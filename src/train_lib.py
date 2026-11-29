import os, json, time, math, glob
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from echo_model import EFNet, count_params
from lora import apply_lora, freeze_for_lora, trainable_state

DATA = os.path.dirname(glob.glob("/kaggle/input/**/index.csv", recursive=True)[0])
CKPT = "/kaggle/working/ckpt/videomamba_t16_k400_f16_res224.pth"
T, SPAN = 16, 31          # 16 stored frames, stride 2 (= every 4th original frame), span 31

class EchoClips(Dataset):
    """train=True: one random clip. train=False: n_clips evenly spaced clips (deterministic)."""
    def __init__(self, split, train, n_clips=1, frac=1.0, limit=None):
        full = pd.read_csv(f"{DATA}/index.csv")
        self.total = int(full.n_kept.sum())
        m = full[full.Split == split].reset_index(drop=True)
        if frac < 1.0:   # nested subsets: same permutation, take the first frac
            perm = np.random.RandomState(0).permutation(len(m))
            m = m.iloc[np.sort(perm[:int(round(frac * len(m)))])].reset_index(drop=True)
        if limit: m = m.iloc[:limit]
        self.start, self.n, self.ef = m.start.values, m.n_kept.values, m.EF.values.astype(np.float32)
        self.train, self.K, self.mm = train, n_clips, None

    def __len__(self): return len(self.n)

    def __getitem__(self, i):
        if self.mm is None:
            self.mm = np.memmap(f"{DATA}/frames.u8", dtype=np.uint8, mode="r", shape=(self.total, 112, 112))
        n = int(self.n[i])
        stride = 2 if n >= SPAN else 1                     # short videos: stride 1
        last = max(n - ((T - 1) * stride + 1), 0)
        if self.train:
            starts = [int(torch.randint(0, last + 1, (1,)))]
        elif self.K == 1:
            starts = [last // 2]
        else:
            starts = np.linspace(0, last, self.K).round().astype(int)
        clips = [self.mm[self.start[i] + np.minimum(s + stride * np.arange(T), n - 1)] for s in starts]
        x = torch.from_numpy(np.stack(clips))[:, None]     # (K,1,T,H,W); frames past the end repeat the last one
        if self.train: x = x[0]
        return x, torch.tensor(self.ef[i] / 100.0)

def augment(x, P=6):
    """x float (B,1,T,H,W) 0-255. Random translation (+-P px) and brightness gain. No flips."""
    B, _, Tn, H, W = x.shape
    xp = F.pad(x.flatten(1, 2), (P, P, P, P))
    out = torch.empty_like(x.flatten(1, 2))
    dx, dy = torch.randint(0, 2 * P + 1, (B,)), torch.randint(0, 2 * P + 1, (B,))
    for b in range(B):
        out[b] = xp[b, :, dy[b]:dy[b] + H, dx[b]:dx[b] + W]
    g = torch.empty(B, 1, 1, 1, 1, device=x.device).uniform_(0.85, 1.15)
    return (out.view_as(x) * g).clamp(0, 255)

def metrics(p, y):
    e = p - y
    return {"mae": float(np.abs(e).mean()), "rmse": float(np.sqrt((e ** 2).mean())),
            "r2": float(1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum()),
            "pearson": float(np.corrcoef(p, y)[0, 1])}

@torch.no_grad()
def predict(net, loader):
    net.eval(); P, Y = [], []
    for x, y in loader:
        B, K = x.shape[:2]
        with torch.autocast("cuda", dtype=torch.float16):
            p = net(x.cuda(non_blocking=True).flatten(0, 1))
        P.append(p.float().view(B, K).mean(1).cpu()); Y.append(y)
    return torch.cat(P).numpy() * 100, torch.cat(Y).numpy() * 100

def make_opt(net, lr, wd):
    dec, nodec = [], []
    for n, p in net.named_parameters():
        if not p.requires_grad: continue
        skip = p.ndim < 2 or any(k in n for k in ("pos_embed", "cls_token", "temporal_pos", "A_log", "A_b_log"))
        (nodec if skip else dec).append(p)
    return torch.optim.AdamW([{"params": dec, "weight_decay": wd}, {"params": nodec, "weight_decay": 0.0}], lr=lr)

DEFAULTS = dict(mode="full", epochs=30, bs=16, lr=1e-4, wd=0.05, warmup_epochs=1, frac=1.0, seed=0,
                drop_path=0.1, val_clips=2, workers=3, aug=True, patience=6, min_epochs=10)

def setup_trainable(net, cfg):
    if cfg["mode"] == "full":
        for p in net.parameters(): p.requires_grad = True
    elif cfg["mode"] == "head":
        for n, p in net.named_parameters(): p.requires_grad = n.startswith("head.")
    elif cfg["mode"] == "lora":
        cfg["lora_layers"] = apply_lora(net, cfg["targets"], cfg.get("rank", 4), cfg.get("scale", 2.0), cfg.get("rank_map"))
        freeze_for_lora(net)
    else:
        raise NotImplementedError(cfg["mode"])

def run(cfg):
    cfg = {**DEFAULTS, **cfg}
    out = f"/kaggle/working/runs/{cfg['name']}"; os.makedirs(out, exist_ok=True)
    torch.manual_seed(cfg["seed"]); np.random.seed(cfg["seed"])
    stats = json.load(open(f"{DATA}/stats.json"))
    net = EFNet(CKPT, stats, drop_path=cfg["drop_path"]).cuda()
    setup_trainable(net, cfg)
    params = [p for p in net.parameters() if p.requires_grad]
    n_train, n_total = count_params(net, True), count_params(net)
    opt, scaler = make_opt(net, cfg["lr"], cfg["wd"]), torch.amp.GradScaler("cuda")
    tr = EchoClips("TRAIN", True, frac=cfg["frac"])
    va = EchoClips("VAL", False, n_clips=cfg["val_clips"])
    g = torch.Generator(); g.manual_seed(cfg["seed"])
    tl = DataLoader(tr, cfg["bs"], shuffle=True, drop_last=True, num_workers=cfg["workers"],
                    pin_memory=True, persistent_workers=True, generator=g)
    vl = DataLoader(va, 16, num_workers=cfg["workers"], pin_memory=True)
    spe = len(tl); total, warm = cfg["epochs"] * spe, cfg["warmup_epochs"] * spe
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm
                                              else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(total - warm, 1))))
    hist, best, start = [], 1e9, 0
    if os.path.exists(f"{out}/last.pt"):
        ck = torch.load(f"{out}/last.pt", map_location="cuda", weights_only=False)
        net.load_state_dict(ck["net"]); opt.load_state_dict(ck["opt"]); scaler.load_state_dict(ck["scaler"])
        sched.load_state_dict(ck["sched"]); hist, best, start = ck["hist"], ck["best"], ck["epoch"]
        print("resumed from epoch", start)
    print(f"[{cfg['name']}] trainable {n_train:,} / {n_total:,} | {len(tr)} train videos | {spe} steps/epoch")
    for ep in range(start, cfg["epochs"]):
        if ep >= cfg["min_epochs"] and ep - (int(np.argmin([h["val"]["mae"] for h in hist])) + 1) >= cfg["patience"]:
            print(f"early stop: no val-MAE gain for {cfg['patience']} epochs"); break
        net.train(); torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); t0 = time.time(); ls = []
        for x, y in tl:
            x, y = x.cuda(non_blocking=True).float(), y.cuda(non_blocking=True)
            if cfg["aug"]: x = augment(x)
            with torch.autocast("cuda", dtype=torch.float16):
                pred = net(x)
            loss = F.smooth_l1_loss(pred.float(), y, beta=0.05)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt); scaler.update(); sched.step(); ls.append(loss.item())
        torch.cuda.synchronize(); tt = time.time() - t0; peak = torch.cuda.max_memory_allocated() / 1e9
        p, yv = predict(net, vl); m = metrics(p, yv)
        hist.append({"epoch": ep + 1, "train_loss": float(np.mean(ls)), "train_time_s": tt, "peak_gb": peak,
                     "val": m, "lr": sched.get_last_lr()[0]})
        if m["mae"] < best:
            best = m["mae"]; torch.save(net.state_dict() if cfg["mode"] == "full" else trainable_state(net), f"{out}/best.pt")
        torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
                    "sched": sched.state_dict(), "hist": hist, "best": best, "epoch": ep + 1}, f"{out}/last.pt")
        print(f"ep {ep+1:2d} | loss {np.mean(ls):.4f} | val MAE {m['mae']:.2f} RMSE {m['rmse']:.2f} R2 {m['r2']:.3f} "
              f"| {tt/60:.1f} min | peak {peak:.2f} GB", flush=True)
        json.dump({"cfg": cfg, "trainable": n_train, "total": n_total, "history": hist,
                   "best_val_mae": best, "finished": ep + 1 == cfg["epochs"]}, open(f"{out}/results.json", "w"), indent=1)
    r = json.load(open(f"{out}/results.json")); r["finished"] = True
    r["best_epoch"] = int(np.argmin([h["val"]["mae"] for h in hist])) + 1; r["epochs_run"] = len(hist)
    json.dump(r, open(f"{out}/results.json", "w"), indent=1)
    return hist

def overfit_test(n=32, steps=150, lr=1e-4):
    stats = json.load(open(f"{DATA}/stats.json"))
    ds = EchoClips("TRAIN", False, n_clips=1, limit=n)        # fixed clip per video so it can be memorised
    dl = DataLoader(ds, 16, shuffle=True, num_workers=2)
    net = EFNet(CKPT, stats, drop_path=0.0).cuda().train()
    opt, scaler = make_opt(net, lr, 0.0), torch.amp.GradScaler("cuda"); it, t0 = 0, time.time()
    while it < steps:
        for x, y in dl:
            x, y = x[:, 0].cuda().float(), y.cuda()
            with torch.autocast("cuda", dtype=torch.float16):
                loss = F.smooth_l1_loss(net(x).float(), y, beta=0.05)
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(net.parameters(), 1.0); scaler.step(opt); scaler.update(); it += 1
            if it % 25 == 0: print(f"step {it} loss {loss.item():.4f}  ({time.time()-t0:.0f}s)")
            if it >= steps: break
    p, yv = predict(net, DataLoader(ds, 16, num_workers=2))
    print("overfit metrics:", metrics(p, yv))
    print("pred std %.2f vs label std %.2f | pred range %.1f-%.1f" % (p.std(), yv.std(), p.min(), p.max()))
