"""Evaluation kernel: reload every saved best.pt, predict with K clips per video, save per-video predictions + metrics.

MODE (env MODE or MODE_DEFAULT):
  smoke : VAL split, first 48 videos, 3 models, K in (1, 2)       -> code check only
  val   : VAL split, all videos. (a) reproduction check of every model at K=2 vs the best val MAE recorded in training,
          (b) clip-count sweep K in (1,2,4,8,16) for full FT and D, K* chosen by a fixed rule (below)
  test  : TEST split, every model, K = K_TEST (fixed from the val run, never changed after seeing test numbers)
Rule for K*: smallest K_i in the sweep such that mean over {full FT, D} of MAE(K_i) - MAE(K_next) < 0.02.
Models: dataset echo-ckpts holds <name>__best.pt and <name>__results.json (cfg used to rebuild LoRA layers / rank map).
Outputs in /kaggle/working/out/<mode>/: preds_<name>_K<k>.csv (video, split, true_ef, pred_ef), metrics_<name>_K<k>.json,
all_metrics.json (rewritten after every model).
"""
import glob, importlib.util, json, os, shutil, subprocess, sys, time, warnings, traceback

warnings.filterwarnings("ignore", category=FutureWarning)

MODE_DEFAULT = "test"
MODE = os.environ.get("MODE", MODE_DEFAULT)
K_TEST = 2            # replaced by the validation-selected K* before the test run
WORK = "/kaggle/working"
SRC, CKPT_DIR, OUT = f"{WORK}/src", f"{WORK}/ckpt", f"{WORK}/out/{MODE}"
KS_SWEEP = (1, 2, 4, 8, 16)
SWEEP_MODELS = ("full_lr1e-4", "varD_importance")
MODELS = ["head_lr1e-4", "full_lr1e-4", "varA_proj_r8", "varB_ssm_r8", "varC_all_r4", "varD_importance",
          "rank_r1", "rank_r2", "rank_r8", "rank_r16", "rank_r32_lr5e-4",
          "place_in_r13", "place_out_r22", "place_x_r15", "place_nodt_r5",
          "full_10pct", "full_25pct", "full_50pct", "D_10pct", "D_25pct", "D_50pct"]
SMOKE_MODELS = ["head_lr1e-4", "full_lr1e-4", "varD_importance"]


def sh(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


# ------------------------------------------------------------------ setup (same as the training kernels)
def setup():
    whls = sorted(glob.glob("/kaggle/input/**/*.whl", recursive=True))
    print("wheels:", whls)
    r = sh([sys.executable, "-m", "pip", "install", "--no-deps", "-q", *whls])
    print("wheel install return code:", r.returncode, r.stderr[-300:])
    if r.returncode != 0 or len(whls) < 2:
        sys.exit("wheel install failed or fewer than 2 wheels found")
    r = sh([sys.executable, "-m", "pip", "install", "-q", "einops", "timm"])
    print("einops/timm install return code:", r.returncode, r.stderr[-300:])

    p = importlib.util.find_spec("mamba_ssm").origin          # locate without importing
    s = open(p).read()
    if "patched out" not in s:
        s = s.replace("from mamba_ssm.models.mixer_seq_simple import MambaLMHeadModel",
                      "# from mamba_ssm.models.mixer_seq_simple import MambaLMHeadModel  # patched out")
        open(p, "w").write(s)
    print("mamba_ssm __init__ patched out:", "patched out" in open(p).read())

    os.makedirs(SRC, exist_ok=True); os.makedirs(CKPT_DIR, exist_ok=True)
    missing = []
    for pat, dst in [("vm_local.py", SRC), ("videomamba_t16_k400_f16_res224.pth", CKPT_DIR),
                     ("echo_model.py", SRC), ("train_lib.py", SRC), ("lora.py", SRC)]:
        f = glob.glob(f"/kaggle/input/**/{pat}", recursive=True)
        print(pat, "->", f if f else "MISSING")
        if f: shutil.copy(f[0], dst)
        else: missing.append(pat)
    for name in MODELS:
        for kind in ("best.pt", "results.json"):
            if not glob.glob(f"/kaggle/input/**/{name}__{kind}", recursive=True):
                missing.append(f"{name}__{kind}")
    data = glob.glob("/kaggle/input/**/index.csv", recursive=True)
    print("data:", data if data else "MISSING")
    for extra in ("frames.u8", "stats.json"):
        f = glob.glob(f"/kaggle/input/**/{extra}", recursive=True)
        print(extra, "->", f if f else "MISSING")
        if not f: missing.append(extra)
    if not data: missing.append("index.csv")
    if missing:
        sys.exit(f"missing files: {missing}")
    print("nvidia-smi:\n", sh(["nvidia-smi", "-L"]).stdout)


# ------------------------------------------------------------------ evaluation
def find(name, kind):
    f = glob.glob(f"/kaggle/input/**/{name}__{kind}", recursive=True)
    if not f: raise FileNotFoundError(f"{name}__{kind}")
    return f[0]


def build(name):
    import torch
    from echo_model import EFNet
    from lora import apply_lora, freeze_for_lora
    import train_lib as T
    cfg = json.load(open(find(name, "results.json")))["cfg"]
    stats = json.load(open(f"{T.DATA}/stats.json"))
    net = EFNet(T.CKPT, stats, drop_path=0.0).cuda()
    if cfg["mode"] == "lora":
        apply_lora(net, cfg["targets"], cfg.get("rank", 4), cfg.get("scale", 2.0), cfg.get("rank_map"))
        freeze_for_lora(net)
    elif cfg["mode"] == "head":
        for n, p in net.named_parameters(): p.requires_grad = n.startswith("head.")
    sd = torch.load(find(name, "best.pt"), map_location="cuda")
    res = net.load_state_dict(sd, strict=False)
    assert not res.unexpected_keys, f"{name}: unexpected keys {res.unexpected_keys[:3]}"
    if cfg["mode"] == "full":
        assert not res.missing_keys, f"{name}: missing keys {res.missing_keys[:3]}"
    else:   # every tensor that was trained must have come from the checkpoint, and nothing else
        trainable = {n for n, p in net.named_parameters() if p.requires_grad}
        assert trainable == set(sd), f"{name}: trainable/ckpt mismatch ({len(trainable)} vs {len(sd)})"
    net.eval()
    return net, cfg


def video_names(split, limit):
    import pandas as pd
    import train_lib as T
    full = pd.read_csv(f"{T.DATA}/index.csv")
    print("index.csv columns:", list(full.columns), "| splits:", full.Split.value_counts().to_dict())
    m = full[full.Split == split].reset_index(drop=True)
    col = next((c for c in ("FileName", "Filename", "filename", "file", "video", "name") if c in m.columns), None)
    names = m[col].astype(str).tolist() if col else [str(i) for i in range(len(m))]
    return names[:limit] if limit else names


def evaluate(net, split, K, limit):
    from torch.utils.data import DataLoader
    import train_lib as T
    ds = T.EchoClips(split, False, n_clips=K, limit=limit)
    dl = DataLoader(ds, max(1, 128 // K), num_workers=2, pin_memory=True)
    return T.predict(net, dl)


def save(name, split, K, p, y, names, extra):
    import csv
    import numpy as np
    import train_lib as T
    assert len(names) == len(p), (len(names), len(p))
    with open(f"{OUT}/preds_{name}_K{K}.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["video", "split", "true_ef", "pred_ef"])
        for n, t, q in zip(names, y, p): w.writerow([n, split, f"{t:.4f}", f"{q:.4f}"])
    m = {**T.metrics(np.asarray(p, dtype=np.float64), np.asarray(y, dtype=np.float64)), "n": int(len(p)), "K": K,
         "split": split, "name": name, **extra}
    json.dump(m, open(f"{OUT}/metrics_{name}_K{K}.json", "w"), indent=1)
    return m


def main():
    import torch
    print("MODE", MODE, "K_TEST", K_TEST)
    setup()
    sys.path.insert(0, SRC)
    os.makedirs(OUT, exist_ok=True)
    split = "TEST" if MODE == "test" else "VAL"
    limit = 48 if MODE == "smoke" else None
    names = video_names(split, limit)
    print(f"{split}: {len(names)} videos, first names {names[:3]}")
    assert len(names) > 0
    allm, failed = {}, []
    if MODE == "smoke":
        models, jobs = SMOKE_MODELS, {m: (1, 2) for m in SMOKE_MODELS}
    elif MODE == "val":
        models, jobs = MODELS, {m: (KS_SWEEP if m in SWEEP_MODELS else (2,)) for m in MODELS}
    else:
        models, jobs = MODELS, {m: (K_TEST,) for m in MODELS}
    for name in models:
        t0 = time.time()
        try:
            net, cfg = build(name)
            rec = json.load(open(find(name, "results.json")))
            for K in jobs[name]:
                p, y = evaluate(net, split, K, limit)
                extra = {"trainable": rec["trainable"], "recorded_best_val_mae": rec["best_val_mae"], "mode": cfg["mode"]}
                m = save(name, split, K, p, y, names, extra); allm[f"{name}_K{K}"] = m
                chk = f" | recorded val {rec['best_val_mae']:.3f}" if split == "VAL" and K == 2 else ""
                print(f"[{name}] {split} K={K}: MAE {m['mae']:.3f} RMSE {m['rmse']:.3f} R2 {m['r2']:.3f} r {m['pearson']:.3f}{chk}", flush=True)
            del net; torch.cuda.empty_cache()
        except Exception:
            failed.append(name); print(f"!! {name} FAILED\n{traceback.format_exc()}", flush=True)
        json.dump(allm, open(f"{OUT}/all_metrics.json", "w"), indent=1)      # saved after every model
        print(f"   ({time.time()-t0:.0f}s)", flush=True)
    if MODE == "val" and not failed:
        import numpy as np
        mae = {K: float(np.mean([allm[f"{m}_K{K}"]["mae"] for m in SWEEP_MODELS])) for K in KS_SWEEP}
        ks = next((K for K, Kn in zip(KS_SWEEP, KS_SWEEP[1:]) if mae[K] - mae[Kn] < 0.02), KS_SWEEP[-1])
        json.dump({"mean_mae_by_K": mae, "K_star": ks, "rule": "smallest K with mean(full,D) MAE(K)-MAE(next K) < 0.02"},
                  open(f"{OUT}/k_selected.json", "w"), indent=1)
        print("mean MAE by K:", mae, "-> K* =", ks)
        bad = [(n, allm[f"{n}_K2"]["mae"], allm[f"{n}_K2"]["recorded_best_val_mae"]) for n in MODELS
               if abs(allm[f"{n}_K2"]["mae"] - allm[f"{n}_K2"]["recorded_best_val_mae"]) > 0.05]
        print("reproduction mismatches (>0.05):", bad if bad else "none")
    print("FAILED:", failed if failed else "none")
    if failed: sys.exit(f"failed: {failed}")


if __name__ == "__main__":
    main()
