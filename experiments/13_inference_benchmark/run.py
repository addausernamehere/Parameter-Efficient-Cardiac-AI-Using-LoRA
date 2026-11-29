"""Clean inference benchmark: per-video latency, peak GPU memory, merge check, storage size for all 21 models.

One GPU, one model at a time, warm cache. Uses 100 VALIDATION videos (test set untouched), 2 clips per video as in
evaluation, clips pre-loaded on the GPU so only the model forward is timed. LoRA models are timed unmerged and after merge_lora.
"""
import glob, importlib.util, json, os, shutil, subprocess, sys, time, warnings, traceback

warnings.filterwarnings("ignore", category=FutureWarning)

SMOKE_DEFAULT = "0"
SMOKE = os.environ.get("SMOKE", SMOKE_DEFAULT) == "1"
MODE_DEFAULT = "bench"
MODE = os.environ.get("MODE", MODE_DEFAULT)
K_TEST = 2            # replaced by the validation-selected K* before the test run
WORK = "/kaggle/working"
SRC, CKPT_DIR, OUT = f"{WORK}/src", f"{WORK}/ckpt", f"{WORK}/out/{MODE}{'_smoke' if SMOKE else ''}"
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


N_VIDEOS, N_WARM = (20, 3) if SMOKE else (100, 10)


def clips():
    """First N_VIDEOS validation videos, 2 evenly spaced clips each, kept on the GPU (K, 1, T, H, W) float32."""
    import train_lib as T
    ds = T.EchoClips("VAL", False, n_clips=2, limit=N_VIDEOS)
    xs = [ds[i][0].cuda().float() for i in range(len(ds))]
    return xs


def time_model(net, xs):
    import numpy as np, torch
    net.eval()
    preds, ts = [], []
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        for i, x in enumerate(xs):
            torch.cuda.synchronize(); t0 = time.perf_counter()
            with torch.autocast("cuda", dtype=torch.float16):
                p = net(x).float().mean()
            torch.cuda.synchronize(); dt = time.perf_counter() - t0
            preds.append(float(p) * 100)
            if i >= N_WARM: ts.append(dt * 1000)
    return {"median_ms": float(np.median(ts)), "mean_ms": float(np.mean(ts)), "p95_ms": float(np.percentile(ts, 95)),
            "peak_mb": torch.cuda.max_memory_allocated() / 2 ** 20}, np.array(preds)


def main():
    import numpy as np, torch
    print("MODE", MODE)
    setup()
    sys.path.insert(0, SRC)
    from lora import merge_lora
    os.makedirs(OUT, exist_ok=True)
    xs = clips()
    print("clips loaded:", len(xs), tuple(xs[0].shape), "| GPU:", torch.cuda.get_device_name(0), flush=True)
    res, failed = {}, []
    for name in (SMOKE_MODELS if SMOKE else MODELS):
        try:
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
            net, cfg = build(name)
            weights_mb = torch.cuda.memory_allocated() / 2 ** 20
            rec = json.load(open(find(name, "results.json")))
            r = {"name": name, "mode": cfg["mode"], "trainable": rec["trainable"], "total": rec["total"],
                 "weights_mb": weights_mb, "ckpt_mb": os.path.getsize(find(name, "best.pt")) / 2 ** 20}
            t, p0 = time_model(net, xs)
            r["unmerged"] = t
            if cfg["mode"] == "lora":
                merge_lora(net); torch.cuda.empty_cache()
                t2, p1 = time_model(net, xs)
                r["merged"] = t2
                r["merge_max_abs_diff_ef"] = float(np.abs(p0 - p1).max())
                r["merge_mean_abs_diff_ef"] = float(np.abs(p0 - p1).mean())
            r["inference"] = r.get("merged", r["unmerged"])
            res[name] = r
            print(f"[{name}] {r['mode']}: {r['inference']['median_ms']:.1f} ms/video (median), peak {r['inference']['peak_mb']:.0f} MB"
                  + (f", unmerged {r['unmerged']['median_ms']:.1f} ms, merge diff max {r['merge_max_abs_diff_ef']:.4f}" if "merged" in r else "")
                  + f", ckpt {r['ckpt_mb']:.2f} MB", flush=True)
            del net; torch.cuda.empty_cache()
        except Exception:
            failed.append(name); print(f"!! {name} FAILED\n{traceback.format_exc()}", flush=True)
        json.dump({"gpu": torch.cuda.get_device_name(0), "n_videos": len(xs), "n_warmup": N_WARM, "models": res},
                  open(f"{OUT}/bench.json", "w"), indent=1)
    print("FAILED:", failed if failed else "none")
    if failed: sys.exit(f"failed: {failed}")


if __name__ == "__main__":
    main()
