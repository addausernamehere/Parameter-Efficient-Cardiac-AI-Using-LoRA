"""Reduced-data study: full fine-tuning vs LoRA variant D (importance ranks), 10/25/50% of the TRAIN videos.

Two GPUs, one job per GPU at a time (CUDA_VISIBLE_DEVICES), each job a subprocess calling train_lib.run(cfg).
Nested subsets via cfg frac (train_lib: fixed permutation, first frac). Validation set is always the full one.
Protocol as the full-data runs (full FT: lr 1e-4, wd 0.05; D: lr 1e-3, wd 0, scale 2.0, rank_map below,
30 epochs, batch 16). Deviation: patience 30 (early stopping off) for BOTH methods, so each gets 30 epochs
(full-data full FT used patience 6, which never triggered). Seed 0.

Smoke test: SMOKE_DEFAULT = "1" -> one full-FT and one D run, 1 epoch, frac 0.05, one GPU (sequential).
"""
import glob, importlib.util, json, os, queue, shutil, subprocess, sys, threading, time, warnings

warnings.filterwarnings("ignore", category=FutureWarning)

SMOKE_DEFAULT = "0"
SMOKE = os.environ.get("SMOKE", SMOKE_DEFAULT) == "1"

WORK = "/kaggle/working"
SRC, CKPT_DIR, RUNS, OUT = f"{WORK}/src", f"{WORK}/ckpt", f"{WORK}/runs", f"{WORK}/out"
STALL_MIN, MAX_ATTEMPTS = 15, 2   # kill a job with no log output for 15 min, retry once (resumes from last.pt)
RANK_MAP_D = {"layers.7.mixer.dt_proj_b": 3, "layers.10.mixer.dt_proj_b": 2, "layers.3.mixer.in_proj": 6, "layers.0.mixer.x_proj_b": 4, "layers.11.mixer.out_proj": 5, "layers.20.mixer.out_proj": 4, "layers.12.mixer.out_proj": 5, "layers.8.mixer.in_proj": 5, "layers.12.mixer.x_proj": 4, "layers.18.mixer.dt_proj_b": 2, "layers.19.mixer.x_proj_b": 3, "layers.3.mixer.x_proj": 4, "layers.7.mixer.in_proj": 5, "layers.3.mixer.dt_proj_b": 3, "layers.14.mixer.in_proj": 5, "layers.21.mixer.dt_proj": 2, "layers.21.mixer.dt_proj_b": 1, "layers.22.mixer.dt_proj": 2, "layers.3.mixer.out_proj": 6, "layers.14.mixer.dt_proj_b": 2, "layers.23.mixer.dt_proj": 3, "layers.1.mixer.x_proj": 5, "layers.15.mixer.dt_proj": 2, "layers.9.mixer.dt_proj": 2, "layers.2.mixer.out_proj": 6, "layers.8.mixer.x_proj": 4, "layers.19.mixer.x_proj": 4, "layers.15.mixer.x_proj_b": 3, "layers.19.mixer.dt_proj_b": 1, "layers.9.mixer.dt_proj_b": 2, "layers.16.mixer.out_proj": 5, "layers.16.mixer.in_proj": 4, "layers.9.mixer.in_proj": 5, "layers.14.mixer.out_proj": 5, "layers.6.mixer.dt_proj": 1, "layers.22.mixer.x_proj": 5, "layers.2.mixer.dt_proj": 3, "layers.7.mixer.out_proj": 6, "layers.7.mixer.x_proj_b": 4, "layers.14.mixer.dt_proj": 2, "layers.5.mixer.dt_proj_b": 3, "layers.1.mixer.dt_proj": 3, "layers.5.mixer.x_proj_b": 5, "layers.2.mixer.dt_proj_b": 3, "layers.18.mixer.dt_proj": 2, "layers.11.mixer.dt_proj_b": 2, "layers.15.mixer.in_proj": 4, "layers.7.mixer.dt_proj": 3, "layers.20.mixer.dt_proj": 1, "layers.8.mixer.x_proj_b": 4, "layers.11.mixer.in_proj": 5, "layers.11.mixer.dt_proj": 2, "layers.17.mixer.dt_proj": 2, "layers.20.mixer.x_proj_b": 2, "layers.21.mixer.out_proj": 4, "layers.20.mixer.dt_proj_b": 1, "layers.23.mixer.x_proj": 4, "layers.1.mixer.dt_proj_b": 2, "layers.13.mixer.x_proj_b": 4, "layers.13.mixer.x_proj": 5, "layers.1.mixer.x_proj_b": 5, "layers.17.mixer.out_proj": 5, "layers.10.mixer.out_proj": 6, "layers.23.mixer.out_proj": 5, "layers.2.mixer.x_proj": 5, "layers.15.mixer.out_proj": 5, "layers.19.mixer.dt_proj": 2, "layers.8.mixer.dt_proj_b": 2, "layers.9.mixer.x_proj_b": 5, "layers.18.mixer.x_proj_b": 3, "layers.22.mixer.x_proj_b": 3, "layers.20.mixer.x_proj": 3, "layers.21.mixer.in_proj": 4, "layers.21.mixer.x_proj": 4, "layers.4.mixer.dt_proj": 3, "layers.6.mixer.x_proj": 4, "layers.13.mixer.out_proj": 5, "layers.10.mixer.dt_proj": 2, "layers.3.mixer.dt_proj": 3, "layers.18.mixer.x_proj": 3, "layers.8.mixer.out_proj": 6, "layers.4.mixer.x_proj_b": 4, "layers.14.mixer.x_proj": 3, "layers.13.mixer.dt_proj": 2, "layers.18.mixer.in_proj": 4, "layers.11.mixer.x_proj_b": 4, "layers.17.mixer.dt_proj_b": 2, "layers.18.mixer.out_proj": 4, "layers.16.mixer.dt_proj_b": 2, "layers.0.mixer.out_proj": 5, "layers.22.mixer.dt_proj_b": 2, "layers.17.mixer.x_proj": 3, "layers.10.mixer.x_proj": 4, "layers.7.mixer.x_proj": 4, "layers.0.mixer.in_proj": 5, "layers.2.mixer.in_proj": 6, "layers.23.mixer.in_proj": 5, "layers.5.mixer.out_proj": 6, "layers.22.mixer.in_proj": 4, "layers.17.mixer.x_proj_b": 3, "layers.12.mixer.dt_proj_b": 2, "layers.1.mixer.in_proj": 5, "layers.17.mixer.in_proj": 4, "layers.13.mixer.in_proj": 4, "layers.19.mixer.out_proj": 4, "layers.4.mixer.dt_proj_b": 2, "layers.0.mixer.dt_proj": 3, "layers.12.mixer.x_proj_b": 4, "layers.12.mixer.dt_proj": 2, "layers.19.mixer.in_proj": 4, "layers.6.mixer.dt_proj_b": 2, "layers.4.mixer.out_proj": 6, "layers.0.mixer.dt_proj_b": 3, "layers.22.mixer.out_proj": 5, "layers.21.mixer.x_proj_b": 3, "layers.12.mixer.in_proj": 5, "layers.1.mixer.out_proj": 6, "layers.6.mixer.in_proj": 5, "layers.8.mixer.dt_proj": 2, "layers.14.mixer.x_proj_b": 4, "layers.15.mixer.x_proj": 4, "layers.4.mixer.x_proj": 5, "layers.0.mixer.x_proj": 4, "layers.20.mixer.in_proj": 4, "layers.9.mixer.out_proj": 6, "layers.23.mixer.dt_proj_b": 3, "layers.16.mixer.x_proj_b": 3, "layers.5.mixer.dt_proj": 2, "layers.5.mixer.x_proj": 4, "layers.23.mixer.x_proj_b": 5, "layers.5.mixer.in_proj": 6, "layers.15.mixer.dt_proj_b": 2, "layers.10.mixer.x_proj_b": 4, "layers.10.mixer.in_proj": 5, "layers.2.mixer.x_proj_b": 5, "layers.9.mixer.x_proj": 5, "layers.11.mixer.x_proj": 4, "layers.16.mixer.x_proj": 3, "layers.13.mixer.dt_proj_b": 2, "layers.3.mixer.x_proj_b": 5, "layers.6.mixer.out_proj": 6, "layers.4.mixer.in_proj": 6, "layers.16.mixer.dt_proj": 2, "layers.6.mixer.x_proj_b": 4}
TARGETS = ["in_proj", "out_proj", "x_proj", "x_proj_b", "dt_proj", "dt_proj_b"]
FRACS = (0.5, 0.25, 0.1)   # biggest first for load balance
N_GPUS = 2


def sh(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


# ------------------------------------------------------------------ setup (same as the notebook setup cells)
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


# ------------------------------------------------------------------ queue
def make_cfgs():
    cfgs = []
    for frac in ((0.05,) if SMOKE else FRACS):
        pct = int(round(frac * 100))
        tag = ("smoke_" if SMOKE else "") + f"{pct:02d}pct"
        full = dict(name=f"full_{tag}", mode="full", lr=1e-4, wd=0.05, epochs=30, patience=30, workers=2, frac=frac)
        d = dict(name=f"D_{tag}", mode="lora", targets=TARGETS, rank=4, rank_map=RANK_MAP_D, scale=2.0,
                 lr=1e-3, wd=0.0, epochs=30, patience=30, workers=2, frac=frac)
        for c in (full, d):
            if SMOKE: c["epochs"] = 1
            cfgs.append(c)
    return cfgs


def is_finished(name):
    for base in (RUNS, OUT):
        f = f"{base}/{name}/results.json"
        if os.path.exists(f):
            try:
                if json.load(open(f)).get("finished"):
                    return True
            except Exception:
                pass
    return False


WORKER_CODE = ("import json, sys; from train_lib import run; run(json.loads(sys.argv[1]))")


def collect(name):
    os.makedirs(f"{OUT}/{name}", exist_ok=True)
    for fn in ("results.json", "best.pt"):
        src = f"{RUNS}/{name}/{fn}"
        if os.path.exists(src):
            shutil.copy(src, f"{OUT}/{name}/{fn}")
        else:
            print(f"!! {name}: {fn} not found in {RUNS}/{name}", flush=True)


failures, lock = [], threading.Lock()


def gpu_worker(gpu, q):
    while True:
        try:
            cfg = q.get_nowait()
        except queue.Empty:
            return
        name = cfg["name"]
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "PYTHONPATH": SRC, "PYTHONUNBUFFERED": "1"}
        print(f"[gpu{gpu}] START {name}", flush=True); t0 = time.time()
        os.makedirs(f"{OUT}/logs", exist_ok=True)
        rc = -1
        for attempt in range(1, MAX_ATTEMPTS + 1):          # a retry resumes from last.pt (train_lib.run does this)
            with open(f"{OUT}/logs/{name}.log", "a") as lf:
                p = subprocess.Popen([sys.executable, "-c", WORKER_CODE, json.dumps(cfg)], cwd=SRC, env=env,
                                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                last_out, stalled = [time.time()], threading.Event()

                def watchdog(p=p, last_out=last_out, stalled=stalled):
                    while p.poll() is None:
                        time.sleep(30)
                        if time.time() - last_out[0] > STALL_MIN * 60:
                            print(f"!! [gpu{gpu} {name}] no output for {STALL_MIN} min, killing (attempt {attempt})", flush=True)
                            stalled.set(); p.kill(); return
                threading.Thread(target=watchdog, daemon=True).start()
                for line in p.stdout:
                    last_out[0] = time.time()
                    lf.write(line); lf.flush()
                    print(f"[gpu{gpu} {name}] {line}", end="", flush=True)
                    if "val MAE nan" in line:        # diverged: weights are NaN, stop and free the GPU (no retry)
                        print(f"!! [gpu{gpu} {name}] NaN validation, killing run", flush=True)
                        p.kill(); break
                rc = p.wait()
            if rc == 0 or not stalled.is_set():
                break
            print(f"[gpu{gpu}] RETRY {name}: attempt {attempt} stalled", flush=True)
        mins = (time.time() - t0) / 60
        if rc == 0:
            collect(name)
            print(f"[gpu{gpu}] DONE {name} in {mins:.1f} min -> copied to {OUT}/{name}", flush=True)
        else:
            with lock: failures.append(name)
            collect(name)        # keep whatever partial results/best.pt exist
            print(f"[gpu{gpu}] FAILED {name} (rc={rc}) after {mins:.1f} min", flush=True)


def summarize():
    rows = {}
    for f in sorted(glob.glob(f"{OUT}/*/results.json")):
        d = json.load(open(f)); n = os.path.basename(os.path.dirname(f))
        rows[n] = {"trainable": d["trainable"], "best_val_mae": d["best_val_mae"], "best_epoch": d.get("best_epoch"),
                   "epochs_run": d.get("epochs_run", len(d["history"])), "finished": d["finished"]}
    json.dump(rows, open(f"{OUT}/summary.json", "w"), indent=1)
    for n, r in rows.items():
        print(f"{n:12s} trainable {r['trainable']:>10,} | best val MAE {r['best_val_mae']:.3f} "
              f"| best ep {r['best_epoch']} | epochs {r['epochs_run']} | finished {r['finished']}")


def main():
    print("SMOKE mode" if SMOKE else "FULL reduced-data study")
    setup()
    os.makedirs(OUT, exist_ok=True)
    q = queue.Queue()
    for cfg in make_cfgs():
        if is_finished(cfg["name"]):
            print("skip (already finished):", cfg["name"])
            if not os.path.exists(f"{OUT}/{cfg['name']}/results.json"): collect(cfg["name"])
        else:
            q.put(cfg)
    n_gpu = 1 if SMOKE else N_GPUS
    threads = [threading.Thread(target=gpu_worker, args=(g, q)) for g in range(n_gpu)]
    try:
        for t in threads: t.start()
        for t in threads: t.join()
    finally:
        for f in glob.glob(f"{RUNS}/*/last.pt") + glob.glob(f"{OUT}/*/last.pt"):
            os.remove(f); print("deleted", f)
        summarize()
    if failures:
        sys.exit(f"failed runs: {failures}")


if __name__ == "__main__":
    main()
