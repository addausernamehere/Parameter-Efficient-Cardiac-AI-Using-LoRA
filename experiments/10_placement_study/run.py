"""Placement study at ~300k LoRA params: which layer types get the adapters (uniform rank within a placement).

Two GPUs, one job per GPU at a time (CUDA_VISIBLE_DEVICES), each job is a subprocess calling
train_lib.run(cfg). Outputs (results.json + best.pt per run) are copied to /kaggle/working/out/
as each run finishes. last.pt files are deleted at the end. Stall watchdog + NaN kill as in rank_r32.

Smoke test: set SMOKE=1 in the environment, or change SMOKE_DEFAULT below to "1" before pushing.
Smoke = first placement only, 1 epoch, 5% of the training data, one GPU.
Protocol identical to the rank study: lr 1e-3, scale 2.0, wd 0, 30 epochs, patience 30.
"""
import glob, importlib.util, json, os, queue, shutil, subprocess, sys, threading, time, warnings

warnings.filterwarnings("ignore", category=FutureWarning)

SMOKE_DEFAULT = "0"
SMOKE = os.environ.get("SMOKE", SMOKE_DEFAULT) == "1"

WORK = "/kaggle/working"
SRC, CKPT_DIR, RUNS, OUT = f"{WORK}/src", f"{WORK}/ckpt", f"{WORK}/runs", f"{WORK}/out"
STALL_MIN, MAX_ATTEMPTS = 15, 2   # kill a job with no log output for 15 min, retry once (resumes from last.pt)
# name -> (target layer types, uniform rank). LoRA params per unit rank, summed over 24 blocks (checked against the
# r1 total of 76,416): in_proj 23,040; out_proj 13,824; x_proj 10,272; x_proj_b 10,272; dt_proj 9,504; dt_proj_b 9,504.
PLACEMENTS = {
    "place_in_r13":   (["in_proj"], 13),                                    # 299,520
    "place_out_r22":  (["out_proj"], 22),                                   # 304,128
    "place_x_r15":    (["x_proj", "x_proj_b"], 15),                         # 308,160
    "place_nodt_r5":  (["in_proj", "out_proj", "x_proj", "x_proj_b"], 5),   # 287,040 (r6 would be 344,448)
}   # reference: variant C = all six types r4 = 305,664; A = in/out r8; B = SSM projections r8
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
    items = list(PLACEMENTS.items())
    for name, (targets, r) in (items[:1] if SMOKE else items):
        cfg = dict(name=("smoke_" if SMOKE else "") + name, mode="lora", targets=targets, rank=r,
                   scale=2.0, lr=1e-3, wd=0.0, epochs=30, patience=30, workers=2)
        if SMOKE:
            cfg.update(epochs=1, frac=0.05)
        cfgs.append(cfg)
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
    print("SMOKE mode" if SMOKE else "FULL rank study")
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
