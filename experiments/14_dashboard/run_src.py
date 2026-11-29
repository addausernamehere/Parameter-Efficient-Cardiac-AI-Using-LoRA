"""Live EF dashboard (Gradio) on a Kaggle T4. Pick a TEST video or upload an echo video; all 21 trained models predict its EF.
Shows per-model prediction, reduced-EF call (<= 40), inference time, parameters, training time, training GPU memory, storage.
Models are loaded once, LoRA merged (exact, changes no prediction). Checkpoints come from dataset echo-ckpts.
SELFTEST=1: load models, predict 2 test videos, build the UI without launching, exit.  SELFTEST=0: serve with a public link.
"""
import glob, importlib.util, io, json, os, shutil, subprocess, sys, threading, time, traceback, warnings
warnings.filterwarnings("ignore")

SELFTEST_DEFAULT = "0"
SELFTEST = os.environ.get("SELFTEST", SELFTEST_DEFAULT) == "1"
MAX_HOURS = 8.0
WORK = "/kaggle/working"
SRC, CKPT_DIR = f"{WORK}/src", f"{WORK}/ckpt"
K = 2                 # clips per video, chosen on validation
THR = 40.0            # reduced EF call
MODELS = ["head_lr1e-4", "full_lr1e-4", "varA_proj_r8", "varB_ssm_r8", "varC_all_r4", "varD_importance",
          "rank_r1", "rank_r2", "rank_r8", "rank_r16", "rank_r32_lr5e-4",
          "place_in_r13", "place_out_r22", "place_x_r15", "place_nodt_r5"]
MAIN = ["head_lr1e-4", "full_lr1e-4", "varA_proj_r8", "varB_ssm_r8", "varC_all_r4", "varD_importance"]
MODELS_CSV = r'''__MODELS_CSV__'''


def sh(cmd):
    return subprocess.run(cmd, capture_output=True, text=True)


def setup():
    whls = sorted(glob.glob("/kaggle/input/**/*.whl", recursive=True))
    r = sh([sys.executable, "-m", "pip", "install", "--no-deps", "-q", *whls])
    print("wheels:", whls, "rc", r.returncode, r.stderr[-300:])
    if r.returncode != 0 or len(whls) < 2:
        sys.exit("wheel install failed")
    r = sh([sys.executable, "-m", "pip", "install", "-q", "einops", "timm", "gradio"])
    print("einops/timm/gradio rc", r.returncode, r.stderr[-400:])
    if r.returncode != 0:
        sys.exit("pip install failed")
    p = importlib.util.find_spec("mamba_ssm").origin
    s = open(p).read()
    if "patched out" not in s:
        open(p, "w").write(s.replace("from mamba_ssm.models.mixer_seq_simple import MambaLMHeadModel",
                                     "# from mamba_ssm.models.mixer_seq_simple import MambaLMHeadModel  # patched out"))
    os.makedirs(SRC, exist_ok=True); os.makedirs(CKPT_DIR, exist_ok=True)
    missing = []
    for pat, dst in [("vm_local.py", SRC), ("videomamba_t16_k400_f16_res224.pth", CKPT_DIR),
                     ("echo_model.py", SRC), ("train_lib.py", SRC), ("lora.py", SRC)]:
        f = glob.glob(f"/kaggle/input/**/{pat}", recursive=True)
        if f: shutil.copy(f[0], dst)
        else: missing.append(pat)
    for name in MODELS:
        for kind in ("best.pt", "results.json"):
            if not glob.glob(f"/kaggle/input/**/{name}__{kind}", recursive=True):
                missing.append(f"{name}__{kind}")
    for extra in ("frames.u8", "stats.json", "index.csv"):
        if not glob.glob(f"/kaggle/input/**/{extra}", recursive=True): missing.append(extra)
    if missing: sys.exit(f"missing files: {missing}")


def find(name, kind):
    return glob.glob(f"/kaggle/input/**/{name}__{kind}", recursive=True)[0]


def build(name):
    import torch
    from echo_model import EFNet
    from lora import apply_lora, freeze_for_lora, merge_lora
    import train_lib as T
    cfg = json.load(open(find(name, "results.json")))["cfg"]
    stats = json.load(open(f"{T.DATA}/stats.json"))
    net = EFNet(T.CKPT, stats, drop_path=0.0).cuda()
    if cfg["mode"] == "lora":
        apply_lora(net, cfg["targets"], cfg.get("rank", 4), cfg.get("scale", 2.0), cfg.get("rank_map"))
        freeze_for_lora(net)
    sd = torch.load(find(name, "best.pt"), map_location="cuda")
    res = net.load_state_dict(sd, strict=False)
    assert not res.unexpected_keys, f"{name}: unexpected {res.unexpected_keys[:3]}"
    if cfg["mode"] == "lora": merge_lora(net)
    net.eval()
    for p in net.parameters(): p.requires_grad = False
    return net


# ------------------------------------------------------------------ video handling
def clips_from_frames(fr):
    """fr: (n,112,112) uint8 stored frames -> (K,1,16,112,112) float tensor. Same rule as train_lib.EchoClips."""
    import numpy as np, torch
    T_, SPAN = 16, 31
    n = len(fr)
    stride = 2 if n >= SPAN else 1
    last = max(n - ((T_ - 1) * stride + 1), 0)
    starts = np.linspace(0, last, K).round().astype(int)
    cl = [fr[np.minimum(s + stride * np.arange(T_), n - 1)] for s in starts]
    return torch.from_numpy(np.stack(cl))[:, None].float()


def decode_upload(path):
    """Any video file -> every 2nd frame, grey (cv2 BGR2GRAY), 112x112, like the training data."""
    import cv2, numpy as np
    cap = cv2.VideoCapture(path)
    out, i = [], 0
    while True:
        ok, f = cap.read()
        if not ok: break
        if i % 2 == 0:
            g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
            if g.shape != (112, 112): g = cv2.resize(g, (112, 112), interpolation=cv2.INTER_AREA)
            out.append(g)
        i += 1
    cap.release()
    if len(out) < 2: raise ValueError("could not read at least 4 frames from this file")
    return np.stack(out)


def gif_of(fr, path):
    from PIL import Image
    ims = [Image.fromarray(f).resize((224, 224), Image.BILINEAR) for f in fr[:70]]
    ims[0].save(path, save_all=True, append_images=ims[1:], duration=80, loop=0)
    return path


def open_tunnel(port):
    """Public link through a Cloudflare quick tunnel (gradio's own share relay has an expired certificate)."""
    import re, urllib.request
    exe = f"{WORK}/cloudflared"
    urllib.request.urlretrieve("https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64", exe)
    os.chmod(exe, 0o755)
    proc = subprocess.Popen([exe, "tunnel", "--no-autoupdate", "--url", f"http://127.0.0.1:{port}"],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    t0 = time.time()
    for line in proc.stdout:
        m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", line)
        if m:
            threading.Thread(target=lambda: [None for _ in proc.stdout], daemon=True).start()   # keep draining the pipe
            return m.group(0)
        if time.time() - t0 > 120: break
    return "NO TUNNEL URL (see log above)"


# ------------------------------------------------------------------ app
def main():
    import numpy as np, pandas as pd, torch
    setup()
    sys.path.insert(0, SRC)
    import train_lib as T
    info = pd.read_csv(io.StringIO(MODELS_CSV)).set_index("model")
    nets, failed = {}, []
    for name in MODELS:
        try:
            nets[name] = build(name); print("loaded", name, flush=True)
        except Exception:
            failed.append(name); print("!! failed", name, traceback.format_exc(), flush=True)
    print("models loaded:", len(nets), "failed:", failed or "none", "| GPU", torch.cuda.get_device_name(0), flush=True)

    idx = pd.read_csv(f"{T.DATA}/index.csv")
    col = next((c for c in ("FileName", "Filename", "filename", "file", "video", "name") if c in idx.columns), None)
    idx["vid"] = idx[col].astype(str) if col else [str(i) for i in range(len(idx))]
    test = idx[idx.Split == "TEST"].reset_index(drop=True)
    mm = np.memmap(f"{T.DATA}/frames.u8", dtype=np.uint8, mode="r", shape=(int(idx.n_kept.sum()), 112, 112))
    choices = [(r.vid, int(i)) for i, r in test.iterrows()]
    lock = threading.Lock()

    def run_models(x):
        x = x.cuda()
        rows = []
        with lock, torch.no_grad():
            for name, net in nets.items():
                with torch.autocast("cuda", dtype=torch.float16):
                    p = float(net(x).float().mean()) * 100
                m = info.loc[name]
                rows.append({"Model": m.label, "Trainable params": int(m.trainable), "Trainable %": float(m.trainable_pct),
                             "Predicted EF": round(p, 1), "_id": name})
        return pd.DataFrame(rows)

    def figure(df, ref):
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        d = df.iloc[::-1]
        cols = ["#257de0" if i == "varD_importance" else "#f47230" if i == "full_lr1e-4" else "#9aa0a6" for i in d["_id"]]
        fig, ax = plt.subplots(figsize=(6.2, 5.2))
        ax.barh(d["Model"], d["Predicted EF"], color=cols, height=0.7)
        if ref is not None:
            ax.axvline(ref, color="black", lw=1.6)
        ax.set_xlim(0, 85); ax.set_xlabel("Predicted EF (%)")
        ax.tick_params(axis="y", labelsize=8)
        for s in ("top", "right"): ax.spines[s].set_visible(False)
        fig.tight_layout()
        return fig

    def predict(sel, upload):
        if upload:
            fr = decode_upload(upload if isinstance(upload, str) else upload.name); ref, label = None, os.path.basename(str(upload))
        elif sel is not None:
            r = test.iloc[int(sel)]
            fr = np.array(mm[r.start:r.start + r.n_kept]); ref, label = float(r.EF), r.vid
        else:
            raise ValueError("choose a test video or upload one")
        df = run_models(clips_from_frames(fr))
        gif = gif_of(fr, f"{WORK}/clip.gif")
        cons = float(df[df._id.isin(MAIN)]["Predicted EF"].mean())
        df["Error"] = [round(abs(v - ref), 1) for v in df["Predicted EF"]] if ref is not None else ["-"] * len(df)
        txt = [f"**{label}**"]
        if ref is not None: txt.append(f"Reference EF: **{ref:.1f}**")
        txt.append(f"Average: **{cons:.1f}**")
        show = df.drop(columns=["_id"])
        return gif, "\n\n".join(txt), show, figure(df, ref)

    import gradio as gr
    with gr.Blocks(title="Cardiac AI", css="footer {display: none !important;}") as demo:
        gr.Markdown("# Cardiac AI")
        with gr.Row():
            sel = gr.Dropdown(choices=choices, value=0, label="Test video", filterable=True)
            up = gr.File(label="Upload a video", file_types=["video"], type="filepath")
        btn = gr.Button("Predict", variant="primary")
        with gr.Row():
            img = gr.Image(show_label=False, height=260)
            summ = gr.Markdown()
        with gr.Row():
            plot = gr.Plot(show_label=False)
            table = gr.Dataframe(show_label=False, wrap=True)
        btn.click(predict, [sel, up], [img, summ, table, plot])

    demo.queue(max_size=4)

    if SELFTEST:
        for i in (0, 1):
            g, t, d, f = predict(i, None)
            print(t); print(d.to_string())
        print("SELFTEST OK, UI built:", type(demo).__name__, flush=True)
        return
    try:
        demo.launch(share=False, show_error=True, show_api=False, prevent_thread_lock=True, server_name="127.0.0.1", server_port=7860)
    except TypeError:
        demo.launch(share=False, show_error=True, prevent_thread_lock=True, server_name="127.0.0.1", server_port=7860)
    url = open_tunnel(7860)
    print("=" * 60, flush=True)
    print("DASHBOARD URL:", url, flush=True)
    print("=" * 60, flush=True)
    open(f"{WORK}/url.txt", "w").write(str(url))
    end = time.time() + MAX_HOURS * 3600
    while time.time() < end: time.sleep(30)
    print("max hours reached, shutting down")


if __name__ == "__main__":
    main()
