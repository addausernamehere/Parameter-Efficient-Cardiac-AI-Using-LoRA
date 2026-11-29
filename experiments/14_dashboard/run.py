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
MODELS_CSV = r'''model,label,group,mode,data_pct,trainable,trainable_pct,epochs,train_total_min,train_epoch_min,train_peak_gb,best_val_mae,ckpt_mb,test_mae,test_rmse,test_r2,test_pearson,det_acc,det_prec,det_recall,det_f1,det_auc,infer_ms,infer_peak_mb,infer_unmerged_ms
head_lr1e-4,Head-only,Head-only,head,100,193,0.0028,30,30.8354,1.0278,0.3949,8.1816,0.0024,8.2096,11.9229,0.0489,0.3699,0.8747,,0.0,,0.762,34.4082,454.0479,34.4082
full_lr1e-4,Full fine-tuning,Full fine-tuning,full,100,6930049,100.0,30,107.339,3.578,2.5111,4.2055,26.5555,4.459,6.0155,0.7579,0.8717,0.9483,0.8456,0.7188,0.777,0.9717,34.9297,220.5713,34.9297
varA_proj_r8,LoRA A in/out r8,LoRA variants,lora,100,295105,4.2583,30,106.4387,3.548,2.4844,4.391,1.1518,4.6211,6.2121,0.7418,0.8624,0.9468,0.8538,0.6938,0.7655,0.9657,34.4155,210.3052,40.6181
varB_ssm_r8,LoRA B SSM r8,LoRA variants,lora,100,316609,4.5686,30,105.7019,3.5234,2.1365,4.6854,1.259,4.9615,6.6839,0.7011,0.8398,0.9428,0.8321,0.6812,0.7491,0.9612,37.4588,210.3052,45.7622
varC_all_r4,LoRA C uniform r4,LoRA variants,lora,100,305857,4.4135,30,103.0436,3.4348,2.4845,4.3249,1.2432,4.5591,6.1655,0.7457,0.8647,0.9483,0.8507,0.7125,0.7755,0.966,34.8523,210.3052,52.2975
varD_importance,LoRA D importance,LoRA variants (ours: D),lora,100,305673,4.4108,30,104.5984,3.4866,2.4845,4.2963,1.2449,4.5429,6.1263,0.7489,0.8665,0.9436,0.8607,0.6562,0.7447,0.9706,34.1724,210.3052,50.8292
rank_r1,Rank r1,Rank study,lora,100,76609,1.1055,30,108.465,3.6155,2.4836,4.4772,0.3701,4.7956,6.4693,0.72,0.8506,0.9413,0.84,0.6562,0.7368,0.9658,37.3444,210.3052,51.8927
rank_r2,Rank r2,Rank study,lora,100,153025,2.2081,30,110.2199,3.674,2.4839,4.4639,0.6631,4.6689,6.3293,0.732,0.8584,0.9413,0.8295,0.6688,0.7405,0.9668,34.7503,210.3052,51.9325
rank_r8,Rank r8,Rank study,lora,100,611521,8.8242,30,104.779,3.4926,2.4857,4.2487,2.4093,4.5506,6.1344,0.7482,0.8663,0.9436,0.8284,0.6938,0.7551,0.969,34.7427,210.3052,52.0743
rank_r16,Rank r16,Rank study,lora,100,1146817,16.5485,30,106.0553,3.5352,2.4878,4.2562,4.4513,4.6086,6.1517,0.7468,0.8647,0.9491,0.8417,0.7312,0.7826,0.9683,34.4547,210.3052,50.9878
rank_r32_lr5e-4,Rank r32 (lr 5e-4),Rank study,lora,100,2065345,29.8027,30,104.844,3.4948,2.4915,4.2469,7.9552,4.493,6.0935,0.7516,0.8688,0.953,0.8968,0.7062,0.7902,0.9681,34.5185,210.3052,53.016
place_in_r13,Place in_proj r13,Placement study,lora,100,299713,4.3248,30,100.6181,3.3539,2.2532,4.3885,1.1568,4.5627,6.1184,0.7495,0.868,0.946,0.8421,0.7,0.7645,0.9706,34.3848,210.3052,37.442
place_out_r22,Place out_proj r22,Placement study,lora,100,304321,4.3913,30,102.9754,3.4325,2.3036,4.4341,1.1745,4.6267,6.2248,0.7408,0.8609,0.9475,0.8444,0.7125,0.7729,0.9698,34.3768,210.3052,37.8547
place_x_r15,Place x_proj+x_proj_b r15,Placement study,lora,100,308353,4.4495,30,96.4674,3.2156,2.1365,5.667,1.2045,5.7098,7.8159,0.5913,0.7724,0.9272,0.7863,0.575,0.6643,0.931,35.729,210.3052,40.2872
place_nodt_r5,Place all but dt r5,Placement study,lora,100,287233,4.1447,30,105.3115,3.5104,2.4844,4.4015,1.1477,4.5075,6.073,0.7532,0.8687,0.9522,0.8561,0.7438,0.796,0.9702,37.1891,210.3052,50.933
full_10pct,Full FT 10% data,"Reduced data, full FT",full,10,6930049,100.0,30,10.2078,0.3403,2.5111,6.4776,26.5555,6.337,8.6463,0.4998,0.7128,0.9178,0.8481,0.4188,0.5607,0.8953,34.6783,220.5713,34.6783
full_25pct,Full FT 25% data,"Reduced data, full FT",full,25,6930049,100.0,30,25.5721,0.8524,2.5111,5.1882,26.5555,5.3508,7.2565,0.6477,0.8091,0.9295,0.8365,0.5438,0.6591,0.9567,34.1359,220.5713,34.1359
full_50pct,Full FT 50% data,"Reduced data, full FT",full,50,6930049,100.0,30,55.2065,1.8402,2.5111,4.5526,26.5555,4.8166,6.4028,0.7257,0.8522,0.9421,0.8308,0.675,0.7448,0.9704,35.4903,220.5713,35.4903
D_10pct,LoRA D 10% data,"Reduced data, LoRA D",lora,10,305673,4.4108,30,10.5495,0.3517,2.4845,6.3384,1.2449,6.3806,8.7518,0.4875,0.708,0.9131,0.7952,0.4125,0.5432,0.9044,36.1104,210.3052,53.4092
D_25pct,LoRA D 25% data,"Reduced data, LoRA D",lora,25,305673,4.4108,30,26.5055,0.8835,2.4845,5.2622,1.2449,5.525,7.5338,0.6203,0.7905,0.9256,0.7778,0.5688,0.657,0.9447,35.4481,210.3052,51.9662
D_50pct,LoRA D 50% data,"Reduced data, LoRA D",lora,50,305673,4.4108,30,52.818,1.7606,2.4845,4.6488,1.2449,4.9495,6.6808,0.7014,0.8393,0.946,0.8583,0.6812,0.7596,0.9649,35.5235,210.3052,53.7818'''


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
