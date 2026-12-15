#!/usr/bin/env python3
"""Evaluation-only experiments for the footwear-variation paper. No training happens here.

Stages (run in this order, or all at once with --stage all):
  project  Invert every test image with each projection variant and score the reconstruction.
             z07   : Z space, truncation psi = 0.7  (exactly what app.py deploys)
             z10   : Z space, psi = 1.0            (isolates the effect of truncation)
             w     : W space, one w for all layers, started at the mean latent
             wplus : W+ space, one w per layer, started at the mean latent
           All variants use the deployed loss (MSE + LPIPS-VGG), Adam lr 0.01 halved every
           200 steps, 1,000 steps, and keep the lowest-loss iterate. Nothing is tuned.
  vary     For the deployed variant only: z_var = z* + sigma * eps, eps ~ N(0, I), K draws per
           sigma, rendered with psi = 0.7 as in app.py, then scored.
  time     Single-image projection latency (batch size 1), as a user request would see it.
  nn       Nearest UT-Zappos50K image (CLIP cosine) for outside inputs, random generator samples,
           reconstructions and variations: a coarse check of how close outputs come to the dataset.
           Needs --utzap_root; skipped without it.
  report   Turns the CSVs into LaTeX tables, macros and figures for the paper.

Scores: LPIPS (AlexNet; the loss uses VGG, so we do not score with the objective itself),
PSNR, SSIM, CLIP ViT-B/32 cosine similarity, and footwear-type agreement from zero-shot
CLIP classification (12 fine types mapped to the 4 UT-Zappos50K categories).

Run from the repository root (needs dnnlib/, legacy.py, torch_utils/, training/), e.g.
  python paper_eval/run_eval.py --stage all \
      --network /path/network-snapshot-007132.pkl \
      --manifest paper_eval/testset/manifest.csv \
      --out paper_eval/results_run --paper_dir paper

Use a CUDA GPU (a free Kaggle or Colab session is enough). CPU is not practical: on a 2-core,
7 GB test machine one forward pass of the full 128-px StyleGAN3-T took 5.7 s and the backward
pass ran out of memory.

--smoke builds a tiny random generator and random-weight scoring networks. It only checks
that the code runs end to end; its numbers mean nothing and must never go in the paper.
"""
import argparse
import csv
import json
import platform
import re
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

CATEGORIES = ["Boots", "Sandals", "Shoes", "Slippers"]
TYPES = ["sneaker", "running shoe", "boot", "ankle boot", "sandal", "flip-flop", "slipper",
         "high-heeled shoe", "ballet flat", "loafer", "oxford shoe", "clog"]
COARSE = {"sneaker": "Shoes", "running shoe": "Shoes", "boot": "Boots", "ankle boot": "Boots",
          "sandal": "Sandals", "flip-flop": "Sandals", "slipper": "Slippers",
          "high-heeled shoe": "Shoes", "ballet flat": "Shoes", "loafer": "Shoes",
          "oxford shoe": "Shoes", "clog": "Shoes"}
TEMPLATES = ["a product photo of a {}.", "a photo of a {} on a white background."]
METHOD_LABELS = {
    "z07": r"$\mathcal{Z}$, $\psi{=}0.7$\textsuperscript{\dag}",
    "z10": r"$\mathcal{Z}$, $\psi{=}1$",
    "w": r"$\mathcal{W}$",
    "wplus": r"$\mathcal{W}^{+}$",
}
SET_LABELS = {"utz": "Catalog", "ext": "Outside"}


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default=str(Path(__file__).resolve().parent.parent),
                    help="StyleGAN3 repository root (default: parent of this folder)")
    ap.add_argument("--network", help="Trained generator pickle, e.g. network-snapshot-007132.pkl")
    ap.add_argument("--manifest", default="paper_eval/testset/manifest.csv")
    ap.add_argument("--out", default="paper_eval/results_run")
    ap.add_argument("--paper_dir", default=None, help="Paper folder; report writes results/ and figures/ into it")
    ap.add_argument("--stage", default="all",
                    choices=["warmup", "project", "score", "vary", "varyspace", "time", "nn", "report", "all"])
    ap.add_argument("--methods", default="z07,z10,w,wplus")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--batch", type=int, default=16, help="Images projected in parallel; lower it if the GPU runs out of memory")
    ap.add_argument("--sigmas", default="0.1,0.2,0.3,0.5")
    ap.add_argument("--k", type=int, default=8, help="Variations drawn per sigma per image")
    ap.add_argument("--vary_methods", default="w,wplus",
                    help="Stage varyspace: spaces whose projected codes also get noise variations, for comparison "
                         "with the deployed Z-space variations")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="Use only the first N images (quick timing run)")
    ap.add_argument("--shard", default="", help="i/n: project only every n-th image starting at i, so n "
                    "processes (one per GPU) can share the work; then run --stage score once")
    ap.add_argument("--hours", type=float, default=0,
                    help="Projection time budget; no new batch is started if it would end after it (0 = none)")
    ap.add_argument("--time_single", type=int, default=3, help="Images timed at batch size 1")
    ap.add_argument("--utzap_root", default=None,
                    help="UT-Zappos50K image folder, for the nearest-training-image check (stage nn)")
    ap.add_argument("--nn_samples", type=int, default=500, help="Random generator samples for the nn check")
    ap.add_argument("--workers", type=int, default=2, help="Image-loading workers for the nn check")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--ops", default="auto", choices=["auto", "ref"],
                    help="StyleGAN3 custom CUDA kernels: auto = use them if they compile, else fall back to the "
                         "reference PyTorch implementation of the same operations; ref = always use the reference")
    ap.add_argument("--smoke", action="store_true", help="Plumbing test with random networks; numbers are meaningless")
    return ap.parse_args()


# ----------------------------------------------------------------------------- setup

def setup(args):
    sys.path.insert(0, str(Path(args.repo).resolve()))
    import torch
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cudnn.benchmark = False
    setup_custom_ops(args)
    return torch.device(args.device)


def setup_custom_ops(args):
    """StyleGAN3 compiles three CUDA kernels (bias_act, upfirdn2d, filtered_lrelu) on first use and, unlike
    StyleGAN2-ADA, stops with an error if a build fails. Each kernel has a reference PyTorch implementation
    of the same operation in the same file; this makes a failed build fall back to it (slower, same maths)."""
    import torch.utils.cpp_extension as cpp_ext
    if not getattr(cpp_ext.load, "_registers_module", False):
        # Newer PyTorch builds the kernel and returns it from load() but no longer makes it importable by
        # name, so StyleGAN3's importlib.import_module(name) fails with ModuleNotFoundError even though the
        # build worked. Registering the returned module under its name fixes that.
        original_load = cpp_ext.load

        def load_and_register(*a, **kw):
            module = original_load(*a, **kw)
            name = kw.get("name", a[0] if a else None)
            if module is not None and name:
                sys.modules[name] = module
            return module
        load_and_register._registers_module = True
        cpp_ext.load = load_and_register

    from torch_utils.ops import bias_act, filtered_lrelu, upfirdn2d
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    used = {}

    def wrap(mod, name):
        original = mod._init
        state = {}

        def safe_init():
            if "ok" not in state:
                if args.ops == "ref":
                    state["ok"] = False
                else:
                    try:
                        state["ok"] = bool(original())
                    except Exception as exc:  # noqa: BLE001  build or import failure
                        print(f"[ops] {name}: CUDA kernel unavailable ({type(exc).__name__}); "
                              f"using the reference PyTorch implementation")
                        state["ok"] = False
                used[name] = "cuda" if state["ok"] else "ref"
                (out / "ops_info.json").write_text(json.dumps(used, indent=2))
            return state["ok"]
        mod._init = safe_init

    for mod, name in ((bias_act, "bias_act"), (upfirdn2d, "upfirdn2d"), (filtered_lrelu, "filtered_lrelu")):
        wrap(mod, name)


def device_name(device):
    import torch
    if device.type == "cuda":
        return torch.cuda.get_device_name(device)
    return f"CPU ({platform.processor() or platform.machine()})"


def load_generator(args, device):
    if args.smoke:
        from training.networks_stylegan3 import Generator
        G = Generator(z_dim=512, c_dim=0, w_dim=512, img_resolution=128, img_channels=3,
                      mapping_kwargs=dict(num_layers=2), channel_base=2048, channel_max=32, num_fp16_res=0)
        save_network_info(args, dict(max_size=16, xflip=False, resolution=128, path="smoke.zip"))
    else:
        if not args.network:
            raise SystemExit("--network is required (path to the trained .pkl)")
        import dnnlib
        import legacy
        with dnnlib.util.open_url(args.network) as f:
            data = legacy.load_network_pkl(f)
        G = data["G_ema"]
        save_network_info(args, dict(data.get("training_set_kwargs") or {}))
    return G.eval().requires_grad_(False).to(device)


def save_network_info(args, kwargs):
    """Training facts StyleGAN3 stores in every snapshot: number of training images, x-flip, resolution
    and the dataset file name (the folder part of the path is dropped)."""
    info = dict(max_size=kwargs.get("max_size"), xflip=kwargs.get("xflip"),
                resolution=kwargs.get("resolution"),
                dataset_file=re.split(r"[\\/]", str(kwargs.get("path") or ""))[-1] or None)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "network_info.json").write_text(json.dumps(info, indent=2))
    print(f"[network] training images: {info['max_size']}, x-flip: {info['xflip']}, "
          f"resolution: {info['resolution']}, dataset file: {info['dataset_file']}")


def read_manifest(args):
    with open(args.manifest, newline="") as f:
        rows = list(csv.DictReader(f))
    if args.limit:
        rows = rows[: args.limit]
    base = Path(args.manifest).resolve().parent
    for i, r in enumerate(rows):
        r["index"] = i
        p = Path(r["path"])
        r["path"] = str(p if p.is_absolute() else base / p)
        if not Path(r["path"]).exists():
            raise SystemExit(f"Image listed in the manifest is missing: {r['path']}")
    return rows


def load_target(path, res):
    """Exactly the deployed preprocessing in app.py: RGB, resize to res x res, scale to [-1, 1]."""
    import torch
    img = Image.open(path).convert("RGB").resize((res, res))
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return torch.from_numpy(arr.transpose(2, 0, 1).copy()) * 2 - 1


def to_uint8(img):
    """[N,3,H,W] in [-1,1] -> list of HxWx3 uint8 arrays."""
    x = ((img.detach().float().cpu().clamp(-1, 1) + 1) * 127.5).round().to(dtype=__import__("torch").uint8)
    return [a.permute(1, 2, 0).numpy() for a in x]


def save_png(arr, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(path)


def seeded_randn(shape, seed, device):
    import torch
    g = torch.Generator().manual_seed(int(seed) & 0x7FFFFFFF)
    return torch.randn(shape, generator=g).to(device)


# ----------------------------------------------------------------------------- scoring

class Scorer:
    def __init__(self, device, smoke):
        import lpips
        import open_clip
        import torch
        self.torch = torch
        self.device = device
        self.lp_alex = lpips.LPIPS(net="alex", pnet_rand=smoke, verbose=False).to(device).eval()
        model, _, preprocess = open_clip.create_model_and_transforms(
            "ViT-B-32", pretrained=None if smoke else "openai")
        self.clip = model.to(device).eval()
        self.preprocess = preprocess
        tokenizer = open_clip.get_tokenizer("ViT-B-32")
        with torch.no_grad():
            feats = []
            for t in TYPES:
                tok = tokenizer([tpl.format(t) for tpl in TEMPLATES]).to(device)
                e = self.clip.encode_text(tok).float()
                e = e / e.norm(dim=-1, keepdim=True)
                e = e.mean(0)
                feats.append(e / e.norm())
            self.text = torch.stack(feats)  # [T, D]

    def lpips(self, a, b):
        with self.torch.no_grad():
            return self.lp_alex(a.to(self.device), b.to(self.device)).flatten().cpu().numpy()

    def clip_embed(self, imgs):
        torch = self.torch
        with torch.no_grad():
            batch = torch.stack([self.preprocess(Image.fromarray(a)) for a in to_uint8(imgs)]).to(self.device)
            e = self.clip.encode_image(batch).float()
            return e / e.norm(dim=-1, keepdim=True)

    def classify(self, emb):
        idx = (emb @ self.text.T).argmax(dim=1).cpu().numpy()
        fine = [TYPES[i] for i in idx]
        return fine, [COARSE[t] for t in fine]


def psnr(a, b):
    x = (a.detach().float().cpu() + 1) / 2
    y = (b.detach().float().cpu() + 1) / 2
    mse = (x - y).pow(2).flatten(1).mean(1).clamp_min(1e-10)
    return (10 * (1.0 / mse).log10()).numpy()


def ssim(a, b):
    from skimage.metrics import structural_similarity
    return np.array([structural_similarity(x, y, channel_axis=2, data_range=255)
                     for x, y in zip(to_uint8(a), to_uint8(b))])


# ----------------------------------------------------------------------------- projection

def synth_fn(G, method):
    if method == "z07":
        return lambda v: G(v, None, truncation_psi=0.7, noise_mode="const")
    if method == "z10":
        return lambda v: G(v, None, truncation_psi=1.0, noise_mode="const")
    if method == "w":
        return lambda v: G.synthesis(v.unsqueeze(1).repeat(1, G.num_ws, 1), noise_mode="const")
    if method == "wplus":
        return lambda v: G.synthesis(v, noise_mode="const")
    raise ValueError(method)


def init_latent(G, method, indices, seed, device):
    import torch
    if method in ("z07", "z10"):
        # One random start per image, like app.py, but seeded per image so results do not
        # depend on batch composition.
        return torch.cat([seeded_randn([1, G.z_dim], seed * 1_000_003 + i, device) for i in indices])
    w_avg = G.mapping.w_avg.detach().to(device)
    if method == "w":
        return w_avg.unsqueeze(0).repeat(len(indices), 1).clone()
    return w_avg.view(1, 1, -1).repeat(len(indices), G.num_ws, 1).clone()


def project(G, lpips_vgg, targets, method, indices, args, device):
    """Batched version of app.py's project_image_z_space; per-image dynamics are unchanged
    because the summed loss gives each latent its own gradient and Adam is element-wise."""
    import torch
    synth = synth_fn(G, method)
    var = init_latent(G, method, indices, args.seed, device).requires_grad_(True)
    opt = torch.optim.Adam([var], lr=args.lr)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=200, gamma=0.5)
    best = torch.full([len(indices)], float("inf"), device=device)
    best_var = var.detach().clone()
    for _ in range(args.steps):
        img = synth(var)
        mse = (img - targets).pow(2).flatten(1).mean(1)
        lp = lpips_vgg(img, targets).flatten()
        loss = mse + lp
        with torch.no_grad():
            better = loss < best
            best = torch.where(better, loss.detach(), best)
            best_var[better] = var.detach()[better]
        opt.zero_grad(set_to_none=True)
        loss.sum().backward()
        opt.step()
        sched.step()
    with torch.no_grad():
        recon = synth(best_var)
    return best_var.detach(), recon.detach(), best.detach().cpu().numpy()


DEPLOYED = dict(steps=1000, lr=0.01)  # app.py settings; the paper text assumes these


def check_run_config(args):
    """One set of projection settings per --out folder, so a resumed run cannot mix settings."""
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = dict(steps=args.steps, lr=args.lr, seed=args.seed, smoke=bool(args.smoke),
               network=Path(args.network).name if args.network else None)
    f = out / "run_config.json"
    if f.exists():
        old = json.loads(f.read_text())
        diff = {k: (old.get(k), v) for k, v in cfg.items() if old.get(k) != v}
        if diff:
            raise SystemExit(f"{out} was made with other settings (old, new): {diff}. Use a new --out folder.")
    else:
        f.write_text(json.dumps(cfg, indent=2))
    if not args.smoke and (args.steps != DEPLOYED["steps"] or args.lr != DEPLOYED["lr"]):
        print(f"WARNING: steps/lr differ from the deployed {DEPLOYED}; the paper will show a red banner.")


def stage_project(args, device, rows):
    import lpips
    import torch
    check_run_config(args)
    G = load_generator(args, device)
    res = G.img_resolution
    lpips_vgg = lpips.LPIPS(net="vgg", pnet_rand=args.smoke, verbose=False).to(device).eval()
    for p in lpips_vgg.parameters():
        p.requires_grad_(False)
    out = Path(args.out)
    timing = {}
    shard_i, shard_n = 0, 1
    if args.shard:
        shard_i, shard_n = (int(v) for v in args.shard.split("/"))
    mine = [r for j, r in enumerate(rows) if j % shard_n == shard_i]
    t_start, last_batch, out_of_time = time.time(), 0.0, False
    for method in [m for m in args.methods.split(",") if m]:
        if out_of_time:
            break
        todo = [r for r in mine if not (out / "latents" / method / f"{r['image_id']}.npy").exists()]
        print(f"[project] {method}: {len(todo)} of {len(mine)} images to do", flush=True)
        spent, done = 0.0, 0
        for start in range(0, len(todo), args.batch):
            chunk = todo[start: start + args.batch]
            # A short last batch takes about as long per step as a full one.
            if args.hours and time.time() - t_start + last_batch > args.hours * 3600:
                print(f"[project] time budget of {args.hours} h reached; stopping before the next batch", flush=True)
                out_of_time = True
                break
            targets = torch.stack([load_target(r["path"], res) for r in chunk]).to(device)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.time()
            latent, recon, loss = project(G, lpips_vgg, targets, method, [r["index"] for r in chunk], args, device)
            if device.type == "cuda":
                torch.cuda.synchronize()
            spent += time.time() - t0
            last_batch = max(last_batch, time.time() - t0)
            done += len(chunk)
            for r, lat, img, l in zip(chunk, latent.cpu().numpy(), to_uint8(recon), loss):
                save_png(img, out / "recon" / method / f"{r['image_id']}.png")
                (out / "latents" / method).mkdir(parents=True, exist_ok=True)
                np.save(out / "latents" / method / f"{r['image_id']}.npy", lat)
                with open(out / "latents" / method / f"{r['image_id']}.loss", "w") as f:
                    f.write(f"{float(l):.6f}")
            print(f"  {method}: {done}/{len(todo)} done, {spent / done:.1f} s per image (batched)", flush=True)
        if done:
            timing[method] = dict(images=done, batch=args.batch, seconds_per_image_batched=spent / done)
    if timing:
        tf = out / (f"timing_batched_shard{shard_i}of{shard_n}.json" if args.shard else "timing_batched.json")
        old = json.loads(tf.read_text()) if tf.exists() else {}
        for m, t in timing.items():
            if m in old:  # a resumed run: pool with the earlier part
                n = old[m]["images"] + t["images"]
                t = dict(images=n, batch=t["batch"], seconds_per_image_batched=(
                    old[m]["seconds_per_image_batched"] * old[m]["images"] + t["seconds_per_image_batched"] * t["images"]) / n)
            old[m] = t
        old["device"] = device_name(device)
        tf.write_text(json.dumps(old, indent=2))
    if args.shard:
        print("[project] shard finished; run --stage score once all shards are done", flush=True)
    else:
        score_reconstructions(args, device, rows, G)


def stage_warmup(args, device, rows):
    """Builds StyleGAN3's CUDA kernels once (two short steps on one image, nothing saved), so that
    processes started afterwards on other GPUs reuse the build instead of compiling at the same time."""
    import copy
    import lpips
    G = load_generator(args, device)
    lpips_vgg = lpips.LPIPS(net="vgg", pnet_rand=args.smoke, verbose=False).to(device).eval()
    a = copy.copy(args)
    a.steps = 2
    project(G, lpips_vgg, load_target(rows[0]["path"], G.img_resolution).unsqueeze(0).to(device), "z07",
            [rows[0]["index"]], a, device)
    print("[warmup] kernels ready", flush=True)


def stage_score(args, device, rows):
    """Scores every reconstruction on disk and merges the per-shard timing files."""
    out = Path(args.out)
    shards = sorted(out.glob("timing_batched_shard*.json"))
    if shards:
        merged, tf = {}, out / "timing_batched.json"
        for f in shards:
            t = json.loads(f.read_text())
            merged["device"] = t.get("device")
            for m, v in t.items():
                if m == "device":
                    continue
                if m in merged:
                    n = merged[m]["images"] + v["images"]
                    v = dict(images=n, batch=v["batch"], seconds_per_image_batched=(
                        merged[m]["seconds_per_image_batched"] * merged[m]["images"]
                        + v["seconds_per_image_batched"] * v["images"]) / n)
                merged[m] = v
        tf.write_text(json.dumps(merged, indent=2))
    G = load_generator(args, device)
    score_reconstructions(args, device, rows, G)
    for m in ALL_METHODS:
        n = sum((out / "latents" / m / f"{r['image_id']}.npy").exists() for r in rows)
        print(f"[score] {m}: {n} of {len(rows)} images projected", flush=True)


def score_reconstructions(args, device, rows, G):
    scorer = Scorer(device, args.smoke)
    out = Path(args.out)
    res = G.img_resolution
    records = []
    for method in [m for m in args.methods.split(",") if m]:
        have = [r for r in rows if (out / "recon" / method / f"{r['image_id']}.png").exists()]
        for start in range(0, len(have), 32):
            chunk = have[start: start + 32]
            x = __import__("torch").stack([load_target(r["path"], res) for r in chunk])
            y = __import__("torch").stack([load_target(out / "recon" / method / f"{r['image_id']}.png", res) for r in chunk])
            ex, ey = scorer.clip_embed(x), scorer.clip_embed(y)
            fx, cx = scorer.classify(ex)
            fy, cy = scorer.classify(ey)
            lp, ps, ss = scorer.lpips(x, y), psnr(x, y), ssim(x, y)
            cs = (ex * ey).sum(1).cpu().numpy()
            for j, r in enumerate(chunk):
                loss_file = out / "latents" / method / f"{r['image_id']}.loss"
                records.append(dict(
                    image_id=r["image_id"], set=r["set"], category=r["category"], method=method,
                    lpips=float(lp[j]), psnr=float(ps[j]), ssim=float(ss[j]), clip_sim=float(cs[j]),
                    type_in=fx[j], type_out=fy[j], coarse_in=cx[j], coarse_out=cy[j],
                    type_agree=int(fx[j] == fy[j]), coarse_agree=int(cx[j] == cy[j]),
                    coarse_in_label_match=int(cx[j] == r["category"]),
                    final_loss=float(loss_file.read_text()) if loss_file.exists() else float("nan")))
    write_csv(out / "per_image_recon.csv", records)
    print(f"[project] wrote {len(records)} rows to {out / 'per_image_recon.csv'}")


# ----------------------------------------------------------------------------- variations

def stage_vary(args, device, rows):
    import torch
    check_run_config(args)
    G = load_generator(args, device)
    res = G.img_resolution
    scorer = Scorer(device, args.smoke)
    out = Path(args.out)
    sigmas = [float(s) for s in args.sigmas.split(",")]
    synth = synth_fn(G, "z07")
    records = []
    have = [r for r in rows if (out / "latents" / "z07" / f"{r['image_id']}.npy").exists()]
    print(f"[vary] {len(have)} images x {len(sigmas)} sigmas x {args.k} draws")
    for n, r in enumerate(have):
        zstar = torch.from_numpy(np.load(out / "latents" / "z07" / f"{r['image_id']}.npy")).to(device).view(1, -1)
        x = load_target(r["path"], res).unsqueeze(0)
        with torch.no_grad():
            recon = synth(zstar).cpu()
        e_x, e_r = scorer.clip_embed(x), scorer.clip_embed(recon)
        _, c_x = scorer.classify(e_x)
        _, c_r = scorer.classify(e_r)
        for s_idx, sigma in enumerate(sigmas):
            eps = torch.cat([seeded_randn([1, G.z_dim],
                                          args.seed * 1_000_003 + r["index"] * 1009 + s_idx * 101 + k, device)
                             for k in range(args.k)])
            with torch.no_grad():
                imgs = synth(zstar.repeat(args.k, 1) + sigma * eps).cpu()
            save_png(to_uint8(imgs[:1])[0], out / "var" / f"sigma{sigma:g}" / f"{r['image_id']}.png")
            e_v = scorer.clip_embed(imgs)
            _, c_v = scorer.classify(e_v)
            to_recon = scorer.lpips(imgs, recon.repeat(args.k, 1, 1, 1))
            to_input = scorer.lpips(imgs, x.repeat(args.k, 1, 1, 1))
            ii, jj = np.triu_indices(args.k, 1)
            pair = scorer.lpips(imgs[ii], imgs[jj]) if len(ii) else np.array([np.nan])
            records.append(dict(
                image_id=r["image_id"], set=r["set"], category=r["category"], sigma=sigma, k=args.k,
                lpips_to_recon=float(to_recon.mean()), lpips_to_input=float(to_input.mean()),
                diversity=float(pair.mean()),
                coarse_kept_vs_recon=float(np.mean([c == c_r[0] for c in c_v])),
                coarse_kept_vs_input=float(np.mean([c == c_x[0] for c in c_v])),
                clip_sim_to_input=float((e_v @ e_x.T).mean().cpu())))
        if (n + 1) % 10 == 0 or n + 1 == len(have):
            print(f"  {n + 1}/{len(have)} images")
    write_csv(out / "per_image_var.csv", records)
    print(f"[vary] wrote {len(records)} rows")


def w_spread(G, device, n=10000, seed=12345):
    """Per-dimension standard deviation of W codes from n mapped random z (psi = 1), so that noise
    in W and W+ is scaled to that space's own spread, as unit-variance noise is in Z."""
    import torch
    with torch.no_grad():
        ws = []
        for start in range(0, n, 1000):
            z = seeded_randn([min(1000, n - start), G.z_dim], seed + start, device)
            ws.append(G.mapping(z, None, truncation_psi=1.0)[:, 0, :])
        return torch.cat(ws).std(0)


def stage_varyspace(args, device, rows):
    """Noise variations from the W and W+ projections, measured exactly as stage vary measures the
    deployed Z-space variations. Noise: w* + sigma * s * eps, with s the per-dimension spread of W
    (w_spread) and eps standard normal; for W+ every layer gets its own eps."""
    import torch
    check_run_config(args)
    G = load_generator(args, device)
    res = G.img_resolution
    scorer = Scorer(device, args.smoke)
    out = Path(args.out)
    sigmas = [float(s) for s in args.sigmas.split(",")]
    spread = w_spread(G, device)
    np.save(out / "w_spread.npy", spread.cpu().numpy())
    records = []
    for m_idx, method in enumerate([m for m in args.vary_methods.split(",") if m]):
        if method not in ("w", "wplus"):
            raise SystemExit(f"--vary_methods: only w and wplus (z07 variations come from stage vary), got {method}")
        synth = synth_fn(G, method)
        have = [r for r in rows if (out / "latents" / method / f"{r['image_id']}.npy").exists()]
        print(f"[varyspace] {method}: {len(have)} images x {len(sigmas)} sigmas x {args.k} draws", flush=True)
        for n, r in enumerate(have):
            wstar = torch.from_numpy(np.load(out / "latents" / method / f"{r['image_id']}.npy")).to(device).unsqueeze(0)
            x = load_target(r["path"], res).unsqueeze(0)
            with torch.no_grad():
                recon = synth(wstar).cpu()
            e_x, e_r = scorer.clip_embed(x), scorer.clip_embed(recon)
            _, c_x = scorer.classify(e_x)
            _, c_r = scorer.classify(e_r)
            for s_idx, sigma in enumerate(sigmas):
                eps = torch.cat([seeded_randn([1] + list(wstar.shape[1:]),
                                              args.seed * 1_000_003 + r["index"] * 1009 + s_idx * 101 + k
                                              + (m_idx + 1) * 7_000_003, device)
                                 for k in range(args.k)])
                with torch.no_grad():
                    imgs = synth(wstar.repeat(args.k, *[1] * (wstar.dim() - 1)) + sigma * spread * eps).cpu()
                save_png(to_uint8(imgs[:1])[0], out / "var_spaces" / method / f"sigma{sigma:g}" / f"{r['image_id']}.png")
                e_v = scorer.clip_embed(imgs)
                _, c_v = scorer.classify(e_v)
                to_recon = scorer.lpips(imgs, recon.repeat(args.k, 1, 1, 1))
                to_input = scorer.lpips(imgs, x.repeat(args.k, 1, 1, 1))
                ii, jj = np.triu_indices(args.k, 1)
                pair = scorer.lpips(imgs[ii], imgs[jj]) if len(ii) else np.array([np.nan])
                records.append(dict(
                    image_id=r["image_id"], set=r["set"], category=r["category"], method=method, sigma=sigma, k=args.k,
                    lpips_to_recon=float(to_recon.mean()), lpips_to_input=float(to_input.mean()),
                    diversity=float(pair.mean()),
                    coarse_kept_vs_recon=float(np.mean([c == c_r[0] for c in c_v])),
                    coarse_kept_vs_input=float(np.mean([c == c_x[0] for c in c_v])),
                    clip_sim_to_input=float((e_v @ e_x.T).mean().cpu())))
            if (n + 1) % 20 == 0 or n + 1 == len(have):
                print(f"  {method}: {n + 1}/{len(have)} images", flush=True)
    write_csv(out / "per_image_var_spaces.csv", records)
    print(f"[varyspace] wrote {len(records)} rows", flush=True)


# ----------------------------------------------------------------------------- timing

def stage_time(args, device, rows):
    import lpips
    import torch
    if args.time_single <= 0:
        return
    check_run_config(args)
    G = load_generator(args, device)
    lpips_vgg = lpips.LPIPS(net="vgg", pnet_rand=args.smoke, verbose=False).to(device).eval()
    for p in lpips_vgg.parameters():
        p.requires_grad_(False)
    secs = []
    for r in rows[: args.time_single]:
        target = load_target(r["path"], G.img_resolution).unsqueeze(0).to(device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        project(G, lpips_vgg, target, "z07", [r["index"]], args, device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        secs.append(time.time() - t0)
        print(f"[time] {r['image_id']}: {secs[-1]:.1f} s")
    info = dict(device=device_name(device), steps=args.steps, images=len(secs),
                seconds_single_mean=float(np.mean(secs)), seconds_single_all=secs)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / "timing_single.json").write_text(json.dumps(info, indent=2))


# ----------------------------------------------------------------------------- nearest training images

class _ImageFiles:
    """Map-style dataset for a DataLoader. A plain module-level class, so it also pickles when
    workers start with spawn or forkserver."""

    def __init__(self, files, preprocess):
        self.files, self.preprocess = list(files), preprocess

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        with Image.open(self.files[i]) as im:
            return self.preprocess(im.convert("RGB"))


def list_image_files(root):
    exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    return sorted(p for p in Path(root).rglob("*") if p.suffix.lower() in exts)


def embed_files(scorer, files, workers, batch=256):
    """Unit-length CLIP image embeddings (float16) for a list of image files."""
    import torch

    def run(nw):
        loader = torch.utils.data.DataLoader(_ImageFiles(files, scorer.preprocess), batch_size=batch,
                                             num_workers=nw, shuffle=False)
        chunks = []
        with torch.no_grad():
            for n, x in enumerate(loader):
                e = scorer.clip.encode_image(x.to(scorer.device)).float()
                chunks.append((e / e.norm(dim=-1, keepdim=True)).half().cpu())
                if (n + 1) % 20 == 0:
                    print(f"  embedded {min((n + 1) * batch, len(files))}/{len(files)}")
        return torch.cat(chunks).numpy()

    try:
        return run(workers)
    except Exception as exc:  # worker start-up problems on some notebook setups
        if workers == 0:
            raise
        print(f"  loader with {workers} workers failed ({exc}); retrying with 0")
        return run(0)


def stage_nn(args, device, rows):
    """For each query image, the most similar UT-Zappos50K image by CLIP cosine similarity.
    For catalog queries the input's own dataset image is excluded, so the score asks whether a
    result is a near copy of some other dataset image. This is a coarse proxy, not a novelty proof."""
    import torch
    if not args.utzap_root:
        print("[nn] skipped: give --utzap_root to run the nearest-training-image check")
        return
    check_run_config(args)
    out = Path(args.out)
    nn_dir = out / "nn"
    nn_dir.mkdir(parents=True, exist_ok=True)
    root = Path(args.utzap_root)
    files = list_image_files(root)
    if not files:
        raise SystemExit(f"No images under {root}")
    rel = [f.relative_to(root).as_posix() for f in files]
    scorer = Scorer(device, args.smoke)
    emb_file, list_file = nn_dir / "train_emb.npy", nn_dir / "train_files.txt"
    if emb_file.exists() and list_file.exists() and list_file.read_text().splitlines() == rel:
        train = np.load(emb_file)
        print(f"[nn] reusing embeddings of {len(rel)} dataset images")
    else:
        print(f"[nn] embedding {len(rel)} dataset images")
        train = embed_files(scorer, files, args.workers)
        np.save(emb_file, train)
        list_file.write_text("\n".join(rel) + "\n")
    T = torch.from_numpy(train).to(device).float()
    index_of = {r: i for i, r in enumerate(rel)}

    G = load_generator(args, device)
    res = G.img_resolution
    synth = synth_fn(G, "z07")
    by_id = {r["image_id"]: r for r in rows}
    queries = []  # (record, path of the query image as saved on disk)
    for r in rows:
        if r["set"] == "ext":
            queries.append((dict(kind="input", image_id=r["image_id"], set="ext", sigma=""), Path(r["path"])))
    for r in rows:
        p = out / "recon" / "z07" / f"{r['image_id']}.png"
        if p.exists():
            queries.append((dict(kind="recon", image_id=r["image_id"], set=r["set"], sigma=""), p))
    for sigma in [float(s) for s in args.sigmas.split(",")]:
        for r in rows:
            p = out / "var" / f"sigma{sigma:g}" / f"{r['image_id']}.png"
            if p.exists():
                queries.append((dict(kind="variation", image_id=r["image_id"], set=r["set"], sigma=sigma), p))
    sample_dir = nn_dir / "samples"
    with torch.no_grad():
        for start in range(0, args.nn_samples, 25):
            idx = list(range(start, min(start + 25, args.nn_samples)))
            z = torch.cat([seeded_randn([1, G.z_dim], 7_000_003 + i, device) for i in idx])
            for i, img in zip(idx, to_uint8(synth(z))):
                p = sample_dir / f"sample_{i:04d}.png"
                save_png(img, p)
                queries.append((dict(kind="sample", image_id=p.stem, set="", sigma=""), p))
    print(f"[nn] {len(queries)} query images against {len(rel)} dataset images")

    records = []
    for start in range(0, len(queries), 64):
        chunk = queries[start: start + 64]
        x = torch.stack([load_target(p, res) for _, p in chunk])
        with torch.no_grad():
            sims, idx = (scorer.clip_embed(x) @ T.T).topk(min(2, T.shape[0]), dim=1)
        sims, idx = sims.cpu().numpy(), idx.cpu().numpy()
        for (rec, p), s_row, i_row in zip(chunk, sims, idx):
            own = None
            src = by_id.get(rec["image_id"])
            if src is not None and src["set"] == "utz":
                own = index_of.get(f"{src['category']}/{src['source']}")
            first = 0
            if own is not None and int(i_row[0]) == own and len(i_row) > 1:
                first = 1
            records.append(dict(
                rec, query=str(p), nn_sim=float(s_row[0]), nn_file=rel[int(i_row[0])],
                self_nn="" if own is None else int(int(i_row[0]) == own),
                nn_sim_excl_self=float(s_row[first]), nn_file_excl_self=rel[int(i_row[first])]))
    write_csv(nn_dir / "nn.csv", records)
    make_nn_figure(nn_dir, records, root)
    print(f"[nn] wrote {len(records)} rows to {nn_dir / 'nn.csv'}")


def label_font(size):
    """A TrueType font with Greek letters (psi, sigma). Pillow's fallback font has none, and
    'DejaVuSans.ttf' is not on Pillow's search path everywhere (it was missing on Kaggle), so try
    the copy that ships with matplotlib first."""
    candidates = []
    try:
        import matplotlib
        candidates.append(str(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf"))
    except ImportError:
        pass
    candidates += ["DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                   "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"]
    for c in candidates:
        try:
            return ImageFont.truetype(c, size)
        except OSError:
            continue
    print("[report] warning: no TrueType font found; Greek letters in figure labels may not render")
    return ImageFont.load_default()


def make_nn_figure(nn_dir, records, root, n_pairs=6):
    """Rule-based: the variations with the highest similarity to a dataset image (own input
    excluded), each beside that dataset image."""
    pool = sorted([r for r in records if r["kind"] == "variation"],
                  key=lambda r: float(r["nn_sim_excl_self"]), reverse=True)[:n_pairs]
    if not pool:
        return None
    cell, pad, gap, head = 128, 6, 18, 22
    per_row = 3
    nrows = (len(pool) + per_row - 1) // per_row
    W = per_row * (2 * cell + pad + gap) - gap + 2 * pad
    H = nrows * (cell + head + pad) + pad
    canvas = Image.new("RGB", (W, H), "white")
    draw = ImageDraw.Draw(canvas)
    font = label_font(13)
    for k, r in enumerate(pool):
        row, col = divmod(k, per_row)
        x0 = pad + col * (2 * cell + pad + gap)
        y0 = pad + row * (cell + head + pad)
        sigma = float(r["sigma"])
        draw.text((x0, y0 + 2), f"σ={sigma:g} | sim {float(r['nn_sim_excl_self']):.3f}", fill=(0, 0, 0), font=font)
        for j, p in enumerate([r["query"], root / r["nn_file_excl_self"]]):
            if Path(p).exists():
                img = Image.open(p).convert("RGB").resize((cell, cell))
                canvas.paste(img, (x0 + j * (cell + pad), y0 + head))
    path = nn_dir / "nn_pairs.png"
    canvas.save(path)
    path.with_suffix(".txt").write_text(
        "Pairs (left: variation, right: most similar UT-Zappos50K image, own input excluded), "
        "chosen by rule: highest CLIP similarity\n"
        + "\n".join(f"{k}: {r['image_id']} sigma={r['sigma']} sim={float(r['nn_sim_excl_self']):.3f} "
                    f"nearest={r['nn_file_excl_self']}" for k, r in enumerate(pool)) + "\n")
    return path


# ----------------------------------------------------------------------------- report

ALL_METHODS = ["z07", "z10", "w", "wplus"]


def write_csv(path, records):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    if not records:
        return
    keys = list(records[0].keys())
    for r in records[1:]:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(records)


def read_csv(path):
    if not Path(path).exists():
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def values(rows, key):
    return [float(r[key]) for r in rows if r.get(key) not in (None, "", "nan")]


def mean(rows, key):
    vals = values(rows, key)
    return float(np.mean(vals)) if vals else float("nan")


def fmt(v, digits):
    return "--" if v != v else f"{v:.{digits}f}"


def pct(v):
    return "--" if v != v else f"{100 * v:.0f}\\%"


def signed(v, digits):
    if v != v:
        return "--"
    if round(abs(v), digits) == 0:
        return f"{0:.{digits}f}"
    return ("$+$" if v > 0 else "$-$") + f"{abs(v):.{digits}f}"


def fmt_p(p):
    if p != p:
        return "--"
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def boot_ci(vals, n_boot=2000, seed=0):
    vals = np.asarray(vals, dtype=float)
    if len(vals) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = vals[rng.integers(0, len(vals), (n_boot, len(vals)))].mean(1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def bold_best(texts, nums, agg):
    """Bold the single best cell in a row, judged on the numbers as printed (ties: no bold)."""
    shown = [t if v == v else None for t, v in zip(texts, nums)]
    keyed = [(float(t.replace("\\%", "")), i) for i, t in enumerate(shown) if t not in (None, "--")]
    if len(keyed) < 2:
        return texts
    best = agg(k for k, _ in keyed)
    winners = [i for k, i in keyed if k == best]
    if len(winners) != 1:
        return texts
    return [f"\\textbf{{{t}}}" if i == winners[0] else t for i, t in enumerate(texts)]


def stage_report(args, rows):
    out = Path(args.out)
    recon = read_csv(out / "per_image_recon.csv")
    var = read_csv(out / "per_image_var.csv")
    macros = []

    def setres(key, value):
        macros.append(f"\\setres{{{key}}}{{{value}}}")

    sets = [s for s in ["utz", "ext"] if any(r["set"] == s for r in rows)]
    for s in sets:
        setres(f"n-{s}", sum(r["set"] == s for r in rows))
    setres("n-all", len(rows))
    ni = out / "network_info.json"
    if ni.exists():
        info = json.loads(ni.read_text())
        if info.get("max_size"):
            setres("train-n", f"{int(info['max_size']):,}".replace(",", "{,}"))
        if info.get("xflip") is not None:
            setres("train-xflip", "on" if info["xflip"] else "off")
    cfg_file = out / "run_config.json"
    cfg = json.loads(cfg_file.read_text()) if cfg_file.exists() else dict(steps=args.steps, lr=args.lr)
    if args.smoke or cfg.get("smoke"):
        setres("smoke", "SMOKE TEST: NUMBERS MEANINGLESS")
    elif cfg.get("steps") != DEPLOYED["steps"] or cfg.get("lr") != DEPLOYED["lr"]:
        setres("smoke", f"NON-DEPLOYED SETTINGS (steps {cfg.get('steps')}, lr {cfg.get('lr')})")

    # Classifier sanity check: coarse CLIP label of the input vs the dataset/folder label.
    for s in sets:
        sel = [r for r in recon if r["set"] == s and r["method"] == "z07"]
        if sel:
            setres(f"clipacc-{s}", pct(mean(sel, "coarse_in_label_match")))
    sel = [r for r in recon if r["method"] == "z07"]
    if sel:
        setres("clipacc-all", pct(mean(sel, "coarse_in_label_match")))

    ids = {r["image_id"] for r in rows}
    complete = [m for m in ALL_METHODS if {r["image_id"] for r in recon if r["method"] == m} >= ids]
    for m in ALL_METHODS:
        if m not in complete and any(r["method"] == m for r in recon):
            print(f"[report] {m} is not finished for every image; left out of the tables")
    recon = [r for r in recon if r["method"] in complete]
    methods = complete

    # Table: reconstruction fidelity by set and projection space.
    metrics = [("lpips", 3, min), ("psnr", 1, max), ("ssim", 3, max), ("clip_sim", 3, max),
               ("coarse_agree", None, max), ("type_agree", None, max)]
    lines = []
    for s in sets:
        n = sum(r["set"] == s for r in rows)
        table = {m: {k: mean([r for r in recon if r["set"] == s and r["method"] == m], k) for k, _, _ in metrics}
                 for m in methods}
        shown = {m: {k: (pct(table[m][k]) if d is None else fmt(table[m][k], d)) for k, d, _ in metrics}
                 for m in methods}
        bolded = {m: {} for m in methods}
        for k, _, agg in metrics:
            col = bold_best([shown[m][k] for m in methods], [table[m][k] for m in methods], agg)
            for m, t in zip(methods, col):
                bolded[m][k] = t
        for i, m in enumerate(methods):
            cells = [f"{SET_LABELS[s]} ($n{{=}}{n}$)" if i == 0 else "", METHOD_LABELS[m]]
            for k, d, _ in metrics:
                cells.append(bolded[m][k])
                setres(f"{k}-{m}-{s}", shown[m][k])
            lo, hi = boot_ci(values([r for r in recon if r["set"] == s and r["method"] == m], "lpips"))
            setres(f"ci-lpips-{m}-{s}", f"{fmt(lo, 3)}--{fmt(hi, 3)}")
            lines.append(" & ".join(cells) + r" \\")
        lines.append(r"\midrule")
    if lines:
        lines = lines[:-1]
    write_text(out / "tex" / "table_recon.tex", "\n".join(lines))

    # Table: paired comparison of each alternative space with the deployed one, per set.
    test_lines = paired_tests(recon, sets, methods, setres)
    write_text(out / "tex" / "table_tests.tex", "\n".join(test_lines))

    # Table: per category (both sets pooled), every projection space.
    cat_lines = []
    for c in CATEGORIES:
        sel = {m: [r for r in recon if r["category"] == c and r["method"] == m] for m in ALL_METHODS}
        if not sel["z07"]:
            continue
        lp = [mean(sel[m], "lpips") if sel[m] else float("nan") for m in ALL_METHODS]
        kp = [mean(sel[m], "coarse_agree") if sel[m] else float("nan") for m in ALL_METHODS]
        cells = [c, str(len(sel["z07"]))]
        cells += bold_best([fmt(v, 3) for v in lp], lp, min)
        cells += bold_best([pct(v) for v in kp], kp, max)
        cat_lines.append(" & ".join(cells) + r" \\")
        for m, v, k in zip(ALL_METHODS, lp, kp):
            setres(f"catlpips-{m}-{c}", fmt(v, 3))
            setres(f"catagree-{m}-{c}", pct(k))
    write_text(out / "tex" / "table_category_full.tex", "\n".join(cat_lines))

    # Older two-method category table (kept so the conference draft still builds).
    alt = "wplus" if "wplus" in methods else (methods[-1] if methods else None)
    old_lines = []
    for c in CATEGORIES:
        base = [r for r in recon if r["category"] == c and r["method"] == "z07"]
        other = [r for r in recon if r["category"] == c and r["method"] == alt]
        if base:
            old_lines.append(" & ".join([c, str(len(base)), fmt(mean(base, "lpips"), 3), fmt(mean(other, "lpips"), 3),
                                         pct(mean(base, "coarse_agree")), pct(mean(other, "coarse_agree"))]) + r" \\")
    write_text(out / "tex" / "table_category.tex", "\n".join(old_lines))
    if alt:
        setres("altlabel", METHOD_LABELS[alt])

    # Table: category confusion of the deployed projection (CLIP label of input vs reconstruction).
    z = [r for r in recon if r["method"] == "z07"]
    conf_lines = []
    if z:
        counts = {(a, b): 0 for a in CATEGORIES for b in CATEGORIES}
        for r in z:
            if (r["coarse_in"], r["coarse_out"]) in counts:
                counts[(r["coarse_in"], r["coarse_out"])] += 1
        for a in CATEGORIES:
            total = sum(counts[(a, b)] for b in CATEGORIES)
            if total == 0:
                continue
            cells = [a] + [f"\\textbf{{{counts[(a, b)]}}}" if a == b else str(counts[(a, b)]) for b in CATEGORIES]
            conf_lines.append(" & ".join(cells + [str(total)]) + r" \\")
        off = sorted(((v, a, b) for (a, b), v in counts.items() if a != b and v > 0), reverse=True)
        if off:
            v, a, b = off[0]
            setres("conf-top", f"{a} $\\rightarrow$ {b} ({v} of {sum(counts[(a, x)] for x in CATEGORIES)})")
        setres("conf-n", len(z))
    write_text(out / "tex" / "table_confusion.tex", "\n".join(conf_lines))

    # Table: variation strength, per set, plus pooled macros for the text.
    sigmas_present = sorted({float(r["sigma"]) for r in var})
    sig_lines = []
    for s in sets:
        first = True
        for sigma in sigmas_present:
            sel = [r for r in var if r["set"] == s and float(r["sigma"]) == sigma]
            if not sel:
                continue
            key = f"{sigma:g}-{s}"
            vals = [fmt(mean(sel, "lpips_to_recon"), 3), fmt(mean(sel, "diversity"), 3),
                    pct(mean(sel, "coarse_kept_vs_recon")), pct(mean(sel, "coarse_kept_vs_input"))]
            sig_lines.append(" & ".join([SET_LABELS[s] if first else "", f"{sigma:g}"] + vals) + r" \\")
            first = False
            for name, v in zip(["var-torecon", "var-div", "var-keep", "var-keepin"], vals):
                setres(f"{name}-{key}", v)
        sig_lines.append(r"\midrule")
    if sig_lines:
        sig_lines = sig_lines[:-1]
    write_text(out / "tex" / "table_sigma.tex", "\n".join(sig_lines))
    for sigma in sigmas_present:
        sel = [r for r in var if float(r["sigma"]) == sigma]
        key = f"{sigma:g}"
        setres(f"var-torecon-{key}", fmt(mean(sel, "lpips_to_recon"), 3))
        setres(f"var-div-{key}", fmt(mean(sel, "diversity"), 3))
        setres(f"var-keep-{key}", pct(mean(sel, "coarse_kept_vs_recon")))
        setres(f"var-keepin-{key}", pct(mean(sel, "coarse_kept_vs_input")))
    if var:
        setres("var-k", var[0]["k"])
        setres("var-n", len({r["image_id"] for r in var}))
    sigma_fig = make_sigma_plot(out, var, sets) if var else None
    report_var_spaces(out, var, rows, sets, setres)

    # Nearest-training-image check.
    nn_lines = report_nn(out, setres, sigmas_present)
    write_text(out / "tex" / "table_nn.tex", "\n".join(nn_lines))

    # Timing.
    tb = out / "timing_batched.json"
    ts = out / "timing_single.json"
    device_label = None
    if ts.exists():
        t = json.loads(ts.read_text())
        device_label = t["device"]
        setres("sec-single", f"{t['seconds_single_mean']:.1f}")
    if tb.exists():
        t = json.loads(tb.read_text())
        device_label = device_label or t["device"]
        if "z07" in t:
            setres("sec-batched", f"{t['z07']['seconds_per_image_batched']:.1f}")
            setres("batch", t["z07"]["batch"])
    if device_label:
        for ch, rep in (("\\", ""), ("_", r"\_"), ("%", r"\%"), ("&", r"\&"), ("#", r"\#")):
            device_label = device_label.replace(ch, rep)
        setres("device", device_label)
    setres("steps", cfg.get("steps", args.steps))
    oi = out / "ops_info.json"
    if oi.exists():
        kinds = set(json.loads(oi.read_text()).values())
        setres("ops-impl", "its custom CUDA kernels" if kinds == {"cuda"} else
               ("the reference PyTorch implementation of its custom operations, because the CUDA kernels "
                "could not be compiled on the evaluation machine" if kinds == {"ref"} else
                "a mix of custom CUDA kernels and reference PyTorch implementations"))

    report_background(out, rows, recon, setres)
    if args.utzap_root and (out / "nn" / "nn.csv").exists():
        # Rebuilt here so a resumed run gets the current figure code without redoing the nn stage.
        make_nn_figure(out / "nn", read_csv(out / "nn" / "nn.csv"), Path(args.utzap_root))

    write_text(out / "tex" / "macros.tex", "\n".join(macros))
    figure = make_qualitative_figure(args, rows, recon)
    samples_fig = make_samples_grid(out)

    summary = dict(images=len(rows), sets={s: sum(r["set"] == s for r in rows) for s in sets},
                   methods=methods, smoke=bool(args.smoke), figure=str(figure) if figure else None)
    write_text(out / "summary.json", json.dumps(summary, indent=2))

    if args.paper_dir:
        import shutil
        dst = Path(args.paper_dir)
        (dst / "results").mkdir(parents=True, exist_ok=True)
        (dst / "figures").mkdir(parents=True, exist_ok=True)
        for f in (out / "tex").glob("*.tex"):
            shutil.copy(f, dst / "results" / f.name)
        extra = [figure, figure.with_suffix(".txt") if figure else None,
                 sigma_fig, sigma_fig.with_suffix(".png") if sigma_fig else None,
                 out / "nn" / "nn_pairs.png", out / "nn" / "nn_pairs.txt",
                 samples_fig, samples_fig.with_suffix(".txt") if samples_fig else None,
                 out / "figures" / "var_spaces.pdf", out / "figures" / "var_spaces.png"]
        for f in extra:
            if f and Path(f).exists():
                name = Path(f).name.replace("qualitative_eval.txt", "qualitative_eval_ids.txt")
                shutil.copy(f, dst / "figures" / name)
        print(f"[report] copied tables, macros and figures into {dst}")
    print(f"[report] done: {out / 'tex'}")


def paired_tests(recon, sets, methods, setres):
    """Each alternative space vs the deployed one on the same images: Wilcoxon signed-rank test on
    LPIPS and an exact McNemar test on category kept. p-values are not adjusted."""
    try:
        from scipy.stats import binomtest, wilcoxon
    except ImportError:
        print("[report] scipy not installed: paired tests skipped")
        return []
    lines = []
    for s in sets:
        base = {r["image_id"]: r for r in recon if r["set"] == s and r["method"] == "z07"}
        first = True
        for m in [m for m in methods if m != "z07"]:
            other = {r["image_id"]: r for r in recon if r["set"] == s and r["method"] == m}
            ids = sorted(set(base) & set(other))
            if len(ids) < 2:
                continue
            a = np.array([float(base[i]["lpips"]) for i in ids])
            b = np.array([float(other[i]["lpips"]) for i in ids])
            p_l = float(wilcoxon(b, a).pvalue) if np.any(b != a) else 1.0
            ka = np.array([int(base[i]["coarse_agree"]) for i in ids])
            kb = np.array([int(other[i]["coarse_agree"]) for i in ids])
            n10 = int(((kb == 1) & (ka == 0)).sum())  # kept only by the alternative
            n01 = int(((kb == 0) & (ka == 1)).sum())  # kept only by the deployed space
            p_k = float(binomtest(n10, n10 + n01, 0.5).pvalue) if n10 + n01 else 1.0
            d_l, d_k = float((b - a).mean()), float(kb.mean() - ka.mean())
            cells = [f"{SET_LABELS[s]} ($n{{=}}{len(ids)}$)" if first else "", METHOD_LABELS[m],
                     signed(d_l, 3), fmt_p(p_l), signed(100 * d_k, 0), f"{n10}/{n01}", fmt_p(p_k)]
            lines.append(" & ".join(cells) + r" \\")
            first = False
            setres(f"dlpips-{m}-{s}", signed(d_l, 3))
            setres(f"plpips-{m}-{s}", fmt_p(p_l))
            setres(f"dkept-{m}-{s}", signed(100 * d_k, 0))
            setres(f"pkept-{m}-{s}", fmt_p(p_k))
        lines.append(r"\midrule")
    if lines:
        lines = lines[:-1]
    return lines


SPACE_ORDER = ["z07", "w", "wplus"]


def report_var_spaces(out, var, rows, sets, setres):
    """Table and figure comparing noise variations from the Z (deployed), W and W+ projections, on the
    images that all three cover. Pooled over both test sets in the table; one panel per set in the figure."""
    other = read_csv(out / "per_image_var_spaces.csv")
    if not other or not var:
        return
    allv = [dict(r, method="z07") for r in var] + other
    ids = None
    for m in SPACE_ORDER:
        got = {r["image_id"] for r in allv if r["method"] == m}
        ids = got if ids is None else ids & got
    allv = [r for r in allv if r["image_id"] in ids and r["method"] in SPACE_ORDER]
    methods = [m for m in SPACE_ORDER if any(r["method"] == m for r in allv)]
    sigmas = sorted({float(r["sigma"]) for r in allv})
    setres("vs-n", len(ids))
    lines = []
    for m in methods:
        first = True
        for sigma in sigmas:
            sel = [r for r in allv if r["method"] == m and float(r["sigma"]) == sigma]
            if not sel:
                continue
            vals = [fmt(mean(sel, "lpips_to_recon"), 3), fmt(mean(sel, "diversity"), 3),
                    pct(mean(sel, "coarse_kept_vs_recon")), pct(mean(sel, "coarse_kept_vs_input"))]
            lines.append(" & ".join([METHOD_LABELS[m] if first else "", f"{sigma:g}"] + vals) + r" \\")
            first = False
            for name, v in zip(["torecon", "div", "keep", "keepin"], vals):
                setres(f"vs-{name}-{m}-{sigma:g}", v)
        lines.append(r"\midrule")
    if lines:
        lines = lines[:-1]
    write_text(out / "tex" / "table_var_spaces.tex", "\n".join(lines))
    make_spaces_plot(out, allv, sets, methods, sigmas)


def make_spaces_plot(out, allv, sets, methods, sigmas):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib import font_manager
    except ImportError:
        print("[report] matplotlib not installed: space comparison plot skipped")
        return
    names = {f.name for f in font_manager.fontManager.ttflist}
    family = next((f for f in ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"] if f in names), "sans-serif")
    plt.rcParams.update({"font.family": family, "font.size": 8, "axes.linewidth": 0.6,
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    # Categorical slots 1-3 of the validated palette (all-pairs CVD safe); markers repeat the identity.
    style = {"z07": ("#2a78d6", "o"), "w": ("#eb6834", "s"), "wplus": ("#1baf7a", "^")}
    plain = {"z07": "Z, ψ=0.7 (deployed)", "w": "W", "wplus": "W+"}
    fig, axes = plt.subplots(1, len(sets), figsize=(3.4 * len(sets), 2.7), sharey=True, squeeze=False)
    for ax, s in zip(axes[0], sets):
        for m in methods:
            pts = []
            for sigma in sigmas:
                sel = [r for r in allv if r["set"] == s and r["method"] == m and float(r["sigma"]) == sigma]
                if sel:
                    pts.append((sigma, mean(sel, "lpips_to_recon"), mean(sel, "diversity")))
            if not pts:
                continue
            color, marker = style[m]
            ax.plot([p[1] for p in pts], [p[2] for p in pts], "-", marker=marker, color=color, lw=1.5, ms=6,
                    markeredgecolor="white", markeredgewidth=1.0, label=plain[m], zorder=3)
            if m == "z07":  # points run in sigma order along every line; the caption says so
                for sigma, x, y in (pts[0], pts[-1]):
                    ax.annotate(f"σ={sigma:g}", (x, y), textcoords="offset points", xytext=(-6, 6),
                                ha="right", fontsize=7, color="#52514e")
        ax.set_title(SET_LABELS[s], fontsize=8, color="#0b0b0b")
        ax.set_xlabel("LPIPS to the reconstruction (lower = closer)")
        ax.grid(True, color="#e6e5e0", lw=0.5)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors="#52514e", labelcolor="#0b0b0b", width=0.6)
    axes[0][0].set_ylabel("Pairwise LPIPS among draws\n(higher = more diverse)")
    axes[0][0].legend(frameon=False, loc="upper left")
    fig.tight_layout()
    path = out / "figures" / "var_spaces.pdf"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    fig.savefig(path.with_suffix(".png"), dpi=300)
    plt.close(fig)


def make_sigma_plot(out, var, sets):
    """Mean distance from the reconstruction (x) against mean diversity among draws (y), one line per
    test set, one point per sigma. Saved as vector PDF plus a 300-dpi PNG."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib import font_manager
    except ImportError:
        print("[report] matplotlib not installed: sigma plot skipped")
        return None
    names = {f.name for f in font_manager.fontManager.ttflist}
    family = next((f for f in ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"] if f in names), "sans-serif")
    plt.rcParams.update({"font.family": family, "font.size": 8, "axes.linewidth": 0.6,
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    colors = {"utz": "#2a78d6", "ext": "#eb6834"}  # categorical slots 1-2, validated light-mode pair
    fig, ax = plt.subplots(figsize=(3.6, 2.6))
    sigmas = sorted({float(r["sigma"]) for r in var})
    for s in sets:
        pts = []
        for sigma in sigmas:
            sel = [r for r in var if r["set"] == s and float(r["sigma"]) == sigma]
            if sel:
                pts.append((sigma, mean(sel, "lpips_to_recon"), mean(sel, "diversity")))
        if not pts:
            continue
        ax.plot([p[1] for p in pts], [p[2] for p in pts], "-o", color=colors[s], lw=1.5, ms=6,
                markeredgecolor="white", markeredgewidth=1.0, label=SET_LABELS[s], zorder=3)
        for k, (sigma, x, y) in enumerate(pts):
            if k not in (0, len(pts) - 1):
                continue  # points run in sigma order along each line; the caption says so
            below = s == "ext"
            ax.annotate(f"σ={sigma:g}", (x, y), textcoords="offset points",
                        xytext=(6, -11) if below else (-6, 6), ha="left" if below else "right",
                        fontsize=7, color="#52514e")
    ax.set_xlabel("LPIPS to the reconstruction (lower = closer)")
    ax.set_ylabel("Pairwise LPIPS among draws\n(higher = more diverse)")
    ax.grid(True, color="#e6e5e0", lw=0.5)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors="#52514e", labelcolor="#0b0b0b", width=0.6)
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    path = out / "figures" / "sigma_tradeoff.pdf"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    fig.savefig(path.with_suffix(".png"), dpi=300)
    plt.close(fig)
    return path


def report_nn(out, setres, sigmas):
    nn = read_csv(out / "nn" / "nn.csv")
    if not nn:
        return []
    groups = [(r"Random samples ($\psi{=}0.7$)", [r for r in nn if r["kind"] == "sample"], "sample"),
              ("Outside photographs (inputs)", [r for r in nn if r["kind"] == "input"], "input-ext")]
    for s in ["utz", "ext"]:
        groups.append((f"Reconstructions, {SET_LABELS[s].lower()}",
                       [r for r in nn if r["kind"] == "recon" and r["set"] == s], f"recon-{s}"))
    for sigma in sigmas:
        for s in ["utz", "ext"]:
            groups.append((f"Variations $\\sigma{{=}}{sigma:g}$, {SET_LABELS[s].lower()}",
                           [r for r in nn if r["kind"] == "variation" and r["set"] == s
                            and r["sigma"] not in ("", None) and float(r["sigma"]) == sigma],
                           f"var-{sigma:g}-{s}"))
    lines = []
    for label, sel, key in groups:
        if not sel:
            continue
        sims = values(sel, "nn_sim_excl_self")
        med, p90 = float(np.median(sims)), float(np.percentile(sims, 90))
        own = values([r for r in sel if r.get("self_nn") not in ("", None)], "self_nn")
        own_txt = pct(float(np.mean(own))) if own else "--"
        lines.append(" & ".join([label, str(len(sel)), fmt(med, 3), fmt(p90, 3), own_txt]) + r" \\")
        setres(f"nn-med-{key}", fmt(med, 3))
        setres(f"nn-p90-{key}", fmt(p90, 3))
        if own:
            setres(f"nn-self-{key}", own_txt)
    train_list = out / "nn" / "train_files.txt"
    if train_list.exists():
        setres("nn-ntrain", f"{len(train_list.read_text().splitlines()):,}".replace(",", "{,}"))
    samples = [r for r in nn if r["kind"] == "sample"]
    if samples:
        setres("nn-nsamples", len(samples))
    return lines


def make_samples_grid(out, n=24, cols=8):
    """The first n random samples of the nn stage (fixed seeds, psi=0.7), not selected, as a grid."""
    files = sorted((out / "nn" / "samples").glob("sample_*.png"))
    files = files[: (min(n, len(files)) // cols) * cols]
    if not files:
        return None
    rows_n = len(files) // cols
    cell, pad = 128, 4
    canvas = Image.new("RGB", (cols * (cell + pad) + pad, rows_n * (cell + pad) + pad), "white")
    for k, f in enumerate(files):
        r, c = divmod(k, cols)
        canvas.paste(Image.open(f).convert("RGB").resize((cell, cell)), (pad + c * (cell + pad), pad + r * (cell + pad)))
    path = out / "figures" / "samples_random.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)
    path.with_suffix(".txt").write_text(
        f"First {len(files)} random samples of the nn stage (psi=0.7, seeds 7000003 onwards), none selected\n")
    return path


def write_text(path, text):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(text + "\n")


BG_BORDER, BG_WHITE, BG_SPLIT = 10, 225, 0.9


def border_white_fraction(path):
    """Share of pixels in a 10-pixel border of the 128x128 input whose three channels are all at
    least 225: about 1 for catalog-style photos on white, lower for scenes."""
    img = np.asarray(Image.open(path).convert("RGB").resize((128, 128), Image.BILINEAR)).astype(np.int16)
    b = BG_BORDER
    mask = np.ones((128, 128), bool)
    mask[b:-b, b:-b] = False
    return float((img[mask].min(axis=1) >= BG_WHITE).mean())


def report_background(out, rows, recon, setres):
    """Fidelity of the deployed and W+ projections split by how white the input's border is.
    Threshold-free check: Spearman correlation between border whiteness and deployed LPIPS."""
    from scipy.stats import spearmanr
    bg = {}
    for r in rows:
        if Path(r["path"]).exists():
            bg[r["image_id"]] = border_white_fraction(r["path"])
    if not bg:
        return
    write_csv(out / "per_image_background.csv",
              [dict(image_id=k, border_white=v) for k, v in sorted(bg.items())])
    rec = {(r["image_id"], r["method"]): r for r in recon}
    set_of = {r["image_id"]: r["set"] for r in rows}
    groups = [("Catalog", lambda i: set_of[i] == "utz", "utz"),
              ("Outside, white border", lambda i: set_of[i] == "ext" and bg[i] >= BG_SPLIT, "ext-white"),
              ("Outside, other border", lambda i: set_of[i] == "ext" and bg[i] < BG_SPLIT, "ext-other")]
    lines = []
    for label, keep, key in groups:
        ids = [i for i in bg if keep(i)]
        setres(f"bg-n-{key}", len(ids))
        vals = []
        for m, metric, f in [("z07", "lpips", 3), ("wplus", "lpips", 3), ("z07", "coarse_agree", None),
                             ("wplus", "coarse_agree", None)]:
            sel = [rec[(i, m)] for i in ids if (i, m) in rec]
            v = mean(sel, metric)
            vals.append(fmt(v, f) if f else pct(v))
            setres(f"bg-{metric.replace('_', '')}-{m}-{key}", vals[-1])
        lines.append(" & ".join([label, str(len(ids))] + vals) + r" \\")
    write_text(out / "tex" / "table_background.tex", "\n".join(lines))
    ext = [i for i in bg if set_of[i] == "ext" and (i, "z07") in rec]
    if len(ext) > 3:
        rho, p = spearmanr([bg[i] for i in ext], [float(rec[(i, "z07")]["lpips"]) for i in ext])
        ok = rho == rho
        setres("bg-rho-ext", f"{rho:.2f}".replace("-", "$-$") if ok else "--")
        setres("bg-p-ext", ("$<$0.001" if p < 0.001 else f"{p:.3f}") if ok else "--")
    utz = [bg[i] for i in bg if set_of[i] == "utz"]
    if utz:
        setres("bg-white-utz", pct(float(np.mean([v >= BG_SPLIT for v in utz]))))
    setres("bg-split", f"{BG_SPLIT:g}")


def make_qualitative_figure(args, rows, recon):
    """Rows chosen by a fixed rule, not by hand: for each category, the catalog image and the outside
    photograph with the median deployed-projection LPIPS within that category and set."""
    out = Path(args.out)
    z = [r for r in recon if r["method"] == "z07"]
    if not z:
        return None
    by_id = {r["image_id"]: r for r in rows}
    picked = []
    for c in CATEGORIES:
        for st in ("utz", "ext"):
            pool = sorted([r for r in z if r["category"] == c and r["set"] == st], key=lambda r: float(r["lpips"]))
            if pool:
                picked.append(pool[len(pool) // 2]["image_id"])
    sigmas = [float(s) for s in args.sigmas.split(",")]
    cols = [("Input", lambda i: by_id[i]["path"]),
            (u"Z, ψ=0.7", lambda i: out / "recon" / "z07" / f"{i}.png")]
    if (out / "recon" / "wplus").exists():
        cols.append(("W+", lambda i: out / "recon" / "wplus" / f"{i}.png"))
    for s in sigmas:
        cols.append((u"σ=" + f"{s:g}", lambda i, s=s: out / "var" / f"sigma{s:g}" / f"{i}.png"))
    cell, pad, head, left = 128, 6, 26, 92
    W = left + len(cols) * (cell + pad) + pad
    H = head + len(picked) * (cell + pad) + pad
    canvas = Image.new("RGB", (W, H), "white")
    draw = ImageDraw.Draw(canvas)
    font = label_font(15)
    for j, (name, _) in enumerate(cols):
        draw.text((left + pad + j * (cell + pad) + 4, 5), name, fill=(0, 0, 0), font=font)
    set_name = {"utz": "Catalog", "ext": "Outside"}
    for i, image_id in enumerate(picked):
        y = head + i * (cell + pad)
        draw.text((pad, y + cell // 2 - 18), set_name.get(by_id[image_id]["set"], ""), fill=(0, 0, 0), font=font)
        draw.text((pad, y + cell // 2 + 2), by_id[image_id]["category"], fill=(82, 81, 78), font=font)
        for j, (_, path_of) in enumerate(cols):
            p = Path(path_of(image_id))
            if p.exists():
                img = Image.open(p).convert("RGB").resize((cell, cell))
                canvas.paste(img, (left + pad + j * (cell + pad), y))
    path = out / "figures" / "qualitative_eval.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)
    path.with_suffix(".txt").write_text(
        "Rows (top to bottom), chosen by rule: per category, the median-LPIPS catalog image, then the median-LPIPS "
        "outside photograph\n"
        + "\n".join(f"{k}: {iid} ({by_id[iid]['set']}, {by_id[iid]['category']})" for k, iid in enumerate(picked)) + "\n")
    return path


# ----------------------------------------------------------------------------- main

def main():
    args = parse_args()
    device = setup(args)
    rows = read_manifest(args)
    print(f"{len(rows)} images, device {device_name(device)}{'  [SMOKE TEST]' if args.smoke else ''}")
    stages = ["project", "vary", "time", "nn", "report"] if args.stage == "all" else [args.stage]
    for st in stages:
        if st == "warmup":
            stage_warmup(args, device, rows)
        elif st == "score":
            stage_score(args, device, rows)
        elif st == "project":
            stage_project(args, device, rows)
        elif st == "vary":
            stage_vary(args, device, rows)
        elif st == "varyspace":
            stage_varyspace(args, device, rows)
        elif st == "time":
            stage_time(args, device, rows)
        elif st == "nn":
            stage_nn(args, device, rows)
        elif st == "report":
            stage_report(args, rows)


if __name__ == "__main__":
    main()
