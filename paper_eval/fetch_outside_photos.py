#!/usr/bin/env python3
"""Download the outside test photographs automatically (no account or API key needed).

For each footwear category this script
  1. searches Openverse (api.openverse.org), which indexes openly licensed images, for public-domain
     photographs only (licence CC0 or Public Domain Mark), so the photos may appear in the paper;
  2. downloads up to --candidates photos per category;
  3. keeps the --per_category photos that a CLIP ViT-L/14 model rates most like "a product photo of a
     <boot/sandal/shoe/slipper> on a plain background", rather than people, feet, shops, drawings or
     street scenes, and drops near-duplicates.

It writes
  <out>/<Category>/ov_<openverse id>.<ext>   the chosen photos, byte for byte as downloaded
  <out>/sources.csv                          licence, creator and source page of every chosen photo
  <out>/contact_sheet.png                    all chosen photos, to look at before running the evaluation

Usage (Kaggle/Colab, Internet on):
  python paper_eval/fetch_outside_photos.py --out /kaggle/working/outside_photos
Test the selection step offline on local folders <dir>/<Category>/*.jpg:
  python paper_eval/fetch_outside_photos.py --out /tmp/x --local_candidates <dir> --smoke
"""
import argparse
import csv
import io
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

API = "https://api.openverse.org/v1/images/"
USER_AGENT = ("footwear-paper-eval/1.0 (academic evaluation script; "
              "https://github.com/amjad-c-k/StyleGAN3-Based-Intelligent-Footwear-Design-System-for-Automated-Creative-Generation)")
CATEGORIES = ["Boots", "Sandals", "Shoes", "Slippers"]
QUERIES = {
    "Boots": ["boot", "boots", "ankle boot"],
    "Sandals": ["sandal", "sandals"],
    "Shoes": ["sneaker", "shoe", "high heel shoe", "loafer"],
    "Slippers": ["slipper", "slippers"],
}
NOUN = {"Boots": "boot", "Sandals": "sandal", "Shoes": "shoe", "Slippers": "slipper"}
NEGATIVES = ["a photo of a person", "a photo of feet and legs", "a photo of many shoes in a shop",
             "a drawing or illustration", "a photo of a street or a landscape", "a photo of a room",
             "a photo of text or a logo"]


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--per_category", type=int, default=25)
    ap.add_argument("--candidates", type=int, default=80, help="Photos downloaded per category before selection")
    ap.add_argument("--licenses", default="cc0,pdm",
                    help="Openverse licence codes. cc0,pdm = public domain, no attribution needed. "
                         "Add ',by' only if too few photos are found; CC BY needs attribution (in sources.csv).")
    ap.add_argument("--model", default="ViT-L-14")
    ap.add_argument("--pretrained", default="openai")
    ap.add_argument("--min_side", type=int, default=200, help="Skip photos smaller than this (pixels)")
    ap.add_argument("--local_candidates", default=None, help="Offline test: use <dir>/<Category>/* instead of Openverse")
    ap.add_argument("--smoke", action="store_true", help="Random CLIP weights (tests the code only)")
    ap.add_argument("--device", default="auto")
    return ap.parse_args()


# ----------------------------------------------------------------------------- Openverse

def http_get(url, timeout=30, tries=5):
    """GET with a descriptive User-Agent; waits and retries on rate limits and server errors."""
    wait = 5.0
    for attempt in range(tries):
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504) and attempt < tries - 1:
                print(f"    HTTP {e.code}; waiting {wait:.0f} s")
                time.sleep(wait)
                wait = min(wait * 2, 120)
                continue
            raise
        except (urllib.error.URLError, TimeoutError) as e:
            if attempt < tries - 1:
                time.sleep(wait)
                wait = min(wait * 2, 120)
                continue
            raise e


def search(query, licenses, page):
    params = urllib.parse.urlencode(dict(q=query, license=licenses, category="photograph",
                                         page_size=20, page=page, mature="false"))
    data = json.loads(http_get(f"{API}?{params}"))
    return data.get("results", []), data.get("page_count", 0)


def collect_candidates(cat, args, cache):
    """Search results for the category's queries, interleaved so each query contributes, without duplicates."""
    seen, per_query = set(), []
    for q in QUERIES[cat]:
        found, page, pages = [], 1, 1
        while page <= min(pages, 12) and len(found) < args.candidates:  # anonymous access stops at 240 results
            try:
                results, pages = search(q, args.licenses, page)
            except Exception as e:  # noqa: BLE001
                print(f"  search '{q}' page {page} failed: {e}")
                break
            found += [r for r in results if r.get("url")]
            page += 1
            time.sleep(1.5)  # be polite to the free API
        per_query.append(found)
    merged = []
    for i in range(max((len(f) for f in per_query), default=0)):
        for found in per_query:
            if i < len(found) and found[i]["id"] not in seen:
                seen.add(found[i]["id"])
                merged.append(found[i])
    return merged


def fetch_one(rec, d, min_side):
    """Download one photo; returns its path, or None for dead links, odd formats and tiny images."""
    try:
        raw = http_get(rec["url"], timeout=40, tries=2)
        with Image.open(io.BytesIO(raw)) as im:
            fmt = (im.format or "").upper()
            w, h = im.size
        if fmt not in ("JPEG", "PNG", "WEBP") or min(w, h) < min_side:
            return None
        p = d / f"ov_{rec['id']}{dict(JPEG='.jpg', PNG='.png', WEBP='.webp')[fmt]}"
        p.write_bytes(raw)
        return p
    except Exception as e:  # noqa: BLE001
        print(f"    skipped {rec.get('url', '')[:80]}: {type(e).__name__}")
        return None


def download_candidates(cat, results, args, cache):
    """Download in parallel, then keep the first --candidates usable photos in search order."""
    d = cache / cat
    d.mkdir(parents=True, exist_ok=True)
    todo = results[: int(args.candidates * 1.6) + 10]
    with ThreadPoolExecutor(max_workers=8) as pool:
        paths = list(pool.map(lambda r: fetch_one(r, d, args.min_side), todo))
    return [(p, r) for p, r in zip(paths, todo) if p is not None][: args.candidates]


# ----------------------------------------------------------------------------- selection

def load_clip(args, device):
    import open_clip
    import torch
    model, _, preprocess = open_clip.create_model_and_transforms(
        args.model if not args.smoke else "ViT-B-32", pretrained=None if args.smoke else args.pretrained)
    model = model.to(device).eval()
    tok = open_clip.get_tokenizer(args.model if not args.smoke else "ViT-B-32")
    prompts = [f"a product photo of a {NOUN[c]} on a plain background" for c in CATEGORIES] + NEGATIVES
    with torch.no_grad():
        t = model.encode_text(tok(prompts).to(device)).float()
        t = t / t.norm(dim=-1, keepdim=True)
    return model, preprocess, t


def embed(model, preprocess, paths, device):
    import torch
    feats = []
    with torch.no_grad():
        for i in range(0, len(paths), 32):
            x = torch.stack([preprocess(Image.open(p).convert("RGB")) for p in paths[i:i + 32]]).to(device)
            e = model.encode_image(x).float()
            feats.append(e / e.norm(dim=-1, keepdim=True))
    return torch.cat(feats)


def select(cat, cands, model, preprocess, text, device, n):
    """Keep photos whose best-matching prompt is this category's product prompt; rank by its
    probability; drop near-duplicates (image-embedding cosine > 0.95)."""
    import torch
    if not cands:
        return []
    paths = [p for p, _ in cands]
    img = embed(model, preprocess, paths, device)
    probs = (100.0 * img @ text.T).softmax(dim=-1)
    k = CATEGORIES.index(cat)
    order = torch.argsort(probs[:, k], descending=True).tolist()
    chosen, chosen_emb = [], []
    for i in order:
        if int(probs[i].argmax()) != k:
            continue
        if any(float(img[i] @ e) > 0.95 for e in chosen_emb):
            continue
        chosen.append((cands[i][0], cands[i][1], float(probs[i, k])))
        chosen_emb.append(img[i])
        if len(chosen) >= n:
            break
    return chosen


def contact_sheet(chosen_by_cat, path, cell=128, cols=10):
    rows = []
    for cat in CATEGORIES:
        items = chosen_by_cat.get(cat, [])
        rows.append((cat, items))
    n_rows = sum(max(1, -(-len(items) // cols)) for _, items in rows)
    head = 20
    canvas = Image.new("RGB", (cols * (cell + 4) + 4, n_rows * (cell + 4) + len(rows) * head + 4), "white")
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 14)
    except OSError:
        font = ImageFont.load_default()
    y = 4
    for cat, items in rows:
        draw.text((6, y), f"{cat} ({len(items)})", fill=(0, 0, 0), font=font)
        y += head
        for j, (p, _, _) in enumerate(items):
            r, c = divmod(j, cols)
            im = Image.open(p).convert("RGB")
            im.thumbnail((cell, cell))
            canvas.paste(im, (4 + c * (cell + 4) + (cell - im.width) // 2, y + r * (cell + 4) + (cell - im.height) // 2))
        y += max(1, -(-len(items) // cols)) * (cell + 4)
    canvas.save(path)


def main():
    args = parse_args()
    import torch
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else
                          (args.device if args.device != "auto" else "cpu"))
    out = Path(args.out)
    cache = out / "_candidates"
    out.mkdir(parents=True, exist_ok=True)

    cands = {}
    for cat in CATEGORIES:
        if args.local_candidates:
            files = sorted(p for p in (Path(args.local_candidates) / cat).glob("*")
                           if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"))
            cands[cat] = [(p, dict(id=p.stem, title=p.stem, creator="", license="local", license_version="",
                                   source="local", foreign_landing_url="", url="")) for p in files]
        else:
            print(f"[{cat}] searching Openverse ({args.licenses}) ...")
            results = collect_candidates(cat, args, cache)
            print(f"[{cat}] {len(results)} search results; downloading up to {args.candidates}")
            cands[cat] = download_candidates(cat, results, args, cache)
        print(f"[{cat}] {len(cands[cat])} candidate photos")

    model, preprocess, text = load_clip(args, device)
    chosen_by_cat, records = {}, []
    for cat in CATEGORIES:
        chosen = select(cat, cands[cat], model, preprocess, text, device, args.per_category)
        chosen_by_cat[cat] = chosen
        d = out / cat
        d.mkdir(parents=True, exist_ok=True)
        for old in d.glob("*"):
            old.unlink()
        for p, rec, score in chosen:
            dst = d / p.name
            dst.write_bytes(Path(p).read_bytes())
            records.append(dict(category=cat, file=f"{cat}/{dst.name}", openverse_id=rec.get("id", ""),
                                title=rec.get("title", ""), creator=rec.get("creator", ""),
                                license=rec.get("license", ""), license_version=rec.get("license_version", ""),
                                source=rec.get("source", ""), source_page=rec.get("foreign_landing_url", ""),
                                image_url=rec.get("url", ""), clip_score=f"{score:.3f}"))
        msg = "" if len(chosen) >= min(10, args.per_category) else \
            "  <-- few photos; consider --licenses cc0,pdm,by (needs attribution) or add your own"
        print(f"[{cat}] kept {len(chosen)}{msg}")

    with open(out / "sources.csv", "w", newline="") as f:
        fields = ["category", "file", "openverse_id", "title", "creator", "license", "license_version",
                  "source", "source_page", "image_url", "clip_score"]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(records)
    contact_sheet(chosen_by_cat, out / "contact_sheet.png")
    (out / "selection.json").write_text(json.dumps(dict(
        source="Openverse" if not args.local_candidates else "local", licenses=args.licenses,
        queries=QUERIES, candidates_per_category=args.candidates, per_category=args.per_category,
        model=f"{args.model}/{args.pretrained}" if not args.smoke else "smoke",
        kept={c: len(chosen_by_cat[c]) for c in CATEGORIES}), indent=2))
    print(f"wrote {len(records)} photos, sources.csv and contact_sheet.png to {out}")


if __name__ == "__main__":
    main()
