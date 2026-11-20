#!/usr/bin/env python3
"""Build the test set for the footwear-variation evaluation (no training involved).

Two sets are written to --out, with one manifest.csv describing every image (image paths
in the manifest are relative to the manifest's folder, so the folder can be moved):

  utz  Images sampled from UT-Zappos50K, the same number per top-level category
       (Boots, Sandals, Shoes, Slippers), with a fixed seed.
  ext  Outside photographs you collected yourself, arranged as
         <external_root>/Boots/*.jpg, <external_root>/Sandals/*.jpg, ...

Files are copied byte for byte. Only images with an alpha channel are changed: they are
flattened onto white and saved as lossless PNG, because the deployed app's RGB conversion
would otherwise turn transparent backgrounds black. Resizing to the generator resolution
happens in run_eval.py exactly as in the deployed app.

Example:
  python paper_eval/build_testset.py \
      --utzap_root /data/ut-zap50k-images-square \
      --external_root /data/my_shoe_photos \
      --per_category 25 --out paper_eval/testset
"""
import argparse
import csv
import random
import re
import shutil
from pathlib import Path

from PIL import Image

CATEGORIES = ["Boots", "Sandals", "Shoes", "Slippers"]
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def list_images(folder):
    return sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in IMAGE_EXTS)


def safe_name(text):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("_")[:120]


def copy_or_flatten(src, dst_stem):
    """Copy the file byte for byte, unless it has transparency: then flatten it onto white and
    save a lossless PNG. Returns (path written, flattened?)."""
    img = Image.open(src)
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        img = img.convert("RGBA")
        white = Image.new("RGBA", img.size, (255, 255, 255, 255))
        dst = dst_stem.with_suffix(".png")
        Image.alpha_composite(white, img).convert("RGB").save(dst)
        return dst, True
    dst = dst_stem.with_suffix(src.suffix.lower())
    shutil.copyfile(src, dst)
    return dst, False


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--utzap_root", help="UT-Zappos50K image folder whose top-level subfolders are Boots/Sandals/Shoes/Slippers")
    ap.add_argument("--external_root", help="Your outside photos, in Boots/Sandals/Shoes/Slippers subfolders")
    ap.add_argument("--per_category", type=int, default=25, help="UT-Zappos50K images sampled per category")
    ap.add_argument("--max_external_per_category", type=int, default=25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="paper_eval/testset")
    args = ap.parse_args()

    if not args.utzap_root and not args.external_root:
        ap.error("give --utzap_root and/or --external_root")

    out = Path(args.out)
    rows = []

    if args.utzap_root:
        root = Path(args.utzap_root)
        rng = random.Random(args.seed)
        for cat in CATEGORIES:
            cat_dir = root / cat
            if not cat_dir.is_dir():
                raise SystemExit(f"Missing category folder: {cat_dir}")
            files = list_images(cat_dir)
            if len(files) < args.per_category:
                raise SystemExit(f"{cat_dir} has only {len(files)} images")
            picked = rng.sample(files, args.per_category)
            dst_dir = out / "utz" / cat
            dst_dir.mkdir(parents=True, exist_ok=True)
            for i, src in enumerate(sorted(picked)):
                rel = src.relative_to(cat_dir)
                subcategory = rel.parts[0] if len(rel.parts) > 1 else ""
                image_id = f"utz_{cat.lower()}_{i:03d}"
                dst, flattened = copy_or_flatten(src, dst_dir / image_id)
                rows.append(dict(image_id=image_id, set="utz", category=cat, subcategory=subcategory,
                                 path=dst.relative_to(out).as_posix(), source=rel.as_posix(),
                                 flattened=int(flattened)))
        print(f"UT-Zappos50K: {args.per_category} per category, seed {args.seed}")

    if args.external_root:
        root = Path(args.external_root)
        found = 0
        for cat in CATEGORIES:
            cat_dir = root / cat
            if not cat_dir.is_dir():
                print(f"warning: no folder {cat_dir}; category skipped")
                continue
            files = list_images(cat_dir)[: args.max_external_per_category]
            dst_dir = out / "ext" / cat
            dst_dir.mkdir(parents=True, exist_ok=True)
            for i, src in enumerate(files):
                image_id = f"ext_{cat.lower()}_{i:03d}"
                dst, flattened = copy_or_flatten(src, dst_dir / image_id)
                rows.append(dict(image_id=image_id, set="ext", category=cat, subcategory="",
                                 path=dst.relative_to(out).as_posix(), source=safe_name(src.name),
                                 flattened=int(flattened)))
                found += 1
        print(f"External photos: {found}")

    if not rows:
        raise SystemExit("No images found; check the folder paths.")
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "manifest.csv"
    with open(manifest, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    counts = {}
    for r in rows:
        counts[(r["set"], r["category"])] = counts.get((r["set"], r["category"]), 0) + 1
    for key in sorted(counts):
        print(f"  {key[0]:>3} {key[1]:<8} {counts[key]}")
    print(f"Wrote {len(rows)} images and {manifest}")


if __name__ == "__main__":
    main()
