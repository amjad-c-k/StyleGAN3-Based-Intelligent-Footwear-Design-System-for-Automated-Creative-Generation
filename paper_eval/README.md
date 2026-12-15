# paper_eval — evaluation-only experiments for the journal paper (SN Computer Science)

These scripts measure the image-to-variation pipeline with the trained generator. **No training happens.**
Every number they produce goes into the paper automatically (`results/*.tex`), so nothing is typed in by hand.

## What you need

- A CUDA GPU. A free **Kaggle** notebook (GPU T4 x2 or P100) or **Google Colab** (T4) is enough.
  CPU is not practical: on a 2-core, 7 GB test machine one forward pass of the full 128-px StyleGAN3-T
  took 5.7 s and the backward pass ran out of memory.
- Your trained generator: `network-snapshot-007132.pkl`.
- UT-Zappos50K images (the `ut-zap50k-images-square` folder, with `Boots/ Sandals/ Shoes/ Slippers/` inside).
- Outside photos: none needed. `fetch_outside_photos.py` downloads up to 25 public-domain photos per category
  from Openverse (CC0 or Public Domain Mark, so they may appear in the paper) and keeps those a CLIP ViT-L/14
  model rates as clear product photos of that category. It writes `sources.csv` (source page and licence of
  every photo) and `contact_sheet.png`. The notebook runs it when `MY_PHOTOS` is empty. To use your own
  photos instead, put them in `Boots/ Sandals/ Shoes/ Slippers/` folders and set `MY_PHOTOS`.

## Steps

Put this `paper_eval/` folder inside your repo (next to `app.py`).

```bash
# 0) once: libraries (Kaggle/Colab already have torch)
pip install lpips open_clip_torch scikit-image scipy matplotlib

# 1) download the outside photos (about 10 minutes; skip if you use your own folders)
python paper_eval/fetch_outside_photos.py --out outside_photos

#    then build the test set (fixed seed, 25 per category)
python paper_eval/build_testset.py \
    --utzap_root /path/to/ut-zap50k-images-square \
    --external_root outside_photos \
    --per_category 25 --out paper_eval/testset

# 2) quick timing check on 4 images before the full run
python paper_eval/run_eval.py --stage project --methods z07 --limit 4 --batch 4 \
    --network /path/to/network-snapshot-007132.pkl \
    --manifest paper_eval/testset/manifest.csv --out paper_eval/results_timing

# 3) full run (can be split across sessions: finished images are skipped on restart)
python paper_eval/run_eval.py --stage project --methods z07,z10,w,wplus \
    --network /path/to/network-snapshot-007132.pkl \
    --manifest paper_eval/testset/manifest.csv --out paper_eval/results_run
python paper_eval/run_eval.py --stage vary --network /path/to/network-snapshot-007132.pkl \
    --manifest paper_eval/testset/manifest.csv --out paper_eval/results_run
python paper_eval/run_eval.py --stage time --network /path/to/network-snapshot-007132.pkl \
    --manifest paper_eval/testset/manifest.csv --out paper_eval/results_run
python paper_eval/run_eval.py --stage nn --network /path/to/network-snapshot-007132.pkl \
    --utzap_root /path/to/ut-zap50k-images-square \
    --manifest paper_eval/testset/manifest.csv --out paper_eval/results_run

# 4) write tables, macros and figures into a folder you then copy into the paper
python paper_eval/run_eval.py --stage report --manifest paper_eval/testset/manifest.csv \
    --out paper_eval/results_run --paper_dir paper_out
```

Copy `paper_out/results/` and the files in `paper_out/figures/` into the paper folder and recompile. Every
red `[PENDING RUN]` is replaced by your numbers. Red sentences marked `[PENDING RUN: ...]` are
interpretation that should be written after you see the numbers.

## Order of work if GPU time is short

Run `z07` (the deployed method) first, then `wplus`, then `w` and `z10`. The paper's tables print `--`
for any variant you skip, and the report leaves out any variant not finished for every image. The `nn`
stage needs only a few minutes (it embeds the 50,025 dataset images once with CLIP).

Measured on a Kaggle Tesla T4: about 138 s per image at batch 16 (1,000 steps). All four variants on
161 images are 644 projections, about 25 GPU hours, so the work is split between GPUs and runs:

- `--stage warmup` builds the CUDA kernels once, so parallel processes do not compile at the same time.
- `--shard i/n` makes a process project only every n-th image (run one per GPU with
  `CUDA_VISIBLE_DEVICES=i`); afterwards `--stage score` scores everything and merges the timing files.
- `--hours H` stops a process before a batch that would end after H hours, so a 12-hour session always
  finishes cleanly; rerunning continues where it stopped.

`run_on_kaggle_or_colab.ipynb` does all of this for a Kaggle background run (Save & Run All) on GPU T4 x2.

## If something goes wrong

- *"Failed to build CUDA kernels ... falling back to reference implementation"*: StyleGAN3's custom ops
  did not compile. It still works, only slower and with more memory; lower `--batch` to 4.
- *CUDA out of memory*: lower `--batch`.
- *Session ended mid-run*: run the same command again; finished images are skipped. This only works if
  the `--out` folder survived: on Colab keep the work folder on Google Drive; on Kaggle use
  *Save Version → Save & Run All*, because an interactive session's `/kaggle/working` is wiped.
- *"was made with other settings ... Use a new --out folder"*: each `--out` folder records its settings in
  `run_config.json` and refuses to mix them. Keep the defaults (1,000 steps, lr 0.01, seed 0) for the
  paper; with other steps or learning rate the paper shows a red "DO NOT SUBMIT" banner.

## What each stage does

| Stage | Output |
| --- | --- |
| `project` | `recon/<method>/*.png`, `latents/<method>/*.npy`, `per_image_recon.csv`, `timing_batched.json` |
| `vary` | `var/sigma*/` (first draw per image), `per_image_var.csv` |
| `time` | `timing_single.json` (batch size 1, like a real request) |
| `nn` | `nn/nn.csv` (most similar UT-Zappos50K image for each output), `nn/nn_pairs.png`, cached `nn/train_emb.npy` |
| `report` | `tex/table_recon.tex`, `table_tests.tex`, `table_category_full.tex`, `table_confusion.tex`, `table_sigma.tex`, `table_nn.tex`, `macros.tex`; `figures/qualitative_eval.png` (+ which images and why), `figures/sigma_tradeoff.pdf`, `figures/samples_random.png`; prints the number of training images and the x-flip setting stored in the `.pkl` |

Projection variants: `z07` = Z space, truncation 0.7 (exactly `app.py`); `z10` = Z space, no truncation;
`w` / `wplus` = W / W+ space from the mean latent. All use MSE + LPIPS(VGG), Adam lr 0.01 halved every
200 steps, 1,000 steps, lowest-loss iterate. Scores use LPIPS(AlexNet), PSNR, SSIM, CLIP ViT-B/32
similarity, and CLIP zero-shot footwear category. The report adds paired tests against the deployed
projection (Wilcoxon signed-rank on LPIPS, exact McNemar on category kept) and 95% bootstrap intervals.

The test-set folder can be moved: image paths in `manifest.csv` are relative to the manifest. Files are
copied byte for byte; only images with transparency are flattened onto white (saved as PNG), as noted in
the `flattened` column.

`--smoke` runs everything with tiny random networks to check the code. Its numbers are meaningless, and
the paper prints a red "DO NOT SUBMIT" banner if smoke results are ever copied in.
