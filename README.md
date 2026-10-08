# Expanded9 — PHerc0211 reproduction guide

This repository is the entry point for preparing the archived corpus, training Expanded9 **from random initialization**, running inference, and exporting the PHerc0211 submission image. All required private inputs are in the linked HF repositories and Drive folder. No other private repository, original workstation, hosted notebook, W&B account, HF Pro or GitHub Pro subscription is required.

## Where everything lives

| Location | What belongs there | How it is used |
| --- | --- | --- |
| [Google Drive submission](https://drive.google.com/drive/folders/1bvKolL_TIE3k5Ixi1qlOiAmofQ6r2ocH) | Original PNG, separate PNG with 1 cm bar, native tifxyz mesh folder, VC3D project and [methodology](https://drive.google.com/file/d/1LJaEokRQKgDLcSSWQGUBdPqEI2rjWnWe/view) | Final submission and reference geometry. Keep the four tifxyz files together; nothing is ZIP packaged. |
| [HF dataset — private](https://huggingface.co/datasets/paranke/vesuvius-expanded9-training-data) | Training CT, original labels, sample coordinates, frozen split/source records and historical validation. `submission/PHerc0211-3305-r002-c01/` separately holds target CT, saved probabilities/coverage, manually edited source geometry and the scale-bar raster. | The only training/reproduction data download. The PHerc0211 directory is never read by the training loader. |
| [HF model — private](https://huggingface.co/paranke/vesuvius-expanded9-resunet) | Published epoch-10 `model.safetensors` and model documentation | The exact weights used for the submission. A scratch training run does not download or initialize from these weights. |
| [This GitHub repository — private](https://github.com/priyankaranke/vesuvius-expanded9-training) | Preparation/training/inference/export scripts, original training code, accepted inference engine and UV normalizer, dependency pins | Executable workflow and documentation. No CT, label pixels or model weights are duplicated here. |

**No training or fine-tuning was done on PHerc0211.** The frozen corpus contains 112 training representations and one PHerc0841 validation representation, across 12 parent-scroll groups. Human-approved labels and the manually edited surface are supplied inputs; reproducing the computation does not require redoing the human annotations or edits.

The two paths fit together as follows:

```text
HF training corpus → materialize_dataset.py → train_portable.py (scratch)
                   → checkpoints/last.pt → export_checkpoint.py → new weights

Drive mesh + public CT → prepare_submission.py → native CT planes
HF published weights (or new weights) + native CT → rerun_inference.py
                   → probabilities + coverage → original viewer → PNG
```

Use the **published weights** and saved target inputs when checking the exact submitted result. New training preserves the recipe and seeds but is not promised to regenerate bit-identical weights. The exact-image script rejects different pixels.

## Access and setup

Reviewers need read access to **both** HF repositories and this GitHub repository, plus the Drive link. Private URLs alone do not grant access. Authenticate with an HF read token authorized for those repositories. The scripts use normal Hub file downloads, **not** the paid private-dataset viewer, HF Jobs, Inference Endpoints or Spaces. Training logs/checkpoints are local; the wrapper replaces the historical W&B calls with local-only logging. Ordinary [GitHub Free](https://docs.github.com/en/get-started/learning-about-github/githubs-plans) repository access is sufficient. See [HF private repository access](https://huggingface.co/docs/hub/repositories-settings); its paid [dataset-viewer feature](https://huggingface.co/pricing) is not used here.

Clone once and run commands from this repository's root:

```bash
git clone https://github.com/priyankaranke/vesuvius-expanded9-training.git
cd vesuvius-expanded9-training
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements-viewer.txt
.venv/bin/hf auth login
```

`download_data.py` pins dataset revision `c05d896be56bbf60b6ff147f39f02c76ac2120c2`. The model is pinned to `82c1384eac36be4918e2775e288d629bcde59629` and SHA256 `4865e1133e85be5943da8f2cd64afcf9fcfb1407d23a8624d8f7f44a6bee80da`. Downloading never starts training or inference. Python 3.11+ is required for the viewer; the training and optimized inference environments below are separate.

## 1. Prepare the training data

```bash
.venv/bin/python download_data.py training --output dataset
.venv/bin/python materialize_dataset.py dataset run/expanded9-resunet-20260917
```

The download is about **30.6 GB**: 29.24 GB of compressed CT plus about 1.4 GB of labels, coordinates and metadata. Keeping both the download and restored files uses about 60 GB; allow roughly **70 GB** including model weights and checkpoints. **All 113 prepared training/validation representations are already on HF; none needs new CT rendering.** The materializer restores all **130,645** original-format CT chunks from 113 byte packs, together with `label.png`, `coordinates.npy`, `tiles.npy`, source records and the original `data.json` split. It copies compressed Blosc bytes unchanged; it does not resize, re-encode or alter labels. Each decoded tile is uint8 `[128,128,16]` in Y,X,depth order. `ct-tile-offsets.npy` indexes the concatenated chunks in `tiles.npy` order. These are not ZIP archives.

This is the supported preparation route from the archived, curated corpus; no historical local paths or upstream data login is needed. After downloading, the entire training run reads the downloaded files locally and needs no source-site access. Historical source URLs are provenance, not runtime dependencies of this route. Before training, the original `Atlas` decodes those files and builds the spatial context. It uses the saved sample lists, 39,552 draws per parent group per epoch, and the existing measured-context augmentation. Intensity preprocessing ends with `clamp(raw,0,200)/255`; loss is evaluated on the central 96×96 pixels.

The earlier source-specific preparation is also preserved for inspection:

| Original stage under `training/expanded9-resunet-20260917/` | Frozen inputs and operation |
| --- | --- |
| `prepare_labels.py`, `prepare_ink.py` | Official Ink9 labels; connected-component cleanup, source-UV alignment, published CT transforms, support and context tiles. Records: `ink-manifest.json`, `labels/`, per-representation `ready.json`. |
| `prepare_donors.py` | Approved PHerc0814/0841/0009B labels, original sample lists, depth direction and 2 mm validation exclusion. Records: `donor-source-data.json` and each `source_row` in `data.json`. |
| `prepare_legacy.py` | Scroll 1/5 repository labels and exposed fragments; source-specific physical XY/depth resampling, masks and layer direction. Records: `legacy-plan.json`, `repository-labels/`. |
| `prepare_extra.py` | PHerc0500P2 and PHercMAN5 mesh/label alignment, source-pyramid rendering and cleanup. Recipes are in each `ready.json`. |

The archived `prepare_*.py` files retain their historical host layout; do not run them as fresh-machine launchers. The fully supplied prepared corpus is the reproducible boundary for human curation and source staging. The original September CT cache had been deleted; the supplied CT is its complete October restoration from frozen functions and source records. Original Expanded9 labels are preserved, **not** the later thin25 labels. Historical September CT hashes are unavailable. [TRAINING.md](TRAINING.md) records the full recipe, sources, exclusions and limitations.

## 2. Train the base model from scratch

Use Linux and a separate environment matching the recorded training runtime: Python 3.11.16, PyTorch 2.13.0 with CUDA 13.0 and the versions below. The original profile is GH200-class, with at least 256 GiB host RAM; `Atlas` preserves a 128 GiB reserve. Keep effective batch 64 / microbatch 16.

```bash
python3.11 -m venv .venv-train
.venv-train/bin/python -m pip install torch==2.13.0
.venv-train/bin/python -m pip install -r requirements-training.txt
.venv-train/bin/python train_portable.py --work-dir run
```

The wrapper copies the included source into `run/`, reads only the materialized frozen manifest, obtains the shared GPU lock, and calls the original training loop. It creates the architecture locally with random weights; **there is no pretrained base-model download**. No account or API key for W&B is used, even if W&B is installed on the machine.

The run performs 10 epochs / **74,160 optimizer updates**, using scratch `DeepResidualUNet(deeper=False)`, 223,355,921 parameters, BF16, fused AdamW, peak LR 0.0002, weight decay 0.01, equal-scroll sampling, `scroll-shift-v2` augmentation and 0.5 BCE + 0.5 Dice loss. Seeds and the full LR formula are in TRAINING.md.

Outputs are under `run/expanded9-resunet-20260917/`: `training.jsonl`, `progress.json`, `validation-final.npz`, `training-result.json`, and `checkpoints/{resume,last}.pt`. Rerunning the same command resumes an incomplete run from its saved optimizer/RNG state; a completed run is protected. Use a fresh work directory for another scratch run.

Export the completed weights for the inference engine:

```bash
.venv-train/bin/python export_checkpoint.py \
  run/expanded9-resunet-20260917/checkpoints/last.pt retrained-expanded9.safetensors
```

The script checks the completed step/epoch count and architecture and prints the new file's SHA256. Keep that hash for the retrained-model command below. Original weights remain unchanged on HF.

## 3. Prepare the submission CT

Download the archived native input planes:

```bash
.venv/bin/python download_data.py submission --output dataset
```

For independent rendering from the reconstructed CT, download `x.tif`, `y.tif`, `z.tif`, `meta.json` and `Open in VC3D.volpkg.json` from the [Drive mesh folder](https://drive.google.com/drive/folders/16OiyBCVP4_1Vb8qfq7o5rQwWDIecsZf3) into `mesh/`. The project opens that same mesh against the public PHerc0211 volume in VC3D. Its coordinates were downloaded from Drive, checked against the source and reopened in VC3D.

On Linux with Docker Engine, use the training Python environment (NumPy 2.4.6 and Pillow 12.3.0) for the native preparation command. This uses the public pinned VC container, not a paid Docker Desktop or hosted rendering service:

```bash
.venv-train/bin/python prepare_submission.py --mesh mesh \
  --data dataset/submission/PHerc0211-3305-r002-c01 \
  --output rendered-submission --cpus 0-3
```

Choose CPU IDs allocated to this process. It samples the public PHerc0211 `20250821151803-9.362um-1.2m-113keV-masked.zarr` volume at group 0, scale 1, pyramid 0, 31 planes, one-voxel depth steps, without crop or resize. It compares every pixel in planes 07–23 to the archived inputs before accepting the result. The original probabilities copied into this directory are comparison references; the next step recomputes them into another directory.

To repeat flattening too, add `--reflatten` and use a new output directory. That starts from the archived manually edited tifxyz in HF, runs exactly **50** Flatboi symmetric-Dirichlet iterations, then the vendored accepted Z-aligned UV20 normalizer. It checks regenerated XYZ against the submitted mesh. No additional private renderer repository is required. The supplied human edits are the geometry starting point; ink predictions never optimize XYZ. The inherited normal sign is -1, not an independent physical-side certification.

## 4. Run inference

Use the accepted GH200 inference environment separately: Linux aarch64, Python 3.14.7, PyTorch 2.11.0+cu128, CUDA 12.8, cuDNN 9.19, Triton 3.6.0, cuDNN Frontend 1.30.0. The [included engine](submission/first-letters-inference/README.md) has the exact production working-tree changes over revision `7de6b714cb19f7999f1630270fc3a0b315d015cb`, including explicitly hashed local checkpoints; all accepted numerical kernels are unchanged.

**H100 / x86-64 status:** the data tools and viewer do not depend on ARM, and the pinned native-renderer image includes both Linux amd64 and arm64 builds. Training uses normal PyTorch/CUDA code, but the original microbatch's fit on an H100 80 GB has not been measured. Provision 256 GiB host RAM for the existing loader. The optimized inference engine currently rejects H100 explicitly: it requires a GH200 device name as well as SM90 and pinned dependencies. H100 shares the Hopper architecture, so it is a plausible port, but its fixed convolution plans and exact output comparison still need validation. Do not remove that guard and present the result as a verified reproduction. GH200 remains the supported full-inference profile. See [NVIDIA's architecture description](https://developer.nvidia.com/blog/nvidia-grace-hopper-superchip-architecture-in-depth/).

```bash
submission/first-letters-inference/bootstrap.sh /path/to/python3.14
INFER_PY=./submission/first-letters-inference/.venv/bin/python
$INFER_PY -m pip install tifffile
./submission/first-letters-inference/.venv/bin/hf auth login
$INFER_PY rerun_inference.py \
  --data dataset/submission/PHerc0211-3305-r002-c01 --output rerun-211
```

To use freshly rendered CT, replace `--data` with `rendered-submission`. The script downloads the pinned Expanded9 checkpoint, verifies its hash, selects native planes **23 down to 8**, creates support from nonzero CT, and runs input128 / center96 / stride64 / batch32 with pixel-centered Hann blending and the accepted FP8/BF16 kernels. It writes float32 probabilities and coverage and checks both against the original result. Wrong hardware/runtime/weights or different predictions produce an explicit error; there is no silent fallback.

To evaluate the newly trained model instead:

```bash
$INFER_PY rerun_inference.py \
  --data dataset/submission/PHerc0211-3305-r002-c01 --output retrained-211 \
  --retrained --checkpoint retrained-expanded9.safetensors \
  --checkpoint-sha256 THE_SHA256_PRINTED_BY_EXPORT
```

This uses the same engine and explicitly marks the result as retrained. It reports equality to the saved result without claiming a new model is the submitted one. Use the new directory with `reproduce_image.py --serve-only` to inspect it. The generic release `inference.py` uses different stitching and is retained only for history; it is not the submission command.

## 5. Export the exact submitted image

```bash
.venv/bin/python -m playwright install chromium
.venv/bin/python reproduce_image.py
# To use a verified inference rerun instead:
.venv/bin/python reproduce_image.py --data rerun-211 --output rerun-211/export
```

The first command path downloads only the saved target data. The script launches the original labeling viewer, clicks **Export PNG · native**, and verifies every decoded RGB pixel of both PNGs against the submitted images. PNG compression bytes may differ; RGB pixels must match. No AI image generation, resizing, retouching or character labels are involved.

Exact styling: Expanded9 **Turbo overlay**, **Model contrast**, **0.48 opacity**, CT window **[0,200]**, **MAX of CT planes 14–17**, no viewer ruler or label strokes. Output is **2540 × 5560** pixels. The original float32 probabilities and coverage feed the same uint16/Turbo display encoding and `drawImagery` function as the viewer.

### What inference post-processing does

1. Apply sigmoid to each patch's logits and retain the central 96×96 probabilities from each 128×128 input. Patch centers advance by 64 pixels. There is no test-time augmentation.
2. Stitch the overlapping probabilities with a separable, pixel-centered 96×96 Hann window: `P(x,y) = sum(weight * patch_probability) / sum(weight)`. Mask pixels outside CT support and save the resulting float32 probability map and coverage. This weighted average reduces patch-edge seams; it is not a separate spatial blur, sharpening or connected-component filter.
3. For **display only**, find the covered region's 1st and 99.5th probability percentiles, using the viewer's deterministic strided sample. Match the atlas encoding by rounding probabilities to uint16, stretch that range to [0,1], and map it through the 256-entry Turbo lookup table. The saved float32 map is unchanged. Colors show the stretched range, not an absolute probability scale; there is no binary ink threshold in this display mode.
4. Form the grayscale background from the pixelwise maximum of native planes 14–17, clipping [0,200] and mapping it to [0,255]. The original CT display preset adds no edge enhancement. Inside coverage, blend `0.52 * CT_gray + 0.48 * Turbo(stretched_probability)`, with the browser's normal 8-bit raster rounding. Overlay opacity is uniform, not weighted again by probability.
5. Export through the same viewer drawing function at scale 1, with no resizing, OCR, character annotations or manual correction of predicted strokes. The separate bar image adds only the calibrated margin raster described below.

The separate `-with-1cm-bar.png` changes only the bar rectangle in the original empty black margin. The saved bar raster avoids font substitution: 1068 px is 9.998616 mm at 9.362 µm/px (1 cm = 1068.14783 px). All other pixels remain unchanged. Both filenames match mesh UUID `PHerc0211-3305-r002-c01-manual-20261008-203736-legacyuv20-v1`.

For manual export, run `.venv/bin/python reproduce_image.py --serve-only`, open its printed URL, then click **Export PNG · native**. Afterwards, `.venv/bin/python reproduce_image.py --exported /path/to/export.png` verifies it and makes the identical bar version. `--browser-channel chrome` uses an installed Chrome.

## Verification and limits

A fresh browser export of this packaged viewer matched every submitted RGB pixel, including the separately added bar. The Drive mesh download matched its source and opened in VC3D. The pinned HF inventory contains all 678 required per-representation files (CT pack, offsets, tile coordinates, sample coordinates, label and ready metadata for each of 113 representations). Anonymous access to the pinned OCI renderer index, its public source revision and PHerc0211 CT metadata was checked. Entry-point syntax, the production engine interface and the local-only training logger were checked without GPU work. Full scratch training, fresh CT rendering and a new GPU inference pass were **not** rerun during this documentation/package update. The original completed training result and exact saved inference are supplied; command/runtime mismatches must not be treated as successful reproduction.

Historical validation is the PHerc0841 region with a 2 mm training exclusion: AP 0.0540611 / ROC-AUC 0.805088 on 1,334 patches. To recalculate the archived metrics: `cd dataset && ../.venv-train/bin/python ../evaluate_saved.py`. These include teacher-derived labels and are not independently certified ground truth. The approximately 1.20 mm model window, absence of PHerc0211 training and fiber-visible CT support false-positive review but do not establish every predicted stroke as ink.

Keep discovery material confidential for prize review. Private access requires authorization, not a paid subscription; the workflow does not require the unavailable/login-only label sources explicitly excluded in TRAINING.md.
