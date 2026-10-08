# Expanded9: reproduce the PHerc0211 submission

This private repository is the code entrypoint for the PHerc0211 3305-r002-c01 submission. It contains the original Expanded9 training source, the accepted optimized inference engine, and the exact labeling-viewer renderer used for the submitted image.

| Location | Contents |
| --- | --- |
| [Drive submission](https://drive.google.com/drive/folders/1bvKolL_TIE3k5Ixi1qlOiAmofQ6r2ocH) | Final PNGs, native tifxyz and the VC3D project |
| [One-page methodology](https://drive.google.com/file/d/1LJaEokRQKgDLcSSWQGUBdPqEI2rjWnWe/view) | Method, calibration and links |
| [Private HF dataset](https://huggingface.co/datasets/paranke/vesuvius-expanded9-training-data) | Training CT/labels, original splits, historical validation, and a separate submission-only CT/prediction directory |
| [Private HF model](https://huggingface.co/paranke/vesuvius-expanded9-resunet) | Exact epoch-10 Expanded9 weights and model documentation |

**No training or fine-tuning was done on PHerc0211.** The training manifest has 112 training representations and one PHerc0841 validation representation, across 12 parent-scroll groups. The PHerc0211 directory on HF is explicitly inference-only; the training loader reads only the original manifest.

## Recreate the exact submitted image

Requires Python 3.11+, a Chromium browser, about 4 GB RAM and 1 GB free disk. No GPU is required to render the existing inference. Authenticate to the private HF dataset first; the weights are not downloaded for this command.

```bash
git clone https://github.com/priyankaranke/vesuvius-expanded9-training.git
cd vesuvius-expanded9-training
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-viewer.txt
hf auth login
python -m playwright install chromium
python reproduce_image.py
```

This downloads only `submission/PHerc0211-3305-r002-c01/`, prepares the original viewer, and clicks its **Export PNG · native** button in a fresh browser context. It produces both original and scale-bar PNGs in `outputs/`, at **2540 × 5560 pixels**, without rescaling, cropping, character labels or AI image generation. The script verifies SHA256 of every decoded RGB pixel against the actual submitted images. Different PNG encoders may produce different file bytes while preserving identical pixels; a pixel mismatch stops the script and is never silently accepted.

The exact settings are Expanded9, **Turbo overlay**, **Model contrast**, **opacity 0.48**, **CT window [0,200]**, **MAX of native CT planes 14–17**, and no viewer ruler or label strokes. The renderer reads the original float32 probabilities and original coverage; it does not export the old 8-bit preview. Model contrast uses the original covered-pixel 1st/99.5th percentile display range and the same uint16/Turbo encoding. Native export calls the same `drawImagery` function as the viewer with scale=1.

The separate `-with-1cm-bar.png` adds only the exact saved scale-bar pixels to the original empty black margin. The fixed bar is 1068px (9.998616mm at 9.362µm/px; 1cm is 1068.14783px). Its glyph raster is stored on HF so font substitution cannot change the submitted pixels. All original nonblack pixels are unchanged. The original PNG remains available separately.

For interactive export using the same viewer:

```bash
python reproduce_image.py --serve-only
# Open the URL printed by the script, then click Export PNG · native.
python reproduce_image.py --exported /path/to/the/exported.png
```

The second command verifies the manually exported PNG and creates the identical bar version. To use an installed Chrome instead of bundled Chromium: `python reproduce_image.py --browser-channel chrome`. If an engine/browser produces different pixels, the checksum error is the deciding result; do not describe that output as exact.

Verification: a fresh Chrome export from this packaged viewer on 8 October 2026 matched every decoded RGB pixel of the submitted original; `--exported` also reproduced the scale-bar image exactly. No training or GPU inference rerun was performed for this packaging check.

## Rerun the inference

The saved inference is already on HF. To recompute it, use the included **pinned optimized engine**, copied from `first-letters-inference-optimized` revision `7de6b714cb19f7999f1630270fc3a0b315d015cb`. Its supported environment is Linux aarch64, NVIDIA GH200, Python 3.14.7, PyTorch 2.11.0+cu128, CUDA12.8, cuDNN9.19.0.56, Triton3.6.0 and cuDNN Frontend1.30.0. Use a free GPU; its existing lease mechanism is retained. Read [the engine install instructions](submission/first-letters-inference/README.md).

From the repository root on that GPU host:

```bash
submission/first-letters-inference/bootstrap.sh /path/to/python3.14
INFER_PY=./submission/first-letters-inference/.venv/bin/python
$INFER_PY -m pip install tifffile
./submission/first-letters-inference/.venv/bin/hf auth login
./submission/first-letters-inference/.venv/bin/hf download paranke/vesuvius-expanded9-training-data --repo-type dataset --include 'submission/**' --local-dir dataset
$INFER_PY rerun_inference.py --data dataset/submission/PHerc0211-3305-r002-c01 --output rerun-211
```

Use the CPU viewer environment for the final step:

```bash
.venv/bin/python reproduce_image.py --data rerun-211
```

The wrapper uses model revision `82c1384eac36be4918e2775e288d629bcde59629`, checkpoint SHA256 `4865e1133e85be5943da8f2cd64afcf9fcfb1407d23a8624d8f7f44a6bee80da`. It constructs the native 17-plane stack 07..23, applies normal sign **-1**, and passes planes **23..8** to Expanded9. The support mask is any nonzero voxel in those 16 planes. Preprocessing is clamp(raw,0,200)/255, input128, center96, stride64, batch32, pixel-centered Hann probability blending, accepted FP8/BF16 kernels, no TTA. It preserves the saved outputs and checks recomputed probabilities and coverage for exact equality. A mismatch stops certification of the rerun.

The generic `inference.py` from the model release remains for source history; its stitching differs and it does **not** recreate this submission. Use `rerun_inference.py` above.

## Open or render the submitted mesh

Download the mesh folder from Drive. It contains `x.tif`, `y.tif`, `z.tif`, `meta.json` and `Open in VC3D.volpkg.json`; keep them together in one local directory. In current VC3D, use File → Open Project and select the project file, then double-click its surface entry. The project attaches the correct public PHerc0211 CT volume. Native tifxyz is a coordinate-TIFF triplet plus metadata, not a single-file format; keeping these files together is required by VC3D.

The downloaded Drive mesh was checked against the uploaded source byte-for-byte and opened in VC3D. The mesh UUID is `PHerc0211-3305-r002-c01-manual-20261008-203736-legacyuv20-v1`; both PNG names derive from it.

To regenerate native CT, mount that local mesh directory at `/work/mesh` in the pinned renderer container `ghcr.io/scrollprize/villa/volume-cartographer@sha256:bad516f66001abca759454cc43e4fd11e5b19aa55d36bdc2043817291c8083c4`, with a writable `/work/ct-cache` and output directory. Run:

```bash
vc_render_tifxyz -v /work/ct-cache --remote-url https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc0211/volumes/20250821151803-9.362um-1.2m-113keV-masked.zarr -s /work/mesh -g 0 --scale 1 -n 31 --slice-step 1 --pyramid 0 --tif-output /work/rendered-31
```

The surface began with Will Stevens patch growth and was manually extended in VC3D using CT-supported points. The saved edited surface was reflattened with **50** Flatboi symmetric-Dirichlet iterations, then the accepted legacy UV20 normalization; no XYZ geometry was optimized using ink output. Zero flipped triangles were reported; energy 8.2250676 → 8.0007594. The original edited tifxyz, Flatboi OBJ and original normalization/quality records are on HF under `submission/PHerc0211-3305-r002-c01/geometry/`. The inherited normal convention was transferred geometrically; it is not an independent physical-side certification. The accepted [renderer source](https://github.com/priyankaranke/first-letters-render-optimized/tree/codex/render-throughput) is revision `678b03ffd7cd8a52f765cec47ecc69338e639c1f`.

## Reproduce the training

[TRAINING.md](TRAINING.md) documents the original run, architecture, loss, seeds, sampler and augmentation. Original scripts under `training/` are preserved. The additional `train_portable.py` loads the frozen HF manifest, substitutes local paths, and uses a shared GPU lock instead of the original host's historical handoff file; it calls the unchanged original training loop. It defaults to offline W&B and does not retrain anything just by downloading this repository.

Original training: PyTorch2.13.0+cu130, 10 epochs, 74,160 updates, effective batch64/microbatch16, BF16, scratch initialization, central96 loss, 0.5BCE+0.5Dice, AdamW peakLR2e-4. Use a dedicated GH200-class training machine and the versions in `requirements-training.txt`; training and submission inference use **separate environments**. The CPU atlas requires the decoded CT/labels plus an enforced 128GiB RAM reserve; use at least256GiB host RAM. Allow about70GB disk for the downloaded and materialized corpus plus checkpoints. Preserve batch size, layer order, sampling and geometry rather than silently reducing them.

```bash
# Inside the dedicated training environment with compatible CUDA PyTorch installed:
pip install -r requirements-training.txt
hf auth login
hf download paranke/vesuvius-expanded9-training-data --repo-type dataset --exclude 'submission/**' --local-dir dataset
python materialize_dataset.py dataset run/expanded9-resunet-20260917
python train_portable.py --work-dir run
```

`materialize_dataset.py` restores the original Blosc chunk bytes from 113 concatenated byte packs and offset arrays. It performs no image resampling or label modification. The CT cache had been deleted after training; the upload uses the complete October restoration from frozen preparation functions and source records. Historical September CT byte hashes were not retained. **Original Expanded9 labels are supplied, not the later thin25 labels.**

Historical validation is the recorded PHerc0841 region with a 2mm training exclusion. The labels include teacher-derived material. The saved epoch10 result is AP0.0540611 / ROC-AUC0.805088 on1,334 patches; these are not independently certified ground-truth scores. To recalculate them, run `evaluate_saved.py` from the downloaded dataset directory. The model's approximately1.20mm window, absent PHerc0211 training and fiber-visible CT help assess false positives but do not establish every predicted stroke as genuine ink.

Keep discovery material private for prize review. No credentials, training arrays, CT, labels, result arrays or model weights are stored in this Git repository. Underlying CT and label attribution remains in the HF source records.
