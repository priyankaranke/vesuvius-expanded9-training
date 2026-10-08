# Training recipe and corpus

## Exact run

Run ID: `expanded9-resunet128-v2-scratch-20260917`.
Architecture: `DeepResidualUNet(deeper=False)`, 223,355,921 parameters, widths 48/96/192/384/640, GroupNorm residual 3D convolutions and learned softmax pooling over 16 depth planes. `model.py` copies the actual architecture source unchanged.

| Setting | Value |
|---|---|
| Initialization | Scratch |
| Epochs | 10 |
| Samples per parent-scroll group per epoch | 39,552 |
| Parent-scroll groups | 12 |
| Draws / updates per epoch | 474,624 / 7,416 |
| Total optimizer updates | 74,160 |
| Effective / microbatch | 64 / 16 |
| Input | 16 depth planes, 128×128 |
| Measured parent / augmentation fetch | 352×352 / 224×224 |
| Training loss region | Central 96×96 |
| Loss | 0.5 BCE + 0.5 per-example Dice, smoothing 1 |
| Optimizer | Fused AdamW, weight decay 0.01 |
| Peak LR | 0.0002 |
| Gradient clipping | Global norm 1 |
| Precision | BF16 autocast |
| Compilation | `torch.compile(dynamic=False)` |
| Training / augmentation / sampler seeds | 2026090613 / 2026090719 / 2026091201 |

At zero-based update `s` of `S=74160`, learning rate is:

```python
2e-4 * (0.01 + 0.99 * min(1, (s + 1) / (S * 0.03))) * (
    0.1 + 0.9 * (1 + cos(pi * min(s, S) / S)) / 2
)
```

The original uncapped scroll-shift-v2 augmentations are retained: measured random crop, D4, gain/bias, depth dropout, spatial warp, depth shift/tilt/scale, surface curvature, gamma, smooth bias field, blur/resolution variation, correlated noise, local contrast, depth response and anisotropic blur. Exact formulas and random-draw order are in `augmentation.py` and the vendored `scroll_augment.py`. CPU parity checks against the original implementation returned zero maximum image difference and identical labels/RNG states for four checked cases.

The CPU-decoded tile atlas, pinned prefetch, asynchronous transfers, and less frequent metric readback reduce transfer overhead without changing these operations. Prepared CT is local; training does not stream from HF or S3.

## Included data

The source snapshot has **113 representations: 112 training and one validation**. These are representations/crops, not 113 independent scrolls. There are 12 parent-scroll sampling groups and 15 represented website specimens.

| Parent group | Material | Training representations |
|---|---|---:|
| PHerc0009B | Original dashboard run | 13 |
| PHerc0051 | Exposed Fragment 6: PHerc51Cr4Fr8 | 1 |
| PHerc0139 | Official Ink9 | 14 |
| PHerc0172 / Scroll 5 | Vesuvius-reproduction labels | 13 |
| PHerc0500P2 | Official ink bucket | 1 |
| PHerc0814 | 10 dashboard + 1 Ink9 | 11 |
| PHerc0841 | Dashboard labels; separate held-out region | 18 |
| PHerc1667 / Scroll 4 | 6 Ink9 + exposed Fragment 5: PHerc1667Cr1Fr3 | 7 |
| PHercMAN5 | Official ink bucket | 1 |
| PHercParis1 | Exposed Fragments 3/4: Paris1Fr34, Paris1Fr39 | 2 |
| PHercParis2 | Exposed Fragments 1/2: Paris2Fr47, Paris2Fr143 | 2 |
| PHercParis4 / Scroll 1 | 8 Ink9 + 21 Vesuvius-reproduction | 29 |

All **29 Ink9 label sets** in the selected official release are included: 14 PHerc0139, 1 PHerc0814, 6 PHerc1667, 8 PHercParis4. Source links and per-representation geometry/cleanup records are in `{ink-manifest,source-plan,legacy-plan,data}.json` at the root of the [private HF dataset](https://huggingface.co/datasets/paranke/vesuvius-expanded9-training-data). `materialize_dataset.py` places them beside the training source in the new work directory.

Sources:

- https://huggingface.co/buckets/scrollprize/datasets (the `ink_9um` collection)
- https://scrollprize.org/data_browser
- https://github.com/priyankaranke/vesuvius-reproduction
- Per-artifact Vesuvius S3 URLs in the source records.

Each parent scroll contributes exactly 39,552 draws per epoch. Larger pools use shuffled permutations carried across epochs. Smaller pools contribute all entries and then replacement draws. Fragments belonging to the same parent share one allocation. This equalizes contributions, but does not guarantee visiting every eligible patch from the largest pool within ten epochs. Overlapping patches also mean eligible-entry counts are not independent-letter counts.

## Resolution and label cleanup

CT is rendered from native or appropriate pyramid volumes where valid physical mappings are available; existing source stacks are resampled otherwise. Geometry is source-specific, not a universal resize operation. Rendered model inputs are approximately 9µm. Official source metadata include spacings such as 9.362, 9.596 and 9.600µm; the relevant preparation scripts record their transformations to the prepared grids. Scroll 1/5 source stacks at 7.91µm are resampled in XY and depth to 9µm. See per-source `pitch_um` / `z_pitch_um` records rather than assuming every input has identical native acquisition spacing.

Connected components use 8-connectivity. In 9µm-equivalent pixel units, a component is removed if its area is below 16, or its area is below 64 and its maximum extent is below 16. Long thin strokes can survive the latter rule. Original label files are preserved by the preparation pipeline. This is speck removal, not semantic verification or comprehensive teacher-label denoising.

## Explicit exclusions

- **PHerc0343P:** the website has an Ink tag, but the candidate `ink/unused/P343p` release contained one ambiguous traced glyph and identical ink/supervision files. It was excluded. Coverage is therefore **8/9 website Ink-tagged specimens** at the audit date, not complete website coverage.
- **Hidden-surface labels for Fragments 2–4:** the OneDrive release required login and returned 401 through its API; no original binary label files were locally available. The exposed surfaces are included. Preview overlays were not substituted for labels.
- **Old Scroll 3 repository segment `20240618142022`:** excluded after an earlier geometry audit failed; not part of the selected Ink9 release.
- **`ink/unused/500p2a`:** superseded duplicate of the included PHerc0500P2 source.

## Validation and checkpoints

Validation is the original `donor-841-expanded-layer-03-approved-r000001` region, with the original 2mm training exclusion and 1,334 unique 128×128 patches. Validation loss uses the central 96×96 region; AP and ROC-AUC use central 32×32 predictions. This measures one PHerc0841 region, not cross-scroll generalization. No checkpoint is selected by these metrics: the release uses the completed tenth epoch.

Training saves atomic resumable checkpoints approximately every five minutes with optimizer and RNG state. The final HF safetensors file contains the exact released model state dict. Scratch reproduction does not require the original optimizer checkpoint; a new run writes its own resume/final checkpoints and `export_checkpoint.py` converts its final weights for inference. Final historical metrics, SHA-256 and completed step count are supplied in [training-result.json](training-result.json). Training completed all 10 epochs and 74,160 updates. The final holdout loss/AP/AUC are 0.256293/0.054061/0.805088; epoch 9 AP/AUC were 0.082163/0.869425. The final checkpoint was retained as specified; it was not selected as the strongest validation checkpoint.

## Source snapshot and reproducing training

Follow the [README's numbered commands](README.md) for a fresh machine. `download_data.py` downloads the frozen HF corpus; `materialize_dataset.py` restores its original file layout; `train_portable.py --work-dir run` installs the sibling source layout and calls the unchanged training loop. It replaces historical host ownership coordination with a shared GPU lease and W&B calls with a local-only logging adapter. Existing JSONL metrics and checkpoint writes remain active. No W&B installation, account, API key or subscription is needed. The architecture is constructed locally from random weights, with no pretrained-model or teacher-model download.

`training/` also preserves the source-specific preparation programs for inspecting the historical transformations. The supported data preparation starts from the supplied curated labels and CT archive; it does not require old host paths or redoing manual annotations. The original CT cache was deleted after training; the HF corpus contains its October restoration from frozen source recipes, with original Expanded9 labels and sample frames. September CT hashes are unavailable. Repeating the same recipe/seeds does not guarantee a bit-identical final model; the published weights remain the reference for the exact submitted inference.

The original run used Python with PyTorch 2.13.0, NumPy 2.4.6, SciPy 1.17.1, numcodecs 0.16.5, Pillow 12.3.0, requests 2.34.2, tifffile 2026.3.3, huggingface_hub 0.36.2, W&B 0.29.0 and scikit-learn 1.9.0. Inference requirements are deliberately smaller. No original CT volumes, prepared atlas, label pixels, credentials or optimizer checkpoint are included in GitHub.


## PHerc1447 ROI comparison

After epoch 10, the final checkpoint is applied to the same 105 frozen label-viewer ROIs in two passes:

- **Key 8:** native 8.64µm XY/Z sampling, ascending source planes 7–22.
- **Key 9:** resampled 9.0µm XY/Z input. This spacing accounts for 58.33% of the equal-scroll training draws. The stack midpoint remains native index 14.5; target plane z samples native index `14.5 + (z - 7.5) * 9.0/8.64`.

Both passes use 128px inputs, stride64, the existing central96 Hann aggregation, BF16, and a single unrotated view. Key9 resamples CT with a physical pixel-center affine mapping and trilinear interpolation, rounds to uint8 before the same model normalization, then maps probabilities back to the native8.64µm viewer grid with bilinear interpolation. Physical support and crop placement are preserved. The supplied generic `inference.py` has a different documented stride96 central-crop stitching policy; it is not the exact dashboard comparison driver. The exact comparison scripts are `training/expanded9-resunet-20260917/{roi_sampling,infer_1447}.py` and the existing Hann engine dependencies.
