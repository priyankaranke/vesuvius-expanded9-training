# First Letters optimized inference

Run Studio, Expanded9 and Youssef with the accepted independent-tile GPU pipeline.
The repository contains the model definitions, native preprocessing/plane selection,
Triton kernels, native FP8 cuDNN graphs, fused stem/head kernels, checkpoint pins, lease protocol, profiling tool and CLI.
It does not need the original task catalog, source snapshot, dashboard or another code checkout.

**Start here as an agent:** use the command below. Read AGENTS.md. Do not run the
upstream model repository's inference helper: it has different defaults and slower
execution. Compilation, GPU, checkpoint or memory failures must be resolved explicitly;
there is no automatic eager, CPU, smaller-batch or legacy fallback.

## Install on the GPU host

Validated platform: Linux aarch64, NVIDIA GH200, Python 3.14.7, PyTorch
2.11.0+cu128, CUDA 12.8, cuDNN 9.19.0.56, Triton 3.6.0 and NVIDIA cuDNN
Frontend 1.30.0. Dependencies are pinned. The engine checks the GPU and these
runtime versions before allocating models.
Other GPUs need an explicitly authorized measured profile; this package does not claim
a validated speedup on them.

```bash
git clone https://github.com/priyankaranke/first-letters-inference-optimized.git
cd first-letters-inference-optimized
./bootstrap.sh /path/to/python3.14
.venv/bin/hf auth login
.venv/bin/python -m first_letters_inference prepare --model all
```

Bootstrap installs the pinned environment, including the cuDNN Frontend wheel with
`--no-deps`. Only its native graph API is used; its CUTLASS DSL/CUDA 13 dependencies
are not used or installed. Use bootstrap, not a bare editable pip install.

Prepare downloads about 2.1 GB of weights
to the normal Hugging Face cache. Studio and Expanded9 require existing access to
Priyank's private HF models. No credential belongs in this repository. If checkpoints
already exist on the host, skip prepare and supply `--checkpoint`; every supplied
file is checked against its SHA256. No CT or weights are stored in Git.

For a local fine-tune of the same architecture, supply both `--checkpoint` and
`--checkpoint-sha256` with the hash recorded when exporting the final training
checkpoint. The Engine API accepts the same hash as `checkpoint_sha256=`.
Omitting the hash preserves the original immutable base-model pin. A missing or
mismatched hash, incompatible state dictionary, or unsupported runtime is an error;
the model architecture, precision, tiling, and compiled kernels stay unchanged.

On the original host, the already installed
`/home/ubuntu/PHerc0846A-spiral/env/fit/bin/python` plus Python dependencies in
`/home/ubuntu/PHerc0175A-fullheight-20260927/runtime/ensemble-ink` provide the validated
environment together with
`/home/ubuntu/PHerc0175A-fullheight-20260927/runtime/cudnn-frontend`. Add both
dependency directories and this checkout to PYTHONPATH to reuse it without another
environment download. These paths are conveniences, not package dependencies.

## Run inference

```bash
.venv/bin/python -m first_letters_inference infer \
  --model studio --input /remote/surface/ct17.npy --layout rendered17 \
  --normal-sign 1 --mask /remote/surface/mask.png \
  --output /remote/results/studio.npy

.venv/bin/python -m first_letters_inference infer \
  --model expanded9 --input /remote/surface/ct17.npy --layout rendered17 \
  --normal-sign 1 --mask /remote/surface/mask.png \
  --output /remote/results/expanded9.npy

.venv/bin/python -m first_letters_inference infer \
  --model youssef --input /remote/surface/ct24.npy --layout native24 \
  --normal-sign 1 --output /remote/results/youssef.npy \
  --coverage-output /remote/results/youssef-coverage.npy
```

Use the **verified physical normal sign** for your surface; 1 above is an example,
not an orientation guess. `--normal-sign` is mandatory. Choose new output paths.
The CLI prints runtime, tile count, timings and input order to stdout and writes
float32 [H,W] probabilities. Youssef coverage can be saved separately because only
fully supported tiles are predicted.

The CLI takes the shared GPU lease automatically using
`~/.cache/vesuvius-gpu/exclusive.lock` and `donor-priority.json`.
An active lock or reserved gate stops execution. It never kills another workload,
clears an owner's gate, queues a ROI sweep or grants itself resource authorization.
`VESUVIUS_GPU_LEASE_DIR` may select the agreed lease directory on another host.
When run inside the existing lease wrapper, its ownership token is reused.

For a long-lived worker, reuse one Engine across surfaces to amortize compilation.
Run forwards serially on the current CUDA stream: cached cuDNN plans and workspaces
are shared within the process; concurrent streams or threads are not supported.

```python
import numpy as np
from first_letters_inference.lease import acquire
from first_letters_inference.input import orient_stack
from first_letters_inference.engine import Engine

with acquire():
    engine = Engine("studio", "/remote/checkpoints/studio.safetensors")
    raw = np.load("/remote/surface/ct17.npy", mmap_mode="r")
    volume = orient_stack(raw, "studio", "rendered17", normal_sign=-1)
    mask = np.load("/remote/surface/support.npy") > 0
    probability, coverage, statistics = engine.predict(volume, mask)
    np.save("/remote/results/studio.npy", probability)
```

## Exact input and prediction contract

Input is **surface-rendered uint8 [D,H,W]** at its native physical mapping and pitch,
approximately 8–9 micrometers for these models. It is not a raw 3D scan or normalized
float image. There is no XY resampling, percentile normalization, TTA or thresholding.
Preserve the renderer's UV/physical coordinate mapping, plane offsets, center plane
and verified depth order. This package performs inference only; it does not alter
flattening iterations or the upstream rendering contract.

| Model | Plane selection and order | Independent tile recipe |
|---|---|---|
| Studio / Expanded9 | `model16`: exactly 16 planes, reverse those if sign=-1. `rendered17`: reverse the full 17-plane stack if needed, then take [:16]. | Clamp200 × float32(1/255); FP8 at widths 48/96 and BF16 at 192/384/640; FP8 convolutions; 128px input with per-crop reflection, center96 output; stride64; pixel-centered Hann96; probability numerator / weight sum; batch32. |
| Youssef | `native24`: exactly 24 planes, reverse if needed. `rendered32`: select [3:27] first, then reverse the selected 24. | Clamp200 × float32(1/255); learned per-tile InstanceNorm; original internal trilinear 96×256×256 computed by a fused native-resolution stem; FP8 encoder / FP16 decoder; 64px tiles; stride21; batch16. |

Studio/Expanded9 require an explicit 2D surface support mask. Youssef derives its
coverage by depth maximum >0 and 7×7 elliptical closing, keeps only fully supported
64×64 tiles, and divides its Gaussian-weighted probability sum by **overlap count**,
not weight sum. Sigmoid precedes float32 conversion in Youssef's pinned recipe.
Support and output canvas must match; preserve the full native canvas at boundaries.

Every overlapping crop has independent normalization, boundary context and model
prediction. Features and predictions are never shared between overlapping tiles.
The last partial batch repeats its last valid input only to keep the fixed batch
shape; duplicate outputs are discarded before blending.

## Accepted implementation (v1.2.0)

- Resident raw uint8 input and coordinates; fused tile gather, clipping, scaling
  and native crop reflection; no per-tile GPU→CPU transfer.
- Studio/Expanded9: 68 native FP8 E4M3 cuDNN convolution graphs with aligned
  channels and FAST_FLOAT_FOR_FP8 Tensor Core compute. Fixed measured execution
  plans replace heuristic selection. Residual additions run inside the convolution
  epilogue; their intermediate activation writes and reads are eliminated.
- Studio/Expanded9: activations and residuals at widths 48/96 stay in FP8 at
  scale 8. Widths 192/384/640 stay in BF16. This hybrid retained the speed of a
  fully FP8-resident network while substantially reducing Studio's numerical drift.
  Padding is initialized and passed as views; it never participates in GroupNorm.
- Full-tile GroupNorm statistics remain FP32. Coalesced reductions feed one
  per-channel affine coefficient calculation per tile. A matrix kernel applies
  those coefficients and a 64 KiB lookup for SiLU/BF16 rounding/scale8/FP8
  conversion. The table covers every BF16 bit pattern and introduces no additional
  SiLU approximation. GroupNorm epsilon is scaled by 64 for scale8 input.
- A custom single-input 3³ Tensor Core stem and a fused final
  normalization/SiLU/channel projection/bias/depth-reduction kernel remove
  inefficient small-channel library convolutions and full 3D head intermediates.
  Decoder projection remains before interpolation. Matrix trilinear interpolation
  and skip concatenation share one pass; the equal-depth stage needs four source
  neighbors instead of eight. An FP8 pointwise up-projection consumes padded
  storage through a view. Deeper up-projections retain BF16.
- Four unused statistic reductions are omitted where the next operation is an
  unnormalized up-projection. No tile context, layer, normalization population,
  physical plane, model stride or prediction is shared or removed.
- Youssef: the stem composes the original 4× trilinear interpolation, 7³
  convolution, folded bias, ReLU and XY max-pooling directly from normalized
  native 24×64×64 tiles. Three boundary-aware Tensor Core launches handle the
  interior, edge strips and corners. Original interpolation clamping and
  convolution/pool padding are retained. The 96×256×256 upsample and 3.22 GB
  pre-pool FP16 activation (batch16) are never materialized.
- Youssef: encoder activations remain FP8 E4M3 at scale 8 between layers.
  Native cuDNN 3³ convolutions fuse descale/bias/residual/ReLU. Custom 1³
  projections perform Tensor Core GEMM and the same epilogues in one launch,
  reading and writing FP8 directly. Depth maximum and conversion to the unchanged
  FP16 decoder are fused. Learned per-tile InstanceNorm is unchanged.
- Fused sigmoid and atomic probability stitching; FP32 accumulation; one final
  map/coverage transfer. Fixed full-graph compilation fails on graph breaks.
- Fixed accepted schedules: native Youssef stem BM64/BK32/4 warps/1 stage;
  FP8 projections BM128/BN128/BK64/4 warps/3 stages. No runtime candidate search.
  These are fused portions of each forward, not a claim that the entire network
  runs in one kernel.
- Inductor lowering registration is explicit for the custom GPU operators.
  This avoids recursive diagnostic formatting of a large shared compiler graph.
  The pinned compiler API calls this registration make_fallback; it dispatches
  the same CUDA kernels inside the compiled full graph and does not provide a
  legacy, eager or CPU model path.

## Measured performance and numerical limits

The packaged v1.2 Engine was compared in one process against immutable v1.0
commit `518a6ee68e7139c7b5679cbba342c54b5fdfe230` and the latest v1.1
commit `7dfee9056cafc3da660be09cd2d5c11bb5a5b097`. Reference engines
were rebuilt from those exact committed sources. All three paths used the same
4096×4096 native region (01-control-w075), 3,515 independent Hann tiles,
batch32 and stride64. Output coverage matched exactly.

| Model | v1.0 seconds | v1.1 seconds | v1.2 seconds | v1.2 vs v1.0 | v1.2 vs v1.1 |
|---|---:|---:|---:|---:|---:|
| Studio | 15.0851 | 9.3697 | 7.2875 | 2.0700× | 1.2857× |
| Expanded9 | 15.0764 | 9.3596 | 7.2848 | 2.0696× | 1.2848× |

The 2× claim is relative to v1.0. This continuation improves the latest v1.1
baseline by another approximately 1.285×. Neither ratio includes a stride gain.

| Final map vs v1.0 | Probability MAE | Maximum pixel error | Positive-pixel MAE |
|---|---:|---:|---:|
| Studio | 0.00310550 | 0.410108 | 0.053263 |
| Expanded9 | 0.00411484 | 0.553816 | 0.063482 |

Map MAE and maximum error use the 13,830,216 supported pixels; positive-pixel
MAE restricts that set to baseline probability >0.2. Against v1.1, map MAEs were
0.00301922 and 0.00460612.
The bound is a per-case mean, not a per-pixel or positive-pixel guarantee.
The larger local errors above are an explicit numerical tradeoff.

The packaged engine also ran 64 real tiles per model, 16 from each retained case,
against the pinned original model implementation:

| Model | v1.2 forward ms / 64 tiles | Maximum per-case MAE | Maximum pixel error |
|---|---:|---:|---:|
| Studio | 132.104 | 0.006889867 | 0.305609 |
| Expanded9 | 133.377 | 0.006077919 | 0.248648 |

Retained cases, in order: 01-control-w075, 05-fine-field-w076,
original-fullheight-w076 and 03-normal-emphasis-w077.
Studio's per-case MAEs were 0.000006370, 0.000001000, 0.002201218, 0.006889867;
Expanded9's were 0.005059092, 0.000002448, 0.005091334, 0.006077919.
All checked cases returned finite probabilities and MAE <=0.04.

Youssef's implementation is unchanged from v1.1 and was not rerun in this
Hann-specific continuation. Its retained same-stride 4096² comparison used
30,398 tiles, batch16 and stride21: 139.5155 → 61.8783 seconds (2.2547×),
map MAE 0.00965530, maximum error 0.122336 and positive-pixel MAE 0.012619.
Its 64-tile forward was 128.735 ms; maximum checked per-case MAE was 0.02022697
and maximum pixel error 0.156250. The pinned recipe and accepted kernels remain
the defaults in v1.2.

These measurements establish throughput and probability agreement on the retained
data, not equal model accuracy or generalization to untested surfaces. The engine
refuses non-finite maps and has no smaller-batch, eager, CPU or legacy fallback.

### What the critical-path profile established

Actual native forwards were profiled with shapes, allocation sizes, copy operations
and GPU kernels. The final pipeline sampled batch32 model-forward times of
66.19 ms (Studio)
and 66.04 ms
(Expanded9), down from about 85 ms in v1.1. Resident tile packing remained about
0.0197 ms and fused probability blending about 0.0051–0.0053 ms per batch.
Model computation dominates the critical path.

Native FP8 3D convolutions remain the largest cost. Hann's normalization apply
kernel dropped from roughly 14 ms to 7.4–7.7 ms; FP32 statistics take about 9 ms
and coefficient generation about 0.17 ms per batch. Matrix interpolation and
concatenation take about 1.15 ms versus roughly 5.2 ms previously. Thirty residual
additions execute inside convolution epilogues. Large early-stage intermediate
activations are stored as one-byte FP8; deeper layers retain two-byte BF16.

The final Hann forward profiles recorded no copy/clone/contiguous operations or
GPU↔CPU transfers. Padded residual and up-projection inputs use views. Numerical
conversions occur inside the GPU kernels. Global-memory intermediates were
removed or reduced by the changes above; L2 hit rates and DRAM bytes were not
directly counted.

The full pipeline keeps raw input and coordinates resident and transfers the
final map and coverage once. On this 4096² region, coordinate generation took
about 0.0095 seconds, host contiguity/input H2D about 0.0010 seconds, and final
D2H about 0.0028 seconds. Input was 268,435,456 bytes and the probability output
67,108,864 bytes. Larger native inputs, reversed depth views, cold disk data or
PCIe systems may have different preparation and transfer costs.

These are warm inference-pipeline timings on one GH200. They include coordinate
selection, host contiguity/H2D, evaluation, stitching, finalization and D2H.
Disk opening/materialization before the timed pipeline and first-time compilation
are separate. Compiler caches were warm; OS cache was warm/mixed. No cold-storage
throughput claim is made. Flattening, rendering and uploading are outside these
measurements. A microkernel gain is never presented as a full-pipeline speedup.

## Profile the real critical path

```bash
.venv/bin/python -m first_letters_inference.profile \
  --model studio --input /remote/surface/ct17.npy --layout rendered17 \
  --normal-sign 1 --mask /remote/surface/mask.png \
  --checkpoint /remote/checkpoints/studio.safetensors
```

The tool selects spatially distributed real tiles, reports input/mask preparation,
contiguous materialization and input transfer separately, warms compilation once,
then profiles a real forward with shapes, allocation sizes, copies and GPU kernels.
It writes JSON to stdout; `--trace /remote/profile.json` explicitly opts into a
Chrome trace file. It does not restart or run a ROI sweep.

Profiler observations must be interpreted carefully: CompiledFxGraph range annotations
overlap child kernels and must not be summed as extra GPU work; profiler-end
synchronization is not a model roundtrip. Allocation totals sum calls and differ from
peak live memory. Nsight Compute/Systems was not installed on the measured host;
no L2 hit-rate or DRAM counter measurement is claimed. The profiler, generated-code
inspection and uninstrumented pipeline timing identified and justified the memory
traffic changes above.

## Do not repeat rejected work

Historical rejections remain recorded: shared-context/macro tiling violates
independent predictions; internal resizing and model pruning were withdrawn;
the former FP8 convolution/pointwise rewrites and 27-cuDNN-convolution polyphase
stem lost whole-model time. Batch-size/CUDA-graph searches, the FP16 pointwise
linear rewrite, cached-path cuDNN heuristic toggles, and zero-padding single-input
stems to eight channels did not improve the accepted pipeline.

The v1.1 implementation addresses different execution costs: Youssef's composed
stem uses three fused kernels rather than 27 library convolutions and an output
shuffle; its pointwise encoder keeps FP8 resident rather than converting every
layer to and from FP16. Hann combines aligned native cuDNN FP8 convolutions with
normalization directly into FP8 and uses FAST_FLOAT_FOR_FP8 compute. Do not
substitute the previously rejected implementations for these accepted defaults.

Additional measured rejections in this continuation:

- Direct FP16 convolution/pooling fusion on the already upsampled Youssef input:
  389–642 ms versus a 293 ms baseline per 64 real tiles. Halo gathers and repeated
  work outweighed removing the intermediate.
- Fused F(2,3) Winograd transforms/GEMM/inverse on early Hann convolutions:
  1.04–6.73 seconds versus 274 ms per 64 tiles. Correctness passed, but registers
  and spills dominated; the inspected kernels reached 255 registers and hundreds
  of spills. Compact and bounded-loop schedules were also slower.
- Unaligned FP8 channels with full FLOAT convolution compute: 333–335 ms versus
  274 ms. Alignment plus native FAST_FLOAT_FOR_FP8 is essential.
- Fully unrolled composed-stem loops: 212–234 ms. Bounded loops reduced register
  pressure and reached 193 ms before the FP8 encoder was added; the selected
  interior/strip/corner kernels had 160/132/71 registers and zero reported spills.
- Larger FP8 pointwise tiles: 137–145 ms versus 129 ms for the selected 128×128 tile.

The v1.2 continuation also measured and rejected:

- Removing 48/96-channel padding even with FAST_FLOAT_FOR_FP8: 225–228 ms
  per 64 Studio tiles versus about 170 ms for v1.1.
- Packing early 3D layers into depth-neighbor 2D convolutions: 163–166 ms
  versus 162 ms for the contemporary LUT path; the extra copies consumed the gain.
- Grouping independent tiles as convolution channels for fused statistics:
  approximately 7.0 ms for the measured convolution versus 2.25 ms; native
  FAST_FLOAT_FOR_FP8 genstats fusion was unsupported.
- Flattened affine/LUT normalization: 162–164 ms versus about 140 ms for
  matrix addressing. Removing arithmetic did not compensate for the poorer layout.
- Combining interpolation and statistics in one kernel: 146–149 ms versus
  about 144 ms before the later residual/representation improvements.
- FP8 only between paired convolutions: 141–143 ms; it saved little time.
  Fully FP8-resident layers with the final kernels reached about 133 ms, but the
  accepted hybrid had the same speed and reduced Studio's worst checked case MAE
  from 0.0289 to 0.0069. The fully FP8 Hann route is not the default.
- A BF16-resident fused-residual path reached about 139–140 ms. It passed accuracy
  but missed the requested 2× target. The accepted hybrid removes additional
  early-stage activation traffic.
- Isolated native-plan winners were checked in whole forwards. The 192-channel
  3³ convolution retained kernel configuration 23 after configuration 21 lost
  full-forward time. Do not replace the checked-in plan table with microbenchmark
  winners or a fresh runtime autotuner.

These candidate timings describe the hypothesis being compared at that point;
only the packaged full-map table above is the final pipeline speedup claim.

Keep the accepted changes together and compare complete same-stride model and
pipeline time for any genuinely new hypothesis. The numerical approximation is
intentional and must remain inside the documented real-case probability bound.

See THIRD_PARTY_NOTICES.md for upstream source attribution. The immutable model
repository revisions and checkpoint checksums live in
`first_letters_inference/weights.py`.
