# Start here

Use this repository's `python -m first_letters_inference infer` command or `Engine` API for Studio, Expanded9 and Youssef. Read README.md for the input and environment contract. This is the accepted optimized implementation; do not invoke the original Hugging Face inference helpers or reconstruct a slower loop.

- Run computation and keep CT, checkpoints, caches and output files on the allocated remote GPU host.
- Acquire the existing Vesuvius GPU lease. The CLI does this automatically. For Python, use `with first_letters_inference.lease.acquire():`. Never preempt or reset another owner's gate.
- Preserve independent overlapping tile predictions, native intensity preprocessing, physical plane selection/order and model computation.
- Studio/Expanded9: stride64, 128 input, center96 output, pixel-centered Hann normalized by weight sum, FP8 activations/residuals at widths 48/96 and BF16 at 192/384/640; fixed native FP8 convolution plans, fused residual epilogues, full-tile FP32 normalization, affine/SiLU lookup, matrix interpolation, fused stem/head, batch32.
- Youssef: 24 native planes, unchanged learned InstanceNorm and the original internal 96x256x256 trilinear computation composed into the native-resolution stem, 64px tiles, stride21, full-tile coverage after 7x7 elliptical closing, FP8-resident encoder and FP16 decoder, batch16, Gaussian probability numerator divided by overlap count.
- Keep compiled full-graph execution and all accepted kernels enabled. Unsupported hardware, wrong weights, incompatible dependencies, compiler errors and OOM are errors to resolve. Never silently fall back to CPU, eager execution, legacy inference, smaller batches or another precision.
- Never count a stride change as a performance improvement. New numerical work requires probability MAE <=0.04 on each checked real case against the pinned recipe, and an improvement against the latest accepted same-stride pipeline.
- Reuse the evidence and rejected-experiment record in README.md. v1.2 hybrid Hann kernels and v1.1 Youssef FP8-resident kernels with the three-launch composed stem are accepted defaults. The previously rejected FP8 and 27-convolution polyphase implementations are different execution paths. Do not revert to them or repeat rejected Winograd, direct upsampled-stem, resizing, shared-context, batch/CUDA-graph, unpadding, depth-packing, grouped-genstats, flat normalization, interpolation-statistics fusion or FP16 pointwise experiments. Fully FP8 Hann had more numerical drift without a speed benefit over the accepted hybrid.
- Install with bootstrap.sh, including nvidia-cudnn-frontend==1.30.0 with --no-deps. Keep its native graph API on CUDA 12.8/cuDNN 9.19; do not install unused CUDA 13 DSL dependencies.
- Run one forward at a time per process. Cached cuDNN handles/workspaces are not designed for concurrent CUDA streams.
- Do not start or resume any ROI inference sweep. A request to optimize or package this engine does not authorize a sweep.
- Do not add credentials, raw CT, result arrays or checkpoint weights to Git. Checkpoints download at immutable HF revisions and must match their pinned SHA256.
- Follow the user's cost limits. Use one decisive real-data comparison for a concrete new risk, not smoke tests or duplicate benchmarking.
