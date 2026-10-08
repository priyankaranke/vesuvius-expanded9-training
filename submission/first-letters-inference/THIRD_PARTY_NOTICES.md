# Source attribution

The Studio and Expanded9 DeepResidualUNet definition comes from Priyank Aranke's private model repositories at the immutable revisions in `first_letters_inference/weights.py`. This private distribution does not assign a new license to those sources or their checkpoints.

The Youssef InkDetector definition and Gaussian/coverage recipe come from YoussefMoNader/ink-8um-v8in at revision d89166b41a3f5fad7749b3d7c0fdd1bd3695d844. Its model card identifies code and weights as MIT and attributes the ResNet3D backbone to kenshohara/3D-ResNets-PyTorch (Kensho Hara et al., MIT). The vendored inference recipe contains only the Gaussian and coverage helpers; the slower original prediction loop is excluded.

PyTorch, Triton, NumPy, OpenCV, safetensors, huggingface_hub and Pillow retain their upstream licenses. No training data, raw CT, labels or checkpoint weights are redistributed in Git. Checkpoint downloads require the owner's existing access and remain subject to their upstream terms.
