# Recorded execution environments

These are provenance records, not interchangeable installation recipes. Obtain upstream code and weights separately. The repackaged source has not been rerun on GPUs.

| Component | Torch | CUDA | cuDNN | NumPy | MONAI | Additional settings |
|---|---|---|---|---|---|---|
| SAM-Med3D / VISTA3D | 2.9.1+cu128 | 12.8 | 91002 | 1.26.4 | 1.5.1 | NumPy/Torch seed 0; wrapper TF32 off |
| SegVol, both conditions | 2.9.1+cu128 | 12.8 | 91002 | 1.26.4 | 1.2.0 | Transformers 4.36.2; per-case deterministic policy |
| nnInteractive | 2.14.1 | 13.0 | 92400 | 2.2.6 | 1.5.1 | nnInteractive package 2.6.0; v1.0 checkpoint |

Benchmark GPU: NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition; driver 580.173.02. Nibabel 5.4.2 and SimpleITK 2.5.3 were recorded across the three benchmark environments.

The agent used a separate historical runtime. It requires a Transformers build supporting the checkpoint architecture, Torch, NumPy, SimpleITK, SciPy, Pillow, jsonschema, pydantic, lm-format-enforcer, and the compatible nnInteractive implementation. Its model and processor must be loaded from the exact local checkpoint/revision. The experiment alias is not sufficient to select a checkpoint. Do not install the SegVol Transformers pin into the agent runtime and assume equivalence.
