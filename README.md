# Agent-guided segmentation refinement for RECIST assessment

Code accompanying **Evaluation of agent-guided segmentation refinement for tumor measurement and RECIST 1.1 target-lesion response assessment**.

This repository contains research code for five segmentation configurations, agent-guided refinement of saved nnInteractive masks, mask-derived diameter measurement, and RECIST 1.1 target-lesion response classification. The benchmark used 301 TumorMap pulmonary lesion observations. Agent development used 50 selected observations; clinical application used a separate Stanford cohort. Development is not independent validation.

Only code, protocol descriptions, and configuration templates are included. CT/DICOM images, masks, localization coordinates, patient records, per-observation results, clinical reports, model weights, and experiment logs are not distributed.

## Repository layout

| Directory | Contents |
|---|---|
| `benchmark/` | SAM-Med3D, VISTA3D, SegVol, SegVol + text, and nnInteractive preprocessing/inference wrappers |
| `agent/` | Single-model review, corrective prompts, prompt validation, candidate comparison, rollback, and baseline fallback |
| `analysis/` | Physical 2D diameter geometry, target-response classification, and patient-cluster bootstrap |
| `configs/` | Checkpoint and input-schema templates containing no actual observations |
| `docs/` | Environment notes, source provenance, and execution instructions |

## Reproduction status

The preprocessing/inference functions were extracted from the frozen benchmark execution. The agent's 20 Python core modules and six transport/helper modules were compared by SHA-256 with the actual development-rerun source on the research server. Packaging and path configuration are new; they have not been used to repeat GPU inference. See `docs/source_provenance.json` for source hashes and edits.

This is a research source release rather than a containerized one-command installation. Upstream model implementations and checkpoints must be obtained separately. In particular, the benchmark wrappers import the research benchmark's `src.inference` adapters and SegVol submodule; these dependencies are not redistributed here. Their exact source hashes are listed in `docs/benchmark_dependency_hashes.json`. An installation with different adapters is not the same benchmark configuration.

## Common benchmark inputs and coordinate conventions

All five configurations received the same native CT and the same supplied localization point. In the study, this point was the maximum three-dimensional Euclidean distance-transform voxel in the largest reference-mask component, calculated in voxel-index space **without voxel-spacing weights**. The public runner accepts an existing point; it does not read a reference mask to construct prompts.

The reference-derived point supplies localization assistance and is not autonomous lesion detection. Reference masks were used separately for full-volume Dice, lesion-volume grouping, and visualization. They were not supplied as agent observations. Reference-mask crops, additional reference-derived prompts, and Dice-based candidate selection were not used.

Native NIfTI array coordinates are `(i,j,k)`. SimpleITK arrays are `(k,j,i)`; the agent calls these `(z,y,x)`. Index permutation and physical RAS/LPS orientation are different operations. Each resampling/reorientation maps the point through physical coordinates, and each prediction returns to the native CT grid. A resampled integer point can incur quantization error even when its continuous physical round trip is exact.

## Model-specific preprocessing and inference

### SAM-Med3D

- Original `sam_med3d.pth`, `vit_b_ori`, strict checkpoint matching; not the Turbo checkpoint.
- TorchIO resampling from the native NIfTI affine to 1.5-mm isotropic spacing, then RAS canonicalization.
- Transform the common physical point to the resampled grid and round it. A temporary single-voxel localization label defines a point-centered `128 × 128 × 128` CropOrPad region; it contains no reference-mask boundary or extent.
- Normalize the entire crop using the mean and sample standard deviation of crop voxels with HU > 0. No additional HU clipping.
- One positive point and a zero `32³` prior. Trilinear logit upsampling to `128³`; foreground at sigmoid > 0.5.
- Restore the binary crop to the native CT grid with nearest-neighbor interpolation. No added component filtering.

Implementation: `benchmark/sam.py`.

### VISTA3D

- `vista3d_segresnet_d` and `model.pt`, strict checkpoint matching.
- MONAI: `LoadImaged`, `EnsureChannelFirstd`, intensity clipping from HU `[-963.8247715525971, 1053.678477684517]` to `[0,1]`, RAS orientation, 1.5-mm spacing with bilinear interpolation and `align_corners=True`, then float32 conversion.
- Map the native point through the native and transformed affines to continuous model-grid coordinates. The wrapper's predictor uses the reverse point-axis convention; the conversion is explicit in the code.
- Point-conditioned `128³` windows, overlap 0.625, Gaussian blending; no semantic-class or previous-mask prompt.
- Retain the released point-conditioned component operation and `VistaPostTransform`. MONAI `Invertd` restores native labels with nearest-neighbor interpolation. No extra outer autocast or cleanup.

Implementation: `vista()` in `benchmark/reference_adapters.py`.

### SegVol and SegVol + text

- `SegVol_v1.pth`, input region `32 × 256 × 256`, patch size `4 × 16 × 16`, strict learned-parameter matching. A deterministic CLIP `position_ids` buffer is removed only when absent from the current state and after checking its integer sequence.
- Follow the released training path: reverse native spatial array axes from `(i,j,k)` to `(k,j,i)` without adding physical RAS/LPS canonicalization. The checkpoint did not record the original training-volume orientations; array reversal does not establish a common anatomical orientation across source scans.
- Publisher foreground normalization uses voxels above the whole-volume mean to estimate the 0.05th/99.95th percentile clipping bounds, mean, and standard deviation. Apply axis reversal and min–max scaling to `[0,1]`.
- Publisher symmetric padding and image-only foreground cropping; nearest-exact resize to the zoom-out input. No reference-mask crop or added spacing resampling.
- Reverse the point axes with the image and account for padding/crop offsets. Resize each coordinate with `p_continuous = (p_crop + 0.5) * N_small / N_crop - 0.5`, then rasterize with `floor(p_continuous + 0.5)`. The point encoder and binary reflection map receive the same integer coordinate.
- SegVol receives no semantic text. SegVol + text receives **`lung tumor`**, expanded by the text encoder to **`A computerized tomography of a lung tumor.`** Neither receives an external box.
- Run evaluation-mode zoom-out/zoom-in inference; local sliding-window overlap is 0.5. The publisher's internal zoom-in points come from the sparse reflected prompt and boxes from its own predictions. They are not extra reference annotations.
- Foreground is final logits > 0. Reverse crop/padding and the spatial permutation; retain the native affine. No added component cleanup.
- Runtime assertions check the actual model tensor and prompt, integer encoder/raster agreement, physical point and HU agreement, and the exact inverse permutation.

Implementation: `benchmark/segvol.py`. The earlier physically canonicalized SegVol audit path is deliberately not included as the final configuration.

### nnInteractive

- Pretrained v1.0, `fold_0/checkpoint_final.pth`, `use_fold=0`. This identifies the released checkpoint; no TumorMap cross-validation was performed.
- Native SimpleITK `(k,j,i)` CT array, float32 plus a channel dimension. Reverse the common NIfTI point to the matching array order.
- `do_autozoom=True`, `use_torch_compile=False`, four Torch CPU threads.
- Retain the session's internal CUDA autocast, interaction-buffer precision, and constructor-enabled cuDNN benchmarking. Float32 input does not imply all internal operations are float32.
- Save the native-shape target buffer with the original affine. No external spacing resampling, HU windowing, component selection, or mask postprocessing.

Implementation: `nninteractive()` in `benchmark/reference_adapters.py`.

## Seeds and numerical settings

SAM-Med3D, VISTA3D, and nnInteractive used process-level NumPy/Torch seed 0 and `PYTHONHASHSEED=0`, four Torch/OMP/MKL/OpenBLAS threads, and wrapper-level TF32 disabled. Python `random` was not explicitly seeded for these three configurations. They did not use the stricter SegVol deterministic policy; no strict cross-hardware determinism is claimed.

Each SegVol observation uses the unsigned big-endian integer in the first four bytes of `SHA256("SegVol_locked_v1|" + observation_identifier)`, modulo `2**31`. Immediately before inference it resets Python, NumPy, Torch, and all CUDA seeds. The identifier and seed must remain stable between runs. Processing order and resume order do not select a different seed.

SegVol additionally uses `CUBLAS_WORKSPACE_CONFIG=:4096:8`, deterministic algorithms with `warn_only=False`, cuDNN deterministic mode, cuDNN benchmark disabled, TF32 disabled, and evaluation mode. Internal zoom-in sampling consumes random numbers. The study repeated five diagnostic observations in reverse order in fresh processes on the same recorded GPU; this was a limited same-environment check, not proof across all hardware.

Agent refinement uses seed 42, greedy generation, deterministic algorithms, cuDNN benchmark disabled, and TF32 disabled. These settings do not retrospectively change baseline-generation settings. Sampling seed 20261113 and bootstrap seed 20261120 serve separate purposes.

Recorded software and environment distinctions are in `docs/environments.md`.

## Running the benchmark

1. Obtain authorized CTs, the already supplied localization points, upstream model sources, and checkpoints. Keep them outside the repository.
2. Create a private CSV with `identifier,ct_path,point_i,point_j,point_k`. Use the same point and native CT for every configuration. Do not add reference-mask fields.
3. Fill a local checkpoint JSON using `configs/checkpoints.example.json`. Supply a local JSON mapping upstream dependency paths to their SHA-256 hashes; use the recorded dependency hashes to check compatibility.
4. Prepare a new output directory:

```bash
python benchmark/prepare.py --cases /private/cases.csv \
  --checkpoints /private/checkpoints.json \
  --dependencies /private/dependency_hashes.json --output work/benchmark
```

Run each model in its appropriate environment, with the research dependency checkout available:

```bash
export SEGMENTATION_BENCHMARK_ROOT=/path/to/segmentation-FM-benchmark
export CUDA_VISIBLE_DEVICES=0 PYTHONHASHSEED=0
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
python benchmark/infer.py sam --root work/benchmark
python benchmark/infer.py vista --root work/benchmark
python benchmark/infer.py nninteractive --root work/benchmark
CUBLAS_WORKSPACE_CONFIG=:4096:8 python benchmark/segvol.py segvol --root work/benchmark
CUBLAS_WORKSPACE_CONFIG=:4096:8 python benchmark/segvol.py segvol_text --root work/benchmark
```

These are model-specific environment commands, not five commands to run in one interchangeable environment. Predictions are sealed before separate reference-based evaluation. GPU inference has not been rerun from this repackaged checkout.

## Agent-guided review and refinement

`agent/agent/skill.md`, `qwen_review.py`, `questionnaire.py`, and the transport modules contain the actual prompt construction and response schemas. The research runtime uses the experiment alias `qwen38`; the model class is read from the supplied checkpoint configuration. Obtain the exact checkpoint and revision separately rather than inferring the checkpoint identity from an alias.

The agent starts from the **saved nnInteractive baseline mask**, not a newly generated baseline. It receives sagittal, coronal, and axial overlays with 200-mm context and adaptive views encompassing the prediction plus a 10-mm margin. One optional request for additional CT views is allowed. It assigns a 0–4 self-assessment and classifies the mask as undersegmented, oversegmented, mixed, or accepted.

Undersegmentation permits a positive point/scribble; oversegmentation permits a negative point/scribble; mixed errors permit all four. Negative prompt voxels must be inside the current mask and positive prompt voxels outside it. Geometry, field of view, slice, polarity, and duplicate actions are checked before execution. At most three semantic proposals are attempted at a decision step. Invalid proposals do not consume an executed correction.

After nnInteractive generates a candidate, Qwen compares matched baseline/candidate views. BETTER retains the candidate; SAME/WORSE restores both the mask and the interaction state. Up to five corrections may be executed, including rolled-back candidates. Worker failures retain the original baseline as the final mask and remain in the operational analysis. Reference masks and Dice do not enter agent review.

The historical two-GPU launcher is retained in `agent/run_case.py`; `agent/prepare_runtime.py` assembles its runtime. It requires Linux Landlock ABI >= 3, compatible GPU resources, local checkpoint metadata, and private input manifests. Server paths in launch/isolation scaffolding are replaced with placeholders. See `docs/agent_execution.md`; this launcher has not been certified on an arbitrary workstation.

The separate Figure 1H single-slice direct-outline prompt, generation settings,
and JSON-coordinate display procedure are documented in
[`docs/direct_outline.md`](docs/direct_outline.md). This illustration is separate
from the agent workflow and cohort analyses.

## Dice, diameter, and response analysis

- Segmentation uses full-volume binary three-dimensional Dice on the native grid. Reference-volume bins are `<0.1`, `0.1–0.5`, `0.5–1`, `1–2`, `2–5`, `5–10`, `10–50`, and `≥50 mL`.
- Clinical axes are calculated from the **2D binary mask on the report-specified axial slice**, using the 0.5-level contours and physical in-plane spacing. The long axis joins the farthest boundary pair across all components. The short axis is the longest contiguous within-mask chord perpendicular to that axis. Components are not restricted to the seed-connected component; separated foreground can inflate the long axis. An empty report-slice mask yields zero diameters and does not independently establish disappearance.
- Nodal targets use short axes and other targets long axes for target-diameter sums. Classification evaluates target-lesion response only, excluding non-target disease and new lesions.
- Partial response requires a ≥30% decrease from baseline. Progressive disease requires both a ≥20% and ≥5-mm increase from the prior nadir. Complete response requires disappearance of non-nodal targets and nodal short axes <10 mm; remaining evaluable visits are stable disease.
- All current targets must be measured. Missing visits are not imputed and do not invalidate later complete visits; the nadir uses previously observed complete sums, including baseline. Baseline visits do not enter response-agreement denominators. Baseline-only patients can still contribute to diameter-error analysis.
- Report-documented disappearances are assigned 0 mm in both model measurement histories. This supplies report information and does not test independent disappearance detection. `analysis/response_core.py` also retains the separate no-zero option.
- Confidence intervals use 50,000 patient-cluster percentile bootstrap resamples, seed 20261120. Each draw samples patients with replacement and includes all their paired observations, including repeated copies. The statistic is observation-weighted, not an equally weighted mean of patient means. Calculate changes before rounding. Self-assessment associations use Spearman correlations on the original unjittered scores.

Run the dataset-free checks with:

```bash
python -m pip install -r requirements-analysis.txt
python -m unittest discover -s tests -v
```

## Dependencies and licensing

Third-party code and weights retain their respective authors' licenses and access conditions. No right to redistribute them is implied by this repository. A license for the authors' code has not yet been selected; public visibility alone is not a grant of an open-source license.
