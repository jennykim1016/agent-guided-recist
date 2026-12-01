# Historical agent execution interface

The source contains the exact core controller, views, prompts, and transport logic used for the development rerun. Launch scaffolding contains explicit placeholders for the original research paths. Configure these for an authorized local environment before running.

`agent/prepare_runtime.py` copies the core into an isolated output directory and applies the historical boolean-schema and shape-guidance compatibility hooks to `transport/worker.py`. The generated worker's source hash matched the actual development execution before the documented path redactions.

```bash
python agent/prepare_runtime.py --root /private/new_runtime \
  --runtime-extras /path/to/compatible/extra_python_packages
```

The study directory must provide:

- `input/manifest.json`: `cases`, each with an identifier, `ct_path`, `ct_sha256`, `baseline_path`, `baseline_sha256`, and supplied `point_zyx`.
- `model_status/qwen38.json`: `name=qwen38`, `family=qwen`, local checkpoint `path`, its repository identifier `repo`, and exact `revision`.
- `model_status/qwen38_inventory.json`: checkpoint-relative filenames mapped to SHA-256 hashes.
- The historical launcher's compatibility metadata file `model_status/qwen32_thinking.json`. Its advisor is not instantiated or called by this single-model workflow; do not interpret this legacy filename as a second-model experiment.
- The launcher's coordination locks and runtime inventory. Do not copy private study manifests into Git.

Run `python agent/run_case.py --help` for its explicit path/device arguments. `--initial-mask` in the underlying agent loads the saved baseline; calling the standalone `agent/agent/main.py` directly would bypass the single-model transport hooks and is not the historical workflow.

The worker enforces Linux Landlock read isolation, verifies denied reference/configuration probes, and stops if the expected isolation cannot be established. Configure its placeholder reference-probe paths to real existing files outside its read allowlist. Two CUDA devices and the launcher's resource admission conditions are required. Do not disable these checks and describe the execution as unchanged.

The final worker output includes its prediction SHA-256 and execution/fallback status. Evaluation must run separately after sealing; a fallback remains an observation, with the original baseline used as its final output. Never rerun or exclude a case because its Dice worsened.
