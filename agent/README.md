# Single-model refinement source

See the repository README for preprocessing and the workflow protocol, and
`../docs/agent_execution.md` for runtime preparation and the private input interface.

The `agent/` subdirectory contains controller, views, prompts, validation,
comparison, rollback, reproducibility controls, and the nnInteractive interface.
`transport/` supplies the Qwen-only reviewer transport and isolated worker template.
`prepare_runtime.py` applies the historical worker compatibility hooks.

All observations, including failures that retain the original saved baseline,
belong in the operational segmentation/measurement analysis. Paired model-score
analysis additionally requires both initial and final scores.
