"""Run guided segmentation with up to five model-selected corrections."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

from config import AgentInputs, DEFAULT_MODEL, DEFAULT_SKILL, MODELS


def main():
    parser = argparse.ArgumentParser(description="Lung tumor agent v7 — saved baseline, 200mm + adaptive input")
    parser.add_argument("--ct", type=Path, required=True, help="Raw CT .nii.gz file")
    parser.add_argument("--point", type=int, nargs=3, required=True, metavar=("Z", "Y", "X"),
                        help="Original input-array indices [Z, Y, X]")
    parser.add_argument("--skill", type=Path, default=DEFAULT_SKILL)
    parser.add_argument("--model", choices=MODELS, default=DEFAULT_MODEL)
    parser.add_argument("--output-dir", type=Path, required=True, help="Parent directory for case outputs")
    parser.add_argument("--nninteractive-model", type=Path, required=True,
                        help="Trained nnInteractive model folder")
    parser.add_argument("--nninteractive-device", default="cuda:0")
    parser.add_argument('--initial-mask',type=Path,help='Saved single-original-point baseline; load NN only for correction')
    parser.add_argument("--qwen-model", type=Path, required=True, help="Local Qwen model folder")
    parser.add_argument("--qwen-device", default="cuda:1", help="Device such as cuda:1, or auto/balanced for multiple GPUs")
    args = parser.parse_args()
    if not args.ct.is_file() or not args.ct.name.endswith(".nii.gz"):
        parser.error("--ct must point to an existing .nii.gz file")
    if any(value < 0 for value in args.point):
        parser.error("--point indices must be nonnegative")
    if not args.nninteractive_model.is_dir():
        parser.error("--nninteractive-model must be an existing model folder")
    if not args.qwen_model.is_dir():
        parser.error("--qwen-model must be an existing model folder")
    if not args.skill.is_file():
        parser.error("--skill must point to an existing file")
    if args.output_dir.exists() and not args.output_dir.is_dir():
        parser.error("--output-dir must be a directory path")
    skill_text = args.skill.read_text(encoding="utf-8")
    if not skill_text.strip():
        parser.error("--skill must not be empty")
    identifier = args.ct.name.removesuffix(".nii.gz")
    if not identifier or identifier in (".", ".."):
        parser.error("CT filename must contain a valid case identifier")
    output_dir = args.output_dir.resolve() / identifier
    try:
        output_dir.mkdir(parents=True, exist_ok=False)
    except OSError as exc:
        parser.error(f"Cannot create case output directory: {exc}")
    inputs = AgentInputs(ct=args.ct.resolve(), point=tuple(args.point),
                         identifier=identifier, output_dir=output_dir,
                         nninteractive_model=args.nninteractive_model.resolve(),
                         nninteractive_device=args.nninteractive_device,
                         qwen_model=args.qwen_model.resolve(), qwen_device=args.qwen_device,
                         skill=args.skill.resolve(), model=args.model)
    from nninteractive_api import NNInteractiveAPI

    round_index = 0
    round_dir = output_dir / f"round_{round_index:03d}"
    round_dir.mkdir(exist_ok=False)
    backend = NNInteractiveAPI(inputs.ct, inputs.nninteractive_model, inputs.nninteractive_device)
    from qwen_review import QwenReviewer

    selected_seed = inputs.point
    action = {"round": round_index, "action": "initial_positive_point",
              "original_point_zyx": inputs.point, "point_zyx": selected_seed,
              "reseed_needed": False, "status": "started"}
    action_path = round_dir / "action.json"
    action_path.write_text(json.dumps(action, indent=2) + "\n", encoding="utf-8")
    try:
        if args.initial_mask is not None:
            action.update(action='reuse_saved_baseline',prediction_executed=False,
                          baseline_source=str(args.initial_mask.resolve()))
            mask = backend.initialize_saved_baseline(selected_seed,args.initial_mask)
        else:
            mask = backend.initialize(selected_seed)
            action.update(prediction_executed=True)
        mask_path = backend.save_mask(round_dir / "mask.nii.gz")
        action.update(status="completed", mask_path=str(mask_path))
    except Exception as exc:
        action.update(status="failed", error=str(exc))
        raise
    finally:
        action_path.write_text(json.dumps(action, indent=2) + "\n", encoding="utf-8")
    from agent_action import AgentActions
    from initial_views import create_initial_views
    from questionnaire import get_questionnaire
    from controller import run_initial_agent

    # Keep the supplied localization cue for target identity and comparison views;
    # backend.original_point records the actual single inference prompt separately.
    actions = AgentActions(backend, output_dir, initial_point=inputs.point)
    initial_views = create_initial_views(actions)
    questionnaire_path = round_dir / "questionnaire.json"
    questionnaire_path.write_text(json.dumps(get_questionnaire(), indent=2) + "\n", encoding="utf-8")
    reviewer = QwenReviewer(inputs.qwen_model, inputs.qwen_device, inputs.skill, model=inputs.model)
    actions.reviewer = reviewer
    workflow = run_initial_agent(actions, initial_views)
    active = actions.baseline_state
    selected_mask_path = workflow["tool_result"]["mask_path"] if actions.terminated else (active["mask_path"] if active else mask_path)
    result = {"status": workflow["status"], **asdict(inputs),
                      "round": actions.baseline_round, "round_dir": output_dir / f"round_{actions.baseline_round:03d}",
                      "coordinate_order": "Named z, y, x; internal array order [z, y, x]",
                      "skill_loaded": True, "mask_path": selected_mask_path, "initial_mask_path": mask_path,
                      "shape": list(mask.shape), "voxel_count": int(backend.mask().sum()),
                      "initial_views_metadata": initial_views["metadata_path"],
                      "initial_input_image": initial_views["input_image_path"],
                      "initial_raw_input_image": initial_views.get("raw_input_image_path"),
                      "target_diagnosis_path": workflow["target_diagnosis_path"]}
    result["initial_point_policy"] = "Original point unchanged; no seed review, relocation or CT-only diagnosis"
    result["selected_seed_zyx"] = list(selected_seed)
    result["initial_assessment_path"] = workflow["initial_assessment_path"]
    result["assessment_path"] = workflow.get("final_assessment_path") or (active["assessment_path"] if active else workflow["initial_assessment_path"])
    result["workflow"] = workflow
    result['nninteractive_initialization'] = getattr(backend,'initialization_audit',{})
    result["questionnaire_path"] = str(questionnaire_path)
    serialized = json.dumps(result, default=str, indent=2)
    (round_dir / "initialization.json").write_text(serialized + "\n", encoding="utf-8")
    print(serialized)


if __name__ == "__main__":
    main()
