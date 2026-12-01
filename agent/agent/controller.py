"""Select, refine, compare and keep/rollback for up to five corrections."""
import json
from pathlib import Path

if __package__:
    from .action_plan import validate_action_plan
    from .comparison_decision import atomic_json
    from .config import MAX_REFINEMENTS
    from .initial_views import create_baseline_views
else:
    from action_plan import validate_action_plan
    from comparison_decision import atomic_json
    from config import MAX_REFINEMENTS
    from initial_views import create_baseline_views


def summarize_attempt(action_record, selected, comparison):
    """Keep the location and reasoning needed to avoid repeating rejected corrections."""
    return dict(baseline_round=comparison["baseline_round"], candidate_round=comparison["candidate_round"],
                action=action_record["action"], location_zyx=action_record["comparison_center_zyx"],
                coordinates_zyx=action_record.get("points_zyx", action_record.get("point_zyx")),
                intended_correction=selected["reason"], verdict=comparison["verdict"],
                reason=comparison["reason"], decision=comparison["decision"],
                active_baseline_round=comparison["active_baseline_round"])


def run_initial_agent(actions, initial_views, *, max_refinements=MAX_REFINEMENTS):
    """Reuse one reviewer; one additional observation per case and corrections count once."""
    if type(max_refinements) is not int or not 1 <= max_refinements <= MAX_REFINEMENTS:
        raise ValueError(f"max_refinements must be an integer from 1 to {MAX_REFINEMENTS}")
    if actions.reviewer is None:
        raise ValueError("A Qwen reviewer is required")
    round_dir = actions.output_dir / "round_000"
    initial_assessment = round_dir / "assessment.json"
    if initial_assessment.exists():
        raise FileExistsError("The initial agent phase has already been assessed")
    diagnosis_path, observation_calls = None, 0
    scene, phase_dir = initial_views, round_dir
    observations, comparisons, attempt_history = [], [], []
    last_correction = None
    while True:
        decision_dir = phase_dir / "decisions" / f"decision_{len(observations) + 1:03d}"
        decision_dir.mkdir(parents=True, exist_ok=False)
        baseline_path = actions.current_assessment_path or actions.output_dir / f"round_{actions.baseline_round:03d}" / "assessment.json"
        context = dict(refinements_used=actions.modification_count, max_refinements=max_refinements,
                       refinements_remaining=max_refinements - actions.modification_count,
                       baseline_round=actions.baseline_round, attempt_history=attempt_history,
                       observation_policy=actions.observation_policy_state(),
                       original_point_zyx=list(actions.initial_point), spacing_zyx_mm=list(actions.backend.image.GetSpacing()[::-1]),
                       baseline_assessment=json.loads(baseline_path.read_text()) if baseline_path.exists() else None)
        current_mask = actions.backend.mask()
        evaluation = actions.reviewer.assess_initial(scene, decision_dir, observations=observations,
                                                    context=context, current_mask=current_mask)
        panels = scene.get("zoom_panels", []) + scene["input_panels"] + [p for obs in observations for p in obs["panels"]]
        selected = validate_action_plan(evaluation["assessment"]["next_action"], panels=panels,
                                        shape=actions.backend.array.shape, history=context, mask=current_mask)
        name = selected["name"]
        # Preserve each evaluation; new views may revise the assessment without modifying the mask.
        if not initial_assessment.exists():
            with initial_assessment.open("x", encoding="utf-8") as stream:
                stream.write(Path(evaluation["assessment_path"]).read_text())
        actions.record_current_assessment(evaluation["assessment_path"])
        try:
            result = getattr(actions, name)(**selected["arguments"])
            if name not in ("view", "view_bulk", "accept"):
                result["comparison_application"] = actions.apply_pending_comparison()
        except Exception as exc:
            atomic_json(decision_dir / "execution.json", dict(action=selected, status="failed", error=str(exc)))
            raise
        atomic_json(decision_dir / "execution.json", dict(action=selected, status="completed", result=result))
        if name in ("view", "view_bulk"):
            observations.append(result)
            observation_calls += 1
            continue
        if name == "accept":
            termination_reason = "agent_accept"
            break
        last_correction = result
        comparison_path = Path(result["comparison_application"]["comparison_path"])
        comparison = json.loads(comparison_path.read_text())
        comparisons.append(comparison)
        attempt_history.append(summarize_attempt(result, selected, comparison))
        active_assessment=json.loads(Path(actions.baseline_state['assessment_path']).read_text())
        if active_assessment['classification']=='accepted':
            result=actions.accept(reason=active_assessment['reasoning'])
            termination_reason='accepted_candidate' if comparison['decision']=='keep' else 'accepted_reassessed_baseline'
            break
        if actions.modification_count >= max_refinements:
            result = actions.accept(reason=f"Correction limit ({max_refinements}) reached; select the accepted baseline after keep/rollback.")
            termination_reason = "max_refinements"
            break
        phase_dir = comparison_path.parent / "continuation"
        scene = create_baseline_views(actions, phase_dir / "views")
        observations = []
    result["termination_reason"] = termination_reason
    atomic_json(actions.output_dir / "chosen/accept.json", result)
    atomic_json(actions.output_dir / f"round_{actions.baseline_round:03d}" / "accept.json", result)
    summary = dict(status="accepted", termination_reason=termination_reason,
                   initial_assessment_path=str(initial_assessment), final_assessment_path=result.get("assessment_path"),
                   target_diagnosis_path=diagnosis_path, next_action=selected,
                   observation_calls=observation_calls, refinements_used=actions.modification_count,
                   max_refinements=max_refinements, active_baseline_round=actions.baseline_round,
                   comparisons=comparisons, last_correction=last_correction, tool_result=result)
    atomic_json(actions.output_dir / "run_summary.json", summary)
    return summary
