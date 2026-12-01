"""Apply a validated comparison while retaining rejected candidate artifacts."""
from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile

import numpy as np

if __package__:
    from .comparison_views import _load_mask, comparison_panels
    from .questionnaire import validate_assessment
    from .qwen_review import validate_comparison
    from .session_state import file_sha256
else:
    from comparison_views import _load_mask, comparison_panels
    from questionnaire import validate_assessment
    from qwen_review import validate_comparison
    from session_state import file_sha256


def atomic_json(path, value):
    path = Path(path)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.write("\n")
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def apply_comparison(actions):
    actions._ensure_active()
    pair = actions.pending_comparison
    if pair is None or pair["status"] not in ("comparison_received", "apply_failed", "resolved"):
        raise RuntimeError("A completed comparison is required before keep/rollback")
    folder = actions.output_dir / f"round_{pair['candidate_round']:03d}"
    path = folder / "comparison.json"
    comparison = json.loads(path.read_text())
    if (comparison.get("verdict") not in ("BETTER", "SAME", "WORSE")
            or comparison.get("baseline_round") != pair["baseline_round"]
            or comparison.get("candidate_round") != pair["candidate_round"]):
        raise ValueError("Comparison verdict or round IDs do not match the pending pair")
    decision = "keep" if comparison["verdict"] == "BETTER" else "rollback"
    baseline_assessment = json.loads(Path(pair["baseline_assessment_path"]).read_text())
    candidate_assessment = json.loads((folder / "assessment.json").read_text())
    baseline_mask = _load_mask(pair["baseline"]["mask_path"], actions.backend.image)
    candidate_mask = _load_mask(pair["candidate_mask_path"], actions.backend.image)
    metadata = json.loads(Path(pair["comparison_images"]["metadata_path"]).read_text())
    if metadata.get("mask_sha256") != dict(baseline=file_sha256(pair["baseline"]["mask_path"]),
                                           candidate=file_sha256(pair["candidate_mask_path"])):
        raise ValueError("Source mask hashes are missing or changed since comparison rendering")
    if metadata["baseline_assessment"] != baseline_assessment:
        raise ValueError("Baseline assessment changed after comparison images were generated")
    validate_assessment({k:v for k,v in baseline_assessment.items() if k!='next_action'})
    validate_comparison(dict(baseline_assessment={k:v for k,v in baseline_assessment.items() if k!='next_action'},candidate_assessment=candidate_assessment,verdict=comparison['verdict']),
        identical=np.array_equal(baseline_mask,candidate_mask),baseline_score=baseline_assessment['score'])
    expected_mask = candidate_mask if decision == "keep" else baseline_mask
    prompts_path = Path(pair["candidate_prompts_path"]) if decision == "keep" else Path(pair["baseline"]["folder"]) / "prompts.json"
    expected_prompts = json.loads(prompts_path.read_text())
    accepted_round = pair["candidate_round"] if decision == "keep" else pair["baseline_round"]

    try:
        if decision == "rollback" and not comparison.get("decision_applied", False):
            restoration = actions.backend.restore(Path(pair["baseline"]["folder"]))
        else:
            restoration = None
        if (not np.array_equal(actions.backend.mask(), expected_mask)
                or actions.backend.prompt_history != expected_prompts):
            raise RuntimeError("Live mask/prompt state differs from the selected result")
        if decision == "keep":
            destination = folder / "accepted_state"
            if not destination.exists():
                with tempfile.TemporaryDirectory(dir=folder) as staging:
                    source = Path(staging) / "state"
                    actions.backend.snapshot(source)
                    source.replace(destination)
            if (not np.array_equal(_load_mask(destination / "mask.nii.gz", actions.backend.image), candidate_mask)
                    or json.loads((destination / "prompts.json").read_text()) != expected_prompts):
                raise RuntimeError("Saved accepted state differs from the candidate")
            snapshot = dict(folder=str(destination), mask_path=str(destination / "mask.nii.gz"),
                            prompts_path=str(destination / "prompts.json"), state_path=str(destination / "state.json"))
            assessment_path = folder / "assessment.json"
        else:
            snapshot = pair["baseline"]
            assessment_path = Path(pair["baseline_assessment_path"])
        baseline = dict(round=accepted_round, mask_path=snapshot["mask_path"], assessment_path=str(assessment_path),
                        snapshot=snapshot, comparison_path=str(path),
                        score=(candidate_assessment if decision=='keep' else baseline_assessment)['score'])
        comparison.update(decision=decision, decision_applied=True, active_baseline_round=accepted_round,
                          baseline_score=baseline_assessment['score'],candidate_score=candidate_assessment['score'],
                          active_score=(candidate_assessment if decision=='keep' else baseline_assessment)['score'])
        comparison.setdefault("applied_at", datetime.now(timezone.utc).isoformat())
        if restoration is not None:
            comparison["restoration"] = restoration
        atomic_json(actions.output_dir / "baseline.json", baseline)
        atomic_json(path, comparison)
        pair.update(status="resolved", decision=decision, decision_applied=True, active_baseline_round=accepted_round)
        if "review" in pair:
            pair["review"].update(comparison)
        pair.pop("error", None)
        atomic_json(folder / "comparison_pair.json", pair)
        (actions.output_dir / "pending_comparison.json").unlink(missing_ok=True)
    except Exception as exc:
        actions._blocked = True
        pair.update(status="apply_failed", error=str(exc))
        actions._save_pending_comparison(folder)
        raise
    actions.baseline_round = accepted_round
    actions.baseline_state = baseline
    actions.record_current_assessment(assessment_path)
    actions.pending_comparison = None
    actions._blocked = False
    return dict(comparison_path=str(path), active_assessment_path=str(assessment_path), **comparison)
