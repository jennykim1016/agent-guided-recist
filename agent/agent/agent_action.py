"""Agent observations, correction actions and per-round outputs."""
from datetime import datetime, timezone
import json
from numbers import Integral
from pathlib import Path
import shutil
from typing import Literal

import numpy as np

if __package__:
    from .anatomy import decorate_views
    from .config import MAX_REFINEMENTS
    from .action_plan import CORRECTIONS, reject_repeated_point, prompt_coordinates, prompt_voxels, validate_prompt_region
    from .rendering import CT_WINDOW, save_views
    from .view_geometry import bbox_edges, slice_geometry, slice_indices
    from .observation_policy import check_request, minimum_fov
else:
    from anatomy import decorate_views
    from config import MAX_REFINEMENTS
    from action_plan import CORRECTIONS, reject_repeated_point, prompt_coordinates, prompt_voxels, validate_prompt_region
    from rendering import CT_WINDOW, save_views
    from view_geometry import bbox_edges, slice_geometry, slice_indices
    from observation_policy import check_request, minimum_fov

Axis = Literal[0, 1, 2]
Point = tuple[int, int, int]  # Original input-array indices [z, y, x].
ViewPoint = tuple[int, int]  # Original horizontal/vertical tick values, NOT image pixels.
FOV = float | Literal["adaptive"]


def scribble_reference_vertex(points_zyx, spacing_zyx) -> dict:
    """Choose an original vertex nearest half the physical polyline length.

    Ties select the first vertex in drawing order; no new coordinate is invented.
    """
    points = np.asarray(points_zyx)
    spacing = np.asarray(spacing_zyx, dtype=float)
    if (points.ndim != 2 or points.shape[1] != 3 or len(points) < 2
            or points.dtype.kind not in "iu" or (points < 0).any()):
        raise ValueError("Expected at least two nonnegative integer [z, y, x] vertices")
    if spacing.shape != (3,) or not np.isfinite(spacing).all() or (spacing <= 0).any():
        raise ValueError("Expected three positive finite spacings in [z, y, x] order")
    lengths = np.linalg.norm(np.diff(points.astype(float), axis=0) * spacing, axis=1)
    cumulative = np.r_[0.0, np.cumsum(lengths)]
    if cumulative[-1] == 0:
        raise ValueError("Scribble must contain at least two distinct vertices")
    index = int(np.argmin(np.abs(cumulative - cumulative[-1] / 2)))
    return dict(vertex_index=index, point_zyx=points[index].tolist(),
                arc_position_mm=float(cumulative[index]), total_length_mm=float(cumulative[-1]))


class AgentActions:
    def __init__(self, backend, output_dir: Path, initial_point: Point | None = None, *, reviewer=None):
        self.backend = backend
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._views = {}
        self._blocked = False
        self.initial_point = initial_point if initial_point is not None else getattr(backend, "original_point", None)
        self._observation_count = 0
        budget_path = self.output_dir / 'extra_observation.json'
        budget = json.loads(budget_path.read_text()) if budget_path.exists() else {}
        self._extra_observations_used = budget.get('used', 0)
        self._zoom_spec = budget.get('spec')
        self.terminated = (self.output_dir / "chosen" / "accept.json").exists()
        baseline_path = self.output_dir / "baseline.json"
        self.baseline_state = json.loads(baseline_path.read_text()) if baseline_path.exists() else None
        self.baseline_round = self.baseline_state["round"] if self.baseline_state else 0
        self.reviewer = reviewer
        current_path=self.output_dir/'current_assessment.json'
        current=json.loads(current_path.read_text()) if current_path.exists() else {}
        self.current_assessment_path=Path(current['assessment_path']) if current.get('assessment_path') else None
        pending_path = self.output_dir / "pending_comparison.json"
        self.pending_comparison = json.loads(pending_path.read_text()) if pending_path.exists() else None
        records = [json.loads(p.read_text()) for p in self.output_dir.glob("round_*/action.json")]
        self.modification_count = sum(r.get("action") in CORRECTIONS and
                                      (r.get("prediction_started", False) or r.get("prediction_completed", False))
                                      for r in records)


    def record_current_assessment(self, path):
        if __package__:
            from .questionnaire import validate_assessment
        else:
            from questionnaire import validate_assessment
        path=Path(path);value=json.loads(path.read_text())
        assessment=validate_assessment({k:v for k,v in value.items() if k!='next_action'})
        self.current_assessment_path=path
        state=dict(round=self.baseline_round,assessment_path=str(path),**assessment)
        (self.output_dir/'current_assessment.json').write_text(json.dumps(state,indent=2)+'\n')
        if self.baseline_state is not None:
            self.baseline_state.update(assessment_path=str(path),score=assessment['score'])
            (self.output_dir/'baseline.json').write_text(json.dumps(self.baseline_state,indent=2)+'\n')
        return assessment

    def _ensure_active(self):
        if self.terminated or (self.output_dir / "chosen" / "accept.json").exists():
            raise RuntimeError("This run has already been accepted and terminated")

    def _record_tool_result(self, name, result):
        if self.reviewer is not None:
            self.reviewer.record_tool_result(name, result, self.output_dir / "conversation.json")

    def register_view(self, view_id: str, *, axis: Axis, index: int,
                      horizontal_axis: Axis, vertical_axis: Axis,
                      horizontal_limits: tuple[float, float] | None = None,
                      vertical_limits: tuple[float, float] | None = None):
        """Renderer-only registration of the actual axes shown by a view's tick labels."""
        self._ensure_active()
        values = (axis, horizontal_axis, vertical_axis, index)
        if any(isinstance(v, bool) or not isinstance(v, Integral) for v in values):
            raise ValueError("View axes and slice index must be integers")
        if sorted((axis, horizontal_axis, vertical_axis)) != [0, 1, 2]:
            raise ValueError("Fixed, horizontal and vertical axes must be distinct")
        if not 0 <= index < self.backend.array.shape[axis]:
            raise ValueError("Slice index is outside the CT")
        if not view_id or view_id in self._views:
            raise ValueError("View ID must be nonempty and unique")
        for limits in (horizontal_limits, vertical_limits):
            if limits is not None and (len(limits) != 2 or not np.isfinite(limits).all() or limits[0] == limits[1]):
                raise ValueError("View limits must contain two distinct finite indices")
        self._views[view_id] = dict(axis=int(axis), index=int(index),
                                   horizontal_axis=int(horizontal_axis), vertical_axis=int(vertical_axis),
                                   window=CT_WINDOW, horizontal_limits=horizontal_limits,
                                   vertical_limits=vertical_limits)
        decorate_views([self._views[view_id]], self.backend.image, original_point=self.initial_point,
                       current_seed=getattr(self.backend, "original_point", self.initial_point), step=self.baseline_round, prompt_history=getattr(self.backend, "prompt_history", ()))

    def view(self, *, axis: Axis, center: Point | None = None,
             fov_mm: FOV = 200,
             overlay: bool = True) -> dict:
        """Return one slice and its view_id/axis metadata. Center defaults to the original point."""
        center = self._view_center(axis, center)
        return self._observe(axis, center, [center[axis]], fov_mm, overlay, "view")

    def view_bulk(self, *, axis: Axis, slice_range: tuple[int, int],
                  center: Point | None = None, fov_mm: FOV = 200,
                  overlay: bool = True) -> dict:
        """Show the required inclusive range, sampling at most 12 unique slices."""
        center = self._view_center(axis, center)
        mask = self.backend.mask()
        indices = slice_indices(slice_range, self.backend.array.shape[axis])
        return self._observe(axis, center, indices, fov_mm, overlay, "view_bulk", mask=mask)

    def view_comparison(self, *, axis: Axis, center: Point | None = None,
                        fov_mm: FOV = 200, overlay: bool = True) -> dict:
        """Inspect a saved pending pair at one matched slice, without inference."""
        center = self._view_center(axis, center)
        return self._observe_comparison(axis, center, [center[axis]], fov_mm, overlay, "view_comparison")

    def view_bulk_comparison(self, *, axis: Axis, slice_range: tuple[int, int],
                             center: Point | None = None, fov_mm: FOV = 200,
                             overlay: bool = True) -> dict:
        """Inspect up to 12 matched baseline/candidate slice pairs over a required range."""
        center = self._view_center(axis, center)
        indices = slice_indices(slice_range, self.backend.array.shape[axis])
        return self._observe_comparison(axis, center, indices, fov_mm, overlay, "view_bulk_comparison")

    @property
    def extra_observations_remaining(self):
        return max(0, 1-self._extra_observations_used)

    def observation_policy_state(self):
        spacing=self.backend.image.GetSpacing()[::-1]
        mask=self.backend.mask()
        return dict(used=self._extra_observations_used, remaining=self.extra_observations_remaining,
                    minimum_fov_at_original_center_mm={str(axis):minimum_fov(axis,self.initial_point,spacing,mask) for axis in range(3)},
                    rule='One extra view/view_bulk per case, FOV >= existing adaptive (full mask bounds + 10mm margin)')

    def validate_extra_observation(self, axis, center=None, fov_mm=200, *, comparison=False):
        if self.extra_observations_remaining <= 0:
            raise ValueError('The one additional observation is already used')
        center=self._view_center(axis,center)
        mask=self.backend.mask()
        if comparison:
            if self.pending_comparison is None:raise RuntimeError('No comparison pending')
            if __package__:
                from .comparison_views import _load_mask
            else:
                from comparison_views import _load_mask
            pair=self.pending_comparison
            mask=_load_mask(pair['baseline']['mask_path'],self.backend.image) | _load_mask(pair['candidate_mask_path'],self.backend.image)
        return check_request(axis,center,self.backend.image.GetSpacing()[::-1],mask,fov_mm,self._extra_observations_used)

    def _remember_extra(self, axis, center, indices, fov_mm):
        self._extra_observations_used += 1
        self._zoom_spec=dict(axis=int(axis),center=list(center),indices=list(indices),fov_mm=float(fov_mm))
        (self.output_dir/'extra_observation.json').write_text(json.dumps(dict(used=self._extra_observations_used,spec=self._zoom_spec),indent=2)+'\n')

    def refresh_zoom(self):
        if self._zoom_spec is None:return None
        spec=self._zoom_spec
        fov=max(spec['fov_mm'],minimum_fov(spec['axis'],spec['center'],self.backend.image.GetSpacing()[::-1],self.backend.mask()))
        return self._observe(spec['axis'],spec['center'],spec['indices'],fov,True,'cached_zoom',policy_exempt=True)

    def refresh_comparison_zoom(self):
        if self._zoom_spec is None:return None
        if __package__:
            from .comparison_views import create_comparison_observation, _load_mask
        else:
            from comparison_views import create_comparison_observation, _load_mask
        spec=self._zoom_spec;pair=self.pending_comparison
        union=_load_mask(pair['baseline']['mask_path'],self.backend.image)|_load_mask(pair['candidate_mask_path'],self.backend.image)
        fov=max(spec['fov_mm'],minimum_fov(spec['axis'],spec['center'],self.backend.image.GetSpacing()[::-1],union))
        return create_comparison_observation(self,spec['axis'],spec['center'],spec['indices'],fov,True,'cached_zoom_comparison',reused_zoom=True)

    def _observe_comparison(self, axis, center, indices, fov_mm, overlay, method):
        if __package__:
            from .comparison_views import create_comparison_observation
        else:
            from comparison_views import create_comparison_observation
        self.validate_extra_observation(axis,center,fov_mm,comparison=True)
        if fov_mm == 'adaptive':
            fov_mm=self.validate_extra_observation(axis,center,fov_mm,comparison=True)
        result = create_comparison_observation(self, axis, center, indices, fov_mm, overlay, method)
        self._remember_extra(axis,center,indices,result['fov_mm'])
        self._record_tool_result(method, result)
        return result

    def _view_center(self, axis, center):
        self._ensure_active()
        if isinstance(axis, bool) or not isinstance(axis, Integral) or axis not in (0, 1, 2):
            raise ValueError("axis must be 0, 1 or 2")
        center = self.initial_point if center is None else center
        if center is None:
            raise ValueError("Provide center or initialize the backend with the original point")
        if (len(center) != 3 or any(isinstance(v, bool) or not isinstance(v, Integral) for v in center)
                or any(v < 0 or v >= s for v, s in zip(center, self.backend.array.shape))):
            raise ValueError("center must contain three in-bounds integer [z, y, x] indices")
        return tuple(int(v) for v in center)

    def _observe(self, axis, center, indices, fov_mm, overlay, method, mask=None, *, policy_exempt=False):
        if overlay is not True:
            raise ValueError("v5 observations require the current mask overlay")
        if mask is None:
            mask = self.backend.mask()
        spacing = np.asarray(self.backend.image.GetSpacing()[::-1])
        if not policy_exempt:
            check_request(axis,center,spacing,mask,fov_mm,self._extra_observations_used)
        if fov_mm == 'adaptive':
            fov_mm=minimum_fov(axis,center,spacing,mask)
        geometry = slice_geometry(axis, indices[0], center, spacing, fov_mm, bbox_edges(mask))
        round_index = self.pending_comparison["candidate_round"] if self.pending_comparison else self.baseline_round
        folder = self.output_dir / f"round_{round_index:03d}" / "views"
        folder.mkdir(parents=True, exist_ok=True)
        while True:
            self._observation_count += 1
            observation_id = f"observation_{self._observation_count:04d}"
            if not (folder / f"{observation_id}.json").exists() and not (folder / f"{observation_id}.png").exists():
                break
        panels = []
        for i, index in enumerate(indices):
            view_id = f"r{round_index:03d}_{observation_id}_p{i + 1:02d}"
            self.register_view(view_id, axis=axis, index=index, horizontal_axis=geometry["horizontal_axis"],
                               vertical_axis=geometry["vertical_axis"], horizontal_limits=geometry["horizontal_limits"],
                               vertical_limits=geometry["vertical_limits"])
            panel = dict(geometry, view_id=view_id, **self._views[view_id])
            panels.append(panel)
        decorate_views(panels, self.backend.image, original_point=self.initial_point,
                       current_seed=getattr(self.backend, "original_point", self.initial_point),
                       step=round_index, prompt_history=getattr(self.backend, "prompt_history", ()))
        path = save_views(self.backend.array, mask, spacing_zyx=spacing, views=panels,
                          overlay=overlay, path=folder / f"{observation_id}.png", original_point=self.initial_point)
        for panel in panels:
            for key in ('horizontal_limits', 'vertical_limits'):
                self._views[panel['view_id']][key] = panel[key]
        result = dict(round=round_index, action=method, created_at=datetime.now(timezone.utc).isoformat(),
                      image_path=str(path), panels=panels, center=list(center),
                      fov_mm=geometry["fov_mm"], window=list(CT_WINDOW), overlay=overlay)
        if method == "view":
            result.update(view_id=panels[0]["view_id"])
        (folder / f"{observation_id}.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        if not policy_exempt:
            self._remember_extra(axis,center,indices,geometry['fov_mm'])
        self._record_tool_result(method, result)
        return result

    def add_positive_scribble(self, *, view_id: str, points_hv: list[ViewPoint]) -> dict:
        """Include missing target tissue along a connected line in the cited slice."""
        return self._apply_prompt(view_id, points_hv, positive=True, kind="scribble")

    def add_negative_scribble(self, *, view_id: str, points_hv: list[ViewPoint]) -> dict:
        """Exclude non-target tissue along a connected line in the cited slice."""
        return self._apply_prompt(view_id, points_hv, positive=False, kind="scribble")

    def _apply_prompt(self, view_id, points_hv, *, positive, kind):
        self._ensure_active()
        if self.pending_comparison is not None:
            raise RuntimeError("Resolve the pending baseline/candidate comparison before another modification")
        if self._blocked:
            raise RuntimeError("Backend state is uncertain after a failed action; start a new session")
        if self.modification_count >= MAX_REFINEMENTS:
            raise RuntimeError(f"Maximum of {MAX_REFINEMENTS} modifying actions reached")
        if kind == "point" and view_id in self._views:
            view = self._views[view_id]
            values = np.asarray(points_hv)
            if values.shape == (1, 2) and values.dtype.kind in "iu":
                point = [0, 0, 0]
                point[view["axis"]] = view["index"]
                point[view["horizontal_axis"]], point[view["vertical_axis"]] = values[0].tolist()
                attempts = []
                for path in self.output_dir.glob("round_*/action.json"):
                    previous = json.loads(path.read_text())
                    if not previous.get("prediction_started", previous.get("prediction_completed", False)):
                        continue
                    pair_path = path.with_name("comparison_pair.json")
                    baseline = previous.get("baseline_round")
                    if baseline is None and pair_path.exists():
                        baseline = json.loads(pair_path.read_text())["baseline_round"]
                    attempts.append(dict(baseline_round=baseline, action=previous["action"],
                                         coordinates_zyx=previous.get("point_zyx")))
                reject_repeated_point(f"add_{'positive' if positive else 'negative'}_point",
                                      point, self.baseline_round, attempts)
        rounds = [int(p.name[6:]) for p in self.output_dir.glob("round_*") if p.name[6:].isdigit()]
        round_index = max(rounds, default=0) + 1
        folder = self.output_dir / f"round_{round_index:03d}"
        folder.mkdir(exist_ok=False)
        coordinate_key = "point_hv" if kind == "point" else "points_hv"
        record = dict(round=round_index, baseline_round=self.baseline_round,
                      action=f"add_{'positive' if positive else 'negative'}_{kind}",
                      view_id=view_id, status="started",
                      started_at=datetime.now(timezone.utc).isoformat())
        record[coordinate_key] = points_hv[0] if kind == "point" else points_hv

        def log():
            (folder / "action.json").write_text(json.dumps(record, indent=2, default=str) + "\n", encoding="utf-8")

        log()
        prediction_started = False
        prediction_finished = False
        try:
            if view_id not in self._views:
                raise ValueError("Unknown view_id; use a registered view")
            view = self._views[view_id]
            points = np.asarray(points_hv)
            if (points.ndim != 2 or points.shape[1] != 2 or points.dtype.kind not in "iu"
                    or (len(points) != 1 if kind == "point" else len(points) < 2)):
                raise ValueError("Expected integer [horizontal, vertical] coordinates: one point or at least two scribble vertices")
            coordinates = prompt_coordinates(points, view)
            if (coordinates < 0).any() or (coordinates >= self.backend.array.shape).any():
                raise ValueError("Prompt coordinates are outside the original CT array")
            validate_prompt_region(coordinates, self.backend.mask(), positive=positive)
            prompt = np.zeros(self.backend.array.shape, dtype=np.uint8)
            if kind == "point":
                prompt[tuple(coordinates[0])] = 1
                record["point_zyx"] = coordinates[0].tolist()
                record["comparison_center_zyx"] = coordinates[0].tolist()
            else:
                if len(np.unique(coordinates, axis=0)) < 2:
                    raise ValueError("Scribble requires at least two distinct vertices")
                voxels = prompt_voxels(coordinates)
                prompt[tuple(voxels.T)] = 1
                np.savez_compressed(folder / "scribble.npz", mask=prompt)
                record.update(points_zyx=coordinates.tolist(), scribble_width_voxels=1,
                              scribble_voxel_count=int(prompt.sum()))
                reference = scribble_reference_vertex(coordinates, self.backend.image.GetSpacing()[::-1])
                record.update(scribble_reference=reference, comparison_center_zyx=reference["point_zyx"],
                              scribble_reference_method="Original vertex nearest half of physical polyline length")
            record.update(view=view, coordinate_order="z, y, x")
            log()
            if __package__:
                from .rendering import save_prompt_overlay
            else:
                from rendering import save_prompt_overlay
            preview = save_prompt_overlay(
                self.backend.array, self.backend.mask(), prompt,
                spacing_zyx=self.backend.image.GetSpacing()[::-1],
                view=view, positive=positive, kind=kind, path=folder / f"{kind}_overlay.png")
            record.update({f"{kind}_overlay_path": str(preview)}, overlay_mask_state="before_refinement")
            log()
            self._view_center(0, None)  # Require the original point before running a modifying action.
            baseline = self.backend.snapshot(folder / "baseline")
            assessment_path = self.current_assessment_path or self.output_dir / f"round_{self.baseline_round:03d}" / "assessment.json"
            assessment = json.loads(assessment_path.read_text()) if assessment_path.exists() else None
            if self.reviewer is not None and assessment is None:
                raise ValueError("Save the baseline assessment before requesting an automatic Qwen comparison")
            saved_assessment = folder / "baseline" / "assessment.json"
            saved_assessment.write_text(json.dumps(assessment, indent=2) + "\n", encoding="utf-8")
            self.pending_comparison = dict(
                baseline_round=self.baseline_round, candidate_round=round_index,
                baseline=baseline, baseline_assessment_path=str(saved_assessment),
                baseline_assessment_available=assessment is not None,
                candidate_mask_path=str(folder / "mask.nii.gz"),
                candidate_prompts_path=str(folder / "candidate_prompts.json"), status="awaiting_prediction",
            )
            record["baseline_snapshot"] = baseline
            self._save_pending_comparison(folder)
            log()
            record["prediction_started"] = True
            log()
            prediction_started = True
            self.modification_count += 1
            if kind == "point":
                mask = self.backend.add_point(tuple(coordinates[0]), positive=positive)
            else:
                mask = self.backend.add_scribble(prompt, positive=positive)
            prediction_finished = True
            record["prediction_completed"] = True
            mask_path = self.backend.save_mask(folder / "mask.nii.gz")
            (folder / "candidate_prompts.json").write_text(
                json.dumps(self.backend.prompt_history, indent=2) + "\n", encoding="utf-8")
            record.update(status="completed", mask_path=str(mask_path), voxel_count=int(mask.sum()))
            if __package__:
                from .comparison_views import create_comparison_images
            else:
                from comparison_views import create_comparison_images
            images = create_comparison_images(self, record)
            record["comparison_images"] = images
            self.pending_comparison["comparison_images"] = images
            self.pending_comparison["status"] = "awaiting_comparison"
            record["reused_zoom"] = self.refresh_comparison_zoom()
            self._save_pending_comparison(folder)
            self._record_tool_result(record["action"], dict(record, mask_state="candidate_pending_comparison"))
            if self.reviewer is not None:
                record["comparison_response"] = self.review_pending_comparison()
        except Exception as exc:
            self._blocked = prediction_started and not prediction_finished
            record.update(status="failed", error=str(exc))
            if self.pending_comparison is not None and self.pending_comparison["status"] != "review_failed":
                self.pending_comparison.update(status="failed", error=str(exc))
                self._save_pending_comparison(folder)
            raise
        finally:
            record["finished_at"] = datetime.now(timezone.utc).isoformat()
            log()
        return record

    def _save_pending_comparison(self, folder):
        if __package__:
            from .comparison_decision import atomic_json
        else:
            from comparison_decision import atomic_json
        atomic_json(folder / "comparison_pair.json", self.pending_comparison)
        atomic_json(self.output_dir / "pending_comparison.json", self.pending_comparison)

    def review_pending_comparison(self):
        """Obtain and save Qwen's assessment/verdict; do not apply its decision."""
        self._ensure_active()
        pair = self.pending_comparison
        if self.reviewer is None or pair is None or "comparison_images" not in pair:
            raise RuntimeError("A reviewer and generated comparison images are required")
        if pair["status"] == "comparison_received":
            return pair["review"]
        if pair["status"] not in ("awaiting_comparison", "review_failed"):
            raise RuntimeError("This comparison is not ready for Qwen review")
        folder = self.output_dir / f"round_{pair['candidate_round']:03d}"
        pair.update(status="reviewing")
        self._save_pending_comparison(folder)
        try:
            result = self.reviewer.compare(pair["comparison_images"]["metadata_path"], folder, observation_tools=self)
        except Exception as exc:
            pair.update(status="review_failed", error=str(exc))
            self._save_pending_comparison(folder)
            raise
        if result.get('baseline_assessment_path'):
            pair['baseline_assessment_path']=result['baseline_assessment_path']
        pair.update(status="comparison_received", review=result)
        pair.pop("error", None)
        self._save_pending_comparison(folder)
        return result

    def apply_pending_comparison(self):
        if __package__:
            from .comparison_decision import apply_comparison
        else:
            from comparison_decision import apply_comparison
        result = apply_comparison(self)
        self._record_tool_result("apply_comparison", result)
        return result

    def add_positive_point(self, *, view_id: str, point_hv: ViewPoint) -> dict:
        """Include missing target tissue at one location in the cited slice."""
        return self._apply_prompt(view_id, [point_hv], positive=True, kind="point")

    def add_negative_point(self, *, view_id: str, point_hv: ViewPoint) -> dict:
        """Exclude non-target tissue at one location in the cited slice."""
        return self._apply_prompt(view_id, [point_hv], positive=False, kind="point")

    def accept(self, *, reason: str, uncertainties: str = "") -> dict:
        """Save the current mask and termination rationale without running inference."""
        self._ensure_active()
        if self.pending_comparison is not None:
            raise RuntimeError("Resolve the pending baseline/candidate comparison before accepting")
        if self._blocked:
            raise RuntimeError("Cannot accept a backend state left uncertain by a failed action")
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("reason must be nonempty text")
        if not isinstance(uncertainties, str):
            raise ValueError("uncertainties must be text")
        mask = self.backend.mask()
        round_index = self.baseline_round
        round_dir = self.output_dir / f"round_{round_index:03d}"
        round_dir.mkdir(exist_ok=True)
        chosen_dir = self.output_dir / "chosen"
        chosen_dir.mkdir(exist_ok=False)
        record = dict(action="accept", status="accepted", terminated=True, round=round_index,
                      refinements_used=self.modification_count,
                      reason=reason.strip(), uncertainties=uncertainties.strip(),
                      accepted_at=datetime.now(timezone.utc).isoformat(),
                      mask_path=str(chosen_dir / "mask.nii.gz"),
                      voxel_count=int(mask.sum()), shape_zyx=list(mask.shape))
        try:
            self.backend.save_mask(chosen_dir / "mask.nii.gz")
            if self.current_assessment_path is not None:
                value=json.loads(self.current_assessment_path.read_text())
                assessment={k:v for k,v in value.items() if k!='next_action'}
                assessment_path=chosen_dir/'assessment.json'
                assessment_path.write_text(json.dumps(assessment,indent=2)+'\n')
                record.update(assessment_path=str(assessment_path),score=assessment['score'],classification=assessment['classification'])
            text = json.dumps(record, indent=2) + "\n"
            (chosen_dir / "accept.json").write_text(text, encoding="utf-8")
            with (round_dir / "accept.json").open("x", encoding="utf-8") as stream:
                stream.write(text)
        except Exception:
            shutil.rmtree(chosen_dir)
            raise
        self.terminated = True
        self._record_tool_result("accept", record)
        return record
