"""Two default comparison images from a saved baseline/candidate pair."""
import json
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure

if __package__:
    from .anatomy import decorate_views
    from .rendering import CT_WINDOW, draw_slice, save_figure, slice_plane, save_paired_views
    from .view_geometry import bbox_edges, slice_geometry
    from .session_state import file_sha256
else:
    from anatomy import decorate_views
    from rendering import CT_WINDOW, draw_slice, save_figure, slice_plane, save_paired_views
    from view_geometry import bbox_edges, slice_geometry
    from session_state import file_sha256

PLANES = ("Axial", "Coronal", "Sagittal")
CHANGE_COLORS = {"added": "lime", "removed": "magenta"}


def _load_mask(path, ct):
    image = sitk.ReadImage(str(path))
    for field in ("GetSize", "GetSpacing", "GetOrigin", "GetDirection"):
        if not np.allclose(getattr(image, field)(), getattr(ct, field)(), rtol=0, atol=1e-5):
            raise ValueError(f"Comparison mask and CT geometry differ: {field}")
    mask = sitk.GetArrayFromImage(image)
    if not np.isin(mask, (0, 1)).all():
        raise ValueError("Comparison masks must be binary")
    return mask.astype(bool)


def create_comparison_images(actions, action_record) -> dict:
    """Render saved predictions without inference or baseline promotion."""
    pair = actions.pending_comparison
    if pair is None:
        raise RuntimeError("There is no pending comparison")
    folder = actions.output_dir / f"round_{pair['candidate_round']:03d}"
    metadata_path = folder / "comparison_views.json"
    if metadata_path.exists():
        raise FileExistsError("Comparison images already exist")
    original = actions._view_center(0, None)
    correction = actions._view_center(0, action_record["comparison_center_zyx"])
    ct = actions.backend.image
    baseline = _load_mask(pair["baseline"]["mask_path"], ct)
    candidate = _load_mask(pair["candidate_mask_path"], ct)
    added, removed = candidate & ~baseline, baseline & ~candidate
    bounds = bbox_edges(baseline | candidate)
    spacing = np.asarray(ct.GetSpacing()[::-1])
    voxel_volume = float(np.prod(spacing))
    metrics = {name: dict(voxel_count=int(region.sum()), volume_mm3=float(region.sum() * voxel_volume),
                          volume_ml=float(region.sum() * voxel_volume / 1000))
               for name, region in (("added", added), ("removed", removed))}

    delta_percent = 100 * (int(candidate.sum()) - int(baseline.sum())) / int(baseline.sum()) if baseline.any() else None
    prompt_color = "red" if "positive" in action_record["action"] else "blue"
    prompt_marker = "+" if "positive" in action_record["action"] else "x"

    # Keep the whole source scribble visible, even if it extends outside both masks.
    change_bounds = None if bounds is None else bounds.copy()
    vertices = np.asarray(action_record["points_zyx"]) if "points_zyx" in action_record else None
    if vertices is not None:
        prompt_bounds = np.column_stack((vertices.min(axis=0) - .5, vertices.max(axis=0) + .5))
        change_bounds = prompt_bounds if bounds is None else np.column_stack((
            np.minimum(bounds[:, 0], prompt_bounds[:, 0]), np.maximum(bounds[:, 1], prompt_bounds[:, 1])))

    changes, comparisons = [], []
    change_fig = Figure(figsize=(18, 6), dpi=120)
    FigureCanvasAgg(change_fig)
    change_axes = []
    for axis, plane in enumerate(PLANES):
        geometry = slice_geometry(axis, correction[axis], correction, spacing, 200, change_bounds)
        panel = dict(geometry, view_id=f"r{pair['candidate_round']:03d}_changes_{plane.lower()}",
                     role="changes", round=pair["candidate_round"], plane=plane, window=CT_WINDOW)
        panel["slice_pixel_counts"] = {name: int(slice_plane(region, panel).sum())
                                        for name, region in (("added", added), ("removed", removed))}
        decorate_views([panel], ct, original_point=original, current_seed=actions.backend.original_point,
                       step=pair["candidate_round"], stage="Correction changes", volume_change_percent=delta_percent)
        changes.append(panel)
        ax = change_fig.add_subplot(1, 3, axis + 1)
        change_axes.append(ax)
        options = draw_slice(ax, actions.backend.array, candidate, spacing_zyx=spacing, view=panel, overlay=False)
        for name, region in (("added", added), ("removed", removed)):
            pixels = slice_plane(region, panel)
            ax.imshow(np.ma.masked_where(~pixels, np.ones_like(pixels)),
                      cmap=ListedColormap([CHANGE_COLORS[name]]), alpha=.65, **options)
        if vertices is not None and np.all(vertices[:, axis] == panel["index"]):
            ax.plot(vertices[:, panel["horizontal_axis"]], vertices[:, panel["vertical_axis"]],
                    color=prompt_color, linewidth=1)
        ax.scatter(correction[panel["horizontal_axis"]], correction[panel["vertical_axis"]],
                   marker=prompt_marker, s=100, linewidths=1.5, color=prompt_color)
        counts = panel["slice_pixel_counts"]
        ax.set_title(ax.get_title() + f"\nAdded {counts['added']} px | Removed {counts['removed']} px", fontsize=10)

    # Each mask keeps the same default two-row layout. Share adaptive geometry
    # across masks so a size change cannot silently alter the comparison scale.
    for role in ("baseline", "candidate"):
        for view_type, fov in (("context", 200), ("adaptive", "adaptive")):
            for axis in (2, 1, 0):
                plane = PLANES[axis]
                geometry = slice_geometry(axis, original[axis], original, spacing, fov, bounds)
                panel = dict(geometry, view_id=f"r{pair['candidate_round']:03d}_{role}_{view_type}_{plane.lower()}",
                             role=role, view_type=view_type, round=pair[f"{role}_round"], plane=plane, window=CT_WINDOW)
                decorate_views([panel], ct, original_point=original, current_seed=actions.backend.original_point,
                               step=pair[f"{role}_round"], stage="Refinement review",
                               volume_change_percent=delta_percent if role=="candidate" else None)
                comparisons.append(panel)

    title = (f"Added (green): {metrics['added']['voxel_count']} vox / {metrics['added']['volume_mm3']:.2f} mm³   |   "
             f"Removed (magenta): {metrics['removed']['voxel_count']} vox / {metrics['removed']['volume_mm3']:.2f} mm³\n"
             f"{prompt_color.title()}: correction prompt ({prompt_marker}); reference Z={correction[0]}, Y={correction[1]}, X={correction[2]}")
    change_path = save_figure(change_fig, change_axes, changes, folder / "change_regions.png", title=title)
    comparison_path = save_paired_views(actions.backend.array, baseline, candidate, spacing_zyx=spacing,
                                        views=comparisons, path=folder / "side_by_side.png", original_point=original, columns=3)
    for panel in changes + comparisons:
        actions.register_view(panel["view_id"], axis=panel["axis"], index=panel["index"],
                              horizontal_axis=panel["horizontal_axis"], vertical_axis=panel["vertical_axis"],
                              horizontal_limits=panel["horizontal_limits"], vertical_limits=panel["vertical_limits"])
        actions._views[panel["view_id"]].update(role=panel["role"], round=panel["round"])
    assessment = json.loads(Path(pair["baseline_assessment_path"]).read_text())
    metadata = dict(
        baseline_round=pair["baseline_round"], candidate_round=pair["candidate_round"],
        baseline_mask_path=pair["baseline"]["mask_path"], candidate_mask_path=pair["candidate_mask_path"],
        mask_sha256=dict(baseline=file_sha256(pair["baseline"]["mask_path"]),
                         candidate=file_sha256(pair["candidate_mask_path"])),
        original_point_zyx=list(original), correction_center_zyx=list(correction),
        correction_vertices_zyx=vertices.tolist() if vertices is not None else None,
        coordinate_order=["z", "y", "x"],
        shape_zyx=list(baseline.shape), spacing_zyx_mm=spacing.tolist(),
        origin_xyz_mm=list(ct.GetOrigin()), direction_xyz=list(ct.GetDirection()), window_hu=list(CT_WINDOW),
        union_bbox_edges_zyx=bounds.tolist() if bounds is not None else None,
        change_fov_bbox_edges_zyx=change_bounds.tolist() if change_bounds is not None else None,
        default_fov_mm=200, baseline_assessment=assessment, changes=metrics,
        fov_policy="Each mask: 200mm row above adaptive row; shared baseline/candidate mask-union adaptive FOV + 10mm margin",
        bbox_edge_convention="Voxel edges: minimum index - 0.5, maximum index + 0.5",
        change_image=dict(image_path=str(change_path), panels=changes, colors=CHANGE_COLORS,
                          count_scope="Full original CT slice; 3D counts/volumes cover the entire volume"),
        comparison_image=dict(image_path=str(comparison_path), panels=comparisons,
                              layout=dict(rows=["baseline_200mm", "baseline_adaptive", "candidate_200mm", "candidate_adaptive"],
                                          columns=["Sagittal", "Coronal", "Axial"], matched_geometry_across_masks=True)),
    )
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return dict(image_paths=[str(change_path), str(comparison_path)], metadata_path=str(metadata_path))


def comparison_panels(metadata):
    return ([p for key in ("change_image", "comparison_image") for p in metadata[key]["panels"]]
            + [p for observation in metadata.get("additional_observations", []) for p in observation["panels"]])


def create_comparison_observation(actions, axis, center, indices, fov_mm, overlay, method, *, reused_zoom=False):
    """Save matched views of the immutable pending masks; append evidence metadata."""
    if overlay is not True:
        raise ValueError("v5 observations require the mask overlay")
    pair = actions.pending_comparison
    if pair is None or pair.get("status") not in ("awaiting_comparison", "reviewing", "review_failed"):
        raise RuntimeError("An unresolved comparison awaiting review is required")
    if "comparison_images" not in pair:
        raise RuntimeError("Generate default comparison images first")
    metadata_path = Path(pair["comparison_images"]["metadata_path"])
    metadata = json.loads(metadata_path.read_text())
    sources = dict(baseline=pair["baseline"]["mask_path"], candidate=pair["candidate_mask_path"])
    hashes = {role: file_sha256(path) for role, path in sources.items()}
    if (metadata["baseline_round"] != pair["baseline_round"]
            or metadata["candidate_round"] != pair["candidate_round"]
            or metadata["mask_sha256"] != hashes):
        raise ValueError("Comparison source masks or round IDs changed")
    masks = {role: _load_mask(path, actions.backend.image) for role, path in sources.items()}
    spacing = np.asarray(actions.backend.image.GetSpacing()[::-1])
    bounds = bbox_edges(masks["baseline"] | masks["candidate"])
    geometry = slice_geometry(axis, indices[0], center, spacing, fov_mm, bounds)
    folder = metadata_path.parent / "comparison_observations"
    folder.mkdir(exist_ok=True)
    number = 1
    while (folder / f"observation_{number:04d}.json").exists() or (folder / f"observation_{number:04d}.png").exists():
        number += 1
    stem = f"observation_{number:04d}"
    panels = []
    for i, index in enumerate(indices):
        for role in ("baseline", "candidate"):
            panels.append(dict(geometry, index=int(index), role=role, round=pair[f"{role}_round"],
                               plane=PLANES[axis], window=CT_WINDOW,
                               view_id=f"r{pair['candidate_round']:03d}_comparison_{number:04d}_s{i + 1:02d}_{role}"))
    columns = 4 if len(indices) > 3 else 2
    delta_percent = 100 * (int(masks["candidate"].sum()) - int(masks["baseline"].sum())) / int(masks["baseline"].sum()) if masks["baseline"].any() else None
    for panel in panels:
        decorate_views([panel], actions.backend.image, original_point=actions.initial_point,
                       current_seed=actions.backend.original_point, step=panel["round"],
                       stage="Refinement comparison", volume_change_percent=delta_percent if panel["role"]=="candidate" else None)
    path = save_paired_views(actions.backend.array, **masks, spacing_zyx=spacing, views=panels,
                            path=folder / f"{stem}.png", overlay=overlay,
                            original_point=actions.initial_point, columns=columns)
    result = dict(action=method, reused_zoom=reused_zoom, baseline_round=pair["baseline_round"], candidate_round=pair["candidate_round"],
                  image_path=str(path), metadata_path=str(folder / f"{stem}.json"), panels=panels,
                  axis=int(axis), center=list(center), slice_indices=indices,
                  fov_mm=geometry["fov_mm"], window_hu=list(CT_WINDOW), overlay=overlay,
                  mask_sha256=hashes, union_bbox_edges_zyx=bounds.tolist() if bounds is not None else None,
                  layout=dict(columns=columns, pairs_per_row=columns // 2, pair_order=["baseline", "candidate"]))
    if __package__:
        from .comparison_decision import atomic_json
    else:
        from comparison_decision import atomic_json
    atomic_json(folder / f"{stem}.json", result)
    metadata.setdefault("additional_observations", []).append(result)
    atomic_json(metadata_path, metadata)
    for panel in panels:
        actions.register_view(panel["view_id"], axis=axis, index=panel["index"],
                              horizontal_axis=panel["horizontal_axis"], vertical_axis=panel["vertical_axis"],
                              horizontal_limits=panel["horizontal_limits"], vertical_limits=panel["vertical_limits"])
        actions._views[panel["view_id"]].update(role=panel["role"], round=panel["round"])
    return result
