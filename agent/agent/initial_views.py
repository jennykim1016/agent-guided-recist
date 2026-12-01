"""One composite: 200mm context above matched adaptive mask-overlay views."""
import json
from pathlib import Path
import numpy as np

if __package__:
    from .rendering import CT_WINDOW, save_views
else:
    from rendering import CT_WINDOW, save_views


def create_initial_views(actions):
    if actions.initial_point is None:
        raise ValueError('Original positive point is required')
    folder = actions.output_dir / 'round_000'
    if any(p.name[6:].isdigit() and int(p.name[6:]) > 0 for p in actions.output_dir.glob('round_*')):
        raise ValueError('Initial views must precede refinement')
    if (folder / 'initial_views.json').exists():
        raise FileExistsError('Initial views already exist')
    return _create_input_views(actions, folder, 'initial')


def create_baseline_views(actions, folder: Path):
    if actions.pending_comparison is not None:
        raise RuntimeError('Resolve comparison before rendering the baseline')
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    return _create_input_views(actions, folder, 'baseline')


def _create_input_views(actions, folder, prefix):
    mask = actions.backend.mask()
    image = actions.backend.image
    panels = []
    for view_type, fov, method in [('context', 200, 'default_context'),
                                   ('adaptive', 'adaptive', 'default_adaptive')]:
        for axis, plane in ((2, 'Sagittal'), (1, 'Coronal'), (0, 'Axial')):
            result = actions._observe(axis, actions.initial_point, [actions.initial_point[axis]],
                                      fov, True, method, policy_exempt=True)
            panels.append(dict(result['panels'][0], plane=result['panels'][0].get('plane', plane),
                               view_type=view_type, individual_image_path=result['image_path']))
    path = save_views(actions.backend.array, mask, spacing_zyx=image.GetSpacing()[::-1],
                      views=panels, overlay=True, path=folder / f'{prefix}_input.png',
                      original_point=actions.initial_point)
    metadata = dict(ct_path=str(getattr(actions.backend, 'ct_path', '')),
        baseline_round=actions.baseline_round, original_point_zyx=list(actions.initial_point),
        selected_seed_zyx=list(actions.backend.original_point), coordinate_order=['z', 'y', 'x'],
        array_shape_zyx=list(mask.shape), spacing_zyx_mm=list(image.GetSpacing()[::-1]),
        origin_xyz_mm=list(image.GetOrigin()), direction_xyz=list(image.GetDirection()),
        orientation='Native input-array slices; no reorientation or resampling', window_hu=list(CT_WINDOW),
        mask_voxel_count=int(mask.sum()), mask_volume_mm3=float(mask.sum() * np.prod(image.GetSpacing())),
        display=dict(mask='cyan contour and translucent fill', original_point='red star'),
        input_image_path=str(path), input_panels=panels,
        input_layout=dict(rows=['context_200mm', 'adaptive'], columns=[p['plane'] for p in panels[:3]],
                          same_slice_and_mask_per_column=True),
        fov_policy='Top: 200mm context. Bottom: adaptive full current-mask bounds + 10mm margin. '
                   'Automatic rows do not consume the one optional extra observation.')
    zoom=actions.refresh_zoom()
    if zoom is not None:
        metadata.update(zoom_image_path=zoom['image_path'],zoom_panels=zoom['panels'])
    metadata_path = folder / f'{prefix}_views.json'
    metadata_path.write_text(json.dumps(metadata, indent=2) + '\n')
    return dict(metadata_path=str(metadata_path), **metadata)
