"""Direction-aware labels for native SimpleITK arrays; no anatomical reorientation."""
import numpy as np

AXIS_NAMES = ('Z', 'Y', 'X')
PATIENT_DIRECTIONS = (('Right', 'Left'), ('Anterior', 'Posterior'), ('Inferior', 'Superior'))
PLANES = ('Sagittal', 'Coronal', 'Axial')


def axis_vector(axis, direction_xyz):
    matrix = np.asarray(direction_xyz, dtype=float).reshape(3, 3)
    if not np.isfinite(matrix).all() or not np.allclose(matrix.T @ matrix, np.eye(3), atol=1e-5):
        raise ValueError('CT direction must be a finite orthonormal matrix')
    return matrix[:, 2 - axis].copy()


def plane_name(axis, direction_xyz=None):
    if direction_xyz is None:
        return f'Native {AXIS_NAMES[axis]} Slice'
    vector = axis_vector(axis, direction_xyz)
    dominant = int(np.argmax(np.abs(vector)))
    return PLANES[dominant] + (' View' if abs(vector[dominant]) > .999 else '-like Oblique View')


def endpoint_directions(axis, limits, direction_xyz):
    vector = axis_vector(axis, direction_xyz)
    vector *= 1 if limits[1] > limits[0] else -1
    dominant = int(np.argmax(np.abs(vector)))
    low, high = PATIENT_DIRECTIONS[dominant]
    return (low, high) if vector[dominant] > 0 else (high, low)


def axis_label(axis, limits, direction_xyz=None, *, vertical=False):
    prefix = f'{AXIS_NAMES[axis]} (voxel index)'
    if direction_xyz is None:
        return prefix + ' | anatomical direction unavailable'
    # x limits run left -> right; matplotlib y limits run bottom -> top.
    first, second = endpoint_directions(axis, limits, direction_xyz)
    if vertical:
        return prefix + f' | top: {second}; bottom: {first}'
    return prefix + f' | {first} to {second}'


def decorate_views(views, image, *, original_point=None, current_seed=None, step=0,
                   stage='Segmentation review', volume_change_percent=None, prompt_history=()):
    direction = list(image.GetDirection())
    for view in views:
        view.update(direction_xyz=direction, spacing_zyx_mm=list(image.GetSpacing()[::-1]),
                    step=int(step), stage=stage,
                    coordinate_contract='Native array voxel indices: named z, y, x; no resampling',
                    mask_color='cyan', positive_color='red', negative_color='blue',
                    grid_spacing_mm=10.0)
        view.update(plane=plane_name(view['axis'], direction),
                    fixed_coordinate={AXIS_NAMES[view['axis']].lower(): int(view['index'])},
                    horizontal_coordinate=AXIS_NAMES[view['horizontal_axis']].lower(),
                    vertical_coordinate=AXIS_NAMES[view['vertical_axis']].lower(),
                    active_points=[dict(point_zyx=list(p['point_zyx']), positive=bool(p['positive']))
                                   for p in prompt_history if p.get('type') == 'point'])
        if original_point is not None:
            view['original_point_zyx'] = list(original_point)
        if current_seed is not None:
            view['current_seed_zyx'] = list(current_seed)
        if volume_change_percent is not None:
            view['prediction_volume_change_percent'] = float(volume_change_percent)
    return views
