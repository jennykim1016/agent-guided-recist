"""One additional observation per case; never crop below full-mask adaptive FOV."""
import numpy as np
if __package__:
    from .view_geometry import bbox_edges, slice_geometry
else:
    from view_geometry import bbox_edges, slice_geometry

MAX_EXTRA_OBSERVATIONS = 1


def minimum_fov(axis, center, spacing_zyx, mask):
    bounds=bbox_edges(mask)
    return slice_geometry(axis, center[axis], center, spacing_zyx, 'adaptive', bounds)['fov_mm']


def check_request(axis, center, spacing_zyx, mask, fov_mm, used):
    if used >= MAX_EXTRA_OBSERVATIONS:
        raise ValueError('The one additional view/view_bulk per case is already used; judge the supplied zoom and 200mm context.')
    floor=minimum_fov(axis,center,spacing_zyx,mask)
    if fov_mm != 'adaptive':
        if type(fov_mm) not in (int,float) or not np.isfinite(fov_mm) or fov_mm <= 0:
            raise ValueError('fov_mm must be a positive number or adaptive')
        if fov_mm < floor - 1e-6:
            raise ValueError(f'FOV must be at least adaptive={floor:.6f} mm (full current mask bounds + 10mm margin); use adaptive or a larger FOV.')
    return floor
