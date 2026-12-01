"""Original-array slice geometry shared by observations and comparisons."""
import numpy as np


def fit_limits_to_image(limits, size):
    """Translate a viewport inside the acquired CT, preserving its span if it fits."""
    low, high = sorted(limits)
    span = min(high - low, float(size))
    low = min(max(low, -.5), float(size) - .5 - span)
    fitted = (float(low), float(low + span))
    return fitted if limits[0] <= limits[1] else fitted[::-1]


def bbox_edges(mask):
    if not np.any(mask):
        return None
    bounds = []
    for axis in range(3):
        occupied = np.flatnonzero(np.any(mask, axis=tuple(a for a in range(3) if a != axis)))
        bounds.append([float(occupied[0]) - .5, float(occupied[-1]) + .5])
    return np.asarray(bounds)


def slice_geometry(axis, index, center, spacing_zyx, fov_mm, bounds):
    """Use the same physical square FOV and voxel ticks for every rendered mask."""
    vertical, horizontal = [a for a in range(3) if a != axis]
    spacing = np.asarray(spacing_zyx)
    if isinstance(fov_mm, str) and fov_mm == "adaptive":
        radius = max((abs(center[a] - edge) * spacing[a]
                      for a in (vertical, horizontal) for edge in bounds[a]), default=0) if bounds is not None else 0
        size = 2 * (radius + 10) if bounds is not None else 80.0
    else:
        if isinstance(fov_mm, (str, bool)) or not np.isscalar(fov_mm) or not np.isfinite(fov_mm) or fov_mm <= 0:
            raise ValueError("fov_mm must be a positive finite number or 'adaptive'")
        size = float(fov_mm)
    half_h, half_v = size / (2 * spacing[horizontal]), size / (2 * spacing[vertical])
    return dict(axis=int(axis), index=int(index), horizontal_axis=horizontal, vertical_axis=vertical,
                horizontal_limits=(float(center[horizontal] - half_h), float(center[horizontal] + half_h)),
                vertical_limits=(float(center[vertical] + half_v), float(center[vertical] - half_v)),
                center_zyx=list(center), fov_mm=float(size))


def slice_indices(slice_range, axis_size):
    """Required inclusive range, shared by regular and comparison montages."""
    from numbers import Integral
    if (not isinstance(slice_range, (tuple, list)) or len(slice_range) != 2
            or any(isinstance(v, bool) or not isinstance(v, Integral) for v in slice_range)
            or not 0 <= slice_range[0] <= slice_range[1] < axis_size):
        raise ValueError("slice_range must be inclusive in-bounds [start, end] indices")
    start, end = slice_range
    return np.rint(np.linspace(start, end, min(12, end - start + 1))).astype(int).tolist()
