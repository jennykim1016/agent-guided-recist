"""Pure mask geometry; no dataset or reference access."""
import numpy as np
import contourpy
from scipy.spatial import ConvexHull,QhullError,distance

def farthest_pair(xy):
    if len(xy) < 2:
        return 0.0, np.repeat(xy[:1], 2, axis=0)
    try:
        xy = xy[ConvexHull(xy).vertices]
    except QhullError:
        pass
    d = distance.cdist(xy, xy)
    i, j = np.unravel_index(np.argmax(d), d.shape)
    return float(d[i, j]), xy[[i, j]]

def axes_from_slice(mask, spacing):
    """Both axes use the same closed 0.5-level mask boundary, in native mm."""
    if not mask.any():
        raise ValueError("Empty point slice")
    paths = contourpy.contour_generator(z=np.pad(mask.astype(float), 1),
                                      line_type="Separate").lines(0.5)
    paths = [(p - 1) * spacing for p in paths if len(p) >= 4]
    if not paths:
        raise ValueError("No closed boundary")
    la, la_endpoints = farthest_pair(np.concatenate(paths))
    u = (la_endpoints[1] - la_endpoints[0]) / la
    v = np.array([-u[1], u[0]])
    start = np.concatenate([p[:-1] for p in paths])
    end = np.concatenate([p[1:] for p in paths])
    t0, t1, s0, s1 = start @ u, end @ u, start @ v, end @ v
    critical = np.unique(np.r_[t0, t1])
    eps = float(min(spacing)) * 1e-6
    candidates = np.r_[critical - eps, critical + eps, (critical[:-1] + critical[1:]) / 2]
    candidates = np.unique(candidates[(candidates > critical[0]) & (candidates < critical[-1])])
    sa, sa_endpoints = 0.0, None
    for t in candidates:
        cross = ((t0 <= t) & (t < t1)) | ((t1 <= t) & (t < t0))
        intersections = np.sort(s0[cross] + (t - t0[cross]) *
                                (s1[cross] - s0[cross]) / (t1[cross] - t0[cross]))
        if len(intersections) % 2:
            raise ValueError("Unpaired contour intersections")
        spans = intersections.reshape(-1, 2)
        if not len(spans):
            continue
        lengths = spans[:, 1] - spans[:, 0]
        k = int(np.argmax(lengths))
        if lengths[k] > sa:
            sa = float(lengths[k])
            sa_endpoints = np.array([u * t + v * spans[k, 0], u * t + v * spans[k, 1]])
    if sa_endpoints is None or not (0 < sa <= la + 1e-5):
        raise ValueError("Invalid perpendicular short axis")
    legacy_la, _ = farthest_pair(np.argwhere(mask)[:, ::-1] * spacing)
    return {"long_axis_mm": la, "short_axis_mm": sa, "average_axis_mm": (la + sa) / 2,
            "legacy_pixel_center_long_axis_mm": legacy_la,
            "la_endpoints_xy": (la_endpoints / spacing).tolist(),
            "sa_endpoints_xy": (sa_endpoints / spacing).tolist(),
            "spacing_xy_mm": spacing.tolist(),
            "boundary_paths_xy": [(p / spacing).tolist() for p in paths]}

def check_geometry():
    yy, xx = np.indices((121, 121))
    circle = (xx - 60) ** 2 + (yy - 60) ** 2 <= 30 ** 2
    a = axes_from_slice(circle, np.array([1., 1.]))
    assert abs(a["long_axis_mm"] - 60) < 1.5
    assert abs(a["short_axis_mm"] - 60) < 1.5
    b = axes_from_slice(circle, np.array([0.5, 0.5]))
    assert np.isclose(a["long_axis_mm"], 2 * b["long_axis_mm"])
    assert np.isclose(a["short_axis_mm"], 2 * b["short_axis_mm"])
    ring = circle & ((xx - 60) ** 2 + (yy - 60) ** 2 >= 20 ** 2)
    assert axes_from_slice(ring, np.ones(2))["short_axis_mm"] < 50
    for angle in (0, np.pi / 6, np.pi / 3):
        x = (xx - 60) * np.cos(angle) + (yy - 60) * np.sin(angle)
        y = -(xx - 60) * np.sin(angle) + (yy - 60) * np.cos(angle)
        e = axes_from_slice((x / 40) ** 2 + (y / 20) ** 2 <= 1, np.ones(2))
        assert abs(e["long_axis_mm"] - 80) < 2
        assert abs(e["short_axis_mm"] - 40) < 2
    tiny = axes_from_slice(np.ones((1, 1), bool), np.ones(2))
    assert tiny["long_axis_mm"] > 0 and tiny["short_axis_mm"] > 0
    print("Geometry checks passed: spacing, rotation, holes, single-pixel mask.", flush=True)
