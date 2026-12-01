"""Shared CT slice rendering with absolute voxel ticks and a fixed lung window."""
from pathlib import Path
import textwrap

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure
from matplotlib.ticker import MultipleLocator, FuncFormatter

if __package__:
    from .anatomy import AXIS_NAMES, axis_label, plane_name
    from .view_geometry import fit_limits_to_image
else:
    from anatomy import AXIS_NAMES, axis_label, plane_name
    from view_geometry import fit_limits_to_image

CT_WINDOW = (-1350, 150)
MASK_COLOR = '#27d9c4'


def draw_reference(ax, view, original_point=None):
    original = view.get('original_point_zyx', original_point)
    seed = view.get('current_seed_zyx', original)
    reference = original if original is not None else view.get('center_zyx')
    if reference is not None:
        h, v = view['horizontal_axis'], view['vertical_axis']
        ax.axvline(reference[h], color='red', alpha=.45, lw=.65, ls='--', zorder=5)
        ax.axhline(reference[v], color='red', alpha=.45, lw=.65, ls='--', zorder=5)
        if reference[view['axis']] == view['index']:
            ax.scatter(reference[h], reference[v], marker='*', s=75, color='red', zorder=7)
    if seed is not None and (original is None or list(seed) != list(original)) and seed[view['axis']] == view['index']:
        ax.scatter(seed[view['horizontal_axis']], seed[view['vertical_axis']],
                   marker='+', s=110, linewidths=1.5, color='red', zorder=7)
    for entry in view.get('active_points', []):
        point = entry['point_zyx']
        if point[view['axis']] != view['index'] or (entry['positive'] and (point == original or point == seed)):
            continue
        ax.scatter(point[view['horizontal_axis']], point[view['vertical_axis']],
                   marker='+' if entry['positive'] else 'x', s=100, linewidths=1.5,
                   color='red' if entry['positive'] else 'blue', zorder=7)


def slice_plane(array, view):
    remaining = [a for a in range(3) if a != view['axis']]
    order = [remaining.index(view['vertical_axis']), remaining.index(view['horizontal_axis'])]
    return np.take(array, view['index'], axis=view['axis']).transpose(order)


def draw_slice(ax, ct, mask, *, spacing_zyx, view, overlay=True):
    image = slice_plane(ct, view)
    aspect = spacing_zyx[view['vertical_axis']] / spacing_zyx[view['horizontal_axis']]
    options = dict(origin='upper', aspect=aspect, interpolation='nearest')
    ax.set_facecolor('black')
    ax.imshow(image, cmap='gray', vmin=CT_WINDOW[0], vmax=CT_WINDOW[1], **options)
    if overlay:
        region = slice_plane(mask, view).astype(bool)
        ax.imshow(np.ma.masked_where(~region, np.ones_like(image)),
                  cmap=ListedColormap([MASK_COLOR]), alpha=0.16, **options)
        if region.any():
            ax.contour(np.arange(-1, region.shape[1] + 1), np.arange(-1, region.shape[0] + 1),
                       np.pad(region, 1), levels=[0.5], colors=[MASK_COLOR], linewidths=0.8)
    # Shift the requested FOV within acquired CT instead of rendering empty space.
    # Store displayed limits so coordinate metadata matches the actual image.
    view['horizontal_limits'] = fit_limits_to_image(
        view['horizontal_limits'] or (-0.5, image.shape[1] - 0.5), image.shape[1])
    view['vertical_limits'] = fit_limits_to_image(
        view['vertical_limits'] or (image.shape[0] - 0.5, -0.5), image.shape[0])
    ax.set_xlim(view['horizontal_limits'])
    ax.set_ylim(view['vertical_limits'])
    direction = view.get('direction_xyz')
    ax.set_xlabel(axis_label(view['horizontal_axis'], ax.get_xlim(), direction), fontsize=9)
    ax.set_ylabel(axis_label(view['vertical_axis'], ax.get_ylim(), direction, vertical=True), fontsize=9)
    grid_mm = float(view.get('grid_spacing_mm', 10.0))
    for coordinate, array_axis, limits in [
            (ax.xaxis, view['horizontal_axis'], ax.get_xlim()),
            (ax.yaxis, view['vertical_axis'], ax.get_ylim())]:
        span_mm = abs(limits[1] - limits[0]) * spacing_zyx[array_axis]
        # Keep the physical grid dense, but label at most seven coordinates.
        label_steps = [grid_mm * factor * 10**power
                       for power in range(8) for factor in (1, 2, 5)]
        label_mm = next(step for step in label_steps if span_mm / step <= 6)
        coordinate.set_major_locator(MultipleLocator(label_mm / spacing_zyx[array_axis]))
        coordinate.set_minor_locator(MultipleLocator(grid_mm / spacing_zyx[array_axis]))
        coordinate.set_major_formatter(FuncFormatter(lambda value, position: f'{value:.1f}'.rstrip('0').rstrip('.')))
    ax.grid(True, which='both', color='white', linestyle=':', linewidth=.65, alpha=.25)
    ax.tick_params(which='minor', length=0)
    ax.tick_params(labelsize=8)
    role = view.get('role', 'current mask' if overlay else 'raw CT').replace('_', ' ').title()
    if role == 'Raw Ct':
        role = 'Raw CT'
    title = f"{plane_name(view['axis'], direction)} ({AXIS_NAMES[view['axis']]} = {view['index']}) | {role}"
    fov_h = abs(ax.get_xlim()[1] - ax.get_xlim()[0]) * spacing_zyx[view['horizontal_axis']]
    fov_v = abs(ax.get_ylim()[1] - ax.get_ylim()[0]) * spacing_zyx[view['vertical_axis']]
    view['display_fov_mm'] = [float(fov_h), float(fov_v)]
    view_type = view.get('view_type', '').replace('_', ' ').title()
    fov_label = f'FOV: {fov_h:.1f} x {fov_v:.1f} mm'
    title += '\n' + (view_type + ' | ' if view_type else '') + fov_label
    seed = view.get('current_seed_zyx', view.get('original_point_zyx'))
    if seed is not None:
        title += f'\nCurrent seed: Z={seed[0]}, Y={seed[1]}, X={seed[2]}'
    stage = view.get('stage', 'Segmentation review' if overlay else 'Initial seed review')
    title += f"\n{stage} | Step {view.get('step', view.get('round', 0))}"
    if 'prediction_volume_change_percent' in view:
        title += f" | Pred. volume change {view['prediction_volume_change_percent']:+.1f}%"
    ax.set_title(title, fontsize=10)
    draw_reference(ax, view)
    return options


def save_views(ct, mask, *, spacing_zyx, views, overlay, path: Path, original_point=None):
    columns = min(3, len(views))
    rows = (len(views) + columns - 1) // columns
    fig = Figure(figsize=(6 * columns, 6 * rows), dpi=120)
    FigureCanvasAgg(fig)
    axes = []
    for i, view in enumerate(views):
        ax = fig.add_subplot(rows, columns, i + 1)
        axes.append(ax)
        draw_slice(ax, ct, mask, spacing_zyx=spacing_zyx, view=view, overlay=overlay)
        if original_point is not None and 'original_point_zyx' not in view:
            draw_reference(ax, view, original_point)
    legend = ('Red star: original cue | Red +: selected positive seed | Blue x: negative prompt | Cyan: prediction | Grid: 10 mm'
              if overlay else 'Raw CT | Red star: original cue | Dashed crosshair: cue projection | Grid: 10 mm')
    if (len(views) == 6 and len({v['axis'] for v in views[:3]}) == 3
            and all((a['axis'], a['index']) == (b['axis'], b['index'])
                    for a, b in zip(views[:3], views[3:]))):
        legend += '\nEach column: SAME CT slice, target and cyan mask; Only viewing window changes; framing may shift at CT boundary. Top: 200mm context | Bottom: adaptive (mask + 10mm margin).'
    if columns == 1:
        legend = textwrap.fill(legend, width=75)
    return save_figure(fig, axes, views, path, title=legend)


def save_figure(fig, axes, views, path, title=None):
    """Save a figure and record actual panel/tick geometry in its own PNG frame."""
    if title:
        fig.suptitle(title, fontsize=11, y=.99)
    fig.tight_layout(pad=2.5, rect=(0, 0, 1, .94 if title else 1))
    fig.canvas.draw()
    width, height = fig.canvas.get_width_height()
    for ax, view in zip(axes, views):
        left, bottom, panel_width, panel_height = ax.get_window_extent().bounds
        view["plot_bbox_pixels"] = [float(left), float(height - bottom - panel_height),
                                   float(panel_width), float(panel_height)]
        view["image_size_pixels"] = [width, height]
        view["horizontal_ticks"] = [float(t) for t in ax.get_xticks() if min(ax.get_xlim()) <= t <= max(ax.get_xlim())]
        view["vertical_ticks"] = [float(t) for t in ax.get_yticks() if min(ax.get_ylim()) <= t <= max(ax.get_ylim())]
    fig.savefig(path)
    return Path(path)


def save_prompt_overlay(ct, mask, prompt_mask, *, spacing_zyx, view, positive, kind, path: Path):
    """Show the actual prompt over the CT and mask before refinement."""
    fig = Figure(figsize=(8, 8), dpi=120)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)
    options = draw_slice(ax, ct, mask, spacing_zyx=spacing_zyx, view=view)
    prompt = slice_plane(prompt_mask, view).astype(bool)
    color = 'red' if positive else 'blue'
    ax.imshow(np.ma.masked_where(~prompt, np.ones_like(prompt)),
              cmap=ListedColormap([color]), **options)
    if kind == 'point':
        rows, cols = np.nonzero(prompt)
        ax.scatter(cols, rows, marker='+' if positive else 'x', s=140, linewidths=1.5, color=color)
    ax.set_title(ax.get_title() + f"\n{'Positive (+)' if positive else 'Negative (x)'} {kind} | Cyan: mask before refinement")
    fig.tight_layout()
    fig.savefig(path)
    return Path(path)


def save_paired_views(ct, baseline, candidate, *, spacing_zyx, views, path,
                      overlay=True, original_point=None, columns=2):
    """Render adjacent baseline-left/candidate-right panels using shared slice drawing."""
    rows = (len(views) + columns - 1) // columns
    fig = Figure(figsize=(6 * columns, 6 * rows), dpi=120)
    FigureCanvasAgg(fig)
    axes = []
    for i, view in enumerate(views):
        ax = fig.add_subplot(rows, columns, i + 1)
        axes.append(ax)
        mask = baseline if view["role"] == "baseline" else candidate
        draw_slice(ax, ct, mask, spacing_zyx=spacing_zyx, view=view, overlay=overlay)
        if original_point is not None and 'original_point_zyx' not in view:
            draw_reference(ax, view, original_point)
    return save_figure(fig, axes, views, path,
        title=('Red star: original cue | Red +: selected positive seed | Cyan: prediction | Grid: 10 mm'
               + ('\nRows: baseline 200mm, baseline adaptive, candidate 200mm, candidate adaptive. '
                  'Columns: sagittal, coronal, axial. Matched slices/FOV across masks.'
                  if len(views) == 12 and columns == 3 else '')))
