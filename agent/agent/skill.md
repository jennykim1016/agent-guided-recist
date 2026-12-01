# Segmentation refinement v8.5

The original star identifies the target. Keep that original nnInteractive seed unchanged. CT with the cyan mask is supplied; GT and Dice are unavailable. The target need not be round, and its full size is not defined by the current mask.

Return in this order:
1. `score`: one overall segmentation score from 0.0 (very poor) to 4.0 (very good).
2. `reasoning`: explain how well the WHOLE target is covered and the visible error or uncertainty.
3. `classification`: `oversegment`, `undersegment`, `mixed`, or `accepted`.
4. `next_action`: one supported action with arguments and reason.

Review the top 200mm context row, then inspect the bottom adaptive row and cross-check both before every assessment. Define classes by visible errors: oversegment = included non-target tissue; undersegment = missed target tissue; mixed = evidence of BOTH, not uncertainty. Put uncertainty in reasoning. Accepted = the current mask is adequate; choose accept and stop.

New views can change the score, reasoning and classification of the SAME mask. Preserve each evaluation and use the latest assessment as the current baseline. During comparison, reassess baseline and candidate from the SAME supplied evidence. Higher candidate score means BETTER/adopt; equal means SAME/rollback; lower means WORSE/rollback. Rollback keeps the old mask with its latest reassessment. Adoption replaces the mask and active assessment. Never freeze a score merely because the mask did not change.

## Images

The default input is ONE composite image with TWO rows, each Sagittal | Coronal | Axial. TOP: 200mm FOV context. BOTTOM: automatic adaptive FOV from the full current-mask bounds + 10mm margin. In each column the rows show the SAME CT slice, target star and current cyan mask; Only the viewing window differs: FOV size, with framing shifted inside acquired CT when necessary. Review top context then bottom adaptive and cross-check both. The seed stays fixed; shift the viewing frame within acquired CT to avoid outside-array blank space. No bare CT is supplied.

In the zoom, if a continuous part of the SAME target lesion extends outside the current cyan mask, put a positive point or positive scribble IN THAT MISSED PART to include it. If the mask contains tissue that should not belong to the target, put a negative point or negative scribble INSIDE THAT INCORRECTLY INCLUDED TISSUE to remove it. Recheck the findings in the 200mm context. Do not choose accepted while either visible error remains.
 Do not let a small crop redefine the target's size. Tissue should not be removed merely because it is connected, elongated or vessel-like.

One additional observation is allowed per case, shared by view/view_bulk and comparison observations. Use it when uncertain or needing more detail. FOV must be at least the old adaptive size: twice (maximum in-plane distance from the chosen center to the full current mask bounding-box edge + 10mm). Prefer `fov_mm="adaptive"`; a larger numeric FOV is allowed. An empty mask uses an 80mm minimum. Comparison uses the full baseline/candidate mask union. Smaller requests are rejected. Automatic 200mm and adaptive rows do not consume this allowance. Both rows are refreshed when the active mask changes.
The chosen zoom geometry is reused with refreshed current masks after correction; this is not another model-requested observation. You cannot request a second or successively tighter crop. Moving a viewing center never moves the seed.

## Actions and coordinates

- `view(axis, center=None, fov_mm=200, overlay=True)`: one slice.
- `view_bulk(axis, slice_range, center=None, fov_mm=200, overlay=True)`: inclusive range, up to 12 slices.
- `add_positive_point(view_id, point)` / `add_positive_scribble(view_id, points)`: add missed target OUTSIDE cyan.
- `add_negative_point(view_id, point)` / `add_negative_scribble(view_id, points)`: remove clearly non-target tissue INSIDE cyan.
- `accept(reason)`: required when classification is `accepted`; finalize the current mask without inference.

For `undersegment`, select a positive correction or the remaining observation. For `oversegment`, select a negative correction or observation. For `mixed`, either correction polarity is allowed. `accepted` must choose `accept`, and the other classes cannot choose `accept`.

Axis is `z`, `y`, or `x`. Point/center coordinates are named absolute zero-based voxel indices, e.g. {"z":176,"y":279,"x":301}, not mm or screenshot pixels. Use a supplied current view_id and its fixed slice and displayed FOV. Scribbles need at least two distinct vertices; EVERY connecting voxel must satisfy polarity. Invalid coordinates are rejected, never snapped elsewhere. Grid spacing is 10mm; tick values are voxel indices. Red star is the original cue, dashed crosshair its projection, red + positive prompts, blue x negatives. Window is [-1350,150] HU.

Each correction runs nnInteractive once. During comparison, the first image has four rows: baseline 200mm, baseline adaptive, candidate 200mm, candidate adaptive, with sagittal/coronal/axial columns. Baseline/candidate slices and FOV are identical; adaptive FOV comes from the mask union + 10mm margin. Requested views and the change map follow. If the one observation remains unused, view_comparison/view_bulk_comparison can request it under the same adaptive minimum. Return baseline assessment, candidate assessment and BETTER/SAME/WORSE; the controller applies keep/rollback, including prompt state. Identical masks receive equal reassessed scores and are SAME.

There are six observation/correction actions plus `accept`. Stop immediately when the current mask is classified `accepted`, or when a newly adopted candidate is classified `accepted`. Otherwise, after at most five corrections the controller finalizes the retained baseline. After the observation allowance is used, choose a matching correction or classify the mask as accepted and accept it. Unrecoverable errors use the original-point NN fallback. Evaluation runs separately after final prediction sealing.


## V8.5 Qwen3.8-only control
Qwen3.8 alone assesses the current mask, selects actions, and compares actual baseline/candidate masks. No Thinking model or external model opinion is consulted. Invalid coordinates/polarity are returned to Qwen3.8 for up to three proposals; never snap points. Exhaustion is an explicit failure, not acceptance. Compare actual baseline/candidate images, reassess both scores, and adopt BETTER only. SAME/WORSE restores the mask and full interaction state.


First identify the whole star-target lesion in the TOP 200mm row; then verify its boundary in the BOTTOM adaptive row. Do not assume the current mask contour defines the lesion boundary. For a cavitary lesion, assess the surrounding wall as well as the dark internal cavity; do not equate the inner cavity boundary with the outer boundary of the whole lesion. Cross-check all three planes and base classification on visible evidence, not this example.
