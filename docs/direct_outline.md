# Direct boundary prediction for Figure 1H

This was a post hoc illustration of one lesion on one axial slice, separate from
the cohort analyses. It was not a cohort-level standalone-VLM comparator and was
not assigned a three-dimensional Dice value.

Qwen3.8-27B received a 120 × 120-mm axial CT crop at 512 × 512 pixels, with a lung
window of −1350 to 150 HU and a green localization cross. Reference masks and
segmentation-model predictions were not supplied.

## User prompt verbatim

```text
this is an axial CT image with a lung lesion indicated with the green interior point. draw the visible boundary of this lesion
```

## System message verbatim

```text
Return the drawn boundary as ONLY JSON: {"vertices":[[x,y],...],"reason":"brief explanation"}. List polygon vertices in boundary order without repeating the first. Use normalized image-edge coordinates: top-left=(0,0), bottom-right=(1000,1000), x right, y down.
```

Both messages were supplied in one generation, using seed 42, `do_sample=False`,
`num_beams=1`, `enable_thinking=False`, and at most 2400 new tokens. This
single-slice generation configuration differs from the agent transport.

The returned normalized coordinates were mapped to the CT crop. Vertices were
connected in their returned order and the polygon was closed without boundary
adjustment. The model produced a text-based coordinate sequence, not a directly
generated image.

The displayed short-prompt call followed an earlier detailed-prompt illustration
on the same lesion. Both outputs were retained; Figure 1H displays the later
short-prompt output.
