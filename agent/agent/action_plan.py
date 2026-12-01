"""Schemas and validation for one model-selected action and its rationale."""
import math

import numpy as np
if __package__:
    from .named_coordinates import model_action_schema, normalize_action
    from .observation_policy import check_request
    from .view_geometry import slice_indices
else:
    from named_coordinates import model_action_schema, normalize_action
    from observation_policy import check_request
    from view_geometry import slice_indices

CORRECTIONS = ("add_positive_point", "add_negative_point", "add_positive_scribble", "add_negative_scribble")
ACTION_NAMES = ("view", "view_bulk", *CORRECTIONS, "accept")


def action_schema(*, allow_observations=True):
    integer = dict(type="integer", minimum=0)

    def coordinates(n):
        return dict(type="array", minItems=n, maxItems=n, items=integer)

    properties = dict(axis=dict(type="integer", enum=[0, 1, 2]), center=dict(anyOf=[coordinates(3), dict(type="null")]),
                      fov_mm=dict(anyOf=[dict(type="number", exclusiveMinimum=0), dict(const="adaptive")]),
                      overlay=dict(type="boolean", const=True))
    alternatives = []
    for name in ACTION_NAMES:
        if name in ("view", "view_bulk"):
            args = dict(properties)
            required = ["axis"]
            if name == "view_bulk":
                args["slice_range"] = coordinates(2)
                required.append("slice_range")
        elif name in CORRECTIONS:
            key = "points_hv" if "scribble" in name else "point_hv"
            args = dict(view_id=dict(type="string", minLength=1))
            args[key] = dict(type="array", minItems=2, items=coordinates(2)) if "scribble" in name else coordinates(2)
            required = ["view_id", key]
        else:
            args = dict(reason=dict(type="string", minLength=1), uncertainties=dict(type="string"))
            required = ["reason"]
        alternatives.append(dict(type="object", properties={
            "name": dict(const=name),
            "arguments": dict(type="object", properties=args, required=required, additionalProperties=False),
            "reason": dict(type="string", minLength=1),
        }, required=["name", "arguments", "reason"], additionalProperties=False))
    if not allow_observations:
        alternatives = [a for a in alternatives if a["properties"]["name"]["const"] not in ("view", "view_bulk")]
    return model_action_schema(dict(oneOf=alternatives))


def reject_repeated_point(name, point_zyx, baseline_round, attempts):
    for previous in attempts:
        if (previous.get("baseline_round") == baseline_round and previous.get("action") == name
                and previous.get("coordinates_zyx") == list(point_zyx)):
            raise ValueError(f"Duplicate {name} at {list(point_zyx)} on baseline round {baseline_round}. "
                             "This point was already attempted. Choose a different location or action, "
                             "or request another view with a different FOV or slice.")


def prompt_coordinates(points_hv, panel):
    coordinates = np.zeros((len(points_hv), 3), dtype=np.int64)
    coordinates[:, panel["axis"]] = panel["index"]
    coordinates[:, panel["horizontal_axis"]] = np.asarray(points_hv)[:, 0]
    coordinates[:, panel["vertical_axis"]] = np.asarray(points_hv)[:, 1]
    return coordinates


def prompt_voxels(coordinates):
    if len(coordinates) == 1:
        return coordinates
    lines = [np.rint(np.linspace(start, end, int(np.abs(end - start).max()) + 1)).astype(int)
             for start, end in zip(coordinates[:-1], coordinates[1:])]
    return np.unique(np.concatenate(lines), axis=0)


def validate_prompt_region(coordinates, mask, *, positive):
    voxels = prompt_voxels(coordinates)
    inside = np.asarray(mask)[tuple(voxels.T)] != 0
    invalid = inside if positive else ~inside
    if invalid.any():
        location = voxels[np.flatnonzero(invalid)[0]].tolist()
        rule = "outside" if positive else "inside"
        polarity = "Positive" if positive else "Negative"
        raise ValueError(f"{polarity} corrections must be entirely {rule} the current cyan mask; "
                         f"invalid voxel [z, y, x] = {location}. Choose another location or request a view. "
                         "Positive prompts belong in missing target tissue; negative prompts belong in "
                         "incorrectly included non-target tissue.")


def validate_action_plan(plan, *, panels, shape, history=None, mask=None):
    plan = normalize_action(plan, panels)
    if not isinstance(plan, dict) or set(plan) != {"name", "arguments", "reason"}:
        raise ValueError("next_action requires name, arguments and reason")
    name, args, reason = (plan[k] for k in ("name", "arguments", "reason"))
    if name not in ACTION_NAMES or not isinstance(args, dict) or not isinstance(reason, str) or not reason.strip():
        raise ValueError("Invalid action name, arguments or reason")

    def indices(value, n):
        return isinstance(value, (list, tuple)) and len(value) == n and all(type(v) is int and v >= 0 for v in value)

    if name in ("view", "view_bulk"):
        required = {"axis", "slice_range"} if name == "view_bulk" else {"axis"}
        if not required <= set(args) or set(args) - (required | {"center", "fov_mm", "overlay"}):
            raise ValueError("Unexpected or missing observation arguments")
        if type(args["axis"]) is not int or args["axis"] not in (0, 1, 2):
            raise ValueError("axis must be 0, 1 or 2")
        if args.get("center") is not None and (not indices(args["center"], 3) or any(v >= s for v, s in zip(args["center"], shape))):
            raise ValueError("center must be in-bounds integer [z, y, x]")
        if "slice_range" in args:
            bounds = args["slice_range"]
            if not indices(bounds, 2) or not bounds[0] <= bounds[1] < shape[args["axis"]]:
                raise ValueError("slice_range must be an inclusive in-bounds range")
        fov = args.get("fov_mm", 200)
        if fov != "adaptive" and (type(fov) not in (int, float) or not math.isfinite(fov) or fov <= 0):
            raise ValueError("Invalid fov_mm")
        if args.get("overlay", True) is not True:
            raise ValueError("v5 observation tools require the current mask overlay")
        if history and 'observation_policy' in history:
            policy=history['observation_policy']
            if policy['remaining'] <= 0:
                raise ValueError('The one additional observation is already used')
            if mask is not None:
                center=args.get('center') or history['original_point_zyx']
                check_request(args['axis'],center,history['spacing_zyx_mm'],mask,fov,policy['used'])
    elif name in CORRECTIONS:
        key = "points_hv" if "scribble" in name else "point_hv"
        if (set(args) != {"view_id", key} or not isinstance(args["view_id"], str)
                or args["view_id"] not in {p["view_id"] for p in panels}):
            raise ValueError("Correction must cite a provided view_id and use its coordinate argument")
        points = args[key] if "scribble" in name else [args[key]]
        if (not isinstance(points, (list, tuple)) or not points or any(not indices(p, 2) for p in points)
                or ("scribble" in name and len({tuple(p) for p in points}) < 2)):
            raise ValueError("Invalid integer point/scribble vertices")
        panel = next(p for p in panels if p["view_id"] == args["view_id"])
        if not {"horizontal_axis", "vertical_axis", "horizontal_limits", "vertical_limits"} <= set(panel):
            raise ValueError("The cited correction panel requires axis and displayed-limit metadata")
        for h, v in points:
            if h >= shape[panel["horizontal_axis"]] or v >= shape[panel["vertical_axis"]]:
                raise ValueError("Correction is outside the original CT array")
            for value, limits in ((h, panel["horizontal_limits"]), (v, panel["vertical_limits"])):
                if not min(limits) <= value <= max(limits):
                    raise ValueError("Correction is outside the cited panel's displayed field of view")
        if history is not None or mask is not None:
            coordinates = prompt_coordinates(points, panel)
            if name.endswith("_point") and history is not None:
                reject_repeated_point(name, coordinates[0], history["baseline_round"], history.get("attempt_history", []))
            if mask is not None:
                if tuple(mask.shape) != tuple(shape):
                    raise ValueError("Current mask shape differs from CT shape")
                validate_prompt_region(coordinates, mask, positive=name.startswith("add_positive"))
    else:
        if set(args)-{'reason','uncertainties'} or not isinstance(args.get('reason'),str) or not args['reason'].strip():
            raise ValueError('accept requires a nonempty reason')
        if 'uncertainties' in args and not isinstance(args['uncertainties'],str):
            raise ValueError('accept uncertainties must be text')
    return dict(name=name, arguments=dict(args), reason=reason.strip())


COMPARISON_ACTIONS = ("view_comparison", "view_bulk_comparison")


def comparison_action_schema():
    alternatives = action_schema()["oneOf"][:2]
    for spec, name in zip(alternatives, COMPARISON_ACTIONS):
        spec["properties"]["name"]["const"] = name
    return dict(oneOf=alternatives)


def validate_comparison_action(plan, *, shape):
    if not isinstance(plan, dict) or plan.get("name") not in COMPARISON_ACTIONS:
        raise ValueError("Comparison observations require view_comparison or view_bulk_comparison")
    mapped = dict(plan, name=plan["name"].removesuffix("_comparison"))
    validated = validate_action_plan(mapped, panels=[], shape=shape)
    return dict(validated, name=plan["name"])
