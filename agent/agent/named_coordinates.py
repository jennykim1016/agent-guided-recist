"""Model-facing named voxel coordinates; internal v2 API remains unchanged."""
import copy

AXES = ('z', 'y', 'x')


def point_schema():
    return dict(type='object', properties={key: dict(type='integer', minimum=0) for key in AXES},
                required=list(AXES), additionalProperties=False)


def as_zyx(value):
    if not isinstance(value, dict) or set(value) != set(AXES):
        raise ValueError('Point must contain exactly named integer keys z, y, x')
    if any(type(value[key]) is not int or value[key] < 0 for key in AXES):
        raise ValueError('Named voxel coordinates must be nonnegative integers')
    return [value[key] for key in AXES]


def model_action_schema(legacy):
    schema = copy.deepcopy(legacy)
    for choice in schema['oneOf']:
        name = choice['properties']['name']['const']
        args = choice['properties']['arguments']
        if name in ('view', 'view_bulk'):
            args['properties']['axis'] = dict(type='string', enum=list(AXES))
            args['properties']['center'] = dict(anyOf=[point_schema(), dict(type='null')])
        elif name.startswith('add_'):
            old = 'points_hv' if 'scribble' in name else 'point_hv'
            new = 'points' if 'scribble' in name else 'point'
            del args['properties'][old]
            args['properties'][new] = (dict(type='array', minItems=2, items=point_schema())
                                       if new == 'points' else point_schema())
            args['required'] = ['view_id', new]
    return schema


def normalize_action(plan, panels):
    """Validate fixed slice explicitly before adapting to the existing validator."""
    plan = copy.deepcopy(plan)
    if not isinstance(plan, dict) or not isinstance(plan.get('arguments'), dict):
        return plan
    args = plan['arguments']
    if isinstance(args.get('axis'), str):
        if args['axis'] not in AXES:
            raise ValueError('axis must be z, y, or x')
        args['axis'] = AXES.index(args['axis'])
    if isinstance(args.get('center'), dict):
        args['center'] = as_zyx(args['center'])
    if 'point' not in args and 'points' not in args:
        return plan  # Existing internal calls can continue to use the legacy API.
    key = 'points' if 'points' in args else 'point'
    expected = {'view_id', key}
    if set(args) != expected:
        raise ValueError('Named correction requires only view_id and point/points')
    panel = next((p for p in panels if p['view_id'] == args.get('view_id')), None)
    if panel is None:
        raise ValueError('Correction must cite a supplied view_id')
    points = args[key] if key == 'points' else [args[key]]
    if not isinstance(points, list) or not points:
        raise ValueError('points must be a nonempty list')
    zyx = [as_zyx(p) for p in points]
    if any(p[panel['axis']] != panel['index'] for p in zyx):
        raise ValueError(f"Point must lie on the cited panel: {AXES[panel['axis']]}={panel['index']}")
    mapped = [[p[panel['horizontal_axis']], p[panel['vertical_axis']]] for p in zyx]
    del args[key]
    args['points_hv' if key == 'points' else 'point_hv'] = mapped if key == 'points' else mapped[0]
    return plan
