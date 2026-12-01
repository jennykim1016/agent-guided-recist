"""Concise complete public explanations, with non-mutating quality telemetry."""
import copy
import json

SOFT_TARGET = 300
HARD_LIMIT = 4096
PROSE_FIELDS = {'reason', 'rationale', 'overall', 'diagnosis', 'tissue_at_seed',
                'uncertainties', 'point_reason', 'mask_reason', 'evidence_and_uncertainty'}
LEGACY_INSTRUCTION = ('Keep each prose field within 1200 characters; use concise CT evidence. '
                      'The schema bounds format and verbosity, not which clinical judgment or action to choose.')
INSTRUCTION = (
    'Write each explanation in one or two short, complete English sentences, aiming for at most '
    '300 characters per prose field. State the decisive visible evidence and its implication, '
    'then stop with terminal punctuation. Do not repeat the question, write a length note, or '
    'continue after the explanation is complete. This is a soft concision target, not a reason '
    'to omit necessary uncertainty or evidence. The 4096-character schema ceiling is an emergency '
    'safety limit, not a length to fill. These writing instructions do not change the clinical '
    'criteria, available actions, coordinates, scores, or required response fields.'
)


def prepare_concise_prompt(prompt, bound_schema):
    marker = '\nRequired response schema:\n'
    if marker not in prompt:
        return prompt
    before, after = prompt.split(marker, 1)
    schema, end = json.JSONDecoder().raw_decode(after)
    schema = copy.deepcopy(schema)

    def remove_injected_legacy_limit(value):
        if isinstance(value, dict):
            if (value.get('type') == 'string' and 'enum' not in value and 'const' not in value
                    and value.get('maxLength') == 1200):
                del value['maxLength']
            for child in value.values():
                remove_injected_legacy_limit(child)
        elif isinstance(value, list):
            for child in value:
                remove_injected_legacy_limit(child)

    remove_injected_legacy_limit(schema)
    before = before.replace(LEGACY_INSTRUCTION, '').replace(INSTRUCTION, '').rstrip()
    return before + '\n' + INSTRUCTION + marker + json.dumps(bound_schema(schema)) + after[end:]


def audit_response(value, hard_limit=HARD_LIMIT):
    """Flag surface symptoms only; never edit text or validate clinical correctness."""
    fields = []

    def visit(item, path=''):
        if isinstance(item, dict):
            for key, child in item.items():
                location = path + '.' + key if path else key
                if key in PROSE_FIELDS and isinstance(child, str):
                    terminal = child.rstrip().rstrip('\"\'’”)]}').rstrip()
                    fields.append(dict(path=location, characters=len(child),
                        exceeds_soft_target=len(child) > SOFT_TARGET,
                        near_hard_limit=len(child) >= hard_limit - 32,
                        missing_terminal_punctuation=bool(terminal) and terminal[-1] not in '.!?',
                        empty=not child.strip()))
                else:
                    visit(child, location)
        elif isinstance(item, list):
            for index, child in enumerate(item):
                visit(child, f'{path}[{index}]')

    visit(value)
    return dict(soft_target=SOFT_TARGET, hard_limit=hard_limit, fields=fields,
                field_count=len(fields),
                near_hard_limit_count=sum(f['near_hard_limit'] for f in fields),
                missing_terminal_punctuation_count=sum(f['missing_terminal_punctuation'] for f in fields),
                exceeds_soft_target_count=sum(f['exceeds_soft_target'] for f in fields),
                note='Surface heuristics only: punctuation does not prove semantic completeness. No response text or decisions were modified.')


def audit_response_text(text):
    try:
        return audit_response(json.loads(text))
    except ValueError as exc:
        return dict(parse_error=str(exc), note='No text repair was applied.')
