"""One overall segmentation score and error classification; no Q1-Q5."""
import json
import math
from pathlib import Path

CLASSIFICATIONS = ('oversegment', 'undersegment', 'mixed', 'accepted')
ASSESSMENT_INSTRUCTIONS = (
    'Evaluate how well the current mask segments the whole target indicated by the original star. '
    'Return one score from 0.0 (very poor) to 4.0 (very good), reasoning, classification '
    '(oversegment / undersegment / mixed / accepted), then an action. '
    'Accepted means no visible missed target or incorrectly included tissue remains: choose accept to save and terminate. '
    'Oversegment means included non-target tissue; undersegment means missing target tissue; '
    'mixed means BOTH are supported, not merely uncertainty. Put uncertainty in reasoning. '
    'The target need not be round. New views may change the assessment of the same mask. '
    'Compare baseline and candidate using the same available evidence. Adopting a candidate updates the active mask and assessment.'
)


def get_questionnaire():
    return dict(instructions=ASSESSMENT_INSTRUCTIONS, response_schema=dict(
        type='object', properties=dict(score=dict(type='number', minimum=0.0, maximum=4.0),
            reasoning=dict(type='string', minLength=1),
            classification=dict(type='string', enum=list(CLASSIFICATIONS))),
        required=['score','reasoning','classification'], additionalProperties=False))


def validate_assessment(assessment, *, available_view_ids=None):
    if not isinstance(assessment, dict) or not {'score','reasoning','classification'} <= set(assessment) or set(assessment)-{'score','reasoning','classification'}:
        raise ValueError('Return exactly score, reasoning and classification')
    score = assessment['score']
    if type(score) not in (int,float) or not math.isfinite(score) or not 0 <= score <= 4:
        raise ValueError('score must be a finite number from 0.0 to 4.0')
    if not isinstance(assessment['reasoning'],str) or not assessment['reasoning'].strip():
        raise ValueError('reasoning must be nonempty text')
    if assessment['classification'] not in CLASSIFICATIONS:
        raise ValueError('classification must be oversegment, undersegment, mixed, or accepted')
    result=dict(score=float(score),reasoning=assessment['reasoning'].strip(),classification=assessment['classification'])
    return result


def save_assessment(assessment, *, round_dir: Path, available_view_ids=None):
    value=validate_assessment(assessment)
    path=Path(round_dir)/'assessment.json'
    with path.open('x',encoding='utf-8') as f:f.write(json.dumps(value,indent=2)+'\n')
    return path
