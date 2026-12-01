"""V8.5: one Qwen3.8 model, no Thinking inference."""
import copy
import hashlib
import json
from pathlib import Path

from jsonschema import Draft202012Validator

MARKER = '\nRequired response schema:\n'
AGREEMENT_REASON_LIMIT = 1024  # Avoid the transport's legacy 1200 -> 4096 rewrite.


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def fingerprint(paths):
    return [dict(path=str(Path(p).resolve()), sha256=hashlib.sha256(Path(p).read_bytes()).hexdigest())
            for p in paths]


def parse_instance(raw):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError('Duplicate JSON key: ' + key)
            result[key] = value
        return result
    def reject(value):
        raise ValueError('Non-finite JSON number: ' + value)
    return json.loads(raw, object_pairs_hook=unique, parse_constant=reject)


def schema_validator(schema):
    """Drafts are proposals: check structure here, action semantics at final review."""
    checker = Draft202012Validator(schema)
    def validate(raw):
        value = parse_instance(raw)
        errors = sorted(checker.iter_errors(value), key=lambda e: str(list(e.path)))
        if errors:
            raise ValueError('Response schema: ' + errors[0].message)
        return value
    return validate


class ProposalValidationExhausted(RuntimeError):
    """The model could not supply an executable proposal within the fixed budget."""


def is_comparison_schema(schema):
    if {'baseline_assessment', 'candidate_assessment', 'verdict'} <= set(schema.get('properties', {})):
        return True
    return any(is_comparison_schema(part) for part in schema.get('oneOf', []))


class ConsultingClient:
    """Compatibility adapter for the Qwen3.8-only control; never constructs an advisor."""
    def __init__(self, primary_spec, advisor_spec, runtime_dir, *, primary=None, advisor=None,
                 vlm_placement='sequential_gpu1', max_proposal_attempts=3):
        if vlm_placement not in ('split','sequential_gpu1'):raise ValueError('Unknown VLM placement')
        if advisor is not None:raise ValueError('V8.5 must not receive a Thinking client')
        if type(max_proposal_attempts) is not int or not 1<=max_proposal_attempts<=3:
            raise ValueError('max_proposal_attempts must be 1..3')
        if primary is None:
            from resident_models import ResidentClient
            primary=ResidentClient(primary_spec,'cuda:1' if vlm_placement=='sequential_gpu1' else 'cuda:0',runtime_dir)
        self.primary=primary;self.max_proposal_attempts=max_proposal_attempts
        self.runtime_dir=Path(runtime_dir);self.runtime_dir.mkdir(parents=True,exist_ok=True)
    def start_conversation(self,prompt):self.primary.start_conversation(prompt)
    def record_tool_result(self,name,result):self.primary.record_tool_result(name,result)
    def save_history(self,path):self.primary.save_history(path)
    def ask(self,prompt,image_paths,folder,validator,max_new_tokens=None):
        head,tail=prompt.split(MARKER,1);schema,end=json.JSONDecoder().raw_decode(tail)
        if tail[end:].strip():raise ValueError('Unexpected text after request schema')
        folder=Path(folder);folder.mkdir(parents=True,exist_ok=False);images=fingerprint(image_paths)
        comparison=is_comparison_schema(schema)
        def check_images():
            if fingerprint(image_paths)!=images:raise RuntimeError('Images changed during V8.5 review')
        save(folder/'input_contract.json',dict(version='v8.5',images=images,
            thinking_calls=0,independent_second_model=False,max_proposal_attempts=self.max_proposal_attempts,
            stage='candidate_comparison' if comparison else 'current_mask_diagnosis_and_action'))
        if comparison:
            selected=self.primary.ask(prompt,image_paths,folder/'01_qwen38_comparison',validator,max_new_tokens)
            check_images();save(folder/'single_model_review.json',dict(model='qwen38',thinking_calls=0,
                stage='actual_candidate_comparison',response=selected,images=images))
            save(folder/'response.json',selected);return selected
        structural=schema_validator(schema);proposals=[]
        for attempt in range(self.max_proposal_attempts):
            request=prompt
            if proposals:
                last=proposals[-1]
                feedback=dict(error=last['error'],classification=last['proposal'].get('classification'),
                              next_action=last['proposal'].get('next_action'))
                request=(head+'\nV8.5 executable proposal validation failed. No correction was executed. '
                    'Reinspect the SAME images. Correct coordinates, fixed slice, visible FOV and polarity. '
                    'All positive prompt voxels must be outside cyan; all negative prompt voxels inside cyan. '
                    'Do not accept merely to bypass validation; use the remaining observation if necessary. '
                    'Validation feedback:\n'+json.dumps(feedback)+MARKER+json.dumps(schema))
            raw=self.primary.ask(request,image_paths,folder/f'01_qwen38_proposal_{attempt+1:02d}',structural,max_new_tokens)
            check_images()
            try:selected=validator(json.dumps(raw,allow_nan=False))
            except ValueError as exc:
                proposals.append(dict(attempt=attempt+1,proposal=raw,valid=False,error=str(exc)))
                save(folder/'proposal_validation.json',proposals);continue
            proposals.append(dict(attempt=attempt+1,proposal=raw,valid=True))
            save(folder/'proposal_validation.json',proposals)
            save(folder/'single_model_review.json',dict(model='qwen38',thinking_calls=0,
                stage='current_mask',response=selected,images=images,full_semantic_validation_passed=True))
            save(folder/'response.json',selected);return selected
        save(folder/'proposal_failure.json',dict(status='validation_exhausted',accepted=False,
            correction_executed=False,attempts=len(proposals),last_error=proposals[-1]['error']))
        raise ProposalValidationExhausted('Qwen3.8 proposal validation exhausted: '+proposals[-1]['error'])
