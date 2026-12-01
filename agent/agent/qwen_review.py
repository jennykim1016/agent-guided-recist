"""Overall segmentation assessment and relative candidate scoring."""
import json
from pathlib import Path
if __package__:
    from .action_plan import action_schema, validate_action_plan, comparison_action_schema, validate_comparison_action
    from .comparison_views import comparison_panels
    from .config import DEFAULT_SKILL, MODELS
    from .questionnaire import get_questionnaire, save_assessment, validate_assessment
else:
    from action_plan import action_schema, validate_action_plan, comparison_action_schema, validate_comparison_action
    from comparison_views import comparison_panels
    from config import DEFAULT_SKILL, MODELS
    from questionnaire import get_questionnaire, save_assessment, validate_assessment


def parse_json(raw):
    def unique(pairs):
        value={}
        for k,v in pairs:
            if k in value:raise ValueError('Duplicate JSON key: '+k)
            value[k]=v
        return value
    def finite(v):raise ValueError('Nonfinite JSON number: '+v)
    return json.loads(raw,object_pairs_hook=unique,parse_constant=finite)


def validate_comparison(response, view_ids=None, *, identical=False, baseline_score=None):
    if not isinstance(response,dict) or set(response)!={'baseline_assessment','candidate_assessment','verdict'}:
        raise ValueError('Return baseline_assessment, candidate_assessment and verdict')
    baseline=validate_assessment(response['baseline_assessment'])
    assessment=validate_assessment(response['candidate_assessment'])
    verdict=response['verdict']
    if verdict not in ('BETTER','SAME','WORSE'):raise ValueError('Invalid comparison verdict')
    if identical and verdict!='SAME':raise ValueError('Identical masks must be SAME')
    delta=assessment['score']-baseline['score']
    expected='SAME' if abs(delta)<1e-9 else 'BETTER' if delta>0 else 'WORSE'
    if verdict!=expected:raise ValueError('Relative score must agree with BETTER / SAME / WORSE')
    return dict(baseline_assessment=baseline,candidate_assessment=assessment,verdict=verdict)


class QwenReviewer:
    def __init__(self, model_path=None, device='cuda:1', skill=DEFAULT_SKILL, *, client=None, model=None):
        self.skill=Path(skill);text=self.skill.read_text()
        if not text.strip():raise ValueError('Skill must not be empty')
        if client is None:
            if __package__:
                from .qwen_client import QwenClient
            else:
                from qwen_client import QwenClient
            client=QwenClient(model_path,device,model=model)
        self.client=client;self.case_context=None
        self.client.start_conversation(text+'\nReturn a JSON instance matching the current response schema.\n'+get_questionnaire()['instructions'])

    def record_tool_result(self,name,result,path):
        self.client.record_tool_result(name,result);self.client.save_history(path)

    def _ask(self,task,image_paths,context,schema,validator,folder):
        folder=Path(folder);folder.mkdir(exist_ok=True)
        n=1
        while (folder/f'call_{n:03d}').exists():n+=1
        prompt=('## Current evaluation request\n'+task+'\nImage context and metadata:\n'+json.dumps(context)
                +'\nRequired response schema:\n'+json.dumps(schema))
        return self.client.ask(prompt,image_paths,folder/f'call_{n:03d}',validator)


    def assess_initial(self,initial_views,round_dir,*,observations=(),context=None,current_mask=None):
        round_dir=Path(round_dir)
        if (round_dir/'assessment.json').exists():raise FileExistsError('Assessment already exists')
        history=dict(context or {})
        history.setdefault('baseline_round',initial_views.get('baseline_round',0))
        history.setdefault('original_point_zyx',initial_views['original_point_zyx'])
        history.setdefault('spacing_zyx_mm',initial_views['spacing_zyx_mm'])
        history.setdefault('observation_policy',dict(used=len(observations),remaining=max(0,1-len(observations))))
        self.case_context=history
        panels=initial_views.get('zoom_panels',[])+list(initial_views['input_panels'])+[p for o in observations for p in o['panels']]
        schema=get_questionnaire()['response_schema']
        schema['properties']['next_action']=action_schema(allow_observations=history['observation_policy']['remaining']>0)
        schema['required'].append('next_action')
        def validate(raw):
            value=parse_json(raw)
            if not isinstance(value,dict) or 'next_action' not in value:raise ValueError('Return score, reasoning, classification and next_action')
            result=validate_assessment({k:v for k,v in value.items() if k!='next_action'})
            result['next_action']=validate_action_plan(value['next_action'],panels=panels,
                shape=initial_views['array_shape_zyx'],history=history,mask=current_mask)
            name=result['next_action']['name'];classification=result['classification']
            if (classification=='accepted') != (name=='accept'):
                raise ValueError('classification accepted requires action accept; other classifications cannot accept')
            if classification=='oversegment' and name.startswith('add_positive'):
                raise ValueError('oversegment requires a negative correction or observation')
            if classification=='undersegment' and name.startswith('add_negative'):
                raise ValueError('undersegment requires a positive correction or observation')
            return result
        zooms=([initial_views['zoom_image_path']] if initial_views.get('zoom_image_path') else [])+[o['image_path'] for o in observations]
        images=[initial_views['input_image_path']]+zooms
        task=('Return score (0.0-4.0), reasoning, classification (oversegment / undersegment / mixed / accepted), then one next_action. '
              'The first image has TWO rows and THREE columns: TOP = 200mm context; BOTTOM = adaptive views '
              '(full current-mask bounds + 10mm margin). Columns are sagittal, coronal, axial. '
              'Within each column, both rows show the SAME CT slice, SAME star target and SAME current cyan mask; Only the viewing window differs (FOV size; framing may shift to stay within acquired CT). '
              'Review the top 200mm row for whole-target context, then the bottom adaptive row for its boundary, '
              'and cross-check both before choosing the score, classification and action. '
              'Adaptive views are already supplied; their small-mask crop is not proof of the target size. '
              'State which tissue is missed or incorrectly included and where. Uncertainty alone does not justify mixed; mixed needs evidence of both errors. '
              'The original star identifies the target, not its size. A small rounded mask need not cover the whole lesion. '
              'If classification is accepted, choose accept with a reason to save the current mask and terminate. '
              'Otherwise explain the error and choose a matching correction (positive for undersegment, negative for oversegment, either for mixed). '
              'New views may change the score and classification of the same mask; use the latest assessment as the comparison baseline. Choose a correction, '
              'or use the one additional view/view_bulk if still available. Its FOV must be at least adaptive '
              '(full current mask bounds + 10mm margin); prefer fov_mm="adaptive". No second observation is allowed. '
              'In the zoom, if a continuous part of the SAME target lesion extends outside the current cyan mask, '
              'place a positive point or positive scribble in that missed part to include it. '
              'If the cyan mask contains tissue that should not belong to the target, place a negative point or negative scribble '
              'inside that incorrectly included tissue to remove it. Recheck both findings in the 200mm context. '
              'Do not choose accepted while either visible error remains. '
              'Do not remove tissue just because it is connected, elongated or vessel-like. '
              'Use named integer voxel coordinates and a supplied current view_id. All scribble voxels must satisfy polarity.')
        response=self._ask(task,images,dict(initial_views=initial_views,additional_observations=list(observations),history=history,
            image_order='first image: top 200mm context, bottom adaptive; requested additional views follow'),schema,validate,round_dir/'qwen_initial')
        path=round_dir/'assessment.json'
        with path.open('x') as f:f.write(json.dumps(response,indent=2,allow_nan=False)+'\n')
        return dict(assessment_path=str(path),assessment=response)

    def compare(self,metadata_path,round_dir,*,observation_tools=None):
        metadata_path=Path(metadata_path);metadata=json.loads(metadata_path.read_text());round_dir=Path(round_dir)
        if any((round_dir/n).exists() for n in ('assessment.json','comparison.json')):raise FileExistsError('Comparison already exists')
        baseline=validate_assessment({k:v for k,v in metadata['baseline_assessment'].items() if k!='next_action'})
        schema=dict(type='object',properties=dict(baseline_assessment=get_questionnaire()['response_schema'],candidate_assessment=get_questionnaire()['response_schema'],
            verdict=dict(type='string',enum=['BETTER','SAME','WORSE'])),required=['baseline_assessment','candidate_assessment','verdict'],additionalProperties=False)
        identical=all(metadata['changes'][k]['voxel_count']==0 for k in ('added','removed'))
        while True:
            can_observe=observation_tools is not None and observation_tools.extra_observations_remaining>0
            request_schema=dict(oneOf=[schema,dict(type='object',properties=dict(next_action=comparison_action_schema()),required=['next_action'],additionalProperties=False)]) if can_observe else schema
            def validate(raw):
                value=parse_json(raw)
                if isinstance(value,dict) and set(value)=={'next_action'} and can_observe:
                    selected=validate_comparison_action(value['next_action'],shape=metadata['shape_zyx'])
                    args=selected['arguments'];observation_tools.validate_extra_observation(args['axis'],args.get('center'),args.get('fov_mm',200),comparison=True)
                    return dict(next_action=selected)
                return validate_comparison(value,identical=identical,baseline_score=baseline['score'])
            images=[metadata['comparison_image']['image_path']]+[o['image_path'] for o in metadata.get('additional_observations',[])]+[metadata['change_image']['image_path']]
            task=('Compare the candidate to the accepted baseline. The first image has four rows: '
                  'baseline 200mm, baseline adaptive, candidate 200mm, candidate adaptive. '
                  'Columns are sagittal, coronal, axial. Each context/adaptive pair shows the SAME slice and target, only FOV differs. '
                  'Baseline/candidate use matched slices and FOV, with adaptive FOV based on their mask union + 10mm margin. '
                  'For each mask, review its 200mm row then adaptive row and cross-check whole-target coverage. '
                  'Reassess the baseline and candidate using the SAME available evidence; new views may change the baseline score too. Score the candidate RELATIVE to that reassessed baseline, '
                  'explain the difference, and classify oversegment / undersegment / mixed / accepted. '
                  'Higher score = BETTER (adopt), equal = SAME (rollback), lower = WORSE (rollback). '
                  'Identical masks must receive equal scores and be SAME. Adoption replaces the active mask and assessment; rollback retains the baseline mask with its latest reassessment. '
                  'Return baseline_assessment, candidate_assessment and verdict.')
            if can_observe:task+=' If uncertain, you may instead use the single extra view_comparison/view_bulk_comparison, with FOV >= adaptive(full baseline/candidate mask union + 10mm margin).'
            context=dict(metadata,baseline_assessment=baseline,image_order='matched 200mm/adaptive mask pairs first; requested views next; change map last')
            if self.case_context:context['history']=self.case_context
            response=self._ask(task,images,context,request_schema,validate,round_dir/'qwen_comparison')
            if 'next_action' not in response:break
            selected=response['next_action'];folder=round_dir/'comparison_decisions';folder.mkdir(exist_ok=True)
            n=len(list(folder.glob('decision_*.json')))+1;log=folder/f'decision_{n:04d}.json'
            if __package__:
                from .comparison_decision import atomic_json
            else:
                from comparison_decision import atomic_json
            observed=getattr(observation_tools,selected['name'])(**selected['arguments'])
            atomic_json(log,dict(action=selected,status='completed',result=observed))
            metadata=json.loads(metadata_path.read_text())
        prior_baseline=baseline
        baseline=response['baseline_assessment']
        candidate=response['candidate_assessment']
        result=dict(baseline_round=metadata['baseline_round'],candidate_round=metadata['candidate_round'],
            baseline_score=baseline['score'],candidate_score=candidate['score'],verdict=response['verdict'],
            reason=candidate['reasoning'],decision='keep' if response['verdict']=='BETTER' else 'rollback',decision_applied=False,
            observation_calls=sum(not o.get('reused_zoom',False) for o in metadata.get('additional_observations',[])),image_paths=images)
        baseline_path=round_dir/'baseline_reassessment.json'
        with baseline_path.open('x') as f:f.write(json.dumps(baseline,indent=2)+'\n')
        metadata['prior_baseline_assessment']=metadata['baseline_assessment']
        metadata['baseline_assessment']=baseline
        metadata_path.write_text(json.dumps(metadata,indent=2)+'\n')
        result['baseline_assessment_path']=str(baseline_path)
        result['prior_baseline_score']=prior_baseline['score']
        assessment_path=save_assessment(candidate,round_dir=round_dir)
        path=round_dir/'comparison.json'
        try:
            with path.open('x') as f:f.write(json.dumps(result,indent=2)+'\n')
        except Exception:
            assessment_path.unlink();raise
        return dict(assessment_path=str(assessment_path),comparison_path=str(path),**result)
