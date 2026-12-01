"""Freeze an isolated two-GPU consultation v8.5 runtime without copying CT, GT or weights."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def prepare(root, extras):
    source = Path(__file__).resolve().parent
    if root.exists():
        raise RuntimeError('Refuse to overwrite an existing v8.5 runtime')
    root.mkdir(parents=True)
    code = root / 'code'; code.mkdir()
    shutil.copytree(source / 'agent', code / 'agent', ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    for name in ('shape_policy.py', 'boolean_const_compat.py'):
        shutil.copy2(source / name, code / name)
    for name in ('model_client.py', 'json_constraints.py', 'prose_quality.py', 'consulting_client.py', 'resident_models.py'):
        shutil.copy2(source / 'transport' / name, code / name)
    shutil.copy2(source / 'agent/skill.md', code / 'skill_english.md')
    for name in ('run_case.py', 'evaluate_case.py', 'README.md'):
        shutil.copy2(source / name, root / name)
    (root / 'runtime_extras').symlink_to(extras.resolve(), target_is_directory=True)
    (root / 'selection.json').write_text('{}\n')
    for folder in ('runs', 'requests'): (root / folder).mkdir()
    template = (source / 'transport/worker.py').read_text()
    anchor = 'qwen_review.QwenReviewer=Reviewer'
    assert template.count(anchor) == 1
    primary = template.replace(anchor, '''qwen_review.QwenReviewer=Reviewer
from boolean_const_compat import install_boolean_const_compat
from shape_policy import install_shape_guidance
install_boolean_const_compat()
install_shape_guidance(Reviewer)''')
    compile(primary, str(code / 'worker.py'), 'exec')
    (code / 'worker.py').write_text(primary)
    (root / 'runtime_inventory.json').write_text(json.dumps(dict(
        version='lung-tumor-agent-v8.5-qwen38-only',
        source_files={str(p.relative_to(source)): sha(p) for p in source.rglob('*')
                      if p.is_file() and '__pycache__' not in p.parts},
        runtime_files={str(p.relative_to(code)): sha(p) for p in code.rglob('*') if p.is_file()},
        policy=dict(primary='Qwen3.8-27B existing experiment alias', advisor=None, thinking_calls=0,
            consultation='Qwen3.8 only: diagnosis -> validated action -> candidate -> comparison',
            nn_cuda_device_guard=True, canonical_model_text=True, do_sample=False, num_beams=1, deterministic_algorithms=True,
            primary_device='cuda:1', advisor_device=None, drafts_executable=False, thinking_actions_executable_after_semantic_validation=False, max_semantic_proposal_attempts=3,
            supported_vlm_placements=['split','sequential_gpu1'], sequential_mode_nn_device='cuda:0',
            consensus_on_initial_zoom_and_candidate_comparison=False, candidate_judge="qwen38_only",
            seed_relocation=False, ct_only_interpretation=False, default_fov_mm=200,
            default_plane_order=['Sagittal', 'Coronal', 'Axial'], automatic_detail=True,
            default_rows=['context_200mm', 'adaptive'], default_composite_images=1,
            baseline_reuse=True, initial_nn_prediction=False, nn_load_policy='first correction only',
            mask_overlay_only=True, observation_fov_adjustable=True,
            max_extra_observations_per_case=1, min_extra_fov="existing adaptive (full mask bounds + 10mm margin)",
            image_order="top 200mm context, bottom adaptive in one composite", assessment="score / reasoning / classification",
            relative_score=True, extent_plan_before_scoring=False, zoom_includes_suspected_regions=False, explicit_concern_resolution=False, explicit_continuous_lesion_correction=True, same_mask_reassessment_with_new_views=True, compare_same_evidence=True, accepted_terminates=True,
            classifications=["oversegment","undersegment","mixed","accepted"],
            selection_actions=['view','view_bulk','add_positive_point','add_negative_point',
                               'add_positive_scribble','add_negative_scribble','accept'],
            max_mask_corrections=5, keep_rollback=True,
            gt_access='Separate post-seal evaluation only', original_agent_modified=False)
    ), indent=2) + '\n')
    print(root, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--runtime-extras', type=Path, required=True)
    a = p.parse_args(); prepare(a.root.resolve(), a.runtime_extras)
