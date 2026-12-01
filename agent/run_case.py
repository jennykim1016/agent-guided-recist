"""Run v8.5 reproducible consultation with primary on GPU0 and Thinking on GPU1."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n')


def execute(script, request, log_path, environment):
    with log_path.open('w') as log:
        process = subprocess.Popen([sys.executable, str(script), '--request', str(request)],
            stdout=log, stderr=subprocess.STDOUT, env=environment, start_new_session=True)
        try:
            return process.wait(timeout=43200)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            return -9


def run(args):
    root, study = args.root.resolve(), args.input_study.resolve()
    case = next(c for c in json.loads((study / 'input/manifest.json').read_text())['cases']
                if c['identifier'] == args.case)
    for key, field in [('ct_path', 'ct_sha256'), ('baseline_path', 'baseline_sha256')]:
        if sha(case[key]) != case[field]:
            raise ValueError('Input hash mismatch: ' + key)
    out = root / 'runs' / args.case
    out.mkdir(parents=True, exist_ok=False)
    primary_out = out / 'primary'
    primary_out.mkdir()
    specs = {role: json.loads((study / 'model_status' / (name + '.json')).read_text())
             for role, name in [('primary', 'qwen38')]}
    save(out / 'model_inventories.json', {role: json.loads((study / 'model_status' /
        (name + '_inventory.json')).read_text()) for role, name in
        [('primary', 'qwen38')]})
    inventory = json.loads((root / 'runtime_inventory.json').read_text())
    for path, digest in inventory['runtime_files'].items():
        if sha(root / 'code' / path) != digest:
            raise ValueError('Frozen v8.5 runtime changed: ' + path)
    nn_model = str(args.nninteractive_model.resolve())
    placement=args.vlm_placement
    common = dict(root=str(root), case=case, nn_model=nn_model,vlm_placement=placement,
                  initial_baseline_path=case['baseline_path'])
    advisor=json.loads((study / 'model_status/qwen32_thinking.json').read_text())
    save(primary_out / 'request.json', dict(common, spec=specs['primary'], advisor_spec=advisor, output=str(primary_out)))
    save(out / 'run_policy.json', dict(version=inventory['version'], case=args.case, gpu=args.gpu,
        seed=42, max_output_tokens=16384, max_mask_corrections=5,
        primary='Qwen3.8: original seed, 200mm context + adaptive mask-overlay rows, adjustable extra observation FOV.',
        seed_relocation=False, advisor=None, thinking_calls=0,
        initial_nn_prediction=False, baseline_reuse=True, nn_load_policy='first correction only',
        baseline_source=case['baseline_path'], baseline_sha256=case['baseline_sha256'],
        consultation='Qwen3.8 only: diagnosis / validated action / actual candidate comparison',
        devices={'primary':'cuda:1' if placement=='sequential_gpu1' else 'cuda:0','nnInteractive':'cuda:0','advisor':None},
        vlm_placement=placement, automatic_detail=True, default_fov_mm=200,
        default_rows=['context_200mm','adaptive'], default_composite_images=1,
        observation_fov_adjustable=True, max_extra_observations_per_case=1,
        min_extra_fov="existing adaptive (full mask bounds + 10mm margin)", image_order="top 200mm context, bottom adaptive in one composite",
        assessment="single relative 0.0-4.0 score / reasoning / classification",
        classifications=["oversegment","undersegment","mixed","accepted"], accepted_terminates=True,
        same_mask_reassessment_with_new_views=True, compare_same_evidence=True, shape_guidance=True,
        runtime_inventory_sha256=sha(root / 'runtime_inventory.json'),
        original_point_policy='Reuse existing registered point under the point-conditioned exception.',
        gt_access=False))
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES=args.gpu, PYTHONPATH=str(root / 'runtime_extras'),
        PYTHONDONTWRITEBYTECODE='1', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
        TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
        PYTORCH_ALLOC_CONF='expandable_segments:True')
    print('V8.5_PREPARED_WAITING_FOR_GPUS', args.case, flush=True)
    start = time.monotonic()
    with (study / 'host_case.lock').open('a') as first, (study / 'host_case_gpu1.lock').open('a') as second, (study / 'host_122_capacity.lock').open('a') as capacity:
        fcntl.flock(first, fcntl.LOCK_EX)
        fcntl.flock(second, fcntl.LOCK_EX)
        fcntl.flock(capacity, fcntl.LOCK_SH)
        while True:
            usage=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True).splitlines()
            stats=dict(line.split() for line in Path('/sys/fs/cgroup/memory.stat').read_text().splitlines())
            headroom=int(Path('/sys/fs/cgroup/memory.max').read_text())-int(stats['anon'])-int(stats['kernel'])
            gpu_ready=(len(usage)==2 and
                ((int(usage[1])<1000 and int(usage[0])<70000) if placement=='sequential_gpu1'
                 else all(int(x)<1000 for x in usage)))
            if gpu_ready and headroom>=7*2**30:
                break
            time.sleep(15)
        admitted = time.monotonic()
        print('V8.5_CONSULTATION_START', flush=True)
        primary_start = time.monotonic()
        code = execute(root / 'code/worker.py', primary_out / 'request.json',
                       primary_out / 'container.log', environment)
        primary_seconds = time.monotonic() - primary_start
        if not (primary_out / 'complete.json').exists():
            shutil.copy2(case['baseline_path'], primary_out / 'final.nii.gz')
            save(primary_out / 'complete.json', dict(identifier=args.case, result_kind='nninteractive_fallback',
                failure_reason=f'V8.5 worker exited {code} before primary finalization; inspect stage logs.',
                prediction=str(primary_out / 'final.nii.gz'), prediction_sha256=sha(primary_out / 'final.nii.gz')))
    result = json.loads((primary_out / 'complete.json').read_text())
    assert sha(result['prediction']) == result['prediction_sha256']
    save(out / 'sealed_prediction.json', dict(result=result, seconds=primary_seconds,
         queue_seconds=admitted-start, primary_seconds=primary_seconds,
         wall_seconds=time.monotonic()-start,
         runtime_inventory_sha256=sha(root / 'runtime_inventory.json'),
         run_policy_sha256=sha(out / 'run_policy.json')))
    print('V8.5_PREDICTION_SEALED', result['result_kind'], flush=True)
    if args.evaluation_root:
        subprocess.run([sys.executable, str(root / 'evaluate_case.py'), '--root', str(root),
                        '--case', args.case, '--evaluation-root', str(args.evaluation_root)], check=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--input-study', type=Path, required=True)
    p.add_argument('--case', required=True)
    p.add_argument('--gpu', choices=['0,1'], default='0,1')
    p.add_argument('--vlm-placement',choices=['split','sequential_gpu1'],default='sequential_gpu1')
    p.add_argument('--nninteractive-model', type=Path,
        default=Path('/path/to/researcher/tumormap/Longitudinal/foundation_3d_experiment/models/models/nnInteractive_v1.0'))
    p.add_argument('--evaluation-root', type=Path)
    run(p.parse_args())
