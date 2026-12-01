"""Prepare a reference-free plan from private CTs and existing index points."""
import argparse
import csv
import hashlib
import json
from pathlib import Path


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cases', required=True, type=Path)
    p.add_argument('--checkpoints', required=True, type=Path)
    p.add_argument('--dependencies', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    a = p.parse_args()
    import nibabel as nib
    import numpy as np
    rows = list(csv.DictReader(a.cases.open()))
    allowed = {'identifier', 'ct_path', 'point_i', 'point_j', 'point_k'}
    if not rows or any(set(row) != allowed for row in rows):
        p.error('CSV must contain exactly identifier,ct_path,point_i,point_j,point_k')
    cases = []
    for row in rows:
        identifier = row['identifier']
        if not identifier or Path(identifier).name != identifier or identifier in {'.', '..'}:
            p.error('Identifiers must be nonempty path-safe names')
        ct = Path(row['ct_path']).resolve(strict=True)
        image = nib.load(ct)
        point = [int(row['point_' + k]) for k in ['i', 'j', 'k']]
        if len(image.shape) != 3 or any(x < 0 or x >= n for x, n in zip(point, image.shape)):
            p.error('Each input must be 3D with an in-bounds supplied point')
        if not np.isfinite(image.affine).all():
            p.error('Non-finite CT affine')
        digest = sha(ct)
        cases.append(dict(identifier=identifier, ct_path=str(ct), ct_sha256=digest,
                          point_native_xyz=point, nn_ct_path=str(ct),
                          nn_ct_sha256=digest, nn_point_xyz=point))
    if len({c['identifier'] for c in cases}) != len(cases):
        p.error('Duplicate identifiers')
    paths = json.loads(a.checkpoints.read_text())
    if set(paths) != {'sam', 'vista', 'segvol', 'nninteractive'}:
        p.error('Checkpoint keys must be sam, vista, segvol, nninteractive')
    checkpoints = {k: dict(path=str(Path(v).resolve(strict=True)), sha256=sha(v)) for k, v in paths.items()}
    dependencies = json.loads(a.dependencies.read_text())
    if not dependencies:
        p.error('Dependency hashes must not be empty')
    for path, expected in dependencies.items():
        if sha(path) != expected:
            p.error('Dependency source hash mismatch')
    a.output.mkdir(parents=True, exist_ok=False)
    code = Path(__file__).resolve().parent
    # The executed SegVol worker checks root-relative job-source hashes.
    for filename in ['segvol.py', 'reference_adapters.py']:
        (a.output / filename).write_bytes((code / filename).read_bytes())
    plan = dict(mode='benchmark301', cases=cases, checkpoints=checkpoints,
                source_sha256=dependencies, models=['sam', 'vista', 'segvol', 'segvol_text', 'nninteractive'],
                job_code_sha256={n: sha(a.output / n) for n in ['segvol.py', 'reference_adapters.py']},
                locked_contract=dict(version='SegVol_locked_v1'),
                references_in_inference_plan=False)
    (a.output / 'plan.json').write_text(json.dumps(plan, indent=2) + '\n')
    print(f'Prepared {len(cases)} observations; no inference performed.')


if __name__ == '__main__':
    main()
