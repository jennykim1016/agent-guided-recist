"""Separate evaluation of finalized V8.5 predictions; never imported by inference."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import SimpleITK as sitk


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def evaluate(args):
    out = args.root / 'runs' / args.case
    seal = json.loads((out / 'sealed_prediction.json').read_text())
    result = seal['result']
    assert sha(result['prediction']) == result['prediction_sha256']
    # Primary request exists before inference starts, including fallback runs.
    request = json.loads((out / 'primary/request.json').read_text())
    case = request['case']
    paths = {'Original NN': Path(case['baseline_path']), 'V8.5 final': Path(result['prediction'])}
    for path in sorted((out / 'primary/agent' / args.case).glob('round_*/mask.nii.gz')):
        paths[path.parent.name] = path
    hashes = {str(path): sha(path) for path in paths.values()}
    (out / 'evaluation_prediction_seal.json').write_text(json.dumps(hashes, indent=2) + '\n')
    # Reference files become accessible only to this post-finalization process.
    manifest = json.loads((args.evaluation_root / 'manifest.json').read_text())
    reference = next(c for c in manifest['cases'] if c['identifier'] == args.case)
    gt_path = args.evaluation_root / reference['gt']
    assert sha(gt_path) == reference['gt_sha256']
    gt_image = sitk.ReadImage(str(gt_path))
    gt = sitk.GetArrayFromImage(gt_image) > 0
    metrics = []
    for stage, path in paths.items():
        image = sitk.ReadImage(str(path))
        for field in ('GetSize', 'GetSpacing', 'GetOrigin', 'GetDirection'):
            assert np.allclose(getattr(image, field)(), getattr(gt_image, field)(), rtol=0, atol=1e-5)
        pred = sitk.GetArrayFromImage(image) > 0
        tp, n, g = int((pred & gt).sum()), int(pred.sum()), int(gt.sum())
        metrics.append(dict(stage=stage, dice=2*tp/(n+g) if n+g else 1.,
                            precision=tp/n if n else 0., recall=tp/g if g else 1.))
    for path, digest in hashes.items():
        assert sha(path) == digest
    report = dict(case=args.case, result_kind=result['result_kind'],
                  runtime_seconds=seal['seconds'], metrics=metrics,
                  evaluation_after_prediction_seal=True)
    (out / 'evaluation.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--case', required=True)
    p.add_argument('--evaluation-root', type=Path, required=True)
    evaluate(p.parse_args())
