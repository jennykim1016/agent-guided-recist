"""Versioned, training-source-based SegVol contract; never edits previous runs.

Public training preparation disables Orientationd. Reverse original array axes,
do not add physical RAS reorientation. A single reference-derived localization
point is the only external prompt. Publisher zoom-in uses its own predictions.
"""
import argparse
import hashlib
import json
from pathlib import Path
import random
import sys

import nibabel as nib
import numpy as np

p = argparse.ArgumentParser()
p.add_argument('phase', choices=['segvol', 'segvol_text'])
p.add_argument('--root', type=Path, required=True)
args = p.parse_args()
r = args.root.resolve()
load = lambda p: json.loads(Path(p).read_text())
dump = lambda p, x: Path(p).write_text(json.dumps(x, indent=2, allow_nan=False)+'\n')
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
plan = load(r/'plan.json')
for name, digest in plan['job_code_sha256'].items():
    assert sha(r/name) == digest, name


import reference_adapters as a
plan, dest = a.common_setup(r, args.phase)
import torch
import monai.transforms as T
from src.inference.seg_vol.seg_vol_utils import create_seg_vol_predictor, prompt_based_prediction_segvol_style_combination as predict
from submodules.SegVol.data_process.demo_data_process import ForegroundNormalization, MinMaxNormalization, DimTranspose
from submodules.SegVol.utils.monai_inferers_utils import build_binary_points

torch.use_deterministic_algorithms(True, warn_only=False)
torch.backends.cudnn.benchmark=False
torch.backends.cudnn.deterministic=True
assert __import__('os').environ['CUBLAS_WORKSPACE_CONFIG'] == ':4096:8'
roi = (32,256,256)
model = create_seg_vol_predictor(torch.device('cuda:0'), roi, (4,16,16))
state = torch.load(plan['checkpoints']['segvol']['path'],map_location='cpu',weights_only=True)['model']
state = {k.removeprefix('module.'):v for k,v in state.items()}
key = 'text_encoder.clip_text_model.text_model.embeddings.position_ids'
if key in state and key not in model.state_dict():
    assert torch.equal(state[key],torch.arange(state[key].shape[-1]).reshape(1,-1));state.pop(key)
model.load_state_dict(state,strict=True);del state
model.eval()
assert not any(x.training for x in model.modules())
text='lung tumor' if args.phase=='segvol_text' else None
expected={}
def check_forward(module, values, kwargs):
    if expected['checked']:return
    actual=values[0].detach().cpu()[0]
    assert torch.equal(actual,torch.as_tensor(expected['small']).float())
    points,labels=kwargs['points']
    assert np.array_equal(points.detach().cpu().numpy()[0],expected['point'][None])
    assert labels.detach().cpu().tolist()==[[1.0]]
    assert kwargs['boxes'] is None and kwargs['text']==text
    assert not module.training
    expected['checked']=True
model.register_forward_pre_hook(check_forward,with_kwargs=True)
records=a.recover(dest,plan)
for c in plan['cases']:
    if any(x['identifier']==c['identifier'] for x in records):continue
    ident=c['identifier'];native=nib.load(c['ct_path'])
    assert a.sha(c['ct_path'])==c['ct_sha256']
    xyz=np.array(c['point_native_xyz'],int)
    loaded=T.LoadImage(image_only=True,ensure_channel_first=True)(c['ct_path'])
    # Physical affine retained for bookkeeping, never misapplied to permuted data.
    assert np.allclose(loaded.affine.numpy(),native.affine)
    assert np.array_equal(np.asarray(loaded)[0],np.asarray(native.dataobj))
    normalized=T.Compose([ForegroundNormalization(['image']),DimTranspose(['image']),MinMaxNormalization()])({'image':np.asarray(loaded)})['image']
    pad=T.SpatialPad(roi,method='symmetric',mode='constant')
    before=np.array([x[0] for x in pad.compute_pad_width(normalized.shape[1:])[1:]])
    padded=pad(normalized)
    item=T.CropForegroundd('image',source_key='image')({'image':padded})
    lo=np.array(item['foreground_start_coord']);crop=np.asarray(item['image'])
    pc=xyz[::-1]+before-lo;shape=np.array(crop.shape[1:])
    assert np.all(pc>=0) and np.all(pc<shape)
    continuous=(pc+.5)*np.array(roi)/shape-.5
    # Explicit nearest raster, same integer coordinate for encoder and binary map.
    grid=np.floor(continuous+.5).astype(int)
    assert np.all(grid>=0) and np.all(grid<np.array(roi))
    continuous_back=(continuous+.5)*shape/np.array(roi)-.5+lo-before
    assert np.max(np.abs(continuous_back-xyz[::-1]))<1e-8
    roundtrip=float(np.linalg.norm(nib.affines.apply_affine(native.affine,continuous_back[::-1])-nib.affines.apply_affine(native.affine,xyz)))
    assert roundtrip<1e-5
    binary_point=build_binary_points(torch.tensor(grid[None]),torch.tensor([1]),roi)
    assert np.array_equal(torch.nonzero(binary_point).numpy(),grid[None])
    small=T.Resize(roi,mode='nearest-exact')(crop)
    # Independent image-only reconstruction in array-index order, matching the
    # published training DimTranspose and observed demo behavior without GT.
    raw=np.asarray(native.dataobj,dtype=np.float32)[None]
    norm=ForegroundNormalization(['image'])({'image':raw})['image']
    oracle=norm.transpose(0,3,2,1)
    oracle=(oracle-oracle.min())/max(float(oracle.max()-oracle.min()),1e-8)
    assert np.allclose(normalized,oracle,atol=2e-6,rtol=2e-6)
    oracle=T.CropForegroundd('image',source_key='image')({'image':pad(oracle)})['image']
    assert np.allclose(crop,np.asarray(oracle),atol=2e-6,rtol=2e-6)
    seed=int.from_bytes(hashlib.sha256(('SegVol_locked_v1|'+ident).encode()).digest()[:4],'big')%(2**31)
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    expected.clear();expected.update(small=small,point=grid,checked=False)
    logits,_=predict(model,torch.as_tensor(crop).float()[None],small.float()[None],np.array([np.r_[grid[::-1],1]]),None,roi,True,text_prompt=text)
    assert expected['checked']
    binary=np.zeros(shape,bool) if logits is None else np.asarray(logits)>0
    full=np.zeros(padded.shape[1:],bool)
    full[tuple(slice(int(s),int(s+n)) for s,n in zip(lo,shape))]=binary
    full=full[tuple(slice(int(b),int(b+n)) for b,n in zip(before,normalized.shape[1:]))]
    native_mask=full.transpose(2,1,0)
    assert native_mask.shape==native.shape
    assert np.array_equal(native_mask.transpose(2,1,0),full)
    # Orientation-independent image/point alignment in native physical space.
    import SimpleITK as sitk
    si=sitk.ReadImage(c['ct_path'])
    assert np.allclose(np.array(si.TransformIndexToPhysicalPoint(tuple(map(int,xyz))))*[-1,-1,1],nib.affines.apply_affine(native.affine,xyz))
    assert float(si[tuple(map(int,xyz))])==float(np.asarray(native.dataobj)[tuple(xyz)])
    raster_back=(grid+.5)*shape/np.array(roi)-.5+lo-before
    checks=dict(contract=plan['locked_contract']['version'],native_axis_directions=list(nib.aff2axcodes(native.affine)),model_axes='native k,j,i (reverse original NIfTI array axes); no physical reorientation',point_native_xyz=xyz.tolist(),point_cropped_kji=pc.tolist(),point_model_tensor_axes=grid.tolist(),continuous_point_model_axes=continuous.tolist(),point_roundtrip_error_mm=roundtrip,point_rasterization_error_mm=float(np.linalg.norm(nib.affines.apply_affine(native.affine,raster_back[::-1])-nib.affines.apply_affine(native.affine,xyz))),actual_model_input_and_point_checked=True,encoder_and_binary_map_same_integer=True,native_mask_inverse_exact=True,image_only_publisher_parity=True,SimpleITK_physical_point_and_HU_match=True,reference_mask_read=False,checkpoint_strict_load=True,per_case_seed=seed,text_prompt=text,GT_crop_or_mask_input=False)
    records.append(a.save_prediction(dest,c,'locked_native_axes_v1',native_mask,checks));a.dump(dest/'progress.json',records)
    print(args.phase,len(records),ident,flush=True)
    del loaded,normalized,padded,item,crop,small,norm,oracle,raw,logits,full,native_mask,si
    expected.clear();torch.cuda.empty_cache()
a.seal(dest,records,dict(packages=a.versions(),contract=plan['locked_contract'],checkpoint=plan['checkpoints']['segvol'],physical_gpu=__import__('os').environ['CUDA_VISIBLE_DEVICES'],deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),warn_only=torch.is_deterministic_algorithms_warn_only_enabled(),cudnn_benchmark=torch.backends.cudnn.benchmark,cudnn_deterministic=torch.backends.cudnn.deterministic,seed_policy='SHA256(SegVol_locked_v1|identifier) mod 2^31'))
