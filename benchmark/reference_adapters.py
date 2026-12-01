"""Executed preprocessing/inference functions, with a configurable dependency root."""
import importlib.metadata
import hashlib
import json
import os
from pathlib import Path
import sys
import nibabel as nib
import numpy as np
REPO = Path(os.environ['SEGMENTATION_BENCHMARK_ROOT']).resolve()
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def dump(p,v):p.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')

def load(p):return json.loads(Path(p).read_text())

def versions():
    out={}
    for name in ['torch','torchio','monai','numpy','nibabel','SimpleITK','transformers','nnInteractive']:
        try:out[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:pass
    return out

def common_setup(out,model):
    import torch
    sys.path.insert(0,str(out/'vendor'));sys.path.insert(0,str(REPO))
    plan=load(out/'plan.json')
    for p,h in plan['source_sha256'].items():assert sha(p)==h,p
    ck=plan['checkpoints'][model if model!='segvol_text' else 'segvol'];assert sha(ck['path'])==ck['sha256']
    torch.set_num_threads(4);torch.manual_seed(0);np.random.seed(0)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.cuda.set_per_process_memory_fraction(.35,0)
    dest=out/model;dest.mkdir(exist_ok=True);assert not (dest/'prediction_seal.json').exists()
    return plan,dest

def save_prediction(dest,c,arm,a,checks):
    ct=nib.load(c['ct_path']);assert a.shape==ct.shape
    path=dest/f"{c['identifier']}_{arm}.nii.gz";nib.save(nib.Nifti1Image(a.astype(np.uint8),ct.affine),path)
    return dict(identifier=c['identifier'],arm=arm,path=str(path),sha256=sha(path),voxels=int(a.sum()),checks=checks)

def recover(dest,plan):
    path=dest/'progress.json'
    if plan.get('mode')!='benchmark301' or not path.exists():return []
    records=load(path)
    for r in records:assert sha(r['path'])==r['sha256']
    return records

def seal(dest,records,runtime):
    dump(dest/'inference_records.json',records);dump(dest/'runtime.json',runtime)
    dump(dest/'prediction_seal.json',dict(predictions={r['path']:r['sha256'] for r in records},GT_read_during_inference=False))

def vista(out):
    plan,dest=common_setup(out,'vista')
    import torch
    import monai.transforms as T
    from monai.data import MetaTensor
    from src.inference.vista3d.vista3d_utils import create_vista3d_predictor,prompt_based_prediction_vista3d_style_combination as predict
    model=create_vista3d_predictor(torch.device('cuda:0')).eval()
    state=torch.load(plan['checkpoints']['vista']['path'],map_location='cpu',weights_only=False)
    model.load_state_dict(state,strict=True);del state
    # Match the checked-in publisher config exactly for image preprocessing.
    transform=T.Compose([T.LoadImaged('image',image_only=True),T.EnsureChannelFirstd('image'),
        T.ScaleIntensityRanged('image',a_min=-963.8247715525971,a_max=1053.678477684517,b_min=0,b_max=1,clip=True),
        T.Orientationd('image',axcodes='RAS'),T.Spacingd('image',pixdim=[1.5]*3,mode='bilinear',align_corners=True),T.CastToTyped('image',dtype=np.float32)])
    inverse=T.Invertd(keys='pred',transform=transform,orig_keys='image',nearest_interp=True,to_tensor=True)
    records=recover(dest,plan)
    for c in plan['cases']:
        if any(r['identifier']==c['identifier'] for r in records):continue
        native=nib.load(c['ct_path']);xyz=np.array(c['point_native_xyz'],float);world=nib.affines.apply_affine(native.affine,xyz)
        batch=transform({'image':c['ct_path']});image=batch['image'];aff=image.affine.numpy()
        idx=nib.affines.apply_affine(np.linalg.inv(aff),world)
        assert np.all(idx>=0) and np.all(idx<np.array(image.shape[1:]))
        assert np.linalg.norm(nib.affines.apply_affine(aff,idx)-world)<1e-5
        assert float(image.min())>=-1e-6 and float(image.max())<=1+1e-6
        # Caller convention is reverse of actual tensor-axis coordinates.
        prompts=np.array([np.r_[idx[::-1],1]])
        pred=predict(model,image.unsqueeze(0),prompts,torch.device('cuda:0'))
        batch['pred']=MetaTensor((pred>0).to(torch.uint8)[None],affine=aff)
        restored=inverse(batch)['pred'];a=restored[0].numpy()>0
        assert a.shape==native.shape and np.allclose(restored.affine.numpy(),native.affine,atol=1e-4)
        checks=dict(point_native_xyz=xyz.tolist(),point_model_tensor_axes=idx.tolist(),point_roundtrip_error_mm=float(np.linalg.norm(nib.affines.apply_affine(aff,idx)-world)),input_shape=list(image.shape),input_affine=aff.tolist(),input_min=float(image.min()),input_max=float(image.max()),official_HU_clipping=True,official_Orientationd=True,official_Spacingd_align_corners=True,official_Invertd=True,checkpoint_strict_load=True,precision='FP32; AMP optional disabled for control',output_affine_native=True)
        records.append(save_prediction(dest,c,'reference_preprocessing',a,checks));dump(dest/'progress.json',records)
        print('vista',c['identifier'],int(a.sum()),flush=True)
        del image,batch,pred,restored,a;torch.cuda.empty_cache()
    seal(dest,records,dict(packages=versions(),worker_sha256=sha(__file__),model_training=model.training,checkpoint=plan['checkpoints']['vista']))

def nninteractive(out):
    plan,dest=common_setup(out,'nninteractive')
    import torch
    import SimpleITK as sitk
    from nnInteractive.inference.inference_session import nnInteractiveInferenceSession
    import nnInteractive.inference.inference_session as source
    model_dir=str(Path(plan['checkpoints']['nninteractive']['path']).parent.parent)
    session=nnInteractiveInferenceSession(device=torch.device('cuda:0'),use_torch_compile=False,verbose=False,torch_n_threads=4,do_autozoom=True)
    session.initialize_from_trained_model_folder(model_dir,use_fold=0)
    records=recover(dest,plan)
    for c in plan['cases']:
        if any(r['identifier']==c['identifier'] for r in records):continue
        assert sha(c['nn_ct_path'])==c['nn_ct_sha256']
        native=nib.load(c['nn_ct_path']);im=sitk.ReadImage(c['nn_ct_path']);a=sitk.GetArrayFromImage(im).astype(np.float32)
        assert np.array_equal(a,np.asarray(native.dataobj).transpose(2,1,0))
        xyz=np.array(c['nn_point_xyz']);idx=tuple(xyz[::-1]);world_lps=np.array(im.TransformIndexToPhysicalPoint(tuple(map(int,xyz))))
        world_ras=nib.affines.apply_affine(native.affine,xyz)
        assert np.allclose(world_ras,world_lps*[-1,-1,1],atol=1e-4)
        assert a[idx]==np.asarray(native.dataobj)[tuple(xyz)]
        session.set_image(a[None]);session.reset_interactions();buffer=torch.zeros(a.shape,dtype=torch.uint8);session.set_target_buffer(buffer)
        session.add_point_interaction(idx,include_interaction=True)
        pred=buffer.numpy()>0
        # Native SimpleITK XYZ/ZYX is an array-axis convention, not RAS loss:
        # this API takes arrays and index points, and performs its own resizing.
        checks=dict(point_native_xyz=xyz.tolist(),point_model_tensor_axes=list(map(int,idx)),native_array_matches_nibabel=True,LPS_RAS_point_match=True,HU_at_point_preserved=True,input_shape=[1,*a.shape],autozoom=True,external_resampling=False,external_normalization=False,postprocessing='none',output_shape_native=pred.shape==a.shape,point_roundtrip_error_mm=float(np.linalg.norm(world_ras-world_lps*[-1,-1,1])),native_seed_retained=bool(pred[idx]),checkpoint_folder=model_dir,software_version=importlib.metadata.version('nnInteractive'))
        records.append(save_prediction(dest,c,'validated_replay',pred.transpose(2,1,0),checks));dump(dest/'progress.json',records)
        print('nninteractive',c['identifier'],int(pred.sum()),flush=True)
    seal(dest,records,dict(packages=versions(),worker_sha256=sha(__file__),inference_session_source=str(source.__file__),inference_session_sha256=sha(source.__file__),checkpoint=plan['checkpoints']['nninteractive']))
