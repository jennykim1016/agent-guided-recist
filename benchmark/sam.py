"""SAM-Med3D inference function from the frozen 301-observation execution."""
import sys
from pathlib import Path
import nibabel as nib
import numpy as np
import reference_adapters as a
REPO = a.REPO
sha, dump = a.sha, a.dump
def sam(out):
    plan,dest=a.common_setup(out,'sam')
    import torch
    import torchio as tio
    sys.path.insert(0,str(REPO))
    from src.inference.sam_med3d.sam_med3d_utils import create_sammed3d_predictor,prompt_based_prediction_sammed3d_style_combination as predict
    model=create_sammed3d_predictor(torch.device('cuda:0'),'sam_med3d').eval()
    state=torch.load(plan['checkpoints']['sam']['path'],map_location='cpu',weights_only=False)['model_state_dict']
    model.load_state_dict(state,strict=True);del state
    records=a.recover(dest,plan)
    for c in plan['cases']:
        if any(r['identifier']==c['identifier'] for r in records):continue
        assert sha(c['ct_path'])==c['ct_sha256']
        native=nib.load(c['ct_path']);xyz=np.array(c['point_native_xyz'],float);world=nib.affines.apply_affine(native.affine,xyz)
        resampled=tio.Resample([1.5]*3)(tio.Subject(image=tio.ScalarImage(c['ct_path'])))
        oriented=tio.ToCanonical()(resampled);assert nib.aff2axcodes(oriented.image.affine)==('R','A','S')
        idx=np.rint(nib.affines.apply_affine(np.linalg.inv(oriented.image.affine),world)).astype(int)
        assert np.all(idx>=0) and np.all(idx<np.array(oriented.image.spatial_shape))
        point_image=torch.zeros_like(oriented.image.data);point_image[(0,*idx)]=1
        oriented.add_image(tio.LabelMap(tensor=point_image,affine=oriented.image.affine),'point')
        crop=tio.CropOrPad((128,128,128),mask_name='point')(oriented)
        normalized=tio.ZNormalization(masking_method=lambda x:x>0)(crop)
        q=nib.affines.apply_affine(np.linalg.inv(crop.image.affine),nib.affines.apply_affine(oriented.image.affine,idx))
        assert np.allclose(q,np.rint(q)) and np.all(q>=0) and np.all(q<128)
        image=normalized.image.data[None].float().to('cuda:0');assert torch.isfinite(image).all()
        binary,_=predict(model,image,np.array([np.r_[q,1]]),None,torch.device('cuda:0'))
        predicted=tio.LabelMap(tensor=torch.from_numpy(binary.copy())[None],affine=crop.image.affine)
        target=tio.ScalarImage(tensor=torch.zeros((1,*native.shape)),affine=native.affine)
        restored=tio.Resample(target=target)(predicted);mask=restored.data[0].numpy()>0
        assert mask.shape==native.shape and np.allclose(restored.affine,native.affine)
        stats=crop.image.data.float();values=stats[stats>0];expected=(stats-values.mean())/values.std(unbiased=True)
        normdiff=float((expected-normalized.image.data).abs().max());assert normdiff<1e-5
        checks=dict(point_native_xyz=xyz.tolist(),point_model_tensor_axes=q.tolist(),point_snap_error_mm=float(np.linalg.norm(nib.affines.apply_affine(oriented.image.affine,idx)-world)),point_roundtrip_error_mm=float(np.linalg.norm(nib.affines.apply_affine(crop.image.affine,q)-nib.affines.apply_affine(oriented.image.affine,idx))),input_shape=list(image.shape),input_affine=crop.image.affine.tolist(),normalization_independent_maxdiff=normdiff,point_only_crop=True,GT_mask_input=False,native_geometry_restored=True,checkpoint_strict_load=True,parent_training=model.training)
        records.append(a.save_prediction(dest,c,'reference_preprocessing',mask,checks));dump(dest/'progress.json',records)
        print('sam',len(records),c['identifier'],int(mask.sum()),flush=True)
        del image,binary,predicted,target,restored,resampled,oriented,crop,normalized,mask;torch.cuda.empty_cache()
    a.seal(dest,records,dict(packages=a.versions(),worker_sha256=sha(__file__),adapter_sha256=sha(Path(a.__file__)),checkpoint=plan['checkpoints']['sam']))
