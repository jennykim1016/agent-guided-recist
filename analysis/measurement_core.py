"""Mask-derived 2D report-slice axes; no clinical records are distributed."""
import numpy as np
import SimpleITK as sitk
from scipy import ndimage
from axis_geometry import axes_from_slice, farthest_pair
def slice_axes(mask,spacing):
 if not mask.any():return dict(long_axis_mm=0.,short_axis_mm=0.,la_endpoints_xy=None,sa_endpoints_xy=None,components=0)
 r=axes_from_slice(mask,np.asarray(spacing,dtype=float));r.pop('boundary_paths_xy',None)
 r['components']=int(ndimage.label(mask,np.ones((3,3)))[1]);return r

def long_only(mask,spacing):
 import contourpy
 paths=contourpy.contour_generator(z=np.pad(mask.astype(float),1),line_type='Separate').lines(.5)
 return farthest_pair(np.concatenate([(p-1)*spacing for p in paths if len(p)>=4]))[0]

def mask_axes(path,ct,reference_z,nodal):
 image=sitk.ReadImage(str(path))
 for k in ['GetSize','GetSpacing','GetOrigin','GetDirection']:assert np.allclose(getattr(image,k)(),getattr(ct,k)()),k
 a=sitk.GetArrayFromImage(image);assert np.isin(a,[0,1]).all();a=a>0
 spacing=np.array(ct.GetSpacing()[:2]);nz=np.flatnonzero(a.any((1,2)))
 assert reference_z is not None and 0<=reference_z<a.shape[0]
 report=slice_axes(a[reference_z],spacing);report['z']=int(reference_z)
 report['empty_report_slice_but_nonempty_3d']=not bool(a[reference_z].any()) and bool(nz.size)
 if not nz.size:best=dict(report,z=int(reference_z))
 elif nodal:
  candidates=[dict(slice_axes(a[z],spacing),z=int(z)) for z in nz]
  best=max(candidates,key=lambda x:(x['short_axis_mm'],-x['z']))
 else:
  z=max(nz,key=lambda z:(long_only(a[z],spacing),-int(z)));best=dict(slice_axes(a[z],spacing),z=int(z))
 return {'report_slice':report,'maximal_axial':best,'voxel_count':int(a.sum()),'volume_mm3':float(a.sum()*np.prod(ct.GetSpacing()))}
