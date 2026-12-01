"""RECIST target-response calculation using available complete measurement history.
Missing current assessments are NE; they do not invalidate subsequent assessments.
Nadir uses complete sums actually observed through the preceding visit, including baseline.
No imputation of missing CT, no reference measurements substituted into model history.
Report-based disappearance zero assignment remains a separate assisted analysis.
Sources: RECIST 1.1 sections 4.3.1 and 4.4.2:
https://recist.eortc.org/wp-content/uploads/sites/4/2015/03/RECISTGuidelines.pdf
"""
def category(values,nodal,baseline,nadir):
 if any(v is None for v in values) or baseline is None or nadir is None:return 'NE'
 if all(v<10 if n else v==0 for v,n in zip(values,nodal)):return 'CR'
 total=sum(values)
 if total-nadir>=5-1e-9 and total>=1.2*nadir-1e-9:return 'PD'
 if total<=.7*baseline+1e-9:return 'PR'
 return 'SD'

def build_responses(refs,measurements,mode,policy,assisted):
 dates=sorted({r['date'] for r in refs});baseline=None;nadir=None;result=[];missing_history_dates=[]
 for i,date in enumerate(dates):
  rows=sorted([r for r in refs if r['date']==date],key=lambda r:r['lesion']);values=[];used=False
  for r in rows:
   if r['reference_state']=='disappeared':
    values.append(0. if assisted else None);used|=assisted
   else:
    m=measurements.get((r['case_id'],mode));ax=m['axes'][policy] if m else None
    values.append(ax['short_axis_mm' if r['is_lymph_node'] else 'long_axis_mm'] if ax else None)
  total=None if any(v is None for v in values) else float(sum(values))
  gt_sod=sum((r['reference_sa_mm'] if r['is_lymph_node'] else r['reference_la_mm']) or 0 for r in rows)
  if i==0:
   baseline=total;nadir=total;code=None
  else:code=category(values,[r['is_lymph_node'] for r in rows],baseline,nadir)
  gt=rows[0]['reported_target_response']
  result.append(dict(patient_id=rows[0]['patient_id'],date=date,mode=mode,axis_policy=policy,
    disappearance_policy='report_zero_assisted' if assisted else 'segmentation_only',reported_disappearance_used_this_timepoint=used,
    report_disappearance_allowed_in_history=assisted,target_values_mm=dict(zip([r['lesion'] for r in rows],values)),
    predicted_sod_mm=total,reference_sod_mm=gt_sod,sod_error_mm=None if total is None else total-gt_sod,
    predicted_target_response=code,reported_target_response=gt,
    category_matches=(code==gt) if gt is not None and code not in [None,'NE'] else None,
    baseline_sod_mm=baseline,previous_nadir_sod_mm=nadir,prior_unevaluable_dates=list(missing_history_dates),
    percent_from_baseline=100*(total-baseline)/baseline if total is not None and baseline else None,
    percent_from_nadir=100*(total-nadir)/nadir if total is not None and nadir else None))
  if total is None:missing_history_dates.append(date)
  elif i==0 or baseline is not None:nadir=total if nadir is None else min(nadir,total)
 return result
