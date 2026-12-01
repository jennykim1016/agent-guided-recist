"""One case, kernel read isolation, frozen v2 controller, original-NN error fallback."""
import argparse,ctypes,errno,hashlib,json,os,pathlib,random,shutil,sys,time,traceback
P=argparse.ArgumentParser();P.add_argument('--request',required=True);a=P.parse_args()
request=pathlib.Path(a.request).resolve();req=json.load(open(request));out=pathlib.Path(req['output']);out.mkdir(parents=True,exist_ok=True)
def save(path,data):path.write_text(json.dumps(data,indent=2,default=str)+'\n')
def sha(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
# Configuration contains CT/point, chosen checkpoint, and original NN only; no GT or Dice.
R=pathlib.Path(req['root']);case=req['case'];spec=req['spec'];start=time.monotonic()
os.environ['TMPDIR']=str(out/'tmp');(out/'tmp').mkdir(exist_ok=True)
os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
os.environ['MPLCONFIGDIR']=str(out/'tmp/mpl');os.environ['XDG_CACHE_HOME']=str(out/'tmp/cache');os.environ['TORCHINDUCTOR_CACHE_DIR']=str(out/'tmp/triton')
os.environ['TRITON_CACHE_DIR']=str(out/'tmp/triton_cache');os.environ['TORCH_EXTENSIONS_DIR']=str(out/'tmp/torch_extensions');os.environ['HF_HOME']=str(out/'tmp/hf');os.environ['PYTHONDONTWRITEBYTECODE']='1';os.environ['TOKENIZERS_PARALLELISM']='false'
if spec['name']=='qwen122_int4' and pathlib.Path(sys.prefix)!=R/'runtime122':
 if not (R/'runtime_122_setup/ready.json').exists():raise RuntimeError('Private GPTQ runtime not ready')
 os.execv(str(R/'runtime122/bin/python'),[str(R/'runtime122/bin/python'),*sys.argv])
if spec['name']=='qwen122_int4':
 import fcntl
 _capacity_lock=(R/'host_122_capacity.lock').open('a')
 fcntl.flock(_capacity_lock,fcntl.LOCK_EX)
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import torch,numpy as np
# CUDA device is selected exclusively by the parent worker's visible-device mapping.
if req.get('vlm_placement')=='sequential_gpu1':torch.cuda.set_device(1)
torch.cuda.init();assert torch.cuda.device_count()==2
libc=ctypes.CDLL(None,use_errno=True);libc.syscall.restype=ctypes.c_long
abi=libc.syscall(444,0,0,1)
if abi<3:raise RuntimeError('Landlock ABI>=3 required')
class Rules(ctypes.Structure):_fields_=[('handled_access_fs',ctypes.c_uint64)]
class Rule(ctypes.Structure):
 _pack_=1
 _fields_=[('allowed_access',ctypes.c_uint64),('parent_fd',ctypes.c_int32)]
rights=(1<<2)|(1<<3)|(1<<13);attr=Rules(rights);fd=libc.syscall(444,ctypes.byref(attr),ctypes.sizeof(attr),0)
if fd<0:raise OSError(ctypes.get_errno(),'create Landlock')
allow=['/usr','/opt/conda','/path/to/researcher/.conda/envs/tumormap','/lib','/lib64','/bin','/etc','/proc','/sys','/dev','/run',str(R/'code'),str(out),str(pathlib.Path(sys.prefix)),spec['path'],req['advisor_spec']['path'],req['nn_model'],case['ct_path'],case['baseline_path']]
# Extra runtime packages are code-only and have no access to other experiment inputs.
if spec['name']=='qwen122_int4':allow.append(str(R/'runtime_extras122'))
if (R/'runtime_extras').exists():allow.append(str(R/'runtime_extras'))
allow.extend(p for p in sys.path if p.endswith('/site-packages') and pathlib.Path(p).is_dir())
for path in sorted(set(allow)):
 p=pathlib.Path(path)
 if not p.exists():continue
 f=os.open(p,os.O_PATH|os.O_CLOEXEC);rule=Rule(rights if p.is_dir() else 1<<2,f)
 ret=libc.syscall(445,fd,1,ctypes.byref(rule),0);os.close(f)
 if ret<0:raise OSError(ctypes.get_errno(),'allow '+path)
assert libc.prctl(38,1,0,0,0)==0
if libc.syscall(446,fd,0)<0:raise OSError(ctypes.get_errno(),'restrict Landlock')
os.close(fd)
probes=[]
for forbidden in ['/private/reference/evaluation_manifest.json','/private/reference/configuration.json',str(R/'selection.json')]:
 for native in [False,True]:
  if native:
   ctypes.set_errno(0);f=libc.open(forbidden.encode(),os.O_RDONLY);err=ctypes.get_errno()
   if f>=0:os.close(f);raise RuntimeError('Forbidden read succeeded')
  else:
   try:f=os.open(forbidden,os.O_RDONLY)
   except OSError as exc:err=exc.errno
   else:os.close(f);raise RuntimeError('Forbidden read succeeded')
  assert err in [errno.EACCES,errno.EPERM],(forbidden,err)
  probes.append(dict(path=forbidden,native=native,errno=err))
save(out/'isolation.json',dict(abi=abi,allowlist=allow,denied_probes=probes,visible_gpu=os.environ['CUDA_VISIBLE_DEVICES']))
sys.path[:0]=[str(R/'code/agent'),str(R/'code')]
from reproducibility import configure_determinism
configure_determinism()
random.seed(42);np.random.seed(42);torch.manual_seed(42);torch.cuda.manual_seed_all(42)
import config,nninteractive_api,qwen_review
from model_client import ObservationLoopError
from consulting_client import ConsultingClient
config.MODELS=tuple(config.MODELS)+(spec['name'],)
original_reviewer=qwen_review.QwenReviewer
class Reviewer(original_reviewer):
 def __init__(self,model_path=None,device='cuda:0',skill=None,**kw):
  super().__init__(model_path,device,skill,client=ConsultingClient(spec,req['advisor_spec'],out/'consultation_runtime',vlm_placement=req.get('vlm_placement','split')))
qwen_review.QwenReviewer=Reviewer
original_initialize=nninteractive_api.NNInteractiveAPI.initialize
def initialize(self,point):
 random.seed(42);np.random.seed(42);torch.manual_seed(42);torch.cuda.manual_seed_all(42)
 return original_initialize(self,point)
nninteractive_api.NNInteractiveAPI.initialize=initialize
# A repeated view on the same mask adds no new image evidence. This common,
# GT-free compute circuit breaker never chooses a correction or candidate.
import inspect
from agent_action import AgentActions
for method_name in ['view','view_bulk']:
 original_method=getattr(AgentActions,method_name)
 def make_guard(original_method,method_name):
  signature=inspect.signature(original_method)
  def guarded(self,*args,**kwargs):
   caller=inspect.currentframe().f_back
   automatic=caller.f_globals.get('__name__','').split('.')[-1]=='initial_views'
   del caller
   if automatic:return original_method(self,*args,**kwargs)
   bound=signature.bind(self,*args,**kwargs);bound.apply_defaults()
   arguments={k:v for k,v in bound.arguments.items() if k!='self'}
   current=self.backend.mask();digest=hashlib.sha256(memoryview(current).cast('B')).hexdigest()
   key=json.dumps(dict(mask_sha256=digest,name=method_name,arguments=arguments),sort_keys=True,default=str)
   counts=getattr(self,'_comparison_observation_counts',{});counts[key]=counts.get(key,0)+1;self._comparison_observation_counts=counts
   if counts[key]>=3:raise ObservationLoopError('Third identical observation request with unchanged mask; use original NN fallback')
   return original_method(self,*args,**kwargs)
  return guarded
 setattr(AgentActions,method_name,make_guard(original_method,method_name))
final=out/'final.nii.gz'
try:
 import main
 sys.argv=['main.py','--ct',case['ct_path'],'--point',*map(str,case['point_zyx']),'--model',spec['name'],'--nninteractive-model',req['nn_model'],'--nninteractive-device','cuda:0','--qwen-model',spec['path'],'--qwen-device','cuda:0','--output-dir',str(out/'agent'),'--skill',str(R/'code/skill_english.md')]
 if req.get('initial_baseline_path'):sys.argv.extend(['--initial-mask',req['initial_baseline_path']])
 main.main()
 agent=out/'agent'/case['identifier'];run=json.load(open(agent/'run_summary.json'))
 source=agent/'chosen/mask.nii.gz';assert source.exists()
 shutil.copy2(source,final)
 result=dict(result_kind='agent',termination_reason=run['termination_reason'],active_baseline_round=run['active_baseline_round'])
except Exception as exc:
 traceback.print_exc()
 shutil.copy2(case['baseline_path'],final)
 result=dict(result_kind='nninteractive_fallback',failure_category=type(exc).__name__,failure_reason=f'{type(exc).__name__}: {exc}',traceback=traceback.format_exc())
result.update(identifier=case['identifier'],model=spec['name'],seconds=time.monotonic()-start,prediction=str(final),prediction_sha256=sha(final),seed=42,request_sha256=sha(request))
save(out/'complete.json',result)
print(json.dumps(result),flush=True)
