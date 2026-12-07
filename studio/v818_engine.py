"""V8.18 isolated control-plane candidate. No autonomous dispatch or network calls.

Only CPU control-plane operations are enabled. A deployment must bind a trusted
Execution Guard lease/verifier and exact model/runtime receipts before enabling
any live backend. Unsupported options fail closed; no generated media claims.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import tempfile
import time
from typing import Any

GIB = 1024**3
FLUX = 'FLUX.2-klein-4B'
WAN = 'Wan2.2-TI2V-5B'
COMFY = 'COMFYUI_BACKEND'
SGL = 'SGLANG_BACKEND'
DIFF = 'DIFFUSERS_BACKEND'
SG_SHA = 'baa9befa381511cd4d56f83980951e5a45fffc6d'
COMFY_SHA = '66c6fd4c0416e0db7b2d86df626ee7fb5b6b0d68'
HEX = re.compile(r'[0-9a-f]{64}\Z')
OPERATIONS = ('GET_CAPABILITIES', 'VALIDATE_CONFIG', 'PREFLIGHT', 'LOAD_MODEL',
              'PREPARE_INPUT', 'GENERATE_IMAGE', 'GENERATE_VIDEO', 'GET_PROGRESS',
              'CHECKPOINT', 'RESUME', 'CANCEL', 'SAVE_ARTIFACT', 'COLLECT_METRICS',
              'RELEASE_RESOURCES')
FIELDS = frozenset('MODEL_ID MODEL_DIGEST BACKEND_ID BACKEND_VERSION PROMPT NEGATIVE_PROMPT SEED WIDTH HEIGHT FRAME_COUNT FPS SAMPLER SCHEDULER STEPS GUIDANCE PRECISION ATTENTION_BACKEND OFFLOAD_CONFIG RESOURCE_BUDGET'.split())

class GuardError(ValueError):
    pass

class Unsupported(GuardError):
    pass

class AdmissionBlocked(GuardError):
    pass


def canonical(x: Any) -> bytes:
    return json.dumps(x, sort_keys=True, separators=(',', ':'), ensure_ascii=False,
                      allow_nan=False).encode('utf-8')


def digest(x: Any) -> str:
    return hashlib.sha256(canonical(x)).hexdigest()


def valid_sha(value: Any) -> bool:
    return isinstance(value, str) and HEX.fullmatch(value) is not None


def file_sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def exact_int(v: Any, lo: int, hi: int) -> bool:
    return type(v) is int and lo <= v <= hi


def numeric(v: Any, lo: float, hi: float) -> bool:
    return type(v) in (float, int) and lo <= v <= hi and math.isfinite(v)


def private_file(root: Path, relative: str, max_bytes: int | None = None) -> Path:
    """Require a regular, non-symlink file in the caller's isolated root.

    This is not a substitute for OS-level isolation or hostile concurrent-writer
    protection. No arbitrary paths, links or device nodes are accepted.
    """
    root = Path(root).absolute()
    p = Path(relative)
    if not relative or p.is_absolute() or '..' in p.parts or '\\' in relative:
        raise GuardError('UNSAFE_PATH')
    if root.is_symlink() or not root.is_dir():
        raise GuardError('INVALID_ROOT')
    q = root
    for part in p.parts:
        q = q / part
        if q.is_symlink():
            raise GuardError('SYMLINK_REJECTED')
    try:
        s = q.stat()
    except FileNotFoundError as e:
        raise GuardError('FILE_MISSING') from e
    if not stat.S_ISREG(s.st_mode) or (max_bytes is not None and s.st_size > max_bytes):
        raise GuardError('FILE_TYPE_OR_SIZE')
    if not q.resolve().is_relative_to(root.resolve()):
        raise GuardError('UNSAFE_PATH')
    return q


@dataclass(frozen=True)
class Config:
    _canonical: bytes

    @classmethod
    def parse(cls, raw: dict[str, Any]) -> Config:
        if type(raw) is not dict or set(raw) != FIELDS:
            raise GuardError('CONFIG_FIELDS')
        if raw['MODEL_ID'] not in (FLUX, WAN) or not valid_sha(raw['MODEL_DIGEST']):
            raise GuardError('MODEL_ID_OR_DIGEST')
        b = raw['BACKEND_ID']
        if b not in (COMFY, SGL, DIFF):
            raise GuardError('BACKEND_ID')
        v = raw['BACKEND_VERSION']
        if not isinstance(v, str) or not re.fullmatch(r'[A-Za-z0-9._+\-]{1,120}', v):
            raise GuardError('BACKEND_VERSION')
        if not isinstance(raw['PROMPT'], str) or not 1 <= len(raw['PROMPT'].strip()) <= 1800:
            raise GuardError('PROMPT')
        if not isinstance(raw['NEGATIVE_PROMPT'], str) or len(raw['NEGATIVE_PROMPT']) > 1800:
            raise GuardError('NEGATIVE_PROMPT')
        if any('\x00' in raw[x] for x in ('PROMPT', 'NEGATIVE_PROMPT')):
            raise GuardError('PROMPT_NUL')
        if not exact_int(raw['SEED'], 0, 2**32-1):
            raise GuardError('SEED')
        div = 32 if raw['MODEL_ID'] == WAN else 16
        for k in ('WIDTH', 'HEIGHT'):
            if not exact_int(raw[k], 256, 2048) or raw[k] % div:
                raise GuardError('GEOMETRY')
        f, fps = raw['FRAME_COUNT'], raw['FPS']
        if raw['MODEL_ID'] == WAN:
            if not exact_int(f, 9, 241) or (f-1)%4 or not exact_int(fps, 1, 60):
                raise GuardError('FRAME_CLOCK')
        elif type(f) is not int or f != 1 or fps is not None:
            raise GuardError('IMAGE_CLOCK')
        if not exact_int(raw['STEPS'], 1, 150) or not numeric(raw['GUIDANCE'], 0, 30):
            raise GuardError('SAMPLE_BOUNDS')
        for k in ('SAMPLER', 'SCHEDULER'):
            if not isinstance(raw[k], str) or not re.fullmatch(r'[A-Za-z0-9_\-.]{1,80}', raw[k]):
                raise GuardError('SAMPLE_NAME')
        if raw['PRECISION'] not in ('FP32','FP16','BF16','INT8','FP8'):
            raise GuardError('PRECISION')
        if raw['ATTENTION_BACKEND'] not in ('SDPA_MATH','SDPA_AUTO','FLASH_ATTENTION_2','FLASH_ATTENTION_3','XFORMERS','TRITON'):
            raise GuardError('ATTENTION_BACKEND')
        off = raw['OFFLOAD_CONFIG']
        if type(off) is not dict or set(off) != {'mode','vae_cpu'} or off['mode'] not in ('none','cpu','layerwise') or type(off['vae_cpu']) is not bool:
            raise GuardError('OFFLOAD_CONFIG')
        budget = raw['RESOURCE_BUDGET']
        limits = {'max_ram_bytes':(128*1024**2, 1024*GIB),'max_vram_bytes':(0, 1024*GIB),
                  'min_free_disk_bytes':(0, 1024*GIB),'max_seconds':(1,14400)}
        if type(budget) is not dict or set(budget) != set(limits) or any(not exact_int(budget[k],*v) for k,v in limits.items()):
            raise GuardError('RESOURCE_BUDGET')
        return cls(canonical(raw))

    def as_dict(self) -> dict:
        return json.loads(self._canonical)

    @property
    def sha(self) -> str:
        return hashlib.sha256(self._canonical).hexdigest()

    def __getitem__(self, k: str) -> Any:
        return self.as_dict()[k]


def read_int(path: str) -> int | None:
    try:
        return int(Path(path).read_text().strip())
    except (OSError,ValueError):
        return None


def resources(root: Path) -> dict:
    try:
        host_available = int(next(l.split()[1] for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:'))) * 1024
    except (StopIteration, OSError, ValueError):
        host_available = None
    limit = read_int('/sys/fs/cgroup/memory.max')
    current = read_int('/sys/fs/cgroup/memory.current')
    available = host_available
    if limit is not None and current is not None:
        remaining = max(0, limit-current)
        available = remaining if available is None else min(available,remaining)
    return {'cgroup_limit_bytes':limit,'cgroup_current_bytes':current,'effective_available_ram_bytes':available,
            'free_disk_bytes':shutil.disk_usage(root).free,
            'affinity_cpus':len(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else os.cpu_count()}


def gpu_preflight(root: Path, *, probe_gpu: bool = False) -> dict:
    """Small actual math/SDPA probes; no model download, no scheduler allocation.

    GPU operations run only if caller explicitly permits *local allocated* GPU.
    A successful micro-operation cannot certify a model pipeline.
    """
    r = {'resources':resources(root),'model_loaded':False,'generated':False,
         'gpu_probe_requested':probe_gpu,'devices':[], 'packages':{}}
    for p in ('torch','numpy','safetensors','sglang','diffusers','xformers','triton','flash-attn','huggingface_hub'):
        try:r['packages'][p]=importlib.metadata.version(p)
        except importlib.metadata.PackageNotFoundError:r['packages'][p]=None
    try:
        import torch
        from torch.nn import functional as F
        from torch.nn.attention import sdpa_kernel, SDPBackend
    except ImportError:
        r['status']='TORCH_OR_SDPA_MISSING';return r
    r['cuda_build']=torch.version.cuda
    r['cuda_available']=torch.cuda.is_available()
    r['cpu_sdpa']={}
    for name,dtype in [('FP32',torch.float32),('FP16',torch.float16),('BF16',torch.bfloat16)]:
        try:
            x=torch.ones((1,2,8,16),dtype=dtype)
            with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
                y=F.scaled_dot_product_attention(x,x,x)
            r['cpu_sdpa'][name]='PASS' if torch.isfinite(y).all().item() and torch.allclose(y,x) else 'FAIL_NUMERIC'
        except Exception as e:r['cpu_sdpa'][name]='FAIL_'+type(e).__name__
    if not r['cuda_available']:
        r['status']='NO_GPU';return r
    if not probe_gpu:
        r['status']='GPU_NOT_PROBED_NO_ADMISSION';return r
    # Do not call nvidia-smi unless a device is already present.
    try:
        r['driver']=subprocess.check_output(['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader'],text=True,timeout=10).strip().splitlines()
    except (OSError,subprocess.SubprocessError):r['driver']=None
    for i in range(torch.cuda.device_count()):
        d=torch.device('cuda',i);cap=torch.cuda.get_device_capability(i)
        with torch.cuda.device(d):
            free,total=torch.cuda.mem_get_info(i)
            row={'name':torch.cuda.get_device_name(i),'compute_capability':list(cap),'free_vram_bytes':free,'total_vram_bytes':total,
                 'native_bf16_candidate':cap[0]>=8,'tensor_core_candidate':cap[0]>=7,
                 'native_fp8_candidate':cap>=(8,9),'sdpa_math':{},'int8_native_kernel':'UNVERIFIED','fp8_native_kernel':'UNVERIFIED',
                 'flash_attention_2':'NOT_PROBED' if cap[0]>=8 else 'BLOCKED_CC',
                 'flash_attention_3':'NOT_PROBED' if cap[0]>=9 else 'BLOCKED_CC',
                 'xformers':'UNVERIFIED','triton':'UNVERIFIED','vae':'UNVERIFIED','cpu_offload':'UNVERIFIED'}
            torch.cuda.reset_peak_memory_stats(i)
            for name,dtype in [('FP32',torch.float32),('FP16',torch.float16),('BF16',torch.bfloat16)]:
                if name=='BF16' and cap[0]<8:
                    row['sdpa_math'][name]='BLOCKED_NON_NATIVE';continue
                try:
                    x=torch.ones((1,2,8,16),device=d,dtype=dtype)
                    with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
                        y=F.scaled_dot_product_attention(x,x,x)
                    torch.cuda.synchronize(d)
                    row['sdpa_math'][name]='PASS' if torch.isfinite(y).all().item() and torch.allclose(y,x) else 'FAIL_NUMERIC'
                    del x,y
                except Exception as e:row['sdpa_math'][name]='FAIL_'+type(e).__name__
            row['probe_peak_allocated_bytes']=torch.cuda.max_memory_allocated(i)
            r['devices'].append(row)
    r['status']='MICROPROBE_ONLY';return r


class Backend:
    id: str
    def get_capabilities(self) -> dict:
        return {'backend':self.id,'operations':{op: ('CONTROL_PLANE' if op in ('GET_CAPABILITIES','VALIDATE_CONFIG','PREFLIGHT','PREPARE_INPUT','GET_PROGRESS','CHECKPOINT','RESUME','CANCEL','SAVE_ARTIFACT','COLLECT_METRICS','RELEASE_RESOURCES') else 'BLOCKED') for op in OPERATIONS},
                'IMPLEMENTED_SCOPE':'CPU_CONTROL_PLANE','GPU_QUALIFIED':False,'MODEL_QUALIFIED':False,'PRODUCTION_APPROVED':False,'exact_neural_resume':False}
    def validate_config(self, c: Config) -> dict:
        if c['BACKEND_ID'] != self.id:
            raise GuardError('BACKEND_MISMATCH')
        return {'status':'CONFIG_SCHEMA_VALID','backend':self.id,'dispatch':False}
    def load_model(self, *_a, **_kw):
        raise AdmissionBlocked('LIVE_MODEL_LOAD_REQUIRES_TRUSTED_ADMISSION')
    def generate_image(self, *_a, **_kw):
        raise AdmissionBlocked('LIVE_IMAGE_GENERATION_NOT_QUALIFIED')
    def generate_video(self, *_a, **_kw):
        raise AdmissionBlocked('LIVE_VIDEO_GENERATION_NOT_QUALIFIED')


class ComfyUIBackend(Backend):
    id=COMFY
    def get_capabilities(self) -> dict:
        return {**super().get_capabilities(),'pinned_revision':COMFY_SHA,
                'wan':'EXISTING_STUDIO_GRAPH_BINDING','flux':'HISTORICAL_STUDIO_PATH_NOT_ADAPTED',
                'fixed_wan_sampler':'uni_pc','fixed_wan_scheduler':'simple','fixed_wan_fps':24,'fixed_wan_guidance':5.0}
    def validate_config(self,c:Config)->dict:
        v=super().validate_config(c)
        if c['BACKEND_VERSION']!=COMFY_SHA:raise GuardError('COMFY_REVISION_MISMATCH')
        if c['MODEL_ID']!=WAN:raise Unsupported('FLUX_COMFY_BINDING_NOT_ADAPTED')
        for k,expected in {'FPS':24,'GUIDANCE':5.0,'SAMPLER':'uni_pc','SCHEDULER':'simple'}.items():
            if c[k]!=expected:raise Unsupported('FIXED_COMFY_'+k)
        from studio.comfy_neural import WAN_LANDSCAPE, wan_geometry
        profile = 'landscape720' if (c['WIDTH'], c['HEIGHT']) == WAN_LANDSCAPE else 'portrait'
        if not wan_geometry(c['WIDTH'],c['HEIGHT'],profile) or not 12<=c['STEPS']<=50 or len(c['PROMPT'].strip())<12:
            raise Unsupported('EXISTING_WAN_GRAPH_GEOMETRY_OR_STEPS')
        return {**v,'status':'COMFY_GRAPH_PARAMETERS_MATCH','negative_prompt':'VERIFY_AGAINST_EXISTING_CONSTANT','runtime_options':'VERIFY_ACTUAL_SERVER'}
    def prepare_workflow(self,c:Config,image_name:str)->dict:
        """Uses the existing Studio implementation, not a duplicated Wan graph."""
        self.validate_config(c)
        try:from studio.comfy_neural import NEGATIVE,wan22_workflow,WAN_LANDSCAPE
        except ImportError as e:raise AdmissionBlocked('EXISTING_STUDIO_MODULE_NOT_MOUNTED') from e
        if c['NEGATIVE_PROMPT']!=NEGATIVE:raise Unsupported('FIXED_COMFY_NEGATIVE_PROMPT')
        profile = 'landscape720' if (c['WIDTH'], c['HEIGHT']) == WAN_LANDSCAPE else 'portrait'
        graph=wan22_workflow(image_name,c['PROMPT'],c['SEED'],width=c['WIDTH'],height=c['HEIGHT'],frames=c['FRAME_COUNT'],steps=c['STEPS'],profile=profile)
        return {'graph':graph,'graph_sha256':digest(graph),'status':'GRAPH_PREPARED_NO_EXECUTION','runtime_precision_offload_verified':False}


class SGLangBackend(Backend):
    id=SGL
    def get_capabilities(self)->dict:
        return {**super().get_capabilities(),'pinned_revision':SG_SHA,'release':'0.5.22',
                'native_model_ids':{FLUX:'black-forest-labs/FLUX.2-klein-4B',WAN:'Wan-AI/Wan2.2-TI2V-5B-Diffusers'},
                'direct_comfy_weights':'UNVERIFIED_NOT_APPROVED','comfy_integrated_mode':'NO_EXACT_CHECKPOINT_SPEC_FOUND'}
    def validate_config(self,c:Config)->dict:
        v=super().validate_config(c)
        if c['BACKEND_VERSION']!=SG_SHA:raise GuardError('SGLANG_REVISION_MISMATCH')
        if c['MODEL_ID']==FLUX and (c['NEGATIVE_PROMPT'] or c['GUIDANCE'] not in (0,1)):
            raise Unsupported('DISTILLED_KLEIN_GUIDANCE_OR_NEGATIVE_UNQUALIFIED')
        # Do not map sampler/scheduler names onto unverified implementations.
        return {**v,'status':'NATIVE_MODEL_REGISTERED_SOURCE_ONLY','unverified_parameters':['SAMPLER','SCHEDULER','PRECISION','ATTENTION_BACKEND','OFFLOAD_CONFIG','GUIDANCE'],'dispatch':False}


class DiffusersBackend(Backend):
    id=DIFF
    def get_capabilities(self)->dict:
        return {**super().get_capabilities(),'candidate_format':'DIFFUSERS_DIRECTORY','runtime':'NOT_INSTALLED_OR_QUALIFIED','direct_comfy_weights':'UNVERIFIED_NOT_APPROVED'}
    def validate_config(self,c:Config)->dict:
        v=super().validate_config(c)
        return {**v,'status':'DIFFUSERS_SCHEMA_ONLY','unverified_parameters':['SAMPLER','SCHEDULER','PRECISION','ATTENTION_BACKEND','OFFLOAD_CONFIG','GUIDANCE'],'dispatch':False}


BACKENDS={b.id:b for b in (ComfyUIBackend(), SGLangBackend(), DiffusersBackend())}


def verify_model_manifest(root:Path, manifest:dict, expected_digest:str)->dict:
    """Digest must be supplied by an external trusted contract, not self-attested."""
    if not valid_sha(expected_digest) or digest(manifest)!=expected_digest:
        raise GuardError('MODEL_MANIFEST_DIGEST_MISMATCH')
    if type(manifest) is not dict or set(manifest)!={'model_id','files'} or manifest['model_id'] not in (FLUX,WAN) or type(manifest['files']) is not list or not 1<=len(manifest['files'])<=2048:
        raise GuardError('MODEL_MANIFEST_SCHEMA')
    seen=set();total=0
    for f in manifest['files']:
        if type(f) is not dict or set(f)!={'path','bytes','sha256'} or not isinstance(f['path'],str) or not exact_int(f['bytes'],1,100*GIB) or not valid_sha(f['sha256']) or f['path'] in seen:
            raise GuardError('MODEL_FILE_SCHEMA')
        p=private_file(root,f['path']);seen.add(f['path'])
        if p.stat().st_size!=f['bytes'] or file_sha(p)!=f['sha256']:
            raise GuardError('MODEL_FILE_MISMATCH')
        total+=f['bytes']
    return {'status':'MANIFEST_BYTES_MATCH','model_id':manifest['model_id'],'files':len(seen),'bytes':total,'manifest_sha256':expected_digest,'actual_runtime_loaded':False}


def prepare_input(root:Path,relative:str,expected_sha:str)->dict:
    if not valid_sha(expected_sha):raise GuardError('INPUT_DIGEST')
    p=private_file(root,relative,32*1024**2)
    if file_sha(p)!=expected_sha:raise GuardError('INPUT_DIGEST_MISMATCH')
    from PIL import Image
    with Image.open(p) as im:
        if im.format not in ('PNG','JPEG','WEBP') or not (1<=im.width<=4096 and 1<=im.height<=4096) or getattr(im,'n_frames',1)!=1:raise GuardError('INPUT_FORMAT')
        size=im.size;im.verify()
    return {'status':'INPUT_VERIFIED','sha256':expected_sha,'width':size[0],'height':size[1],'bytes':p.stat().st_size}


def atomic_new(path:Path,data:bytes)->None:
    """Atomic publish, no overwrite; file remains private at mode 0600."""
    path=Path(path)
    fd,tmp=tempfile.mkstemp(prefix='.v818-',dir=path.parent)
    try:
        with os.fdopen(fd,'wb') as f:
            f.write(data);f.flush();os.fsync(f.fileno())
        os.link(tmp,path)
    finally:Path(tmp).unlink(missing_ok=True)


class Engine:
    """Control-plane state; deliberately no trusted live-dispatch implementation."""
    def __init__(self,c:Config,root:Path):
        self.c=c;self.root=Path(root);self.backend=BACKENDS[c['BACKEND_ID']];self.backend.validate_config(c)
        self.state='PREPARED';self.input=None;self.model=None;self.created=time.monotonic();self.released=False
    def _active(self):
        if self.state!='PREPARED' or self.released:raise AdmissionBlocked('STATE_NOT_PREPARED')
    def get_capabilities(self):return self.backend.get_capabilities()
    def validate_config(self):return self.backend.validate_config(self.c)
    def preflight(self,*,probe_gpu=False):
        self._active();r=gpu_preflight(self.root,probe_gpu=probe_gpu);b=self.c['RESOURCE_BUDGET'];av=r['resources']['effective_available_ram_bytes']
        r['budget_checks']={'ram_available_at_least_declared_budget':av is not None and av>=b['max_ram_bytes'],'disk_free':r['resources']['free_disk_bytes']>=b['min_free_disk_bytes']}
        r['dispatch_allowed']=False;return r
    def verify_model(self,manifest:dict):
        self._active();v=verify_model_manifest(self.root,manifest,self.c['MODEL_DIGEST'])
        if v['model_id']!=self.c['MODEL_ID']:raise GuardError('MODEL_ID_MISMATCH')
        self.model=v;return dict(v)
    def load_model(self):self._active();return self.backend.load_model()
    def prepare_input(self,relative,sha):
        self._active();self.input=prepare_input(self.root,relative,sha);return dict(self.input)
    def generate_image(self):self._active();return self.backend.generate_image()
    def generate_video(self):self._active();return self.backend.generate_video()
    def get_progress(self):return {'state':self.state,'neural_steps_completed':None,'inference_performed':False,'released':self.released}
    def checkpoint(self,path:Path):
        self._active();path=Path(path).absolute()
        if path.parent.resolve()!=self.root.resolve() or path.parent.is_symlink():raise GuardError('CHECKPOINT_OUTSIDE_ROOT')
        p={'schema':1,'config_sha256':self.c.sha,'state':'PREPARED','neural_checkpoint':False,'input':self.input,'model':self.model}
        raw=canonical(p);atomic_new(path,raw);return hashlib.sha256(raw).hexdigest()
    @classmethod
    def resume(cls,c:Config,root:Path,path:Path,expected_sha:str):
        pth=Path(path).absolute()
        if pth.parent.resolve()!=Path(root).resolve():raise GuardError('CHECKPOINT_OUTSIDE_ROOT')
        checked=private_file(root,pth.name,1024*1024)
        with checked.open('rb') as f:raw=f.read(1024*1024+1)
        if len(raw)>1024*1024 or not valid_sha(expected_sha) or hashlib.sha256(raw).hexdigest()!=expected_sha:raise GuardError('CHECKPOINT_DIGEST')
        p=json.loads(raw)
        if type(p) is not dict or p.get('schema')!=1 or p.get('config_sha256')!=c.sha or p.get('state')!='PREPARED' or p.get('neural_checkpoint') is not False:raise GuardError('CHECKPOINT_CONTRACT')
        # Provenance cannot be re-used after restart without re-reading files.
        e=cls(c,root);return e
    def cancel(self):
        if self.released:raise AdmissionBlocked('RESOURCES_RELEASED')
        self.state='CANCELLED';return self.get_progress()
    def save_artifact(self,relative:str,expected_sha:str):
        self._active();p=private_file(self.root,relative)
        if not valid_sha(expected_sha) or file_sha(p)!=expected_sha:raise GuardError('ARTIFACT_DIGEST')
        return {'sha256':expected_sha,'bytes':p.stat().st_size,'provenance':'EXISTING_FILE_NOT_GENERATION','quality':'UNVERIFIED_QUALITY'}
    def collect_metrics(self):return {'elapsed_control_plane_seconds':time.monotonic()-self.created,'inference_performed':False,'generation_metrics':None}
    def release_resources(self):self.released=True;return self.get_progress()
