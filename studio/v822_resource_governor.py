"""Model-stage resource planning extension; no executor or permit authority.

All values carry provenance. Known resource limits never authorize dispatch.
The frozen V8.16 pair is not routed through any optimization here.
"""
from dataclasses import dataclass
from .v818_engine import Config, GuardError, WAN, GIB, exact_int, resources
from .v821_engine_extensions import MediaEngine

STAGES = ('A_MODEL_LOAD','B_TEXT_ENCODING','C_DIFFUSION','D_VAE','E_FRAME_STREAM','F_QUALITY','G_EXPORT')
BASES = ('MEASURED','HISTORICAL','CALCULATED','UNKNOWN')

@dataclass(frozen=True)
class Quantity:
    bytes: int | None
    basis: str
    def __post_init__(self):
        if self.basis not in BASES or (self.basis == 'UNKNOWN') != (self.bytes is None) or (self.bytes is not None and not exact_int(self.bytes,0,1024*GIB)):
            raise GuardError('RESOURCE_PROVENANCE')

@dataclass(frozen=True)
class StageEnvelope:
    name: str
    ram: Quantity
    vram: Quantity
    disk: Quantity
    def __post_init__(self):
        if self.name not in STAGES or not all(isinstance(q,Quantity) for q in (self.ram,self.vram,self.disk)):
            raise GuardError('STAGE_SCHEMA')


def geometry(c: Config) -> dict:
    if c['MODEL_ID'] != WAN:
        return {'shape':None,'latent_bytes':None,'basis':'UNKNOWN_FLUX_LAYOUT'}
    f,h,w = c['FRAME_COUNT'],c['HEIGHT'],c['WIDTH']
    shape=[1,48,(f-1)//4+1,h//16,w//16]
    size=4
    for n in shape: size*=n
    return {'shape':shape,'latent_fp32_bytes':size,'rgb24_bytes':f*h*w*3,'rgb_fp32_bytes':f*h*w*12,'basis':'CALCULATED_NOT_PEAK_MEMORY'}


def stage_plan(c: Config, current: dict, stages: list[StageEnvelope], *, ram_reserve: int, disk_reserve: int, vram_reserve: int = 0, vram_free: int | None = None) -> dict:
    """Sequential resource estimates, no overlap credit unless process exit is verified.

    Historical/calculated values are not current measurements. Even measured
    envelopes require trusted backend/lease/permit binding outside this module.
    Disk envelopes are cumulative retained/intermediate bounds per stage, not
    just incremental writes. No paid fallback or automatic retry.
    """
    if len(stages)!=len(STAGES) or tuple(s.name for s in stages)!=STAGES:
        raise GuardError('STAGE_ORDER')
    if any(not exact_int(x,0,1024*GIB) for x in (ram_reserve,disk_reserve,vram_reserve)):
        raise GuardError('RESERVE_SCHEMA')
    for k in ('effective_available_ram_bytes','free_disk_bytes'):
        v=current.get(k)
        if v is not None and not exact_int(v,0,2**63-1): raise GuardError('RESOURCE_SCHEMA')
    if vram_free is not None and not exact_int(vram_free,0,2**63-1): raise GuardError('RESOURCE_SCHEMA')
    b=c['RESOURCE_BUDGET'];checks={};rows=[]
    av=current.get('effective_available_ram_bytes');disk=current.get('free_disk_bytes')
    for s in stages:
        r,v,d=s.ram.bytes,s.vram.bytes,s.disk.bytes
        checks[s.name]={
            'ram_envelope_known':r is not None,
            'vram_envelope_known':v is not None,
            'disk_envelope_known':d is not None,
            'ram_fit':r is not None and av is not None and r+ram_reserve<=min(av,b['max_ram_bytes']),
            'vram_fit':v is not None and (v==0 and vram_reserve==0 or vram_free is not None and v+vram_reserve<=min(vram_free,b['max_vram_bytes'])),
            'disk_fit':d is not None and disk is not None and d+max(disk_reserve,b['min_free_disk_bytes'])<=disk,
        }
        rows.append({'stage':s.name,**{k:{'bytes':q.bytes,'basis':q.basis} for k,q in [('ram',s.ram),('vram',s.vram),('disk',s.disk)]}})
    return {'geometry':geometry(c),'stages':rows,'checks':checks,'resource_fit_estimate':all(all(x.values()) for x in checks.values()),'deadline_seconds':b['max_seconds'],'provider_quota':'UNKNOWN','permit_balance':'UNKNOWN','dispatch_allowed':False,'status':'BLOCKED_TRUSTED_EXECUTOR_REQUIRED','scope':'sequential resource envelope estimate; model activation peaks unqualified'}


def frozen_pair_limits(current:dict)->dict:
    """Hard resource minima from immutable V8.16 contract; no permit inference."""
    av=current.get('effective_available_ram_bytes');disk=current.get('free_disk_bytes')
    return {'ram_pass':type(av) is int and av>=12*GIB,'disk_pass':type(disk) is int and disk>=20*GIB,'ram_min_bytes':12*GIB,'disk_min_bytes':20*GIB,'dispatch_allowed':False,'permit_balance':'UNKNOWN'}

class PlannedInferenceEngine(MediaEngine):
    def plan_model_stages(self,stages,*,ram_reserve,disk_reserve,vram_reserve=0,vram_free=None):
        self._active()
        return stage_plan(self.c,resources(self.root),stages,ram_reserve=ram_reserve,disk_reserve=disk_reserve,vram_reserve=vram_reserve,vram_free=vram_free)
