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

# Durable *logical* planning reservations. Deliberately separate from provider
# leases, physical enforcement and machine permits; no dispatch API.
RESOURCE_KEYS=('cpu_threads','ram_bytes','vram_bytes','disk_bytes','jobs')


def request_vector(value):
    if type(value) is not dict or set(value)!=set(RESOURCE_KEYS):raise GuardError('RESERVATION_VECTOR')
    for key in RESOURCE_KEYS:
        low=1 if key in ('cpu_threads','ram_bytes','disk_bytes','jobs') else 0
        high=4096 if key in ('cpu_threads','jobs') else 1024*GIB
        if not exact_int(value[key],low,high):raise GuardError('RESERVATION_VECTOR')
    return {k:value[k] for k in RESOURCE_KEYS}


class PlanningReservations:
    """One trusted local principal and one SQLite ledger per project budget.
    No expiry-based reclamation. UNKNOWN holds budget until authoritative
    reconciliation becomes available; this class cannot release UNKNOWN.
    Capacity is a planning cap, not a physical provider reservation.
    """
    def __init__(self, path, capacity):
        import sqlite3,os,json,stat
        from pathlib import Path
        from .model_acquisition import _root
        path=Path(path).absolute();_root(path.parent)
        if path.is_symlink() or (path.exists() and (not path.is_file() or path.stat().st_mode & 0o077)):
            raise GuardError('RESERVATION_PRIVATE_DB')
        fd=os.open(path,os.O_CREAT|os.O_RDWR|os.O_NOFOLLOW|os.O_NONBLOCK,0o600)
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode):raise GuardError('RESERVATION_PRIVATE_DB')
        finally:os.close(fd)
        self.path=path;self.capacity=request_vector(capacity)
        self.db=sqlite3.connect(path,timeout=10,isolation_level=None)
        try:
            self.db.execute('PRAGMA synchronous=FULL')
            self.db.execute('BEGIN IMMEDIATE')
            self.db.execute('CREATE TABLE IF NOT EXISTS planning_capacity (id INTEGER PRIMARY KEY CHECK(id=1), body TEXT NOT NULL)')
            self.db.execute('CREATE TABLE IF NOT EXISTS planning_reservations (job TEXT PRIMARY KEY, plan_sha TEXT NOT NULL, token TEXT NOT NULL UNIQUE, vector TEXT NOT NULL, state TEXT NOT NULL CHECK(state IN (\'RESERVED\',\'UNKNOWN\',\'RELEASED\')), observation TEXT)')
            body=json.dumps(self.capacity,sort_keys=True,separators=(',',':'))
            self.db.execute('INSERT OR IGNORE INTO planning_capacity VALUES(1,?)',(body,))
            if self.db.execute('SELECT body FROM planning_capacity WHERE id=1').fetchone()!=(body,):raise GuardError('RESERVATION_CAPACITY_CHANGED')
            self.db.execute('COMMIT')
        except BaseException:
            self.db.close();raise

    def __enter__(self):return self
    def __exit__(self,*_):self.db.close()

    def _active_sum(self):
        import json
        total={k:0 for k in RESOURCE_KEYS}
        for (raw,) in self.db.execute("SELECT vector FROM planning_reservations WHERE state IN ('RESERVED','UNKNOWN')"):
            row=request_vector(json.loads(raw))
            for k,v in row.items():total[k]+=v
        return total

    def _report(self,job,row,reused=False):
        import json
        sha,token,raw,state,obs=row
        v=request_vector(json.loads(raw))
        return {'job_id':job,'plan_sha256':sha,'local_reservation_id':token,'requested':v,'reserved':v if state!='RELEASED' else {k:0 for k in RESOURCE_KEYS},
                'released':v if state=='RELEASED' else {k:0 for k in RESOURCE_KEYS},'enforced':None,'observed':json.loads(obs) if obs else None,
                'state':state,'reused':reused,'dispatch_allowed':False,'authoritative_permit':False,'scope':'LOCAL_LOGICAL_PLANNING_ONLY'}

    def reserve(self,job,plan_sha,vector,*,workspace):
        import json,secrets,re,os
        from .v818_engine import valid_sha
        if not isinstance(job,str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{1,100}',job) or not valid_sha(plan_sha):raise GuardError('RESERVATION_IDENTITY')
        v=request_vector(vector);raw=json.dumps(v,sort_keys=True,separators=(',',':'))
        self.db.execute('BEGIN IMMEDIATE')
        try:
            old=self.db.execute('SELECT plan_sha,token,vector,state,observation FROM planning_reservations WHERE job=?',(job,)).fetchone()
            if old:
                if old[0]!=plan_sha or old[2]!=raw:raise GuardError('RESERVATION_DUPLICATE_CONFLICT')
                report=self._report(job,old,True)
            else:
                measured=resources(workspace);available=measured.get('effective_available_ram_bytes');disk=measured.get('free_disk_bytes')
                cpu=measured.get('affinity_cpus')
                # Conservative quota floor when cgroup reports a finite CPU limit.
                try:
                    from pathlib import Path
                    quota,period=Path('/sys/fs/cgroup/cpu.max').read_text().split()
                    if quota!='max':cpu=min(cpu,max(0,int(quota)//int(period)))
                except (OSError,ValueError,TypeError):pass
                used=self._active_sum()
                if any(used[k]+v[k]>self.capacity[k] for k in RESOURCE_KEYS):raise GuardError('RESERVATION_LOGICAL_CAPACITY')
                if any(type(n) is not int for n in (available,disk,cpu)) or used['ram_bytes']+v['ram_bytes']>available or used['disk_bytes']+v['disk_bytes']>disk or used['cpu_threads']+v['cpu_threads']>cpu:
                    raise GuardError('RESERVATION_MEASURED_CAPACITY')
                # No GPU witness in this local control plane; do not reserve VRAM.
                if v['vram_bytes']!=0:raise GuardError('RESERVATION_VRAM_UNVERIFIED')
                token=secrets.token_hex(16)
                observed=json.dumps({'scope':'HOST_PREFLIGHT_NOT_WORKER_USAGE','effective_available_ram_bytes':available,'free_disk_bytes':disk,'effective_cpu_threads_floor':cpu},sort_keys=True,separators=(',',':'))
                self.db.execute("INSERT INTO planning_reservations VALUES(?,?,?,?, 'RESERVED',?)",(job,plan_sha,token,raw,observed))
                report=self._report(job,(plan_sha,token,raw,'RESERVED',observed))
            self.db.execute('COMMIT');return report
        except BaseException:
            self.db.execute('ROLLBACK');raise

    def _transition(self,job,token,expected,target,observation=None):
        import json
        self.db.execute('BEGIN IMMEDIATE')
        try:
            row=self.db.execute('SELECT plan_sha,token,vector,state,observation FROM planning_reservations WHERE job=?',(job,)).fetchone()
            if not row or row[1]!=token or row[3]!=expected:raise GuardError('RESERVATION_STALE_OR_UNKNOWN')
            obs=json.dumps(observation,sort_keys=True,separators=(',',':')) if observation is not None else row[4]
            changed=self.db.execute('UPDATE planning_reservations SET state=?, observation=? WHERE job=? AND token=? AND state=?',(target,obs,job,token,expected)).rowcount
            if changed!=1:raise GuardError('RESERVATION_CAS')
            report=self._report(job,(*row[:3],target,obs));self.db.execute('COMMIT');return report
        except BaseException:
            self.db.execute('ROLLBACK');raise

    def abandon_unstarted_plan(self,job,token):
        # Only releases a logical planning record; not a claim of worker exit.
        return self._transition(job,token,'RESERVED','RELEASED')

    def hold_unknown(self,job,token):
        return self._transition(job,token,'RESERVED','UNKNOWN')

    def snapshot(self):
        return {'capacity':dict(self.capacity),'logical_active':self._active_sum(),'enforced':None,'dispatch_allowed':False,'scope':'LOCAL_LOGICAL_PLANNING_ONLY'}


def reserve_compiled_shot(ledger, contract, *, workspace):
    from .conditioning import verify_graph_binding
    g=contract['geometry']
    verify_graph_binding(contract,reference_sha256=contract['reference_sha256'],prompt=contract['graph']['6']['inputs']['text'],seed=g['seed'],width=g['width'],height=g['height'],frames=g['frames'],steps=g['steps'],profile=g['profile'])
    anchor=contract['contract_sha256']
    return ledger.reserve(contract['shot_id']+'-'+anchor,anchor,contract['resource_request'],workspace=workspace)
