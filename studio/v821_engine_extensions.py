"""Local-media extension of the existing V8.18 Engine, not a second neural engine.
Only exact historical postprocessing may run; live generation stays BLOCKED.
"""
from pathlib import Path
from contextlib import contextmanager
import hashlib, json, os, shutil, subprocess, sys, tempfile, threading, time
from .v818_engine import Engine, GuardError, AdmissionBlocked, Unsupported, resources, exact_int, GIB
from .v821_local_storage import private_root
from .v821_segments import assemble
from . import v821_stream_rgb_stage as stream

MEDIA_OPERATIONS={
 'TEXT_TO_IMAGE':'BLOCKED','IMAGE_TO_IMAGE':'BLOCKED','TEXT_TO_VIDEO':'BLOCKED','IMAGE_TO_VIDEO':'BLOCKED',
 'REFERENCE_GUIDED_GENERATION':'BLOCKED','CHARACTER_CONSISTENCY':'BLOCKED','SCENE_CONSISTENCY':'BLOCKED','VIDEO_EXTENSION':'BLOCKED',
 'VIDEO_SEGMENTATION':'LOCAL_EXACT_ASSEMBLY','FRAME_PROCESSING':'LOCAL_EXACT_ASSEMBLY','UPSCALING':'UNSUPPORTED',
 'VIDEO_ENCODING':'LOCAL_LOSSLESS','QUALITY_EVALUATION':'LOCAL_CLASSICAL_DIAGNOSTIC',
}

class MediaEngine(Engine):
    def __init__(self,c,root):
        super().__init__(c,root);self._media_lock=threading.RLock();self._local_job=None;self._local_status='IDLE'
    def get_progress(self):
        with self._media_lock:return {**super().get_progress(),'local_media_status':self._local_status,'local_operation':None if self._local_job is None else self._local_job[0]}
    def cancel(self):
        with self._media_lock:
            if self._local_job is not None:
                self._local_job[1].touch(exist_ok=True)
                self._local_status='CANCEL_REQUESTED'
            return super().cancel()
    def release_resources(self):
        with self._media_lock:
            if self._local_job is not None:raise AdmissionBlocked('LOCAL_JOB_ACTIVE')
            return super().release_resources()
    def get_capabilities(self):
        return {**super().get_capabilities(),'media_operations':dict(MEDIA_OPERATIONS),'live_inference':False,'production':False}
    def media_plan(self,operation,width,height,frames):
        self._active()
        if operation not in MEDIA_OPERATIONS:raise Unsupported('UNKNOWN_MEDIA_OPERATION')
        if not (exact_int(width,4,2048) and exact_int(height,4,2048) and exact_int(frames,1,241)):raise GuardError('MEDIA_GEOMETRY')
        raw=width*height*frames*3; r=resources(self.root); b=self.c['RESOURCE_BUDGET']
        # conservative local postprocess admission envelope, NOT measured inference requirements.
        ram=768*1024**2; disk=raw*3+8*1024**2
        local=MEDIA_OPERATIONS[operation].startswith('LOCAL_');checks={'operation_local':local,'effective_ram':r['effective_available_ram_bytes'] is not None and r['effective_available_ram_bytes']>=ram,'budget_ram':b['max_ram_bytes']>=ram,'disk':r['free_disk_bytes']>=max(disk,b['min_free_disk_bytes']),'ffmpeg':operation!='VIDEO_ENCODING' or bool(shutil.which('ffmpeg')),'cost_zero_local':True}
        return {'operation':operation,'capability':MEDIA_OPERATIONS[operation],'local_admitted':all(checks.values()),'live_admitted':False,'checks':checks,'calculated_rgb24_bytes':raw,'local_policy_ram_reserve_bytes':ram,'local_policy_disk_reserve_bytes':disk,'current_resources':r,'neural_ram':None,'neural_vram':None,'resource_scope':'local postprocess heuristic only, no inference admission'}
    @contextmanager
    def _local_operation(self,operation,width,height,frames):
        root=private_root(self.root)
        with tempfile.TemporaryDirectory(prefix='.v821-control-',dir=root) as control:
            cancel=Path(control)/'cancel'
            with self._media_lock:
                self._active()
                if self._local_job is not None:raise AdmissionBlocked('LOCAL_JOB_BUSY')
                plan=self.media_plan(operation,width,height,frames)
                if not plan['local_admitted']:raise AdmissionBlocked('LOCAL_MEDIA_PREFLIGHT')
                self._local_job=(operation,cancel);self._local_status='RUNNING'
            try:
                yield cancel
                with self._media_lock:self._local_status='VERIFIED_OUTPUT' if operation!='QUALITY_EVALUATION' else 'DIAGNOSTIC_COMPLETE'
            except BaseException:
                with self._media_lock:self._local_status='CANCELLED' if self.state=='CANCELLED' else 'FAILED'
                raise
            finally:
                with self._media_lock:self._local_job=None
    def _local_guard(self,cancel,started):
        if cancel.exists():raise AdmissionBlocked('CANCELLED')
        if time.monotonic()-started>self.c['RESOURCE_BUDGET']['max_seconds']:raise AdmissionBlocked('DEADLINE')
    def encode_existing(self,source,output,sha,width,height,frames):
        root=private_root(self.root);out=Path(output).absolute();src=Path(source).absolute();private_root(out.parent)
        if not out.is_relative_to(root) or not src.is_relative_to(root) or src.resolve()!=src:raise GuardError('MEDIA_PATH_OUTSIDE_ROOT')
        with self._local_operation('VIDEO_ENCODING',width,height,frames) as cancel:
            sec=self.c['RESOURCE_BUDGET']['max_seconds'];cmd=[sys.executable,stream.__file__,str(src),str(out),sha,'--width',str(width),'--height',str(height),'--frames',str(frames),'--deadline',str(sec),'--idle',str(min(20,sec)),'--io-timeout',str(min(15,sec)),'--min-free',str(max(8*1024**2,self.c['RESOURCE_BUDGET']['min_free_disk_bytes'])),'--max-group-rss',str(self.c['RESOURCE_BUDGET']['max_ram_bytes']),'--cancel',str(cancel)]
            p=subprocess.run(cmd,capture_output=True,text=True,timeout=sec+10)
            if p.returncode:raise AdmissionBlocked('LOCAL_ENCODING_FAILED:'+p.stderr[-4096:])
            result=json.loads(p.stdout)
            if result.get('status')!='PASS' or result.get('decoded_sha256')!=sha or result.get('frames')!=frames or not out.is_file() or stream.sha_file(out)!=result.get('output_sha256'):raise AdmissionBlocked('LOCAL_ARTIFACT_NOT_VERIFIED')
            return {**result,'provenance':'EXISTING_RGB24_POSTPROCESS','inference_performed':False,'production':False}
    def assemble_existing(self,source_root,segments,output,*,width,height,frames,sha):
        root=private_root(self.root);src=private_root(source_root);out=Path(output).absolute();dest=private_root(out.parent)
        if not src.is_relative_to(root) or not dest.is_relative_to(root):raise GuardError('MEDIA_PATH_OUTSIDE_ROOT')
        with self._local_operation('VIDEO_SEGMENTATION',width,height,frames) as cancel:
            started=time.monotonic()
            return assemble(src,segments,out,width=width,height=height,expected_frames=frames,expected_sha256=sha,guard=lambda:self._local_guard(cancel,started))
    def evaluate_existing(self,source,sha,width,height,frames):
        from .v821_quality import measure
        src=Path(source).absolute();root=private_root(self.root)
        if frames<2:raise AdmissionBlocked('LOCAL_EVALUATION_PREFLIGHT')
        if not src.is_relative_to(root) or src.resolve()!=src or not src.is_file():raise GuardError('MEDIA_INPUT_NOT_VERIFIED')
        with self._local_operation('QUALITY_EVALUATION',width,height,frames) as cancel:
            started=time.monotonic()
            guard=lambda:self._local_guard(cancel,started)
            if stream.sha_file(src)!=sha:raise GuardError('MEDIA_INPUT_NOT_VERIFIED')
            guard();r=measure(src,width,height,frames,guard=guard)
            if stream.sha_file(src)!=sha or r['input_sha256']!=sha:raise GuardError('MEDIA_INPUT_CHANGED')
            guard();return r
