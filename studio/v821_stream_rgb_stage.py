"""Linux-only Stage E candidate. No model execution or remote side effects.
Private, single-owner output directory required. Supervisor owns publication;
worker and encoder/decoder share a dedicated process group. Only the supervisor
can link a verified result to the final name. No inference qualification.
"""
from __future__ import annotations
import argparse, ctypes, errno, fcntl, hashlib, json, os, pathlib, re, resource, selectors, shutil, signal, stat, subprocess, sys, time
P=pathlib.Path
CAP=65536
BLOCK=65536
_CUSTODY_FD=None

class StageError(RuntimeError): pass

def sha_file(p):
    with open(p,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def event(kind, **kw):
    print(json.dumps({'event':kind,**kw}),flush=True)

def append_tail(buf,b):
    buf.extend(b); del buf[:-CAP]

def parent_death_guard(expected_parent):
    """Single-threaded CLI child pre-exec only. Close fork/prctl race."""
    def arm():
        if ctypes.CDLL(None,use_errno=True).prctl(1,signal.SIGKILL,0,0,0)!=0:os._exit(125)
        if os.getppid()!=expected_parent:os._exit(125)
    return arm


def pump(cmd, *, source=None, digest_output=False, io_timeout=15, expected_bytes=None):
    """Drain both child pipes; nonblocking writes/reads and per-direction deadlines.
    Called only in the worker group. Outer supervisor kills the entire group.
    """
    p=subprocess.Popen(cmd,stdin=subprocess.PIPE if source else subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.PIPE,bufsize=0,preexec_fn=parent_death_guard(os.getpid()),pass_fds=() if _CUSTODY_FD is None else (_CUSTODY_FD,))
    sel=selectors.DefaultSelector(); err=bytearray(); err_total=0; err_hash=hashlib.sha256(); hout=hashlib.sha256(); hin=hashlib.sha256(); ni=no=0; pending=b''; start=time.monotonic(); last_w=last_r=start; last_report=start; last_io=start
    def register(f,mask,tag):
        os.set_blocking(f.fileno(),False);sel.register(f,mask,tag)
    def close(f):
        try:sel.unregister(f)
        except KeyError:pass
        f.close()
    try:
        register(p.stdout,selectors.EVENT_READ,'out');register(p.stderr,selectors.EVENT_READ,'err')
        if source:register(p.stdin,selectors.EVENT_WRITE,'in')
        while sel.get_map() or p.poll() is None:
            now=time.monotonic()
            if source and not p.stdin.closed and now-last_w>io_timeout:raise StageError('WRITE_TIMEOUT')
            if digest_output and not p.stdout.closed and now-last_r>io_timeout:raise StageError('READ_TIMEOUT')
            if now-last_io>io_timeout:raise StageError('IO_IDLE_TIMEOUT')
            for k,mask in sel.select(.05):
                f=k.fileobj
                try:
                    if k.data=='in':
                        if not pending:pending=source.read(BLOCK)
                        if not pending:close(f);continue
                        n=os.write(f.fileno(),pending);hin.update(pending[:n]);ni+=n;pending=pending[n:];last_w=last_io=time.monotonic()
                    else:
                        b=os.read(f.fileno(),BLOCK)
                        if not b:close(f);continue
                        if k.data=='err':
                            append_tail(err,b);err_total+=len(b);err_hash.update(b) # stderr is not proof of progress
                        elif digest_output:
                            hout.update(b);no+=len(b);last_r=last_io=time.monotonic()
                            if expected_bytes is not None and no>expected_bytes:raise StageError('DECODE_OVERFLOW')
                        # Encoder stdout is drained but not considered progress.
                except BlockingIOError:continue
                except BrokenPipeError:
                    if k.data=='in':close(f)
                    else:raise StageError('BROKEN_PIPE')
            now=time.monotonic()
            if now-last_report>=.1 and (ni or no):
                event('progress',in_bytes=ni,out_bytes=no);last_report=now
        if p.wait()!=0:raise StageError('CHILD_EXIT_'+str(p.returncode)+':'+err.decode(errors='replace')[-2048:])
        return {'input_bytes':ni,'input_sha256':hin.hexdigest(),'output_bytes':no,'output_sha256':hout.hexdigest(),'stderr_retained_bytes':len(err),'stderr_total_bytes':err_total,'stderr_sha256':err_hash.hexdigest()}
    finally:
        sel.close()
        for f in (p.stdin,p.stdout,p.stderr):
            if f and not f.closed:f.close()
        # Do not let an unresponsive child block the worker. Supervisor reaps group.
        if p.poll() is None:p.terminate()


def worker(source,tmp,expected,width,height,frames,io_timeout):
    source=P(source);tmp=P(tmp);size=width*height*3*frames
    if not all(type(v) is int for v in (width,height,frames)) or not (1<=width<=2048 and 1<=height<=2048 and 1<=frames<=241):raise StageError('GEOMETRY')
    if not re.fullmatch('[0-9a-f]{64}',expected):raise StageError('INPUT_SHA')
    fd=os.open(source,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
    with os.fdopen(fd,'rb') as f:
        s=os.fstat(f.fileno())
        if not stat.S_ISREG(s.st_mode) or s.st_size!=size:raise StageError('INPUT_SIZE')
        h=hashlib.sha256()
        while b:=f.read(1024*1024):h.update(b);event('progress',phase='hash',bytes=f.tell())
        if h.hexdigest()!=expected:raise StageError('INPUT_SHA')
        f.seek(0)
        event('phase',name='encode')
        a=pump(['ffmpeg','-nostdin','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{width}x{height}','-r','24','-i','pipe:0','-an','-c:v','libx264rgb','-crf','0','-preset','ultrafast','-threads','2','-frames:v',str(frames),'-f','mp4',str(tmp)],source=f,io_timeout=io_timeout)
    if a['input_bytes']!=size or a['input_sha256']!=expected:raise StageError('INPUT_CHANGED')
    event('phase',name='decode')
    b=pump(['ffmpeg','-nostdin','-v','error','-threads','2','-i',str(tmp),'-map','0:v:0','-f','rawvideo','-pix_fmt','rgb24','pipe:1'],digest_output=True,io_timeout=io_timeout,expected_bytes=size)
    if b['output_bytes']!=size or b['output_sha256']!=expected:raise StageError('DECODE_MISMATCH')
    with tmp.open('rb') as f:os.fsync(f.fileno())
    event('result',status='PASS',frames=frames,decoded_sha256=expected,input_sha256=expected,output_sha256=sha_file(tmp),output_bytes=tmp.stat().st_size,worker_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,max_child_peak_rss_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,encoder_stderr_total_bytes=a['stderr_total_bytes'],encoder_stderr_retained_bytes=a['stderr_retained_bytes'],encoder_stderr_sha256=a['stderr_sha256'],decoder_stderr_total_bytes=b['stderr_total_bytes'])


def subreaper():
    if ctypes.CDLL(None,use_errno=True).prctl(36,1,0,0,0)!=0:raise OSError(ctypes.get_errno(),'PR_SET_CHILD_SUBREAPER')


def exited(p):
    # WNOWAIT retains the group leader identity until kill_group reaps it.
    return os.waitid(os.P_PID,p.pid,os.WEXITED|os.WNOHANG|os.WNOWAIT) is not None


def kill_group(p,grace=.25):
    # The worker is the session/process-group leader; its children inherit it.
    try:os.killpg(p.pid,signal.SIGTERM)
    except ProcessLookupError:pass
    end=time.monotonic()+grace
    while time.monotonic()<end:
        time.sleep(.02)
    try:os.killpg(p.pid,signal.SIGKILL)
    except ProcessLookupError:pass
    p.wait(timeout=3)
    # Adopted grandchildren are reaped here, including SIGTERM-resistant ones.
    end=time.monotonic()+3
    while True:
        try:pid,_=os.waitpid(-1,os.WNOHANG)
        except ChildProcessError:break
        if pid==0:
            if time.monotonic()>=end:raise StageError('GROUP_REAP_TIMEOUT')
            time.sleep(.02)


def process_memory(pgid,parent):
    rss=pss=0;pss_complete=True
    for path in P('/proc').iterdir():
        if not path.name.isdigit():continue
        try:
            tail=(path/'stat').read_text().rsplit(')',1)[1].split()
            if int(tail[2])!=pgid and int(path.name) not in (os.getpid(),parent):continue
            rss+=int(tail[21])*os.sysconf('SC_PAGE_SIZE')//1024
            if tail[0]!='Z':
                try:pss+=int(next(l.split()[1] for l in (path/'smaps_rollup').read_text().splitlines() if l.startswith('Pss:')))
                except (OSError,ValueError,StopIteration):pss_complete=False
        except (OSError,ValueError,IndexError):continue
    return rss,pss if pss_complete else None


def memory_available():
    try:
        host=int(next(l.split()[1] for l in P('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:')))*1024
        limit=P('/sys/fs/cgroup/memory.max').read_text().strip();current=int(P('/sys/fs/cgroup/memory.current').read_text().strip())
        return (min(host,max(0,int(limit)-current)) if limit!='max' else host),current
    except (OSError,ValueError,StopIteration):return None,None


def supervise(cmd,output,*,parent_pid,deadline=120,idle=20,min_free=8*1024**2,cancel=None,grace=.25,max_group_rss=768*1024**2,min_mem_available=256*1024**2):
    """Supervisor subprocess. cmd is internal only; append a private temp path.
    Fail closed on parent death, deadlines, cancellation, disk floor, duplicate.
    No remote lease or permit authority. Linux local filesystem semantics only.
    """
    subreaper()
    if not (0<deadline<=14400 and 0<idle<=deadline and 0<grace<=10 and min_free>=0 and max_group_rss>0 and min_mem_available>=0):raise StageError('WATCHDOG_CONFIG')
    output=P(output).absolute();root=output.parent;tmp=root/('.'+output.name+'.v821.partial');lock=root/('.'+output.name+'.v821.lock')
    if root.resolve()!=root or not root.is_dir() or root.stat().st_uid!=os.geteuid() or root.stat().st_mode&0o077 or output.name in ('','.','..'):raise StageError('OUTPUT_ROOT')
    lf=os.open(lock,os.O_CREAT|os.O_RDWR|os.O_NOFOLLOW,0o600);p=None;owned=False;sel=None;start=time.monotonic();last=start;last_progress=None;result=None;err=bytearray();buf=bytearray();peak_group=0;peak_pss=None;peak_cgroup=None;min_available=None;last_sample=0
    def gate():
        now=time.monotonic()
        if os.getppid()!=parent_pid:raise StageError('PARENT_GONE')
        if cancel and P(cancel).exists():raise StageError('CANCELLED')
        if now-start>deadline:raise StageError('DEADLINE')
        if now-last>idle:raise StageError('NO_PROGRESS')
        if shutil.disk_usage(root).free<min_free:raise StageError('DISK_LIMIT')
    try:
        try:fcntl.flock(lf,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise StageError('OUTPUT_BUSY')
        owned=True
        st=os.fstat(lf)
        if not stat.S_ISREG(st.st_mode) or st.st_uid!=os.geteuid() or st.st_nlink!=1 or st.st_mode&0o077:raise StageError('LOCK_UNSAFE')
        if os.path.lexists(output):raise StageError('OUTPUT_EXISTS')
        # An interrupted earlier worker may leave temp. Never reuse unverified bytes.
        tmp.unlink(missing_ok=True);gate()
        fd=os.open(tmp,os.O_CREAT|os.O_EXCL|os.O_WRONLY|os.O_NOFOLLOW,0o600);os.close(fd)
        # The inherited flock remains held until the worker/codec actually exit.
        # The worker must not be started unless the supervisor is still alive.
        p=subprocess.Popen([*cmd,str(tmp),'--custody-fd',str(lf)],stdout=subprocess.PIPE,stderr=subprocess.PIPE,bufsize=0,start_new_session=True,preexec_fn=parent_death_guard(os.getpid()),pass_fds=(lf,))
        sel=selectors.DefaultSelector()
        for tag,f in [('stdout',p.stdout),('stderr',p.stderr)]:os.set_blocking(f.fileno(),False);sel.register(f,selectors.EVENT_READ,tag)
        while sel.get_map() or not exited(p):
            gate()
            if time.monotonic()-last_sample>=.05:
                rss,pss=process_memory(p.pid,parent_pid);peak_group=max(peak_group,rss)
                if pss is not None:peak_pss=max(peak_pss or 0,pss)
                available,cgroup=memory_available()
                if available is None or available<min_mem_available:raise StageError('MEMORY_AVAILABLE_LIMIT')
                min_available=available if min_available is None else min(min_available,available)
                peak_cgroup=max(peak_cgroup or 0,cgroup)
                if rss*1024>max_group_rss:raise StageError('RSS_LIMIT')
                last_sample=time.monotonic()
            for k,_ in sel.select(.05):
                try:b=os.read(k.fd,BLOCK)
                except BlockingIOError:continue
                if not b:sel.unregister(k.fileobj);k.fileobj.close();continue
                if k.data=='stderr':append_tail(err,b);continue
                buf.extend(b)
                while b'\n' in buf:
                    line,_,rest=buf.partition(b'\n');buf=bytearray(rest)
                    if len(line)>CAP:raise StageError('LOG_LIMIT')
                    try:e=json.loads(line)
                    except (ValueError,UnicodeError):raise StageError('WORKER_PROTOCOL')
                    if e.get('event')=='phase':last=time.monotonic();last_progress=None
                    elif e.get('event')=='progress':
                        if e!=last_progress:last=time.monotonic();last_progress=e
                    elif e.get('event')=='result':
                        if result is not None:raise StageError('DUPLICATE_RESULT')
                        result=e;last=time.monotonic()
                    else:raise StageError('WORKER_PROTOCOL')
                if len(buf)>CAP:raise StageError('LOG_LIMIT')
        status=os.waitid(os.P_PID,p.pid,os.WEXITED|os.WNOWAIT)
        if status.si_code!=os.CLD_EXITED or status.si_status!=0:raise StageError('WORKER_EXIT:'+err.decode(errors='replace')[-4096:])
        if not result or result.get('status')!='PASS':raise StageError('MISSING_RESULT')
        # All worker descendants terminated before final publication.
        kill_group(p,grace);p=None
        gate()
        if not tmp.is_file() or tmp.is_symlink() or tmp.stat().st_size!=result['output_bytes']:raise StageError('ARTIFACT_MISMATCH')
        h=hashlib.sha256()
        with tmp.open('rb') as f:
            while b:=f.read(1024*1024):
                gate();h.update(b);last=time.monotonic()
        if h.hexdigest()!=result['output_sha256']:raise StageError('ARTIFACT_MISMATCH')
        gate();os.link(tmp,output,follow_symlinks=False)
        dfd=os.open(root,os.O_RDONLY|os.O_DIRECTORY)
        try:os.fsync(dfd)
        finally:os.close(dfd)
        result.update(sampled_peak_sum_rss_kib=peak_group,sampled_peak_sum_pss_kib=peak_pss,sampled_cgroup_current_peak_bytes=peak_cgroup,sampled_min_available_bytes=min_available,supervisor_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,elapsed_s=time.monotonic()-start)
        return result
    finally:
        try:
            if p is not None:kill_group(p,grace)
        finally:
            if sel:sel.close()
            if p is not None:
                for f in (p.stdout,p.stderr):
                    if not f.closed:f.close()
            if owned:tmp.unlink(missing_ok=True)
            os.close(lf)


def recover_partial(output, wait=3):
    """Controller recovery after supervisor loss; never remove a live job's temp."""
    out=P(output).absolute();root=out.parent
    if root.resolve()!=root or not root.is_dir() or root.stat().st_uid!=os.geteuid() or root.stat().st_mode&0o077:return False
    try:fd=os.open(root/('.'+out.name+'.v821.lock'),os.O_RDWR|os.O_NOFOLLOW|os.O_NONBLOCK)
    except FileNotFoundError:return True
    try:
        s=os.fstat(fd)
        if not stat.S_ISREG(s.st_mode) or s.st_uid!=os.geteuid() or s.st_nlink!=1 or s.st_mode&0o077:return False
        end=time.monotonic()+wait
        while True:
            try:fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB);break
            except BlockingIOError:
                if time.monotonic()>=end:return False
                time.sleep(.025)
        tmp=root/('.'+out.name+'.v821.partial')
        if os.path.lexists(tmp):
            st=tmp.lstat()
            if not stat.S_ISREG(st.st_mode) or st.st_uid!=os.geteuid() or st.st_mode&0o077:return False
            # A crash just after link can leave the verified final and temp hardlinked.
            if st.st_nlink!=1:
                if not out.is_file() or out.is_symlink() or not os.path.samestat(st,out.stat()) or st.st_nlink!=2:return False
            tmp.unlink()
            dfd=os.open(root,os.O_DIRECTORY|os.O_RDONLY)
            try:os.fsync(dfd)
            finally:os.close(dfd)
        return True
    finally:os.close(fd)


def main():
    global _CUSTODY_FD
    a=argparse.ArgumentParser();a.add_argument('source');a.add_argument('output');a.add_argument('sha');a.add_argument('--width',type=int,default=576);a.add_argument('--height',type=int,default=1024);a.add_argument('--frames',type=int,default=49);a.add_argument('--deadline',type=float,default=120);a.add_argument('--idle',type=float,default=20);a.add_argument('--io-timeout',type=float,default=15);a.add_argument('--cancel');a.add_argument('--min-free',type=int,default=8*1024**2);a.add_argument('--max-group-rss',type=int,default=768*1024**2);a.add_argument('--min-mem-available',type=int,default=256*1024**2);a.add_argument('--supervisor-parent',type=int);a.add_argument('--worker',action='store_true');a.add_argument('--temp');a.add_argument('--custody-fd',type=int);x=a.parse_args()
    if not (0<x.io_timeout<=14400 and 0<x.idle<=x.deadline<=14400 and x.min_free>=0 and x.max_group_rss>0 and x.min_mem_available>=0):raise StageError('WATCHDOG_CONFIG')
    if x.worker:
        if x.custody_fd is None:raise StageError('CUSTODY_FD_REQUIRED')
        os.fstat(x.custody_fd);_CUSTODY_FD=x.custody_fd
        worker(x.source,x.temp,x.sha,x.width,x.height,x.frames,x.io_timeout);return
    if x.supervisor_parent:
        cmd=[sys.executable,__file__,x.source,x.output,x.sha,'--width',str(x.width),'--height',str(x.height),'--frames',str(x.frames),'--io-timeout',str(x.io_timeout),'--worker','--temp']
        print(json.dumps(supervise(cmd,x.output,parent_pid=x.supervisor_parent,deadline=x.deadline,idle=x.idle,min_free=x.min_free,cancel=x.cancel,max_group_rss=x.max_group_rss,min_mem_available=x.min_mem_available)),flush=True);return
    p=subprocess.Popen([sys.executable,__file__,*sys.argv[1:],'--supervisor-parent',str(os.getpid())],start_new_session=True)
    # Parent death monitored by supervisor. SIGINT/SIGTERM cause parent exit.
    rc=p.wait()
    if rc!=0:
        if not recover_partial(x.output):print('RECOVERY_PENDING_LOCK_OR_CUSTODY',file=sys.stderr,flush=True)
    sys.exit(rc)
if __name__=='__main__':
    try:main()
    except (StageError,OSError,ValueError) as e:print(str(e),file=sys.stderr,flush=True);sys.exit(1)
