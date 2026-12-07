"""Local fault injection using real subprocesses and executable FFmpeg shim.
The shim is never part of production or model execution. Run as script with
historical RGB path and JSON result path. No private media in evidence.
"""
import ctypes, hashlib, json, os, pathlib, shutil, signal, subprocess, sys, tempfile, time
P=pathlib.Path
ROOT=P(__file__).resolve().parents[1]; CLI=ROOT/'studio/v821_stream_rgb_stage.py'
SOURCE=P(sys.argv[1]); REPORT=P(sys.argv[2]); DIGEST=hashlib.file_digest(SOURCE.open('rb'),'sha256').hexdigest(); REAL=shutil.which('ffmpeg')
# Adopt supervisor if top-level controller is intentionally SIGKILLed.
assert ctypes.CDLL(None,use_errno=True).prctl(36,1,0,0,0)==0
SHIM='''#!/usr/bin/env python3
import os,sys,time,signal,subprocess,pathlib
mode=os.environ['FAULT_MODE']; marker=pathlib.Path(os.environ['FAULT_MARKER']); real=os.environ['REAL_FFMPEG']; encoding='pipe:0' in sys.argv
with marker.open('a') as f:f.write(str(os.getpid())+'\\n');f.flush()
if not encoding and mode=='read_stall':time.sleep(60)
if not encoding:os.execv(real,[real,*sys.argv[1:]])
if mode in ('before','no_stdin','ignore','cancel','parent_crash','concurrent'):
 if mode in ('ignore','parent_crash','cancel'):
  signal.signal(signal.SIGTERM,signal.SIG_IGN)
  c=subprocess.Popen([sys.executable,'-c','import signal,time;signal.signal(signal.SIGTERM,signal.SIG_IGN);time.sleep(60)'])
  with marker.open('a') as f:f.write(str(c.pid)+'\\n');f.flush()
 time.sleep(60)
if mode=='mid':
 os.read(0,1048576);time.sleep(60)
if mode=='stdout_flood':
 for _ in range(64):os.write(1,b'x'*65536)
if mode=='stderr_flood':
 for _ in range(64):os.write(2,b'x'*65536)
if mode=='exit':sys.stderr.write('INJECTED_ENCODER_ERROR');sys.exit(17)
if mode=='enospc':
 try:
  with open('/dev/full','wb',buffering=0) as f:f.write(b'x')
 except OSError as e:sys.stderr.write(str(e));sys.exit(e.errno)
 sys.exit(99)
os.execv(real,[real,*sys.argv[1:]])
'''
rows=[]
with tempfile.TemporaryDirectory(prefix='v821-fault-') as td:
 root=P(td); shim=root/'ffmpeg';shim.write_text(SHIM);shim.chmod(0o700)
 def wait_marker(mark,p):
  until=time.monotonic()+5
  while not mark.exists():
   if p.poll() is not None or time.monotonic()>until:raise AssertionError('marker not reached')
   time.sleep(.025)
 def alive(pid):
  try:return P(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[0]!='Z'
  except FileNotFoundError:return False
 def cleanup(mark,out):
  ids=[int(x) for x in mark.read_text().splitlines()] if mark.exists() else []
  end=time.monotonic()+5
  while any(alive(pid) for pid in ids) or (out.parent/('.'+out.name+'.v821.partial')).exists():
   if time.monotonic()>end:raise AssertionError(('cleanup',ids))
   time.sleep(.05)
  while True:
   try:pid,_=os.waitpid(-1,os.WNOHANG)
   except ChildProcessError:break
   if not pid:break
  return ids
 def run(name,mode='real',expected=None,src=SOURCE,sha=DIGEST,extra=(),action=None,out=None):
  out=out or root/(name+'.mp4'); marker=root/(name+'.pids'); marker.unlink(missing_ok=True);cancel=root/(name+'.cancel');env=os.environ.copy();env.update(PATH=str(root)+os.pathsep+env['PATH'],FAULT_MODE=mode,FAULT_MARKER=str(marker),REAL_FFMPEG=REAL)
  cmd=[sys.executable,str(CLI),str(src),str(out),sha,'--deadline','8','--idle','2','--io-timeout','0.8','--cancel',str(cancel),*extra];t=time.monotonic();p=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.PIPE,env=env)
  if action:
   wait_marker(marker,p)
   if action=='cancel':cancel.touch()
   elif action=='kill':p.kill()
  stdout,stderr=p.communicate(timeout=14);ids=cleanup(marker,out);elapsed=time.monotonic()-t;log=stderr.decode(errors='replace');ok=(p.returncode==0 and out.exists()) if expected is None else (p.returncode!=0 and (expected in log or action=='kill') and (not out.exists() or expected=='OUTPUT_EXISTS'))
  if expected is None:
   res=json.loads(stdout);ok=ok and res['decoded_sha256']==DIGEST and res['output_sha256']=='7e629f62ce87d70e93d447b2786fb171a5b27d2bc84ebf53f0aa133aea7c9138'
  if expected is None and mode=='stderr_flood':ok=ok and res['encoder_stderr_total_bytes']==4194304 and res['encoder_stderr_retained_bytes']==65536
  rows.append(dict(name=name,status='PASS' if ok else 'FAIL',rc=p.returncode,elapsed_s=round(elapsed,3),stderr=log[-1000:],pids=ids,live_after=sum(alive(i) for i in ids),output_exists=out.exists(),temp_absent=not (out.parent/('.'+out.name+'.v821.partial')).exists()))
  REPORT.write_text(json.dumps(rows,indent=2));print(rows[-1],flush=True)
  return out
 if os.environ.get('FAULT_GROUP','all') in ('all','0'):
  run('01_before_first_frame','before','WRITE_TIMEOUT')
  run('02_mid_stream','mid','WRITE_TIMEOUT')
  run('03_stdout_backpressure','stdout_flood')
  run('04_stderr_flood','stderr_flood')
 if os.environ.get('FAULT_GROUP','all') in ('all','1'):
  run('05_child_not_reading_stdin','no_stdin','WRITE_TIMEOUT')
  bad=root/'bad.rgb';bad.write_bytes(b'bad');run('06_corrupt_source',expected='INPUT_SIZE',src=bad,sha=hashlib.sha256(b'bad').hexdigest())
  run('07_disk_admission',expected='DISK_LIMIT',extra=('--min-free',str(1<<50)))
  run('07b_encoder_enospc','enospc','CHILD_EXIT_28')
  run('08_nonzero_exit','exit','CHILD_EXIT_17')
 if os.environ.get('FAULT_GROUP','all') in ('all','2'):
  run('09_ignore_term','ignore','WRITE_TIMEOUT')
  run('10_cancel_during_write','cancel','CANCELLED',action='cancel')
 if os.environ.get('FAULT_GROUP','all') in ('all','3'):
  target=run('11_parent_sigkill','parent_crash','PARENT_GONE',action='kill')
  # Simulate leftover unpublished temp from an interrupted supervisor.
  (target.parent/('.'+target.name+'.v821.partial')).write_bytes(b'UNVERIFIED')
  run('12_restart_after_crash',out=target)
  before=hashlib.file_digest(target.open('rb'),'sha256').hexdigest();run('13_duplicate_publication',expected='OUTPUT_EXISTS',out=target);assert hashlib.file_digest(target.open('rb'),'sha256').hexdigest()==before
 if os.environ.get('FAULT_GROUP','all') in ('all','4'):
  run('14_decoder_read_timeout','read_stall','READ_TIMEOUT')
  run('15_deadline','before','DEADLINE',extra=('--deadline','0.5','--idle','0.5','--io-timeout','5'))
 if os.environ.get('FAULT_GROUP','all') in ('all','5'):
  run('16_idle_timeout','before','NO_PROGRESS',extra=('--idle','0.5','--io-timeout','5'))
  run('17_rss_limit','before','RSS_LIMIT',extra=('--max-group-rss','1'))
  run('18_memory_floor','before','MEMORY_AVAILABLE_LIMIT',extra=('--min-mem-available',str(1<<50)))
 REPORT.write_text(json.dumps(rows,indent=2));print(json.dumps(rows,indent=2));assert all(r['status']=='PASS' for r in rows)
