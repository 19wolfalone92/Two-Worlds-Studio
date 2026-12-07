"""Actual SIGKILL of supervisor with a controlled FFmpeg stall; no model run."""
import argparse, ctypes, hashlib, json, os, pathlib, signal, subprocess, sys, tempfile, time
P=pathlib.Path

def live(pid):
    try:return P(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[0]!='Z'
    except FileNotFoundError:return False

def wait_for(fn,seconds=5):
    until=time.monotonic()+seconds
    while time.monotonic()<until:
        v=fn()
        if v:return v
        time.sleep(.025)
    return None

def children(pid):
    try:return [int(x) for x in P(f'/proc/{pid}/task/{pid}/children').read_text().split()]
    except FileNotFoundError:return []

def probe(cli,source,expect):
    assert ctypes.CDLL(None,use_errno=True).prctl(36,1,0,0,0)==0
    digest=hashlib.file_digest(source.open('rb'),'sha256').hexdigest()
    with tempfile.TemporaryDirectory() as d:
        root=P(d); marker=root/'pids'; shim=root/'ffmpeg'; out=root/'out.mp4'
        shim.write_text('#!'+sys.executable+'\nimport os,time,pathlib,signal\nsignal.signal(signal.SIGTERM,signal.SIG_IGN)\npathlib.Path(os.environ["MARKER"]).write_text(str(os.getpid()))\ntime.sleep(60)\n');shim.chmod(0o700)
        env=dict(os.environ,PATH=str(root)+os.pathsep+os.environ['PATH'],MARKER=str(marker))
        cmd=[sys.executable,str(cli),str(source),str(out),digest,'--deadline','12','--idle','10','--io-timeout','10']
        p=subprocess.Popen(cmd,env=env,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        supervisor=worker=encoder=None
        try:
            assert wait_for(marker.exists), 'encoder did not start'
            encoder=int(marker.read_text());worker=int(P(f'/proc/{encoder}/stat').read_text().rsplit(')',1)[1].split()[1]);supervisor=int(P(f'/proc/{worker}/stat').read_text().rsplit(')',1)[1].split()[1]);assert live(worker) and live(encoder) and supervisor!=p.pid and supervisor>1
            os.kill(supervisor,signal.SIGKILL);p.wait(timeout=5)
            wait_for(lambda:not live(worker) and not live(encoder),2)
            partial=root/'.out.mp4.v821.partial'
            report={'supervisor_killed':not live(supervisor),'controller_rc':p.returncode,'worker_live':live(worker),'encoder_live':live(encoder),'partial_exists':partial.exists(),'output_exists':out.exists()}
            if expect=='baseline':assert report['encoder_live'] or report['partial_exists'], report
            else:
                assert not any(report[k] for k in ('worker_live','encoder_live','partial_exists','output_exists')), report
                # Run same original RGB through real encoder, proving a safe restart.
                r=subprocess.run(cmd,capture_output=True,text=True,timeout=30);assert r.returncode==0,r.stderr
                result=json.loads(r.stdout);assert result['decoded_sha256']==digest
                report.update(restart_sha256=result['output_sha256'],restart_frames=result['frames'])
        finally:
            if worker and live(worker):
                try:os.killpg(worker,signal.SIGKILL)
                except ProcessLookupError:pass
            for pid in (encoder,supervisor,p.pid):
                if pid and live(pid):
                    try:os.kill(pid,signal.SIGKILL)
                    except ProcessLookupError:pass
            p.wait(timeout=5)
            end=time.monotonic()+3
            while time.monotonic()<end:
                try:pid,_=os.waitpid(-1,os.WNOHANG)
                except ChildProcessError:break
                if not pid:time.sleep(.02)
        report['live_after_test_cleanup']=sum(live(pid) for pid in (worker,encoder,supervisor) if pid)
        return report
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('cli',type=P);a.add_argument('source',type=P);a.add_argument('expect',choices=['baseline','fixed']);x=a.parse_args();print(json.dumps(probe(x.cli,x.source,x.expect),indent=2))
