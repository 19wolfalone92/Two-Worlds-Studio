"""Stop the real historical RGB24 encoder and kill its supervisor. Linux only."""
import ctypes, hashlib, json, os, pathlib, signal, subprocess, sys, tempfile, time
P=pathlib.Path

def proc_table():
    out={}
    for p in P('/proc').iterdir():
        if not p.name.isdigit():continue
        try:
            tail=(p/'stat').read_text().rsplit(')',1)[1].split()
            out[int(p.name)]=(int(tail[1]),tail[0],(p/'comm').read_text().strip())
        except (OSError,ValueError,IndexError):pass
    return out

def live(pid):
    row=proc_table().get(pid);return bool(row and row[1]!='Z')

def find_codec(root):
    rows=proc_table()
    supervisors=[p for p,r in rows.items() if r[0]==root]
    for s in supervisors:
        for w,r in rows.items():
            if r[0]!=s:continue
            for c,t in rows.items():
                if t[0]==w and t[2]=='ffmpeg':return s,w,c
    return None

def main(cli,source):
    assert ctypes.CDLL(None,use_errno=True).prctl(36,1,0,0,0)==0
    digest=hashlib.file_digest(source.open('rb'),'sha256').hexdigest()
    with tempfile.TemporaryDirectory() as d:
        root=P(d);out=root/'result.mp4';tmp=root/'.result.mp4.v821.partial'
        cmd=[sys.executable,str(cli),str(source),str(out),digest,'--deadline','25','--idle','20','--io-timeout','20']
        p=subprocess.Popen(cmd,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        ids=None
        try:
            end=time.monotonic()+12
            while time.monotonic()<end:
                ids=find_codec(p.pid)
                if ids:break
                if p.poll() is not None:break
                time.sleep(.005)
            assert ids,'real ffmpeg not observed'
            s,w,c=ids
            assert live(s) and live(w) and live(c)
            os.kill(c,signal.SIGSTOP)
            end=time.monotonic()+1
            while time.monotonic()<end and proc_table().get(c,(0,'',''))[1]!='T':time.sleep(.01)
            stopped=proc_table().get(c,(0,'',''))[1]=='T'
            assert stopped
            os.kill(s,signal.SIGKILL);p.wait(timeout=8)
            end=time.monotonic()+3
            while time.monotonic()<end and any(live(x) for x in ids):time.sleep(.02)
            report={'actual_ffmpeg_stopped':stopped,'supervisor_killed':not live(s),'worker_live':live(w),'codec_live':live(c),'partial_exists':tmp.exists(),'output_exists':out.exists(),'controller_rc':p.returncode}
            assert not any(report[k] for k in ('worker_live','codec_live','partial_exists','output_exists')),report
            r=subprocess.run(cmd,capture_output=True,text=True,timeout=35);assert r.returncode==0,r.stderr
            result=json.loads(r.stdout);assert result['decoded_sha256']==digest and result['output_sha256']=='7e629f62ce87d70e93d447b2786fb171a5b27d2bc84ebf53f0aa133aea7c9138'
            report['restart']=result
        finally:
            if ids:
                for x in reversed(ids):
                    if live(x):
                        try:os.kill(x,signal.SIGKILL)
                        except ProcessLookupError:pass
            if p.poll() is None:p.kill();p.wait(timeout=3)
            end=time.monotonic()+3
            while time.monotonic()<end:
                try:pid,_=os.waitpid(-1,os.WNOHANG)
                except ChildProcessError:break
                if not pid:time.sleep(.025)
        report['live_after_test_cleanup']=sum(live(x) for x in ids)
        return report
if __name__=='__main__':print(json.dumps(main(P(sys.argv[1]),P(sys.argv[2])),indent=2))
