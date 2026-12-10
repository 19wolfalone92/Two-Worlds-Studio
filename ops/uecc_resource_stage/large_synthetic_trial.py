"""Streaming multi-segment synthetic test; all temporary bytes removed on exit."""
import hashlib,json,os,signal,subprocess,sys,tempfile,time
from pathlib import Path
from segmented_cas import SEGMENT_BYTES,build_stream
from resumable_multi_root import restore_composite,plan,file_digest

class Pattern:
    def __init__(self,length,seed): self.remaining=length;self.phase=seed; self.pattern=bytes(range(251))*263
    def read(self,n):
        n=min(n,self.remaining); out=self.pattern[self.phase:self.phase+n]; assert len(out)==n
        self.phase=(self.phase+n)%251;self.remaining-=n;return out

def expected(sizes):
    h=hashlib.sha256(); individual=[]
    for i,n in enumerate(sizes):
        p=Pattern(n,17*i);r=hashlib.sha256()
        while b:=p.read(65536):r.update(b);h.update(b)
        individual.append(r.hexdigest())
    return h.hexdigest(),individual

def main():
    sizes=[SEGMENT_BYTES+123456,SEGMENT_BYTES+12345];whole,pins=expected(sizes)
    t=time.monotonic()
    with tempfile.TemporaryDirectory(prefix='studio-segmented-synthetic-') as td:
        p=Path(td);cas=p/'cas';out=p/'fixture';roots=[];off=0
        for i,n in enumerate(sizes):
            raw,key,meta=build_stream(Pattern(n,17*i),cas,n,pins[i]);roots.append((off,raw,key));off+=n
        (p/'roots.json').write_text(json.dumps([[s,r.decode(),k] for s,r,k in roots]))
        code='''import json,os,signal,sys\nfrom pathlib import Path\nfrom resumable_multi_root import restore_composite\np=Path(sys.argv[1]); roots=[(s,r.encode(),k) for s,r,k in json.loads((p/'roots.json').read_text())]\nrestore_composite(roots,int(sys.argv[2]),sys.argv[3],p/'cas',p/'fixture',after_segment=lambda offset:os.kill(os.getpid(),signal.SIGKILL))'''
        r=subprocess.run([sys.executable,'-c',code,td,str(sum(sizes)),whole],capture_output=True,timeout=30)
        assert r.returncode==-signal.SIGKILL,r.stderr
        identity=plan(roots,sum(sizes),whole)[1];partial=p/('.fixture.'+identity+'.partial');assert partial.stat().st_size==SEGMENT_BYTES and not out.exists()
        receipt=restore_composite(roots,sum(sizes),whole,cas,out)
        assert receipt['reused_segments']==1 and receipt['copied_segments']==3
        assert file_digest(out,sum(sizes))==whole and not partial.exists()
        report={'synthetic':True,'roots':2,'segments':4,'segment_bytes':SEGMENT_BYTES,'bytes':sum(sizes),'expected_sha256':whole,'result':receipt,'interrupted_exit':r.returncode,'partial_bytes_before_resume':SEGMENT_BYTES,'elapsed_seconds':time.monotonic()-t}
    report['temporary_directory_removed']=not p.exists();assert report['temporary_directory_removed']
    print(json.dumps(report,indent=2))
if __name__=='__main__':main()
