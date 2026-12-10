"""Local synthetic-only resumable staging candidate. Not model transport or admission.
Private single-writer directory prerequisite; no arbitrary source/payload API.
"""
import argparse, hashlib, json, os, stat, signal
from pathlib import Path

PARTS=(b'\x11a'*2048,b'\x22b'*2048,b'\x33c'*2048)
FULL=hashlib.sha256(b''.join(PARTS)).hexdigest()
SIZE=sum(map(len,PARTS))
def digest(b):return hashlib.sha256(b).hexdigest()
def syncdir(p):
    fd=os.open(p,os.O_DIRECTORY);os.fsync(fd);os.close(fd)
def save(p,n):
    t=p.with_suffix('.next')
    with open(t,'wb') as f:
        f.write((json.dumps({'schema':'V95_SYNTHETIC_ONLY','completed':n,'sha256':FULL})+'\n').encode());f.flush();os.fsync(f.fileno())
    os.replace(t,p);syncdir(p.parent)
def stage(root, *, crash_after=None, pause_after=None):
    root=Path(root); root.mkdir(mode=0o700,parents=True,exist_ok=True)
    if root.is_symlink() or root.stat().st_uid!=os.getuid() or stat.S_IMODE(root.stat().st_mode)&0o077: raise ValueError('PRIVATE_ROOT')
    tmp=root/'synthetic.part';j=root/'journal.json';out=root/'synthetic.bin';recovered=0
    for p in (tmp,j,out,j.with_suffix('.next')):
        if p.is_symlink() or (p.exists() and not p.is_file()):raise ValueError('PATH_TYPE')
    if out.exists():
        if out.stat().st_size!=SIZE or digest(out.read_bytes())!=FULL:raise ValueError('PUBLISHED_MISMATCH')
        # Recover final link -> cleanup crash, never rewrite the published object.
        if tmp.exists():
            if not os.path.samefile(tmp,out):raise ValueError('PUBLISHED_CONFLICT')
            tmp.unlink()
        if j.exists(): j.unlink()
        syncdir(root);return {'status':'REOPEN','sha256':FULL,'bytes':SIZE}
    if j.exists():
        doc=json.loads(j.read_bytes());n=doc.get('completed');
        if doc.get('schema')!='V95_SYNTHETIC_ONLY' or doc.get('sha256')!=FULL or type(n) is not int or not 0<=n<=len(PARTS):raise ValueError('JOURNAL')
        if not tmp.exists(): raise ValueError('MISSING_STAGE')
    else:
        if tmp.exists(): raise ValueError('ORPHAN_STAGE')
        n=0
        with open(tmp,'xb') as f:f.flush();os.fsync(f.fileno())
        save(j,n)
    committed=sum(map(len,PARTS[:n]));
    with open(tmp,'r+b',buffering=0) as f:
        if os.fstat(f.fileno()).st_size<committed:raise ValueError('SHORT_COMMITTED')
        for p in PARTS[:n]:
            if f.read(len(p))!=p:raise ValueError('COMMITTED_DIGEST_OR_HOLE')
        # Unjournaled tail is not trusted even if it matches. Roll back to committed boundary.
        recovered=os.fstat(f.fileno()).st_size-committed
        if recovered: f.truncate(committed);os.fsync(f.fileno())
        for i in range(n,len(PARTS)):
            p=PARTS[i]; f.write(p);os.fsync(f.fileno())
            if crash_after==i+1:os._exit(73)
            if pause_after==i+1:
                print(json.dumps({"event":"fsynced_uncommitted","part":i+1}),flush=True)
                while True:signal.pause()
            save(j,i+1)
        f.seek(0);actual=hashlib.file_digest(f,'sha256').hexdigest()
        if actual!=FULL or os.fstat(f.fileno()).st_size!=SIZE:raise ValueError('FINAL_DIGEST')
    os.link(tmp,out);syncdir(root);tmp.unlink();j.unlink();syncdir(root)
    return {'status':'PASS_SYNTHETIC_ONLY','sha256':actual,'bytes':SIZE,'rolled_back_uncommitted_bytes':recovered,'resumed_parts':n,'tmp_released':not tmp.exists(),'journal_released':not j.exists()}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root');p.add_argument('--crash-after',type=int);p.add_argument('--pause-after',type=int);a=p.parse_args();print(json.dumps(stage(a.root,crash_after=a.crash_after,pause_after=a.pause_after),sort_keys=True))
