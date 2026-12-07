"""Strict byte-preserving RGB24 assembly, no neural generation.
A mismatching boundary is BLOCKED, never blended or silently discarded.
Caller provides ordered, externally trusted hashes and final expected digest.
"""
import hashlib, os, re, shutil, tempfile
from pathlib import Path
from .v818_engine import GuardError
from .v821_local_storage import exclusive, fsync_dir, private_root, sweep

def assemble(root,segments,destination,*,width,height,expected_frames,expected_sha256,guard=lambda:None):
    p=private_root(root);out=Path(destination).absolute();d=private_root(out.parent)
    if p==d:raise GuardError('SEPARATE_OUTPUT_ROOT')
    if not all(type(v) is int for v in (width,height,expected_frames)) or not(1<=width<=2048 and 1<=height<=2048 and 1<=expected_frames<=241):raise GuardError('GEOMETRY')
    if not re.fullmatch('[a-f0-9]{64}',expected_sha256):raise GuardError('EXPECTED_SHA')
    if not isinstance(segments,list) or not 1<=len(segments)<=5:raise GuardError('SEGMENTS')
    if any(type(r) is not dict or set(r)!= {'file','frames','sha256','start'} or not isinstance(r['file'],str) or not re.fullmatch('[A-Za-z0-9_.-]+',r['file']) or r['file'] in ('.','..') or type(r['frames']) is not int or not 1<=r['frames']<=241 or type(r['start']) is not int or not re.fullmatch('[a-f0-9]{64}',r['sha256']) for r in segments):raise GuardError('SEGMENT_SCHEMA')
    if len({r['file'] for r in segments})!=len(segments):raise GuardError('DUPLICATE_SEGMENT')
    size=width*height*3;count=0;last=None;h=hashlib.sha256();a,b=sorted([p,d],key=str)
    with exclusive(a),exclusive(b):
        if os.path.lexists(out):raise GuardError('OUTPUT_EXISTS')
        sweep(d,'.v821-assemble-')
        if shutil.disk_usage(d).free<expected_frames*size+1024**2:raise GuardError('DISK_LIMIT')
        fd,t=tempfile.mkstemp(prefix='.v821-assemble-',dir=d);tmp=Path(t)
        try:
            with os.fdopen(fd,'wb') as w:
                for i,row in enumerate(segments):
                    guard()
                    if row['start']!=(0 if i==0 else count-1):raise GuardError('SEGMENT_ORDER')
                    q=p/row['file'];fh=os.open(q,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
                    with os.fdopen(fh,'rb') as f:
                        import stat
                        s=os.fstat(f.fileno())
                        if not stat.S_ISREG(s.st_mode) or s.st_mode&0o077 or s.st_uid!=os.geteuid() or s.st_nlink!=1 or s.st_size!=row['frames']*size:raise GuardError('SEGMENT_SIZE_OR_CUSTODY')
                        sh=hashlib.sha256()
                        for j in range(row['frames']):
                            guard()
                            frame=f.read(size)
                            if len(frame)!=size:raise GuardError('SHORT_FRAME')
                            sh.update(frame)
                            if i and j==0:
                                if frame!=last:raise GuardError('OVERLAP_MISMATCH')
                                continue
                            if count>=expected_frames:raise GuardError('FRAME_OVERFLOW')
                            h.update(frame);w.write(frame);last=frame;count+=1
                        if f.read(1) or sh.hexdigest()!=row['sha256']:raise GuardError('SEGMENT_DIGEST')
                if count!=expected_frames or h.hexdigest()!=expected_sha256:raise GuardError('OUTPUT_DIGEST_OR_COUNT')
                w.flush();os.fsync(w.fileno())
            guard();os.link(tmp,out);fsync_dir(d)
        finally:tmp.unlink(missing_ok=True)
    return {'frames':count,'sha256':h.hexdigest(),'overlaps_removed':len(segments)-1,'scope':'existing frames, no inference, interpolation or temporal quality certification'}
