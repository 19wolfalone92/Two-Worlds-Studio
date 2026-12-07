"""Private local filesystem custody wrapper for the unchanged V8.18 codec.
All users of a root must use this wrapper. Not a remote ACL/lease authority.
"""
from contextlib import contextmanager
import fcntl, os, stat, shutil
from pathlib import Path
from .v818_storage import pack, restore
from .v818_engine import GuardError

def private_root(path):
    p=Path(path).absolute();s=p.lstat()
    if p.resolve()!=p or not stat.S_ISDIR(s.st_mode) or s.st_uid!=os.geteuid() or s.st_mode&0o077:raise GuardError('PRIVATE_ROOT_REQUIRED')
    return p

def fsync_dir(p):
    fd=os.open(p,os.O_DIRECTORY|os.O_RDONLY|os.O_NOFOLLOW)
    try:os.fsync(fd)
    finally:os.close(fd)

@contextmanager
def exclusive(root):
    p=private_root(root);fd=os.open(p/'.v821-storage.lock',os.O_CREAT|os.O_RDWR|os.O_NOFOLLOW,0o600)
    try:
        s=os.fstat(fd)
        if not stat.S_ISREG(s.st_mode) or s.st_uid!=os.geteuid() or s.st_nlink!=1 or s.st_mode&0o077:raise GuardError('LOCK_UNSAFE')
        try:fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise GuardError('STORAGE_BUSY')
        yield p
    finally:os.close(fd)

def check_objects(p):
    for q in p.glob('*.chunk'):
        s=q.lstat()
        if not stat.S_ISREG(s.st_mode) or s.st_uid!=os.geteuid() or s.st_nlink!=1 or s.st_mode&0o077:raise GuardError('CHUNK_CUSTODY')

def sweep(p,prefix):
    # Only codec temporary namespace; caller owns a dedicated private directory.
    for q in p.glob(prefix+'*'):
        s=q.lstat()
        if stat.S_ISREG(s.st_mode) and s.st_uid==os.geteuid() and s.st_nlink==1 and not s.st_mode&0o077:q.unlink()
        else:raise GuardError('STALE_TEMP_UNSAFE')

def guarded_pack(source,root,**kw):
    with exclusive(root) as p:
        check_objects(p);sweep(p,'.v818-');r=pack(source,p,**kw);check_objects(p);fsync_dir(p);return r

def guarded_restore(root,manifest,digest,destination,**kw):
    dest=Path(destination).absolute();p=private_root(root);d=private_root(dest.parent)
    if p==d:raise GuardError('SEPARATE_RESTORE_ROOT_REQUIRED')
    # Stable global lock order prevents deadlock (nonblocking anyway).
    a,b=sorted([p,d],key=str)
    with exclusive(a),exclusive(b):
        check_objects(p);sweep(d,'.v818-restore-');r=restore(p,manifest,digest,dest,**kw);fsync_dir(d);return r
