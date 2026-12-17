"""Bounded local staging primitive; no network, deletion, or inference.
Caller supplies reconciled original rows and an exclusively owned work directory.
"""
import hashlib
import os
import shutil
from pathlib import Path
from .wan_stage_readiness import _regular_open, _identity


def assemble(rows, target, expected_sha, fetch, *, reserve_bytes=0):
    """Append one verified segment at a time; rehash committed prefix on resume.

    fetch(row) returns a regular source file, which is never deleted here.
    An interrupted partial segment is truncated only in our own .partial file.
    """
    target = Path(target).absolute()
    if '..' in target.parts or any(p.is_symlink() for p in (target, *target.parents)):
        raise ValueError('unsafe target')
    rows = list(rows)
    pos = 0
    for row in rows:
        if row['start'] != pos or row['bytes'] <= 0 or row['end'] != pos + row['bytes']:
            raise ValueError('invalid range')
        pos = row['end']
    if not rows or reserve_bytes < 0:
        raise ValueError('invalid budget')
    partial = target.with_name(target.name + '.partial')
    if target.exists():
        path, f = _regular_open(target)
        with f:
            before = os.fstat(f.fileno())
            if (before.st_size != pos or hashlib.file_digest(f, 'sha256').hexdigest() != expected_sha
                    or _identity(before) != _identity(os.fstat(f.fileno()))
                    or _identity(before) != _identity(path.lstat())):
                raise ValueError('existing target mismatch')
        return {'bytes': pos, 'reused': True, 'peak_extra_bound': 0}
    fd = os.open(partial, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
    import stat, fcntl
    with os.fdopen(fd, 'r+b') as out:
        if not stat.S_ISREG(os.fstat(out.fileno()).st_mode) or os.fstat(out.fileno()).st_nlink != 1:
            raise ValueError('unsafe partial')
        fcntl.flock(out, fcntl.LOCK_EX | fcntl.LOCK_NB)
        size = os.fstat(out.fileno()).st_size
        if size > pos:
            raise ValueError('oversized partial')
        whole = hashlib.sha256(); resumed = 0
        for row in rows:
            if row['end'] > size: break
            digest = hashlib.sha256(); remaining = row['bytes']
            while remaining:
                data = out.read(min(1024**2, remaining))
                if not data: raise ValueError('short prefix')
                digest.update(data); whole.update(data); remaining -= len(data)
            if digest.hexdigest() != row['sha256']: raise ValueError('corrupt prefix')
            resumed = row['end']
        bound = pos - resumed + max(r['bytes'] for r in rows) + reserve_bytes
        if shutil.disk_usage(target.parent).free < bound:
            raise OSError('insufficient staging space')
        out.truncate(resumed); out.seek(resumed)
        for row in rows:
            if row['end'] <= resumed: continue
            path, src = _regular_open(fetch(row))
            with src:
                before = os.fstat(src.fileno())
                if before.st_size != row['bytes'] or (before.st_dev,before.st_ino)==(os.fstat(out.fileno()).st_dev,os.fstat(out.fileno()).st_ino):
                    raise ValueError('invalid source')
                digest = hashlib.sha256()
                try:
                    remaining = row['bytes']
                    while remaining:
                        data = src.read(min(1024**2, remaining))
                        if not data: raise ValueError('short segment')
                        digest.update(data); whole.update(data); out.write(data)
                        remaining -= len(data)
                    if src.read(1): raise ValueError('oversized segment')
                    if digest.hexdigest()!=row['sha256'] or _identity(before)!=_identity(os.fstat(src.fileno())) or _identity(before)!=_identity(path.lstat()):
                        raise ValueError('corrupt segment')
                    out.flush(); os.fsync(out.fileno())
                except BaseException:
                    out.seek(row['start']); out.truncate(); out.flush(); os.fsync(out.fileno()); raise
        if whole.hexdigest()!=expected_sha or out.tell()!=pos:
            raise ValueError('whole digest mismatch')
        out.flush(); os.fsync(out.fileno())
        os.link(partial,target)  # never overwrite an existing final file
        partial.unlink()
        dfd=os.open(target.parent,os.O_DIRECTORY)
        try: os.fsync(dfd)
        finally: os.close(dfd)
    return {'bytes':pos,'reused':False,'resumed_bytes':resumed,'peak_extra_bound':bound}
