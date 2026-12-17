"""Bounded local staging primitive; no network, deletion, or inference.
Caller supplies reconciled original rows and an exclusively owned work directory.
"""
import hashlib
from contextlib import contextmanager
import re
import os
import shutil
from pathlib import Path
from .wan_stage_readiness import _regular_open, _identity


@contextmanager
def _local_segment(fetch, row):
    path, src = _regular_open(fetch(row))
    with src:
        before = os.fstat(src.fileno())
        if before.st_size != row['bytes']:
            raise ValueError('invalid source')
        yield src
        if (_identity(before) != _identity(os.fstat(src.fileno()))
                or _identity(before) != _identity(path.lstat())):
            raise ValueError('corrupt segment')


def assemble(rows, target, expected_sha, fetch, *, reserve_bytes=0):
    """Append one verified segment at a time; rehash committed prefix on resume.

    fetch(row) returns a regular source file, which is never deleted here.
    An interrupted partial segment is truncated only in our own .partial file.
    """
    return _assemble(rows, target, expected_sha,
                     lambda row: _local_segment(fetch, row),
                     reserve_bytes=reserve_bytes, spool_bound=True)


def assemble_stream(rows, target, expected_sha, open_segment, *, reserve_bytes=0):
    """Stream exact source bytes from a caller-owned context manager.

    No segment spool is created; one MiB is requested per read. Transport,
    custody, admission and provider quotas remain the caller's responsibility.
    No inference, deletion of originals or authorization is performed here.
    The disk bound excludes any buffering outside this function.
    """
    return _assemble(rows, target, expected_sha, open_segment,
                     reserve_bytes=reserve_bytes, spool_bound=False)


def _assemble(rows, target, expected_sha, open_segment, *, reserve_bytes, spool_bound):
    target = Path(target).absolute()
    if '..' in target.parts or any(p.is_symlink() for p in (target, *target.parents)):
        raise ValueError('unsafe target')
    rows = list(rows)
    pos = 0
    for row in rows:
        if (type(row['start']) is not int or type(row['end']) is not int or type(row['bytes']) is not int
                or row['start'] != pos or row['bytes'] <= 0 or row['end'] != pos + row['bytes']
                or not isinstance(row['sha256'], str) or not re.fullmatch(r'[0-9a-f]{64}', row['sha256'])):
            raise ValueError('invalid range')
        pos = row['end']
    if (not rows or type(reserve_bytes) is not int or reserve_bytes < 0
            or not isinstance(expected_sha, str) or not re.fullmatch(r'[0-9a-f]{64}', expected_sha)):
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
        bound = pos - resumed + (max(r['bytes'] for r in rows) if spool_bound else 0) + reserve_bytes
        if shutil.disk_usage(target.parent).free < bound:
            raise OSError('insufficient staging space')
        out.truncate(resumed); out.seek(resumed)
        for row in rows:
            if row['end'] <= resumed: continue
            digest = hashlib.sha256()
            try:
                with open_segment(row) as src:
                    # Reject an aliased source when it exposes a file descriptor.
                    try:
                        source_stat = os.fstat(src.fileno())
                    except (AttributeError, OSError):
                        source_stat = None
                    out_stat = os.fstat(out.fileno())
                    if source_stat and (source_stat.st_dev, source_stat.st_ino) == (out_stat.st_dev, out_stat.st_ino):
                        raise ValueError('invalid source')
                    remaining = row['bytes']
                    while remaining:
                        limit = min(1024**2, remaining)
                        data = src.read(limit)
                        if not isinstance(data, bytes) or not data:
                            raise ValueError('short segment')
                        if len(data) > limit:
                            raise ValueError('oversized segment')
                        digest.update(data); whole.update(data); out.write(data)
                        remaining -= len(data)
                    if src.read(1) != b'': raise ValueError('oversized segment')
                    if digest.hexdigest() != row['sha256']:
                        raise ValueError('corrupt segment')
                # A context-manager exit failure is also a failed segment.
                out.flush(); os.fsync(out.fileno())
            except BaseException:
                out.seek(row['start']); out.truncate(); out.flush(); os.fsync(out.fileno()); raise
        if whole.hexdigest()!=expected_sha or out.tell()!=pos:
            raise ValueError('whole digest mismatch')
        out.flush(); os.fsync(out.fileno())
        # Do not publish a replaced path instead of the verified descriptor.
        info = os.fstat(out.fileno())
        if (_identity(info) != _identity(partial.lstat()) or info.st_nlink != 1):
            raise ValueError('partial path changed')
        os.link(partial,target)  # never overwrite an existing final file
        partial.unlink()
        dfd=os.open(target.parent,os.O_DIRECTORY)
        try: os.fsync(dfd)
        finally: os.close(dfd)
    return {'bytes':pos,'reused':False,'resumed_bytes':resumed,'peak_extra_bound':bound}
