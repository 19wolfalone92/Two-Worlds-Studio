"""Local-only composite stage. Immutable UECC v2 roots, trusted whole pin.
No network, admission, model loading or protected execution. Private directory,
cooperative writers; power-loss and hostile local writers are not qualified.
"""
import fcntl
import hashlib
import os
import stat
import shutil
from pathlib import Path
if __package__:
    from .gitlab_transport import HEX, canonical, digest, IntegrityError
    from .segmented_cas import parse_root, _manifest, _verify_stream, sync_dir
else:
    from gitlab_transport import HEX, canonical, digest, IntegrityError
    from segmented_cas import parse_root, _manifest, _verify_stream, sync_dir


def require(ok, code):
    if not ok:
        raise IntegrityError(code)


def plan(roots, expected_size, expected_sha):
    require(type(expected_size) is int and expected_size > 0 and isinstance(expected_sha, str)
            and HEX.fullmatch(expected_sha), 'WHOLE_PIN')
    require(roots, 'NO_ROOTS')
    offset = 0
    parsed = []
    keys = []
    for start, raw, root_sha in roots:
        require(type(start) is int and start == offset, 'ROOT_COVERAGE')
        root = parse_root(raw, root_sha)
        require(root['size'] > 0, 'EMPTY_ROOT')
        parsed.append(root)
        keys.append({'offset': start, 'root_sha256': root_sha})
        offset += root['size']
        require(offset <= expected_size, 'ROOT_TRAILING')
    require(offset == expected_size, 'ROOT_GAP')
    identity = digest(canonical({'schema': 'studio-composite-stage-v1', 'size': expected_size,
                                 'sha256': expected_sha, 'roots': keys}))
    return parsed, identity


def private_open(path, flags):
    fd = os.open(path, flags | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
    try:
        info = os.fstat(fd)
        require(stat.S_ISREG(info.st_mode), 'NOT_REGULAR')
        require(info.st_uid == os.geteuid(), 'LOCAL_OWNER')
        require(info.st_mode & 0o077 == 0, 'LOCAL_PRIVATE_FILE')
        return fd
    except BaseException:
        os.close(fd)
        raise


def file_digest(path, expected_size):
    h = hashlib.sha256()
    count = 0
    with os.fdopen(private_open(path, os.O_RDONLY), 'rb') as f:
        while block := f.read(1024 * 1024):
            count += len(block)
            require(count <= expected_size, 'FINAL_TRAILING')
            h.update(block)
    require(count == expected_size, 'FINAL_SIZE')
    return h.hexdigest()


class RootWriter:
    def __init__(self, dest, root_hash):
        self.dest = dest
        self.root_hash = root_hash

    def write(self, block):
        self.root_hash.update(block)
        if self.dest is not None:
            require(self.dest.write(block) == len(block), 'SHORT_WRITE')


def restore_composite(roots, expected_size, expected_sha, cas, output,
                      *, reserve_bytes=0, after_segment=None, before_publish=None, after_publish=None):
    """Resume only cryptographically valid prefix segments; root/whole pin checked.
    No output overwrite. Callbacks are local synthetic fault-injection hooks only.
    """
    parsed, identity = plan(roots, expected_size, expected_sha)
    require(type(reserve_bytes) is int and reserve_bytes >= 0, 'RESERVE')
    output = Path(output)
    require(output.parent.is_dir() and not output.parent.is_symlink(), 'DESTINATION')
    require(output.parent.stat().st_uid == os.geteuid() and
            output.parent.stat().st_mode & 0o077 == 0, 'PRIVATE_DIRECTORY')
    partial = output.with_name('.' + output.name + '.' + identity + '.partial')
    lock = output.with_name('.' + output.name + '.lock')
    with os.fdopen(private_open(lock, os.O_RDWR | os.O_CREAT), 'r+b') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # A previous process may have died after link, before unlink.
        if os.path.lexists(output):
            require(file_digest(output, expected_size) == expected_sha, 'EXISTING_OUTPUT_MISMATCH')
            if os.path.lexists(partial):
                require(not partial.is_symlink() and os.path.samefile(output, partial), 'UNRELATED_PARTIAL')
                partial.unlink()
                sync_dir(output.parent)
            return {'status': 'ALREADY_PUBLISHED', 'size': expected_size, 'sha256': expected_sha,
                    'identity': identity, 'reused_segments': 0, 'copied_segments': 0}
        with os.fdopen(private_open(partial, os.O_RDWR | os.O_CREAT), 'r+b') as dest:
            require(os.fstat(dest.fileno()).st_nlink == 1, 'PARTIAL_LINK_COUNT')
            existing = os.fstat(dest.fileno()).st_size
            # Extra bytes are invalid tail, not credit towards usable storage.
            require(existing <= expected_size, 'PARTIAL_TRAILING')
            whole = hashlib.sha256()
            offset = reused = copied = 0
            # Verify prefixes without trusting a persisted cursor. Once a bad segment
            # is found, the entire subsequent tail is discarded.
            for root in parsed:
                root_h = hashlib.sha256()
                root_start = offset
                for seg in root['segments']:
                    manifest, source = _manifest(cas, seg)
                    valid = False
                    if existing >= offset + seg['size']:
                        dest.seek(offset)
                        trial_whole, trial_root = whole.copy(), root_h.copy()
                        try:
                            _verify_stream(dest, manifest, dst=RootWriter(None, trial_root), whole=trial_whole)
                        except IntegrityError:
                            pass
                        else:
                            whole, root_h = trial_whole, trial_root
                            offset += seg['size']
                            reused += 1
                            valid = True
                    if valid:
                        continue
                    dest.truncate(offset)
                    dest.flush()
                    os.fsync(dest.fileno())
                    existing = offset
                    # Re-evaluate after truncating an invalid/sparse tail.
                    require(shutil.disk_usage(output.parent).free >= expected_size - offset + reserve_bytes,
                            'DISK_BUDGET')
                    dest.seek(offset)
                    with source.open('rb') as src:
                        _verify_stream(src, manifest, dst=RootWriter(dest, root_h), whole=whole)
                        require(not src.read(1), 'SEGMENT_TRAILING')
                    offset += seg['size']
                    copied += 1
                    dest.flush()
                    os.fsync(dest.fileno())
                    sync_dir(output.parent)
                    if after_segment is not None:
                        after_segment(offset)
                require(offset-root_start == root['size'] and root_h.hexdigest() == root['sha256'],
                        'ROOT_PAYLOAD_DIGEST')
            require(offset == expected_size and whole.hexdigest() == expected_sha, 'WHOLE_DIGEST')
            dest.truncate(offset)
            dest.flush()
            os.fsync(dest.fileno())
        # Independent actual output read, before publication. No second payload copy.
        require(file_digest(partial, expected_size) == expected_sha, 'STAGE_READBACK')
        require(shutil.disk_usage(output.parent).free >= reserve_bytes, 'DISK_RESERVE_BEFORE_PUBLISH')
        if before_publish is not None:
            before_publish()
        os.link(partial, output)
        sync_dir(output.parent)
        if after_publish is not None:
            after_publish()
        partial.unlink()
        sync_dir(output.parent)
        return {'status': 'PUBLISHED', 'size': expected_size, 'sha256': expected_sha,
                'identity': identity, 'reused_segments': reused, 'copied_segments': copied}
