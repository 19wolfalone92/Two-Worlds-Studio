"""Private offline acquisition/custody only, not installation or execution.
AGW38 binary_transport.py is byte-identical (blob ce38cc497fda8124329474bc9639d8181eec37d5).
External HTTP remains prohibited by that module; no machine admission is granted.
Trusted single OS principal; cache root is dedicated to this project, never a shared ACL boundary.
"""
from __future__ import annotations
import fcntl
import hashlib
import json
import os
import re
import shutil
import stat
from contextlib import contextmanager
from pathlib import Path
from . import _agw38_binary_transport as transport
from .v823_weight_manifest import FLUX, WAN, WeightPin
from .v822_tensor_stream import verify_weight_file

PINS = {(p.repo, p.revision, p.path): p for p in (*WAN, *FLUX)}
MAX_VOLUMES = 4096
SHA = re.compile(r'[0-9a-f]{64}')
META_RESERVE = 2*1024**2


def _int(n, low=0):
    if type(n) is not int or n < low or n > 2**63-1:
        raise ValueError('ACQUISITION_BUDGET_SCHEMA')
    return n


def _dir(path):
    p = Path(path).absolute()
    if ".." in p.parts or any(x.is_symlink() for x in (p, *p.parents)) or not p.is_dir():
        raise ValueError('ACQUISITION_DIRECTORY')
    return p


def _root(path):
    p = _dir(path)
    if p.stat().st_mode & 0o077:
        raise ValueError('ACQUISITION_PRIVATE_ROOT_REQUIRED')
    source = Path(__file__).resolve().parents[1]
    if p == source or source in p.parents:
        raise ValueError('ACQUISITION_OUTSIDE_SOURCE_REQUIRED')
    return p


def _pin(repo, revision, path):
    try:
        return PINS[(repo, revision, path)]
    except (KeyError, TypeError) as e:
        raise ValueError('ACQUISITION_UNPINNED_MODEL') from e


@contextmanager
def _locked(root):
    fd = os.open(root / '.acquisition.lock', os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError('ACQUISITION_LOCK_TYPE')
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def _used(root):
    """Conservative logical bytes, no dedup credit except identical inode."""
    total, seen = 0, set()
    def raise_error(error):
        raise error
    for folder, dirs, files in os.walk(root, followlinks=False,onerror=raise_error):
        for name in dirs + files:
            p = Path(folder) / name
            s = p.lstat()
            if stat.S_ISDIR(s.st_mode):
                continue
            if not stat.S_ISREG(s.st_mode):
                raise ValueError('ACQUISITION_UNSAFE_CACHE_ENTRY')
            key = (s.st_dev, s.st_ino)
            if key not in seen:
                total += s.st_size
                seen.add(key)
    return total


def _capacity(root, additional, budget, reserve):
    additional, budget, reserve = _int(additional), _int(budget, 1), _int(reserve)
    used, free = _used(root), shutil.disk_usage(root).free
    if used + additional > budget or additional + reserve > free:
        raise OSError('ACQUISITION_STORAGE_BUDGET')
    return {'cache_logical_bytes': used, 'free_bytes': free, 'additional_bytes': additional,
            'cache_budget_bytes': budget, 'disk_reserve_bytes': reserve}


def _verified(root, pin):
    p = root / pin.sha256
    if not p.exists() and not p.is_symlink():
        return None
    transport.check_file(p, pin.sha256, pin.size)
    report = verify_weight_file(p, pin.sha256)
    if report['status'] != 'CHECKPOINT_BYTES_VERIFIED':
        raise ValueError('ACQUISITION_TENSOR_INTEGRITY')
    return {'repo': pin.repo, 'revision': pin.revision, 'path': pin.path,
            'sha256': pin.sha256, 'bytes': pin.size, 'tensor_count': len(report['tensors']),
            'status': 'CHECKPOINT_BYTES_VERIFIED', 'model_loaded': False,
            'inference_performed': False, 'dispatch_allowed': False}


def plan(root, *, cache_budget_bytes, disk_reserve_bytes):
    """Read-only plan. Existing bytes are reverified, never infer from filename.
    Plans independent per-object imports with one final-copy footprint, no eviction.
    Concurrent external writers and physical provider quotas are not established.
    """
    root = _root(root)
    with _locked(root):
        baseline = _capacity(root, 0, cache_budget_bytes, disk_reserve_bytes)
        missing, present = [], []
        for pin in PINS.values():
            receipt = _verified(root, pin)
            (present if receipt else missing).append(receipt or {'repo':pin.repo,'revision':pin.revision,'path':pin.path,'sha256':pin.sha256,'bytes':pin.size})
        usable = min(baseline['free_bytes']-disk_reserve_bytes, cache_budget_bytes-baseline['cache_logical_bytes'])
        missing_bytes = sum(x['bytes'] for x in {x['sha256']:x for x in missing}.values())
        return {**baseline, 'verified':present, 'missing':missing, 'missing_bytes':missing_bytes,
                'all_fit_without_eviction':missing_bytes + META_RESERVE <= usable,
                'minimum_shortfall_bytes':max(0, missing_bytes+META_RESERVE-usable),
                'individual_fit':{x['sha256']:x['bytes']+META_RESERVE<=usable for x in missing},
                'dispatch_allowed':False,'scope':'LOCAL_CAPACITY_NOT_PROVIDER_RESERVATION'}


def _volume_manifest(root,pin,rows):
    path=root/(pin.sha256+'.volumes.json')
    fields={'repo':pin.repo,'revision':pin.revision,'path':pin.path,'sha256':pin.sha256,'bytes':pin.size}
    if path.exists() or path.is_symlink():
        if path.is_symlink() or not path.is_file() or path.stat().st_size>MAX_VOLUMES*400+4096:
            raise ValueError('ACQUISITION_MANIFEST_TYPE_SIZE')
        raw=path.read_bytes()
        doc=json.loads(raw)
        if type(doc) is not dict or set(doc)!=set(fields)|{'volumes'} or any(doc[k]!=v for k,v in fields.items()):
            raise ValueError('ACQUISITION_MANIFEST_PIN')
        records=doc['volumes']
    else:
        records=[{'name':part.name,'bytes':n,'sha256':sha} for part,n,sha in rows]
        raw=json.dumps({**fields,'volumes':records},sort_keys=True,separators=(',',':')).encode()
    if type(records) is not list or not 1<=len(records)<=MAX_VOLUMES:
        raise ValueError('ACQUISITION_MANIFEST_VOLUME_COUNT')
    total=0;names=set()
    with (root/pin.sha256).open('rb') as f:
        for row in records:
            if type(row) is not dict or set(row)!={'name','bytes','sha256'}:
                raise ValueError('ACQUISITION_MANIFEST_SCHEMA')
            name,n,sha=row['name'],_int(row['bytes'],1),row['sha256']
            if not isinstance(name,str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]{0,200}',name) or name in names or not isinstance(sha,str) or not SHA.fullmatch(sha):
                raise ValueError('ACQUISITION_MANIFEST_RECORD')
            names.add(name);total+=n
            h=hashlib.sha256();remaining=n
            while remaining:
                b=f.read(min(remaining,1024**2))
                if not b: raise ValueError('ACQUISITION_MANIFEST_TRUNCATED')
                h.update(b);remaining-=len(b)
            if h.hexdigest()!=sha: raise ValueError('ACQUISITION_MANIFEST_VOLUME_DIGEST')
        if total!=pin.size or f.read(1): raise ValueError('ACQUISITION_MANIFEST_SIZE')
    digest=hashlib.sha256(raw).hexdigest()
    transport.publish(root,path.name,lambda out:out.write(raw),digest,len(raw))
    return {'manifest_sha256':digest,'manifest_volume_count':len(records)}


def accept_volumes(root, repo, revision, path, source_dir, volumes, *, cache_budget_bytes, disk_reserve_bytes):
    """Accept already physically returned chunks, in manifest order, without network.
    Each input part has a byte count and hash; original publisher pin is mandatory.
    Input parts are never deleted or hardlinked; independent final readback required.
    Caller must own/authorize private source and root. No live model install.
    """
    pin = _pin(repo, revision, path)
    root, source = _root(root), _dir(source_dir)
    if root == source or root in source.parents or source in root.parents:
        raise ValueError('ACQUISITION_SOURCE_CACHE_OVERLAP')
    if type(volumes) is not list or not 1 <= len(volumes) <= MAX_VOLUMES:
        raise ValueError('ACQUISITION_VOLUME_COUNT')
    names, rows = set(), []
    for row in volumes:
        if type(row) is not dict or set(row) != {'name','bytes','sha256'}:
            raise ValueError('ACQUISITION_VOLUME_SCHEMA')
        name, n, sha = row['name'], _int(row['bytes'],1), row['sha256']
        if not isinstance(name,str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]{0,200}',name) or name in names or not isinstance(sha,str) or not SHA.fullmatch(sha):
            raise ValueError('ACQUISITION_VOLUME_NAME_OR_DIGEST')
        names.add(name); rows.append((source/name,n,sha))
    if sum(n for _,n,_ in rows) != pin.size:
        raise ValueError('ACQUISITION_VOLUME_SIZE')
    with _locked(root):
        receipt = _verified(root,pin)
        if receipt:
            _capacity(root,0 if (root/(pin.sha256+'.volumes.json')).exists() else META_RESERVE,cache_budget_bytes,disk_reserve_bytes)
            return {**receipt,**_volume_manifest(root,pin,rows),'reused':True,'new_payload_bytes':0}
        _capacity(root,pin.size+META_RESERVE,cache_budget_bytes,disk_reserve_bytes)
        # AGW38 publish performs atomic no-clobber and full expected SHA readback.
        # Open each source with O_NOFOLLOW; identity and hash checked while copying.
        def writer(out):
            for part,n,sha in rows:
                fd=os.open(part,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
                with os.fdopen(fd,'rb') as f:
                    before=os.fstat(f.fileno())
                    if not stat.S_ISREG(before.st_mode) or before.st_size != n:
                        raise ValueError('ACQUISITION_VOLUME_TYPE_SIZE')
                    h=hashlib.sha256(); remaining=n
                    while remaining:
                        b=f.read(min(remaining,1024**2))
                        if not b: raise ValueError('ACQUISITION_VOLUME_TRUNCATED')
                        out.write(b);h.update(b);remaining-=len(b)
                    after=os.fstat(f.fileno())
                    identity=lambda s:(s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns)
                    if f.read(1) or h.hexdigest()!=sha or identity(before)!=identity(after) or identity(after)!=identity(part.lstat()):
                        raise ValueError('ACQUISITION_VOLUME_CHANGED_OR_CORRUPT')
        created=transport.publish(root,pin.sha256,writer,pin.sha256,pin.size)
        receipt=_verified(root,pin)
        return {**receipt,**_volume_manifest(root,pin,rows),'reused':not created,'new_payload_bytes':pin.size if created else 0,'volume_count':len(rows)}


def loopback_qualification(root, repo, revision, path, spec, *, cache_budget_bytes, disk_reserve_bytes):
    """AGW38 HTTP Range for explicit loopback fixtures, never external acquisition."""
    pin=_pin(repo,revision,path); root=_root(root)
    if type(spec) is not dict or spec.get('sha256')!=pin.sha256 or spec.get('size')!=pin.size or spec.get('source_revision')!=pin.revision:
        raise ValueError('ACQUISITION_HTTP_PIN_MISMATCH')
    with _locked(root):
        prior=_verified(root,pin)
        # AGW38 retains all chunks; reserve the full double-copy envelope.
        stage=root/(pin.sha256+'.http')
        if stage.is_symlink() or (stage.exists() and not stage.is_dir()):
            raise ValueError('ACQUISITION_UNSAFE_CACHE_ENTRY')
        retained=_used(stage) if stage.exists() else 0
        remaining=max(0,_int(spec.get('disk_budget_bytes'),1)-retained)
        _capacity(root,0 if prior else remaining,cache_budget_bytes,disk_reserve_bytes)
        result=transport.stage_http_verified(root,spec,fixture_loopback=True)
        return {**result,**_verified(root,pin),'external_acquisition_verified':False}


def stage_capacity_plan(root, *, cache_budget_bytes, disk_reserve_bytes,
                        work_reserve_bytes):
    """Exact per-family staged footprint; no eviction, model loading or permit.

    A hypothetical cold-family fit is deliberately separate from fit with all
    current retained files. No persistent-copy credit or temporary deletion.
    work_reserve_bytes is caller-provided space for latent/output/dependencies,
    *not* an inferred model runtime memory requirement.
    """
    root = _root(root)
    work = _int(work_reserve_bytes)
    with _locked(root):
        base = _capacity(root, 0, cache_budget_bytes, disk_reserve_bytes)
        present = {pin.sha256: _verified(root, pin) for pin in PINS.values()}
        free = base['free_bytes']; used = base['cache_logical_bytes']
        usable = min(free - disk_reserve_bytes, cache_budget_bytes - used)
        result = []
        for name, pins in [('FLUX_VAE', FLUX[-1:]), ('FLUX_FULL', FLUX),
                           ('WAN_VAE_C1_C2', WAN[:1]), ('WAN_FULL', WAN)]:
            total = sum(p.size for p in pins)
            missing = sum(p.size for p in pins if not present[p.sha256])
            required = missing + work + META_RESERVE
            result.append({'stage': name, 'pinned_model_bytes': total,
                           'verified_model_bytes': total - missing,
                           'missing_model_bytes': missing, 'work_reserve_bytes': work,
                           'additional_bytes_required': required,
                           'fits_retained_cache': required <= usable,
                           'shortfall_retained_bytes': max(0, required - usable),
                           'missing_sha256': [p.sha256 for p in pins if not present[p.sha256]],
                           'models_available': missing == 0, 'runtime_fit_verified': False,
                           'dispatch_allowed': False})
        return {**base, 'scope': 'STAGED_DISK_PLAN_ONLY_NO_EVICTION', 'stages': result,
                'usable_additional_bytes': usable, 'persistent_provider_quota_verified': False,
                'eviction_authorized': False, 'dispatch_allowed': False}


class IncompleteComposite(ValueError):
    """Metadata-only rejection; diagnostic is not an acquisition receipt."""
    def __init__(self, pin, coverage):
        self.diagnostic = {
            'status': 'INCOMPLETE_TRANSPORT_REJECTED',
            'publisher_pin': dict(repo=pin.repo, revision=pin.revision,
                                  path=pin.path, size=pin.size, sha256=pin.sha256),
            'first_missing_range': coverage['holes'][0],
            'missing_ranges': coverage['holes'],
            'durable_receipt_bytes': coverage['bytes'],
            'contiguous_prefix': coverage['contiguous_prefix'],
            'receipt_issued': False, 'payload_read': False, 'allocation_started': False,
            'publication_started': False, 'whole_sha_computed': False,
            'dispatch_allowed': False,
        }
        super().__init__('ACQUISITION_INCOMPLETE_TRANSPORT ' +
                         str(self.diagnostic['first_missing_range']))


def _composite_coverage(pin, composite):
    """Recompute coverage from a trusted retained receipt, not its summary/cursor.

    This is deliberately pure metadata processing. The caller authenticates the
    transport snapshot; even complete historical receipts do not prove local
    possession. Root manifests and all payloads must still pass whole-pin I/O.
    """
    from .v95_transport_index import Interval, index_ranges
    if type(composite) is not dict or set(composite) != {'index', 'parent', 'roots'}:
        raise ValueError('ACQUISITION_COMPOSITE_SCHEMA')
    index = composite['index']
    expected = dict(repo=pin.repo, revision=pin.revision, path=pin.path,
                    size=pin.size, sha256=pin.sha256)
    if (type(index) is not dict or index.get('publisher_pin') != expected or
            type(index.get('full_bytes')) is not int or index['full_bytes'] != pin.size):
        raise ValueError('ACQUISITION_COMPOSITE_PIN')
    rows = index.get('intervals')
    if type(rows) is not list or len(rows) > MAX_VOLUMES:
        raise ValueError('ACQUISITION_COMPOSITE_INTERVALS')
    parent = composite['parent']
    if parent is not None and (not isinstance(parent, str) or not parent):
        raise ValueError('ACQUISITION_COMPOSITE_PARENT')
    intervals = [Interval(**row) for row in rows]
    if any(row.level == 'sender_metadata' and
           (row.parent is None or row.owner_ok is not True) for row in intervals):
        raise ValueError('ACQUISITION_COMPOSITE_OWNER_PARENT')
    report = index_ranges(intervals, full_bytes=pin.size, parent=parent)
    coverage = report['durable_receipt_coverage']
    # Never trust a supplied contiguous cursor, "resource ready" or whole digest flag.
    if coverage['holes']:
        raise IncompleteComposite(pin, coverage)
    return report


def accept_composite(root, repo, revision, path, source_dir, composite, *,
                     cache_budget_bytes, disk_reserve_bytes):
    """Same private acquisition cache and verification contract as accept_volumes.

    Coverage and root sequence must be complete *before* touching destination or
    payloads. Composite roots use the existing UECC helper; no download or model
    activation. Partial bytes count once towards the cache budget. The helper
    independently revalidates the prefix and rechecks free space before writing.
    """
    pin = _pin(repo, revision, path)
    coverage = _composite_coverage(pin, composite)
    from ops.uecc_resource_stage import resumable_multi_root as stage
    roots = composite['roots']
    if type(roots) not in (list, tuple) or not 1 <= len(roots) <= MAX_VOLUMES:
        raise ValueError('ACQUISITION_COMPOSITE_ROOTS')
    parsed, identity = stage.plan(roots, pin.size, pin.sha256)
    root, source = _root(root), _dir(source_dir)
    if root == source or root in source.parents or source in root.parents:
        raise ValueError('ACQUISITION_SOURCE_CACHE_OVERLAP')
    if source.stat().st_mode & 0o077 or source.stat().st_uid != os.geteuid():
        raise ValueError('ACQUISITION_PRIVATE_SOURCE_REQUIRED')
    reserve = _int(disk_reserve_bytes)
    budget = _int(cache_budget_bytes, 1)
    with _locked(root):
        target = root / pin.sha256
        partial = root / ('.' + target.name + '.' + identity + '.partial')
        # Logical capacity credit only for the exact identity-bound partial.
        # The helper revalidates bytes and enforces physical space after rollback.
        retained = 0
        if os.path.lexists(partial):
            info = partial.lstat()
            if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid() or
                    info.st_mode & 0o077 or info.st_size > pin.size):
                raise ValueError('ACQUISITION_COMPOSITE_PARTIAL')
            retained = info.st_size
        additional = 0 if os.path.lexists(target) else pin.size - retained
        _capacity(root, additional + META_RESERVE, budget, reserve)
        result = stage.restore_composite(roots, pin.size, pin.sha256, source, target,
                                         reserve_bytes=reserve + META_RESERVE)
        # This is the existing canonical Studio verification and receipt path.
        receipt = _verified(root, pin)
        if receipt is None:
            raise ValueError('ACQUISITION_COMPOSITE_OUTPUT_MISSING')
        sizes = [seg['size'] for r in parsed for seg in r['segments']]
        reused = result['status'] == 'ALREADY_PUBLISHED'
        new_bytes = 0 if reused else sum(sizes[result['reused_segments']:])
        return {**receipt, 'reused': reused, 'new_payload_bytes': new_bytes,
                'composite_stage': result, 'manifest_root_count': len(parsed),
                'durable_receipt_bytes': coverage['durable_receipt_coverage']['bytes'],
                'receipt_issued': True, 'whole_sha_computed': True}
