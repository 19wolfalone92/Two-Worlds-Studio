"""Wan staging inventory for the existing private acquisition receiver.

No network, no checkpoint assembly, no model installation or inference. An optional
existing cache uses the receiver lock. A local
inventory is not a provider reservation, witness, lease, or execution authority.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import re
import stat

from .release_project import parse_json
from .v823_weight_manifest import WAN

STAGE_MANIFEST_SHA = 'b8f83f1a04dd6635195570249263a7446fdff2e10fc9f8219ce824a3964d6f6f'
SOURCE_RECEIPT_SHA = '0ab12185283429e8661e5ddc122f69bb97d17f458d9d8b1a1fb9cac539825fa2'
GIB = 1024**3
ORDER = ('UMT5', 'TI2V', 'VAE')
PIN_MAP = dict(zip(('VAE', 'TI2V', 'UMT5'), WAN))
TENSOR_COUNTS = {'UMT5': 412, 'TI2V': 825, 'VAE': 196}
HEX = re.compile(r'[0-9a-f]{64}\Z')
NAME = re.compile(r'[A-Za-z0-9][A-Za-z0-9._-]{0,200}\Z')


def _regular_open(path):
    p = Path(path).absolute()
    if '..' in p.parts or any(q.is_symlink() for q in (p, *p.parents)):
        raise ValueError('WAN_STAGE_UNSAFE_PATH')
    fd = os.open(p, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    f = os.fdopen(fd, 'rb')
    try:
        if not stat.S_ISREG(os.fstat(f.fileno()).st_mode):
            raise ValueError('WAN_STAGE_REGULAR_FILE_REQUIRED')
        return p, f
    except BaseException:
        f.close()
        raise


def _identity(s):
    return (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)


def _checked_read(path, sha, limit):
    p, f = _regular_open(path)
    with f:
        before = os.fstat(f.fileno())
        if before.st_size > limit:
            raise ValueError('WAN_STAGE_MANIFEST_SIZE')
        raw = f.read(limit + 1)
        if (len(raw) != before.st_size or hashlib.sha256(raw).hexdigest() != sha
                or _identity(before) != _identity(os.fstat(f.fileno()))
                or _identity(before) != _identity(p.lstat())):
            raise ValueError('WAN_STAGE_MANIFEST_DIGEST')
    return parse_json(raw)


def reconcile(stage, source, pins):
    """Strictly reconcile both existing manifests, in original byte order."""
    if (type(stage) is not dict or type(source) is not dict or
            type(stage.get('models')) is not dict or type(source.get('models')) is not dict or
            set(stage['models']) != set(pins) or not set(pins) <= set(source['models'])):
        raise ValueError('WAN_STAGE_MODEL_SET')
    result = {}; seen = set()
    for key, pin in pins.items():
        model = stage['models'][key]; origin = source['models'][key]
        if (type(model) is not dict or type(origin) is not dict or
                model.get('pin') != asdict(pin) or origin.get('publisher_pin') != (
                    {'size':pin.size,'sha256':pin.sha256} if key == 'VAE' else asdict(pin))
                or origin.get('whole_sha256') != pin.sha256 or origin.get('bytes_read') != pin.size):
            raise ValueError('WAN_STAGE_MODEL_PIN')
        rows, originals = model.get('volumes'), origin.get('parts')
        if (type(rows) is not list or type(originals) is not list or
                not 1 <= len(rows) <= 4096 or len(rows) != len(originals)):
            raise ValueError('WAN_STAGE_VOLUME_COUNT')
        pos = 0; checked = []
        for row, original in zip(rows, originals):
            if (type(row) is not dict or set(row) != {'name','bytes','sha256'} or
                    type(original) is not dict):
                raise ValueError('WAN_STAGE_VOLUME_SCHEMA')
            name,n,sha = row['name'],row['bytes'],row['sha256']
            if (type(name) is not str or not NAME.fullmatch(name) or name in seen or
                    type(n) is not int or n <= 0 or type(sha) is not str or not HEX.fullmatch(sha)):
                raise ValueError('WAN_STAGE_VOLUME_SCHEMA')
            if (original.get('name') != name or original.get('size') != n or
                    original.get('sha256') != sha or type(original.get('start')) is not int or
                    type(original.get('end')) is not int or original['start'] != pos or
                    original['end'] != pos+n or type(original.get('source_id')) is not str or
                    not original['source_id']):
                raise ValueError('WAN_STAGE_VOLUME_RANGE')
            checked.append({**row,'start':pos,'end':pos+n,'source_id':original['source_id']})
            seen.add(name); pos += n
        if pos != pin.size or origin.get('parts_verified') != len(rows):
            raise ValueError('WAN_STAGE_VOLUME_TOTAL')
        result[key] = checked
    return result


def _verify_part(path,row):
    p,f = _regular_open(path)
    with f:
        before=os.fstat(f.fileno())
        if before.st_size != row['bytes']:
            raise ValueError('WAN_STAGE_PART_SIZE')
        digest=hashlib.file_digest(f,'sha256').hexdigest()
        if (digest != row['sha256'] or _identity(before) != _identity(os.fstat(f.fileno()))
                or _identity(before) != _identity(p.lstat())):
            raise ValueError('WAN_STAGE_PART_DIGEST')


def inventory(rows_by_model, roots, *, free_bytes, reserve_bytes, completed=None):
    """Hash only local named segments; propose remaining transfer without I/O.

    This is a conservative same-filesystem budget retaining all originals and
    allocating all final checkpoints. Separate provider storage/quotas are not
    inferred from local disk space. Corrupt or ambiguous custody fails closed.
    """
    if (type(free_bytes) is not int or free_bytes < 0 or
            type(reserve_bytes) is not int or reserve_bytes < 0):
        raise ValueError('WAN_STAGE_BUDGET')
    roots=tuple(Path(p).absolute() for p in roots)
    if len(set(roots)) != len(roots): raise ValueError('WAN_STAGE_DUPLICATE_ROOT')
    for root in roots:
        if '..' in root.parts or not root.is_dir() or any(p.is_symlink() for p in (root,*root.parents)):
            raise ValueError('WAN_STAGE_UNSAFE_ROOT')
    completed={} if completed is None else completed
    if not set(completed) <= set(rows_by_model): raise ValueError('WAN_STAGE_UNKNOWN_COMPLETED_MODEL')
    report={}; total=present=assembled=0
    for key,rows in rows_by_model.items():
        model_bytes=sum(r['bytes'] for r in rows)
        if key in completed:
            if completed[key].get('status')!='CHECKPOINT_BYTES_VERIFIED' or completed[key].get('bytes')!=model_bytes:
                raise ValueError('WAN_STAGE_COMPLETED_RECEIPT')
            total+=model_bytes;assembled+=model_bytes
            report[key]={'segments':len(rows),'verified_local_segments':0,'verified_local_bytes':0,
                         'verified_local_names':[],'duplicates_checked':0,'missing':[],
                         'transfer_bytes':0,'assembled_model_verified':True,'assembled_receipt':completed[key]}
            continue
        ready=[]; missing=[]; duplicate=0
        for row in rows:
            total += row['bytes']
            candidates=[root/row['name'] for root in roots if os.path.lexists(root/row['name'])]
            for path in candidates: _verify_part(path,row)
            if candidates:
                present+=row['bytes'];ready.append(row['name']);duplicate+=len(candidates)-1
            else:
                missing.append({'name':row['name'],'bytes':row['bytes'],'sha256':row['sha256'],'source_id':row['source_id']})
        ready_set=set(ready)
        report[key]={'segments':len(rows),'verified_local_segments':len(ready),
                     'verified_local_bytes':sum(r['bytes'] for r in rows if r['name'] in ready_set),
                     'verified_local_names':ready,'duplicates_checked':duplicate,
                     'missing':missing,'transfer_bytes':sum(r['bytes'] for r in missing),
                     'assembled_model_verified':False}
    transfer=total-present-assembled
    required=transfer+(total-assembled)+reserve_bytes
    return {'scope':'LOCAL_SEGMENT_INVENTORY_ONLY', 'models':report,'total_model_bytes':total,
            'local_segment_bytes':present,'verified_assembled_bytes':assembled,'remaining_transfer_bytes':transfer,
            'remaining_assembly_bytes':total-assembled,'same_filesystem_reserve_bytes':reserve_bytes,
            'same_filesystem_additional_bytes':required,'observed_free_bytes':free_bytes,
            'same_filesystem_fit_estimate':required<=free_bytes,
            'separate_capture_reservation_verified':False,'runtime_ram_vram_fit_verified':False,
            'existing_receiver':'studio.model_install.accept_model_return',
            'transfer_performed':False,'assembly_performed':False,'inference_performed':False,
            'dispatch_allowed':False,'admission':'NOT_ISSUED'}


def verified_completed(cache_root, pins):
    """Use the existing pinned acquisition receiver's physical readback, not a local flag."""
    from .model_acquisition import _root, _verified, _locked
    cache=_root(cache_root)
    results={}
    with _locked(cache):
        for key,pin in pins.items():
            receipt=_verified(cache,pin)
            if receipt is not None: results[key]=receipt
    return results


def plan(stage_path, source_path, roots, *, free_bytes, cache_root=None):
    stage=_checked_read(stage_path,STAGE_MANIFEST_SHA,2*1024**2)
    source=_checked_read(source_path,SOURCE_RECEIPT_SHA,2*1024**2)
    rows=reconcile(stage,source,PIN_MAP)
    completed=verified_completed(cache_root,PIN_MAP) if cache_root is not None else {}
    result=inventory({k:rows[k] for k in ORDER},roots,free_bytes=free_bytes,reserve_bytes=26*GIB,completed=completed)
    result.update(stage_manifest_sha256=STAGE_MANIFEST_SHA,source_receipt_sha256=SOURCE_RECEIPT_SHA,
                  expected_tensor_counts=TENSOR_COUNTS,minimum_free_ram_bytes=12*GIB,
                  work_reserve_bytes=20*GIB,capture_reserve_bytes=6*GIB)
    return result


def main(argv=None):
    import shutil
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage-manifest',type=Path,required=True)
    p.add_argument('--source-receipt',type=Path,required=True)
    p.add_argument('--parts-dir',type=Path,action='append',default=[])
    p.add_argument('--target-directory',type=Path,required=True)
    p.add_argument('--verified-cache',type=Path,help='existing private receiver cache; reverify complete Wan files only')
    a=p.parse_args(argv)
    print(json.dumps(plan(a.stage_manifest,a.source_receipt,a.parts_dir,
                          free_bytes=shutil.disk_usage(a.target_directory).free,cache_root=a.verified_cache),indent=2))
    return 2  # diagnostics never grant permission


if __name__ == '__main__': raise SystemExit(main())
