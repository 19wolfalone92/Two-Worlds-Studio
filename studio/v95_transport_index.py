"""Receipt-only coverage index. No payload reads, network, quota reservation or model load."""
from __future__ import annotations
import hashlib, json, os, re, tempfile
from pathlib import Path
from dataclasses import dataclass, asdict

HEX = re.compile(r'[0-9a-f]{64}\Z')
LEVELS = {'receiver', 'sender_metadata', 'historical_probe'}

@dataclass(frozen=True)
class Interval:
    start: int
    end: int
    sha256: str | None
    object_id: str
    level: str
    owner_ok: bool | None
    parent: str | None = None


def index_ranges(rows, *, full_bytes, parent=None, byte_budget=None):
    if type(full_bytes) is not int or full_bytes <= 0:
        raise ValueError('FULL_BYTES')
    if byte_budget is not None and (type(byte_budget) is not int or byte_budget < 0):
        raise ValueError('BUDGET')
    rows = sorted(rows, key=lambda x: (x.start, x.end))
    seen, seen_ids = set(), set(); cursor = 0; holes = []
    for r in rows:
        if (type(r.start) is not int or type(r.end) is not int or not 0 <= r.start < r.end <= full_bytes
                or r.level not in LEVELS or not isinstance(r.object_id,str) or not r.object_id):
            raise ValueError('INTERVAL')
        if r.level != 'historical_probe' and (not isinstance(r.sha256,str) or not HEX.fullmatch(r.sha256)):
            raise ValueError('DIGEST')
        if r.sha256 is not None and not HEX.fullmatch(r.sha256): raise ValueError('DIGEST')
        if r.owner_ok is False or (r.parent is not None and (r.parent != parent or r.owner_ok is not True)):
            raise ValueError('OWNER_PARENT')
        key=(r.start,r.end,r.sha256)
        if key in seen or r.object_id in seen_ids: raise ValueError('DUPLICATE')
        seen.add(key); seen_ids.add(r.object_id)
        if r.start < cursor: raise ValueError('OVERLAP')
        if r.start > cursor: holes.append([cursor,r.start])
        cursor=r.end
    if cursor < full_bytes: holes.append([cursor,full_bytes])
    def coverage(allowed):
        end=0; gaps=[]; total=0
        for r in rows:
            if r.level not in allowed: continue
            if end < r.start: gaps.append([end,r.start])
            end=r.end; total+=r.end-r.start
        if end<full_bytes: gaps.append([end,full_bytes])
        return {'bytes':total,'contiguous_prefix':gaps[0][0] if gaps else full_bytes,'holes':gaps}
    observed=coverage(LEVELS); durable=coverage({'receiver','sender_metadata'}); physical=coverage({'receiver'})
    if byte_budget is not None and durable['bytes'] > byte_budget: raise ValueError('BUDGET_EXCEEDED')
    return {'intervals':[asdict(r) for r in rows], 'full_bytes':full_bytes, 'observed':observed,
            'durable_receipt_coverage':durable,'receiver_physical_receipt_coverage':physical,
            'byte_budget':byte_budget,'quota_verified':False,'write_authorized':False,
            'whole_sha_computed':False,'scope':'historical receipt composition only; no payload read'}


def advance_index(rows, *, prior, full_bytes, parent, byte_budget=None):
    """Append-only proof: reject gaps/new overlapping ranges, unknown budget not admission."""
    if not prior: raise ValueError('PRIOR_REQUIRED')
    old=index_ranges(prior,full_bytes=full_bytes,parent=parent,byte_budget=byte_budget)
    if not rows: raise ValueError('NO_NEW_INTERVALS')
    start=old['observed']['contiguous_prefix']
    for r in sorted(rows,key=lambda x:x.start):
        if r.start!=start: raise ValueError('NONCONTIGUOUS_NEW')
        if r.level not in ('receiver','sender_metadata') or r.parent != parent or r.owner_ok is not True: raise ValueError('NEW_DURABLE_OWNER_PARENT_REQUIRED')
        start=r.end
    out=index_ranges([*prior,*rows],full_bytes=full_bytes,parent=parent,byte_budget=byte_budget)
    out['new_bytes']=sum(r.end-r.start for r in rows);return out


def checkpoint(report, path, *, dry_run=True):
    """Single-writer private directory only; publish immutable new checkpoint atomically.
    Dry-run returns canonical bytes/digest without touching filesystem.
    """
    raw=(json.dumps(report,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
    result={'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest(),'written':False}
    if dry_run: return result
    p=Path(path); directory=p.parent
    if directory.is_symlink() or not directory.is_dir():raise ValueError('PRIVATE_DIRECTORY_REQUIRED')
    fd,tmp=tempfile.mkstemp(prefix='.receipt-',dir=directory)
    try:
        with os.fdopen(fd,'wb') as f: f.write(raw); f.flush(); os.fsync(f.fileno())
        os.link(tmp,p) # atomic no clobber
        d=os.open(directory,os.O_DIRECTORY);os.fsync(d);os.close(d)
        result['written']=True;return result
    finally:
        os.unlink(tmp)
