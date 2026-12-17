"""Offline preflight for the CPU/CUDA companion wheelhouse, not an installer or permit.
Exact public locks are retained by the parallel qualification branches. This
module does not download, run pip, import torch, or allocate an accelerator.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import re
from packaging.utils import canonicalize_name, parse_wheel_filename
from packaging.version import Version
from .wan_stage_readiness import _regular_open, _identity
import os

LOCKS={
    'cpu':('241189db98851b44b476d1c44827f8178c271b7e448eae445569327e6fbd74b0',72,'2.11.0+cpu','0.26.0+cpu'),
    'cu128':('f5654de287e912d7d11643bd87dc10666e66157cf6682f1d05ac3f329fa3b098',91,'2.11.0+cu128','0.26.0+cu128'),
}
LINE=re.compile(r'([a-z0-9][a-z0-9-]*)==([A-Za-z0-9.+!_-]+) --hash=sha256:([a-f0-9]{64})\Z')


def parse_lock(raw):
    rows={}
    for line in raw.decode('ascii').splitlines():
        match=LINE.fullmatch(line)
        if match is None: raise ValueError('WAN_LOCK_INVALID_LINE')
        name,version,digest=match.groups()
        if name in rows or canonicalize_name(name)!=name: raise ValueError('WAN_LOCK_DUPLICATE_OR_NAME')
        rows[name]={'version':str(Version(version)),'sha256':digest}
    if not rows: raise ValueError('WAN_LOCK_EMPTY')
    return rows


def load_lock(path,profile):
    if profile not in LOCKS: raise ValueError('WAN_LOCK_PROFILE')
    digest,count,torch,vision=LOCKS[profile]
    p,f=_regular_open(path)
    with f:
        before=os.fstat(f.fileno());raw=f.read(128*1024+1)
        if len(raw)>128*1024 or len(raw)!=before.st_size or hashlib.sha256(raw).hexdigest()!=digest or _identity(before)!=_identity(os.fstat(f.fileno())) or _identity(before)!=_identity(p.lstat()):
            raise ValueError('WAN_LOCK_DIGEST')
    rows=parse_lock(raw)
    if len(rows)!=count or rows.get('torch',{}).get('version')!=torch or rows.get('torchvision',{}).get('version')!=vision:
        raise ValueError('WAN_LOCK_PROFILE_MISMATCH')
    return rows


def inventory(rows,roots):
    """Only exact version+digest can be reused; no substitution across ABI or CUDA variants."""
    found={}; wrong=[]; corrupt=[]; roots=[Path(p).absolute() for p in roots]
    for root in roots:
        if not root.is_dir() or any(q.is_symlink() for q in (root,*root.parents)) or '..' in root.parts:
            raise ValueError('WAN_WHEEL_ROOT')
        for path in sorted(root.glob('*.whl')):
            name,version,_,_=parse_wheel_filename(path.name)
            if name not in rows or str(version)!=rows[name]['version']:
                wrong.append(path.name);continue
            p,f=_regular_open(path)
            with f:
                before=os.fstat(f.fileno());sha=hashlib.file_digest(f,'sha256').hexdigest()
                if _identity(before)!=_identity(os.fstat(f.fileno())) or _identity(before)!=_identity(p.lstat()):
                    raise ValueError('WAN_WHEEL_CHANGED')
            if sha!=rows[name]['sha256']:
                corrupt.append(path.name);continue
            item={'filename':path.name,'bytes':before.st_size,'sha256':sha}
            if name in found and found[name]!=item: raise ValueError('WAN_WHEEL_AMBIGUOUS')
            found[name]=item
    missing=sorted(set(rows)-set(found))
    return {'scope':'OFFLINE_WHEEL_BYTES_ONLY','required':len(rows),'verified':len(found),
            'verified_bytes':sum(r['bytes'] for r in found.values()),'found':found,
            'missing':missing,'wrong_variant_or_unneeded':sorted(set(wrong)),
            'same_version_digest_mismatch':sorted(set(corrupt)),
            'complete':not missing and not corrupt,'runtime_installed':False,'cuda_operators_verified':False,
            'dispatch_allowed':False,'inference_performed':False}


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--profile',choices=tuple(LOCKS),required=True)
    p.add_argument('--lock',type=Path,required=True)
    p.add_argument('--wheel-dir',type=Path,action='append',required=True)
    a=p.parse_args(argv);report=inventory(load_lock(a.lock,a.profile),a.wheel_dir)
    print(json.dumps(report,indent=2));return 0 if report['complete'] else 2


if __name__=='__main__':raise SystemExit(main())
