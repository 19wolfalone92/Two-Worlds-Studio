#!/usr/bin/env python3
"""Offline Linux x86_64 installation of the pinned Studio CPU companion.

This installer never downloads, executes inference, accepts a compute lease,
assembles multi-GB weights, or updates a previous installation. The existing
model_acquisition receiver is the model staging path on a suitable host.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import zipfile

CHUNK=1024**2
HEX=re.compile(r'[a-f0-9]{64}\Z')
PARTS=tuple(f'TWS_RELEASE_FIRST_OFFLINE_RUNTIME.zip.part{i:02d}' for i in range(1,6))
ORIGINALS=(
    'cpython-3.12.16+20261208-x86_64-unknown-linux-gnu-install_only_stripped.tar.gz',
    'cpu-wheelhouse.zip', 'ComfyUI-66c6fd4c0416e0db7b2d86df626ee7fb5b6b0d68.zip',
    'STUDIO_V86_FLUX_CP312_EXACT_DELTA.zip')
COMPANION_SHA='f690e58f3fe1c465f0505ac1104ac6fadf1714293842655e33ecc8435bf557a5'
COMPANION_BYTES=285505159


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(CHUNK),b''): h.update(b)
    return h.hexdigest()


def regular(path):
    p=Path(path).absolute()
    if '..' in p.parts or any(q.is_symlink() for q in (p,*p.parents)) or not p.is_file():
        raise ValueError('INSTALL_REGULAR_FILE_REQUIRED: '+p.name)
    return p


def verify(path,pin):
    p=regular(path)
    if type(pin.get('bytes')) is not int or pin['bytes']<=0 or type(pin.get('sha256')) is not str or not HEX.fullmatch(pin['sha256']):
        raise ValueError('INSTALL_INVALID_PIN')
    if p.stat().st_size!=pin['bytes'] or digest(p)!=pin['sha256']:
        raise ValueError('INSTALL_DIGEST_MISMATCH: '+p.name)
    return p


def _pairs(pairs):
    out={}
    for k,v in pairs:
        if k in out: raise ValueError('INSTALL_DUPLICATE_JSON')
        out[k]=v
    return out


def load_json(path):
    p=regular(path)
    if p.stat().st_size>1024**2: raise ValueError('INSTALL_MANIFEST_SIZE')
    return json.loads(p.read_bytes(),object_pairs_hook=_pairs)


def join_parts(part_dir,rows,expected,dest):
    """Verify every original range and whole digest; only a new temporary file."""
    if len(rows)!=len({r['name'] for r in rows}) or not rows: raise ValueError('INSTALL_PART_LIST')
    total=0; whole=hashlib.sha256(); dest=Path(dest)
    try:
        with dest.open('xb') as out:
            for row in rows:
                name=row['name']
                if type(name) is not str or Path(name).name!=name or name in ('.','..'): raise ValueError('INSTALL_PART_NAME')
                p=regular(Path(part_dir)/name); part=hashlib.sha256(); count=0
                with p.open('rb') as src:
                    for block in iter(lambda:src.read(CHUNK),b''):
                        count+=len(block); total+=len(block)
                        if count>row['bytes'] or total>expected['bytes']: raise ValueError('INSTALL_PART_LENGTH')
                        part.update(block); whole.update(block); out.write(block)
                if count!=row['bytes'] or part.hexdigest()!=row['sha256']: raise ValueError('INSTALL_PART_DIGEST: '+name)
            if total!=expected['bytes'] or whole.hexdigest()!=expected['sha256']: raise ValueError('INSTALL_COMPANION_DIGEST')
            out.flush(); os.fsync(out.fileno())
    except BaseException:
        # Do not delete a caller's pre-existing file on open('xb') failure.
        if 'out' in locals(): dest.unlink(missing_ok=True)
        raise
    return {'parts':len(rows),'bytes':total,'sha256':whole.hexdigest()}


def safe_zip_extract(archive,dest,*,expected=None,max_bytes=2*1024**3):
    """No links, absolute paths, duplicate names or unbounded expansion."""
    dest=Path(dest);dest.mkdir(mode=0o700,parents=True,exist_ok=False)
    with zipfile.ZipFile(archive) as z:
        infos=z.infolist();names=[i.filename for i in infos]
        if len(infos)>100000 or len(names)!=len(set(names)) or sum(i.file_size for i in infos)>max_bytes:
            raise ValueError('INSTALL_ZIP_LIMIT')
        if expected is not None and set(names)!=set(expected):raise ValueError('INSTALL_ZIP_MEMBERS')
        for i in infos:
            n=i.filename; parts=n.rstrip('/').split('/'); mode=i.external_attr>>16
            if not n or '\\' in n or '\0' in n or any(x in ('','.','..') for x in parts) or any(':' in x for x in parts) or stat.S_ISLNK(mode) or (stat.S_IFMT(mode) not in (0,stat.S_IFREG,stat.S_IFDIR)):
                raise ValueError('INSTALL_ZIP_UNSAFE_MEMBER')
            if expected is not None and (i.is_dir() or i.file_size!=expected[n]['bytes']):raise ValueError('INSTALL_ZIP_MEMBER_SIZE')
            p=dest.joinpath(*parts)
            if i.is_dir(): p.mkdir(mode=0o700,parents=True,exist_ok=True); continue
            p.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
            with z.open(i) as src,p.open('xb') as out: shutil.copyfileobj(src,out,CHUNK)
            if expected is not None: verify(p,expected[n])
    return len(infos)


def run(cmd,root):
    env=os.environ.copy()
    for k in ('PYTHONPATH','PYTHONHOME','VIRTUAL_ENV','PIP_INDEX_URL','PIP_EXTRA_INDEX_URL','PIP_FIND_LINKS'):
        env.pop(k,None)
    env.update(PIP_CONFIG_FILE=os.devnull,PIP_NO_INDEX='1',PIP_DISABLE_PIP_VERSION_CHECK='1',PYTHONNOUSERSITE='1')
    p=subprocess.run([str(x) for x in cmd],cwd=root,env=env,capture_output=True,text=True,timeout=240)
    if p.returncode: raise RuntimeError(f'INSTALL_SUBPROCESS_FAILED {Path(cmd[0]).name} exit={p.returncode}: '+p.stderr[-1200:])
    return p.stdout


def install(bundle,part_dir,destination,manifest_sha):
    if platform.system()!='Linux' or platform.machine() not in ('x86_64','AMD64'):
        raise RuntimeError('INSTALL_ONLY_LINUX_X86_64_QUALIFIED')
    bundle=Path(bundle).absolute();destination=Path(destination).absolute()
    if '..' in destination.parts or any(p.is_symlink() for p in (destination,*destination.parents)) or not destination.parent.is_dir() or destination.parent.stat().st_mode&0o077 or os.path.lexists(destination):
        raise ValueError('INSTALL_NEW_PRIVATE_DESTINATION_REQUIRED')
    manifest_path=regular(bundle/'install-manifest.json')
    if type(manifest_sha) is not str or not HEX.fullmatch(manifest_sha) or digest(manifest_path)!=manifest_sha:raise ValueError('INSTALL_MANIFEST_DIGEST')
    m=load_json(manifest_path)
    if m.get('schema')!='tws-release-cpu-install/v1':raise ValueError('INSTALL_MANIFEST_SCHEMA')
    receipt=load_json(verify(bundle/'runtime/companion-receipt.json',m['companion_receipt']))
    if receipt['bytes']!=COMPANION_BYTES or receipt['sha256']!=COMPANION_SHA or tuple(x['name'] for x in receipt['parts'])!=PARTS or set(receipt['originals'])!=set(ORIGINALS):raise ValueError('INSTALL_COMPANION_PINS')
    wheel_name=m['wheel']['name']
    if not re.fullmatch(r'two_worlds_studio-[0-9.]+-py3-none-any\.whl',wheel_name):raise ValueError('INSTALL_WHEEL_NAME')
    wheel=verify(bundle/'runtime'/wheel_name,m['wheel'])
    if shutil.disk_usage(destination.parent).free<3*1024**3:raise ValueError('INSTALL_INSUFFICIENT_DISK')
    # Install into an exclusive new directory. No READY marker before all checks;
    # on failure remove only this invocation's new directory, never user data.
    destination.mkdir(mode=0o700,exist_ok=False)
    complete=False
    try:
        with tempfile.TemporaryDirectory(prefix='.install-',dir=destination) as tmp:
            tmp=Path(tmp); archive=tmp/'companion.zip'
            assembly=join_parts(part_dir,receipt['parts'],receipt,archive)
            # The original whole-archive pin also covers its two bounded
            # metadata members. Reconcile its internal manifest independently.
            expected=dict(receipt['originals'])
            with zipfile.ZipFile(archive) as z:
                for name in ('README.txt','MANIFEST.json'):
                    info=z.getinfo(name)
                    if not 0<info.file_size<=4096:raise ValueError('INSTALL_COMPANION_METADATA_SIZE')
                    raw=z.read(info)
                    if name=='MANIFEST.json' and json.loads(raw,object_pairs_hook=_pairs)!=receipt['originals']:
                        raise ValueError('INSTALL_INTERNAL_MANIFEST_MISMATCH')
                    expected[name]={'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest()}
            orig=tmp/'originals'; members=safe_zip_extract(archive,orig,expected=expected,max_bytes=512*1024**2);archive.unlink()
            with tarfile.open(orig/ORIGINALS[0],'r:gz') as t:
                # The exact pinned CPython archive has internal relative symlinks.
                if any(not (x.name=='python' or x.name.startswith('python/')) for x in t):raise ValueError('INSTALL_PYTHON_ARCHIVE_ROOT')
                t.extractall(destination,filter='data')
            py=destination/'python/bin/python3.12'
            version=run([py,'-I','-c','import sys; print(sys.version.split()[0])'],destination).strip()
            if version!='3.12.16':raise ValueError('INSTALL_PYTHON_VERSION')
            wh=tmp/'wheelhouse';wheelhouse_count=safe_zip_extract(orig/ORIGINALS[1],wh,max_bytes=512*1024**2)
            # This exact lock was previously verified with the 14-wheel CPU receipt.
            lock=regular(wh/'requirements-hashed.txt')
            run([py,'-I','-m','pip','--isolated','install','--no-index','--no-cache-dir','--only-binary=:all:','--require-hashes','--find-links',wh/'wheels','-r',lock],destination)
            run([py,'-I','-m','pip','--isolated','install','--no-index','--no-deps','--no-cache-dir',wheel],destination)
            pip_check=run([py,'-I','-m','pip','check'],destination).strip()
            doctor=json.loads(run([py,'-I','-m','studio.cli','doctor'],destination))
            tk=run([py,'-I','-c','import tkinter; print(tkinter.TkVersion)'],destination).strip()
            # Preserve exact upstream ComfyUI source and FLUX import delta; do
            # not run upstream installers or pretend CUDA closure is qualified.
            resources=destination/'resources';resources.mkdir(mode=0o700)
            for n in ORIGINALS[2:]:
                shutil.move(orig/n,resources/n);verify(resources/n,receipt['originals'][n])
            # The launch path uses the absolute installed interpreter, no shell.
            result={'status':'LOCAL_CPU_INSTALL_PASS_GPU_RELEASE_HOLD','source_commit':m['source_commit'],'source_tree':m['source_tree'],'wheel_sha256':m['wheel']['sha256'],'companion':assembly,'original_members':members,'wheelhouse_members':wheelhouse_count,'python':version,'tk':tk,'pip_check':pip_check,'doctor':doctor,'comfy_source':'PRESERVED_NOT_GPU_QUALIFIED','flux_delta':'PRESERVED_NOT_COMPLETE_FLUX_RUNTIME','model_weights_installed':False,'compute_lease':'NOT_ISSUED','dispatch_allowed':False,'release_approved':False,'gui_launch':[str(py),'-m','studio.release_gui']}
        p=destination/'INSTALL_RECEIPT.json'
        with p.open('x') as out:json.dump(result,out,indent=2);out.write('\n');out.flush();os.fsync(out.fileno())
        complete=True;return result
    finally:
        if not complete: shutil.rmtree(destination)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--bundle',type=Path,required=True);p.add_argument('--parts',type=Path,required=True);p.add_argument('--destination',type=Path,required=True);p.add_argument('--manifest-sha256',required=True)
    a=p.parse_args(argv);print(json.dumps(install(a.bundle,a.parts,a.destination,a.manifest_sha256),indent=2));return 0

if __name__=='__main__':raise SystemExit(main())
