"""Lossless byte-preserving transport; no publication and no external network.

Each chunk independently hashed, compressed and restored; interruption can
reuse a fully verified chunk. The expected manifest digest must be obtained
from trusted evidence, separately from the transfer. No modification of V8.16.
"""
from __future__ import annotations
import gzip, hashlib, json, os, re, shutil, tempfile, time
from pathlib import Path
from .v818_engine import GIB, GuardError, atomic_new, canonical, digest, file_sha, valid_sha, exact_int, private_file

MAX_TOTAL=6*GIB
MAX_CHUNK=32*1024**2


def pack(source:Path,root:Path,*,chunk_size:int=8*1024**2,level:int=3,codec:str='gzip',max_total:int=MAX_TOTAL)->dict:
    source=Path(source);root=Path(root)
    if not exact_int(chunk_size,1024,MAX_CHUNK) or not exact_int(level,0,9) or codec not in ('gzip','raw') or not exact_int(max_total,1,MAX_TOTAL):raise GuardError('PACK_CONFIG')
    if source.is_symlink() or not source.is_file() or source.stat().st_size>max_total:raise GuardError('SOURCE_INVALID_OR_TOO_LARGE')
    if root.is_symlink() or not root.is_dir():raise GuardError('PACK_ROOT')
    total=0;rows=[];h=hashlib.sha256();stored=0;reused=0;start=time.monotonic()
    with source.open('rb') as f:
        while raw:=f.read(chunk_size):
            total+=len(raw)
            if total>max_total:raise GuardError('SOURCE_SIZE_LIMIT')
            h.update(raw);raw_sha=hashlib.sha256(raw).hexdigest()
            payload=gzip.compress(raw,compresslevel=level,mtime=0) if codec=='gzip' else raw
            if stored+len(payload)>max_total:raise GuardError('STORED_SIZE_LIMIT')
            packed_sha=hashlib.sha256(payload).hexdigest()
            name=packed_sha+'.chunk';target=root/name
            if target.exists() or target.is_symlink():
                p=private_file(root,name,MAX_CHUNK+1024**2)
                if p.stat().st_size!=len(payload) or file_sha(p)!=packed_sha:raise GuardError('EXISTING_CHUNK_CORRUPT')
                reused+=1
            else:
                if shutil.disk_usage(root).free<len(payload)+1024**2:raise GuardError('DISK_LIMIT')
                atomic_new(target,payload)
            stored+=len(payload)
            rows.append({'file':name,'raw_sha256':raw_sha,'raw_bytes':len(raw),'stored_sha256':packed_sha,'stored_bytes':len(payload)})
    manifest={'schema':1,'codec':codec,'source_sha256':h.hexdigest(),'source_bytes':total,'chunk_size':chunk_size,'chunks':rows}
    return {'manifest':manifest,'manifest_sha256':digest(manifest),'stored_bytes':stored,'reused_chunks':reused,'seconds':time.monotonic()-start}


def restore(root:Path,manifest:dict,expected_digest:str,destination:Path,*,max_total:int=MAX_TOTAL)->dict:
    root=Path(root);destination=Path(destination)
    if not exact_int(max_total,1,MAX_TOTAL) or not valid_sha(expected_digest) or digest(manifest)!=expected_digest:raise GuardError('MANIFEST_DIGEST')
    if type(manifest) is not dict or set(manifest)!={'schema','codec','source_sha256','source_bytes','chunk_size','chunks'} or manifest['schema']!=1 or manifest['codec'] not in ('gzip','raw') or not valid_sha(manifest['source_sha256']) or not exact_int(manifest['source_bytes'],0,max_total) or not exact_int(manifest['chunk_size'],1024,MAX_CHUNK) or type(manifest['chunks']) is not list:raise GuardError('MANIFEST_SCHEMA')
    count=(manifest['source_bytes']+manifest['chunk_size']-1)//manifest['chunk_size']
    if len(manifest['chunks'])!=count:raise GuardError('CHUNK_COUNT')
    if destination.exists() or destination.is_symlink():raise GuardError('DESTINATION_EXISTS')
    if shutil.disk_usage(destination.parent).free<manifest['source_bytes']+1024**2:raise GuardError('RESTORE_DISK_LIMIT')
    fd,tmp=tempfile.mkstemp(prefix='.v818-restore-',dir=destination.parent);h=hashlib.sha256();total=0;stored=0;start=time.monotonic()
    try:
        with os.fdopen(fd,'wb') as out:
            for i,row in enumerate(manifest['chunks']):
                if type(row) is not dict or set(row)!={'file','raw_sha256','raw_bytes','stored_sha256','stored_bytes'} or not valid_sha(row['raw_sha256']) or not valid_sha(row['stored_sha256']) or row['file']!=row['stored_sha256']+'.chunk' or not exact_int(row['stored_bytes'],1,MAX_CHUNK+1024**2):raise GuardError('CHUNK_SCHEMA')
                stored+=row['stored_bytes']
                if stored>max_total:raise GuardError('STORED_SIZE_LIMIT')
                expected_len=min(manifest['chunk_size'],manifest['source_bytes']-total)
                if type(row['raw_bytes']) is not int or row['raw_bytes']!=expected_len:raise GuardError('RAW_SIZE')
                p=private_file(root,row['file'],MAX_CHUNK+1024**2)
                if p.stat().st_size!=row['stored_bytes'] or file_sha(p)!=row['stored_sha256']:raise GuardError('STORED_CHUNK_DIGEST')
                try:
                    with (gzip.open(p,'rb') if manifest['codec']=='gzip' else p.open('rb')) as f:
                        raw=f.read(expected_len+1)
                except (OSError,EOFError) as e:raise GuardError('DECOMPRESSION_FAILED') from e
                if len(raw)!=expected_len or hashlib.sha256(raw).hexdigest()!=row['raw_sha256']:raise GuardError('RAW_CHUNK_DIGEST')
                total+=len(raw);h.update(raw);out.write(raw)
            if total!=manifest['source_bytes'] or h.hexdigest()!=manifest['source_sha256']:raise GuardError('SOURCE_DIGEST')
            out.flush();os.fsync(out.fileno())
        os.link(tmp,destination)
    finally:Path(tmp).unlink(missing_ok=True)
    return {'sha256':h.hexdigest(),'bytes':total,'seconds':time.monotonic()-start,'exact_bytes_match':True}
