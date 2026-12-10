"""Local segmented resource format. V1 manifests stay unchanged. No provider or dispatch API.
Trusted local directory, one cooperative writer per destination. Root digest must come
from an independently retained receipt, not from the untrusted source itself.
"""
import fcntl, hashlib, json, os, shutil, tempfile
from pathlib import Path
# Support the Studio package and the original standalone qualification scripts.
if __package__:
    from .gitlab_transport import (canonical, digest, parse_manifest, HEX, MAX_CHUNK,
                                   IntegrityError, atomic_write, read_bounded)
else:
    from gitlab_transport import (canonical, digest, parse_manifest, HEX, MAX_CHUNK,
                                  IntegrityError, atomic_write, read_bounded)

SEGMENT_BYTES = 64 * 1024**2
MAX_SEGMENTS = 128  # 8 GiB; separate from v1 part cap
MAX_ROOT_BYTES = 64 * 1024
MAX_MANIFEST_BYTES = 2 * 1024**2


def require(ok, code):
    if not ok: raise IntegrityError(code)


def sync_dir(path):
    fd=os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try: os.fsync(fd)
    finally: os.close(fd)


def parse_root(raw, expected):
    require(isinstance(raw,bytes) and len(raw)<=MAX_ROOT_BYTES,'ROOT_LIMIT')
    require(isinstance(expected,str) and HEX.fullmatch(expected) and digest(raw)==expected,'ROOT_DIGEST')
    def pairs(xs):
        d={}
        for k,v in xs:
            require(k not in d,'ROOT_DUPLICATE_KEY'); d[k]=v
        return d
    try: r=json.loads(raw,object_pairs_hook=pairs)
    except (ValueError,UnicodeError) as e: raise IntegrityError('ROOT_FORMAT') from e
    require(isinstance(r,dict) and set(r)=={'schema','size','sha256','segments'} and r['schema']=='eg-segmented-resource-v2','ROOT_SCHEMA')
    require(canonical(r)==raw,'ROOT_CANONICAL')
    require(type(r['size']) is int and 0<=r['size']<=SEGMENT_BYTES*MAX_SEGMENTS,'RESOURCE_LIMIT')
    require(isinstance(r['sha256'],str) and HEX.fullmatch(r['sha256']),'ROOT_SHA')
    s=r['segments']; require(isinstance(s,list) and len(s)<=MAX_SEGMENTS,'SEGMENT_LIMIT')
    total=0
    for i,x in enumerate(s):
        require(isinstance(x,dict) and set(x)=={'index','size','sha256','manifest_sha256'},'SEGMENT_SCHEMA')
        require(type(x['index']) is int and x['index']==i,'SEGMENT_ORDER')
        require(type(x['size']) is int and 0<x['size']<=SEGMENT_BYTES,'SEGMENT_SIZE')
        require(all(isinstance(x[k],str) and HEX.fullmatch(x[k]) for k in ('sha256','manifest_sha256')),'SEGMENT_SHA')
        total+=x['size']
    require(total==r['size'],'ROOT_SIZE')
    return r


def _paths(cas, manifest_id):
    require(isinstance(manifest_id,str) and HEX.fullmatch(manifest_id),'SEGMENT_ID')
    p=Path(cas)/manifest_id
    return p.with_suffix('.json'),p.with_suffix('.bin')


def _manifest(cas, seg):
    mp,bp=_paths(cas,seg['manifest_sha256'])
    try: raw=read_bounded(mp,MAX_MANIFEST_BYTES)
    except OSError as e: raise IntegrityError('SEGMENT_MANIFEST_MISSING') from e
    require(len(raw)<=MAX_MANIFEST_BYTES,'SEGMENT_MANIFEST_LIMIT')
    m=parse_manifest(raw,seg['manifest_sha256'])
    require((m['size'],m['sha256'])==(seg['size'],seg['sha256']),'SEGMENT_IDENTITY')
    return m,bp


def _verify_stream(src,m,dst=None,whole=None):
    h=hashlib.sha256(); n=0
    for p in m['parts']:
        b=src.read(p['size']); require(len(b)==p['size'] and digest(b)==p['sha256'],'CHUNK_DIGEST')
        h.update(b); n+=len(b)
        if whole is not None: whole.update(b)
        if dst is not None: dst.write(b)
    require(n==m['size'] and h.hexdigest()==m['sha256'],'SEGMENT_DIGEST')
    return n


def build_stream(source,cas,expected_size,expected_sha256=None):
    """Stream exact declared bytes; only publish root after all segments verified.
    Raw segment CAS deduplicates whole segments; v1 manifests give chunk integrity.
    Input is a local file-like object, not a network fetcher.
    """
    require(type(expected_size) is int and 0<=expected_size<=SEGMENT_BYTES*MAX_SEGMENTS,'RESOURCE_LIMIT')
    require(expected_sha256 is None or isinstance(expected_sha256,str) and HEX.fullmatch(expected_sha256),'ROOT_SHA')
    cas=Path(cas); cas.mkdir(parents=True,exist_ok=True)
    require(shutil.disk_usage(cas).free>=expected_size+MAX_MANIFEST_BYTES*MAX_SEGMENTS,'DISK_BUDGET')
    root_hash=hashlib.sha256(); segs=[]; total=0; reused=0
    while total<expected_size:
        n=min(SEGMENT_BYTES,expected_size-total); left=n; parts=[]; h=hashlib.sha256()
        fd,tmp=tempfile.mkstemp(prefix='.segment-',dir=cas)
        try:
            with os.fdopen(fd,'wb') as f:
                while left:
                    b=source.read(min(MAX_CHUNK,left)); require(isinstance(b,bytes) and 0<len(b)<=min(MAX_CHUNK,left),'SOURCE_LENGTH')
                    parts.append({'index':len(parts),'size':len(b),'sha256':digest(b)})
                    require(len(parts)<=16384,'PART_COUNT'); f.write(b); h.update(b); root_hash.update(b); left-=len(b)
                f.flush(); os.fsync(f.fileno())
            m={'schema':'eg-resource-v1','size':n,'sha256':h.hexdigest(),'parts':parts}; raw=canonical(m); key=digest(raw); parse_manifest(raw,key)
            mp,bp=_paths(cas,key); valid=False
            if bp.is_file():
                try:
                    with bp.open('rb') as f: _verify_stream(f,m); require(not f.read(1),'SEGMENT_TRAILING')
                    valid=True
                except (IntegrityError,OSError): pass
            if valid: reused+=1
            else: os.replace(tmp,bp); sync_dir(cas)
            atomic_write(mp,raw); sync_dir(cas)
            segs.append({'index':len(segs),'size':n,'sha256':m['sha256'],'manifest_sha256':key}); total+=n
        finally:
            if os.path.exists(tmp): os.unlink(tmp)
    require(not source.read(1),'SOURCE_TRAILING')
    sha=root_hash.hexdigest(); require(expected_sha256 is None or sha==expected_sha256,'FULL_DIGEST')
    raw=canonical({'schema':'eg-segmented-resource-v2','size':total,'sha256':sha,'segments':segs}); key=digest(raw);parse_root(raw,key)
    atomic_write(cas/(key+'.root.json'),raw);sync_dir(cas)
    return raw,key,{'bytes':total,'segments':len(segs),'reused_segments':reused,'sha256':sha}


def restore(raw,expected,cas,output,after_segment=None):
    """Revalidate existing partial bytes on restart, then append remaining segments.
    Same destination lock is cooperative, not an administrative security boundary.
    Existing published file stays intact until exact full SHA-256 succeeds.
    """
    root=parse_root(raw,expected); output=Path(output); output.parent.mkdir(parents=True,exist_ok=True)
    partial=output.with_name(output.name+'.'+expected+'.partial'); lock=output.with_name(output.name+'.lock')
    with lock.open('a+b') as l:
        fcntl.flock(l,fcntl.LOCK_EX|fcntl.LOCK_NB)
        require(shutil.disk_usage(output.parent).free>=max(0,root['size']-(partial.stat().st_size if partial.exists() else 0)),'DISK_BUDGET')
        # Never trust a progress counter: only a complete verified prefix can be reused.
        whole=hashlib.sha256(); offset=0; reused=0; copied=0
        with partial.open('a+b') as dest:
            dest.seek(0,os.SEEK_END); existing=dest.tell()
            for seg in root['segments']:
                m,bp=_manifest(cas,seg)
                if existing>=offset+m['size']:
                    dest.seek(offset); trial=whole.copy()
                    try: _verify_stream(dest,m,whole=trial)
                    except IntegrityError: existing=offset; dest.truncate(offset)
                    else: whole=trial;offset+=m['size'];reused+=1;continue
                # Discard incomplete tail; validate each source chunk before writing.
                dest.truncate(offset);dest.seek(offset);trial=whole.copy()
                try:
                    with bp.open('rb') as src: _verify_stream(src,m,dst=dest,whole=trial);require(not src.read(1),'SEGMENT_TRAILING')
                except OSError as e: raise IntegrityError('SEGMENT_MISSING') from e
                whole=trial;offset+=m['size'];copied+=1;dest.flush();os.fsync(dest.fileno());sync_dir(output.parent)
                if after_segment is not None: after_segment(offset)
            dest.truncate(offset);dest.flush();os.fsync(dest.fileno())
            require(offset==root['size'] and whole.hexdigest()==root['sha256'],'FULL_DIGEST')
        os.replace(partial,output);sync_dir(output.parent)
    return {'size':offset,'sha256':whole.hexdigest(),'reused_segments':reused,'copied_segments':copied}
