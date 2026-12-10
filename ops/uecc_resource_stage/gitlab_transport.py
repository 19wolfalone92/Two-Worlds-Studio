"""Local, bounded synthetic/resource integrity adapter. No network or execution API."""
import base64, hashlib, json, os, re, tempfile
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

MAX_CHUNK=65536
MAX_PARTS=16384
MAX_WORKERS=4
HEX=re.compile(r'[0-9a-f]{64}\Z')
class IntegrityError(ValueError): pass

def digest(b): return hashlib.sha256(b).hexdigest()
def git_blob(b): return hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()
def canonical(x): return json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=True).encode('ascii')
def encode(b): return base64.b64encode(b)
def decode(b):
    try:
        raw=base64.b64decode(b,validate=True)
        if encode(raw)!=b: raise ValueError('noncanonical padding or bits')
        return raw
    except (ValueError,TypeError) as e: raise IntegrityError('INVALID_BASE64') from e

def parse_manifest(raw, expected):
    if not isinstance(expected,str) or not HEX.fullmatch(expected) or digest(raw)!=expected: raise IntegrityError('MANIFEST_DIGEST')
    def pairs(p):
        d={}
        for k,v in p:
            if k in d: raise IntegrityError('DUPLICATE_KEY')
            d[k]=v
        return d
    try: m=json.loads(raw,object_pairs_hook=pairs)
    except (ValueError,UnicodeError) as e: raise IntegrityError('MANIFEST_FORMAT') from e
    if not isinstance(m,dict) or set(m)!={'schema','size','sha256','parts'} or m['schema']!='eg-resource-v1': raise IntegrityError('MANIFEST_SCHEMA')
    if canonical(m)!=raw: raise IntegrityError('MANIFEST_CANONICAL')
    if type(m['size']) is not int or m['size']<0 or not isinstance(m['sha256'],str) or not HEX.fullmatch(m['sha256']): raise IntegrityError('MANIFEST_SCHEMA')
    if not isinstance(m['parts'],list) or len(m['parts'])>MAX_PARTS: raise IntegrityError('PART_COUNT')
    total=0
    for i,p in enumerate(m['parts']):
        if not isinstance(p,dict) or set(p)!={'index','size','sha256'}: raise IntegrityError('PART_SCHEMA')
        if type(p['index']) is not int or p['index']!=i: raise IntegrityError('PART_ORDER')
        if type(p['size']) is not int or not 1<=p['size']<=MAX_CHUNK or not isinstance(p['sha256'],str) or not HEX.fullmatch(p['sha256']): raise IntegrityError('PART_SCHEMA')
        total+=p['size']
    if total!=m['size']: raise IntegrityError('TOTAL_SIZE')
    return m

def build(source, chunk=MAX_CHUNK):
    if type(chunk) is not int or not 1<=chunk<=MAX_CHUNK: raise IntegrityError('CHUNK_LIMIT')
    parts=[]; h=hashlib.sha256(); size=0; payloads={}
    # Prototype: bounded at 16 MiB aggregate in-memory staging. Large resources require streaming storage adapter.
    with open(source,'rb') as f:
        while b:=f.read(chunk):
            size+=len(b)
            if size>16*1024*1024 or len(parts)>=MAX_PARTS: raise IntegrityError('STAGING_LIMIT')
            key=digest(b); h.update(b); parts.append({'index':len(parts),'size':len(b),'sha256':key});payloads.setdefault(key,encode(b))
    raw=canonical({'schema':'eg-resource-v1','size':size,'sha256':h.hexdigest(),'parts':parts})
    return raw,digest(raw),payloads

def atomic_write(path,b):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(dir=path.parent,prefix='.partial-')
    try:
        with os.fdopen(fd,'wb') as f: f.write(b); f.flush(); os.fsync(f.fileno())
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)

def read_bounded(path, limit):
    """Never allocate a corrupt oversized local cache entry."""
    with open(path,'rb') as f:
        return f.read(limit+1)

def check_part(p,b64):
    if len(b64)!=4*((p['size']+2)//3): raise IntegrityError('ENCODED_SIZE')
    raw=decode(b64)
    if len(raw)!=p['size'] or digest(raw)!=p['sha256']: raise IntegrityError('PART_DIGEST')
    return raw

def restore(manifest,expected,fetch,cache,output,workers=2):
    """Fetch only missing/corrupt parts, revalidate cache, atomic verified output. fetch is supplied by caller; no network logic."""
    if type(workers) is not int or not 1<=workers<=MAX_WORKERS: raise IntegrityError('WORKER_LIMIT')
    m=parse_manifest(manifest,expected); cache=Path(cache); cache.mkdir(parents=True,exist_ok=True)
    unique={}
    for p in m['parts']:
        old=unique.setdefault(p['sha256'],p)
        if old['size']!=p['size']: raise IntegrityError('INCONSISTENT_PART')
    def obtain(p):
        path=cache/p['sha256']
        if path.is_file():
            b=read_bounded(path,p['size'])
            if len(b)==p['size'] and digest(b)==p['sha256']: return 'cache'
        try: encoded=fetch(p['sha256'])
        except KeyError as e: raise IntegrityError('MISSING_PART') from e
        raw=check_part(p,encoded);atomic_write(path,raw);return 'fetch'
    with ThreadPoolExecutor(max_workers=workers) as pool: stats=list(pool.map(obtain,unique.values()))
    output=Path(output); output.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(dir=output.parent,prefix='.restore-'); h=hashlib.sha256(); n=0
    try:
        with os.fdopen(fd,'wb') as f:
            for p in m['parts']:
                b=read_bounded(cache/p['sha256'],p['size'])
                if len(b)!=p['size'] or digest(b)!=p['sha256']: raise IntegrityError('CACHE_CHANGED')
                f.write(b);h.update(b);n+=len(b)
            if n!=m['size'] or h.hexdigest()!=m['sha256']: raise IntegrityError('FULL_DIGEST')
            f.flush();os.fsync(f.fileno())
        os.replace(tmp,output)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)
    return {'size':n,'sha256':h.hexdigest(),'unique_parts':len(unique),'fetched':stats.count('fetch'),'cached':stats.count('cache')}

def connector_file_decode(response, expected_part):
    """Strict adapter for existing GitLab get_repository_file result, ASCII envelope only."""
    if response.get('encoding')!='base64': raise IntegrityError('API_ENCODING')
    try: envelope=decode(response['content'].encode('ascii'))
    except (UnicodeError,AttributeError,KeyError) as e: raise IntegrityError('API_ENCODING') from e
    if response.get('size')!=len(envelope) or response.get('content_sha256')!=digest(envelope) or response.get('blob_id')!=git_blob(envelope): raise IntegrityError('API_METADATA')
    return check_part(expected_part,envelope)


def build_to_cas(source, spool, chunk=MAX_CHUNK, max_bytes=16*1024*1024):
    """Stream resource into disk-backed ASCII CAS. Local prototype cap is explicit, never raises a remote quota."""
    if type(chunk) is not int or not 1<=chunk<=MAX_CHUNK: raise IntegrityError('CHUNK_LIMIT')
    if type(max_bytes) is not int or not 0<=max_bytes<=MAX_CHUNK*MAX_PARTS: raise IntegrityError('STAGING_LIMIT')
    spool=Path(spool);spool.mkdir(parents=True,exist_ok=True)
    parts=[];h=hashlib.sha256();size=0;written=0;reused=0
    with open(source,'rb') as f:
        while b:=f.read(chunk):
            size+=len(b)
            if size>max_bytes or len(parts)>=MAX_PARTS: raise IntegrityError('STAGING_LIMIT')
            key=digest(b);h.update(b);part={'index':len(parts),'size':len(b),'sha256':key};parts.append(part)
            dest=spool/(key+'.b64');valid=False
            if dest.is_file() and dest.stat().st_size==4*((len(b)+2)//3):
                try: valid=check_part(part,read_bounded(dest,4*((len(b)+2)//3)))==b
                except IntegrityError: pass
            if valid: reused+=1
            else: atomic_write(dest,encode(b));written+=1
    raw=canonical({'schema':'eg-resource-v1','size':size,'sha256':h.hexdigest(),'parts':parts})
    return raw,digest(raw),{'written':written,'reused':reused,'size':size}
