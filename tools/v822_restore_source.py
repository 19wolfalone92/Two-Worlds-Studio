"""Read-only incremental reconstruction of an authorized Git tree.

Only plain regular blob modes supported (the pinned Studio tree is 100644).
Validate the entire recursive tree against a trusted root SHA before using it.
Do not treat this as recovery of commit history. No remote mutations or jobs.
Network option requires ordinary approved GitHub API access in the environment.
"""
from __future__ import annotations
import argparse,base64,hashlib,json,os,re,stat,subprocess,tempfile
from pathlib import Path,PurePosixPath
from urllib.request import Request,urlopen

REPO='19wolfalone92/Two-Worlds-Studio'
ROOT='db9fd612106fdfe5a7aa3d55e219e2b9fbf1a983'
SHA=re.compile(r'[0-9a-f]{40}\Z')
MAX_BLOB=16*1024**2

def obj_hash(kind,data):return hashlib.sha1(f'{kind} {len(data)}\0'.encode()+data).hexdigest()
def blob_sha(data):return obj_hash('blob',data)

def tree_hash(rows):
    ordered=sorted(rows,key=lambda x:(x['name']+('/' if x['type']=='tree' else '')).encode('utf-8'))
    data=b''.join((e['mode'].lstrip('0')+' '+e['name']+'\0').encode()+bytes.fromhex(e['sha']) for e in ordered)
    return obj_hash('tree',data)

def verify_tree(doc,expected):
    if not SHA.fullmatch(expected) or doc.get('sha')!=expected or doc.get('truncated') is not False or type(doc.get('tree')) is not list:
        raise ValueError('TREE_ROOT_OR_TRUNCATED')
    dirs={'':[]};tree_pins={'':expected};seen=set();blobs=[]
    for e in doc['tree']:
        path=e.get('path');sha=e.get('sha');mode=e.get('mode');kind=e.get('type')
        if not isinstance(path,str) or not path or '\\' in path or '\0' in path or not isinstance(sha,str) or not SHA.fullmatch(sha):raise ValueError('TREE_ENTRY')
        parts=path.split('/')
        if any(p in ('','.','..','.git') for p in parts) or path in seen:raise ValueError('UNSAFE_OR_DUPLICATE_PATH')
        seen.add(path);parent='/'.join(parts[:-1]);dirs.setdefault(parent,[]).append({'name':parts[-1],'type':kind,'mode':mode,'sha':sha})
        if kind=='tree' and mode=='040000':dirs.setdefault(path,[]);tree_pins[path]=sha
        elif kind=='blob' and mode in ('100644','100755') and type(e.get('size')) is int and 0<=e['size']<=MAX_BLOB:blobs.append({k:e[k] for k in ('path','sha','size','mode')})
        else:raise ValueError('UNSUPPORTED_MODE_OR_SIZE')
    if set(dirs)!=set(tree_pins):raise ValueError('MISSING_PARENT_TREE')
    for path,rows in dirs.items():
        if tree_hash(rows)!=tree_pins[path]:raise ValueError('TREE_DIGEST_MISMATCH:'+path)
    return sorted(blobs,key=lambda e:e['path'])

def read_blob(path,row):
    if path.is_symlink() or not path.is_file():return None
    st=path.stat()
    if st.st_size!=row['size'] or bool(st.st_mode & stat.S_IXUSR)!=(row['mode']=='100755'):return None
    data=path.read_bytes()
    return data if blob_sha(data)==row['sha'] else None

def safe_path(root,relative):
    root=root.absolute();p=root
    if root.is_symlink() or not root.is_dir():raise ValueError('UNSAFE_ROOT')
    for part in PurePosixPath(relative).parts:
        p=p/part
        if p.is_symlink():raise ValueError('SYMLINK_IN_PATH')
    return p

def api_json(path,maximum):
    token=os.environ.get('GITHUB_TOKEN');headers={'Accept':'application/vnd.github+json','User-Agent':'Studio-readonly-tree-recovery','X-GitHub-Api-Version':'2022-11-28'}
    if token:headers['Authorization']='Bearer '+token
    with urlopen(Request('https://api.github.com/repos/'+REPO+path,headers=headers),timeout=30) as r:
        data=r.read(maximum+1)
    if len(data)>maximum:raise ValueError('RESPONSE_TOO_LARGE')
    return json.loads(data)

def fetch_blob(row):
    a=api_json('/git/blobs/'+row['sha'],MAX_BLOB*2+4096)
    if a.get('sha')!=row['sha'] or a.get('encoding')!='base64' or a.get('size')!=row['size']:raise ValueError('BLOB_RESPONSE')
    return base64.b64decode(''.join(a['content'].split()),validate=True)

def atomic_new(path,data,mode):
    path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(prefix='.blob-',dir=path.parent)
    try:
        with os.fdopen(fd,'wb') as f:f.write(data);f.flush();os.fsync(f.fileno())
        os.chmod(tmp,0o700 if mode=='100755' else 0o600);os.link(tmp,path)
    finally:Path(tmp).unlink(missing_ok=True)

def recover(rows,root,*,sources=(),get_blob=None,limit=None):
    root.mkdir(mode=0o700,parents=True,exist_ok=True);results=[];fetched=0
    for row in rows:
        target=safe_path(root,row['path']);data=read_blob(target,row)
        if data is not None:status='REUSED_VERIFIED'
        elif target.exists():status='CONFLICT_NO_OVERWRITE'
        else:
            data=None
            for source in sources:
                data=read_blob(safe_path(source,row['path']),row)
                if data is not None:break
            if data is None and get_blob is not None and (limit is None or fetched<limit):
                try:data=get_blob(row);fetched+=1
                except Exception as exc:
                    results.append({**row,'status':'FETCH_STOPPED','error_type':type(exc).__name__});break
            if data is None:status='MISSING'
            elif len(data)!=row['size'] or blob_sha(data)!=row['sha']:status='DIGEST_REJECTED'
            else:atomic_new(target,data,row['mode']);status='RECOVERED_VERIFIED'
        results.append({**row,'status':status})
    return {'total_expected':len(rows),'verified':sum(x['status'] in ('REUSED_VERIFIED','RECOVERED_VERIFIED') for x in results),'rows':results,'fetch_calls':fetched,'complete':len(results)==len(rows) and all(x['status'] in ('REUSED_VERIFIED','RECOVERED_VERIFIED') for x in results)}


def ingest_connector_batch(batch, rows, root, *, expected_root=ROOT):
    """Ingest a bounded exported batch against independently pinned tree rows.

    Call verify_tree first for full-tree use. For partial recovery, rows must
    come from the trusted pinned recursive tree, never the batch itself.
    Validate the entire batch before writing any file; repeat is idempotent.
    """
    if type(batch) is not dict or batch.get('root') != expected_root or type(batch.get('rows')) is not list or not 1 <= len(batch['rows']) <= 32:
        raise ValueError('BATCH_SCHEMA')
    by_path={r['path']:r for r in rows}
    if len(by_path)!=len(rows):raise ValueError('DUPLICATE_PIN')
    verified={};selected=[];total=0
    for e in batch['rows']:
        if type(e) is not dict or set(e)!={'path','sha','size','mode','content_base64'}:raise ValueError('BATCH_ENTRY')
        path=e['path'];row=by_path.get(path)
        if row is None or path in verified or any(e[k]!=row[k] for k in ('sha','size','mode')):raise ValueError('BATCH_PIN_MISMATCH')
        if not isinstance(path,str) or '\\' in path or any(x in ('','.','..','.git') for x in path.split('/')):raise ValueError('BATCH_PATH')
        enc=e['content_base64']
        if type(enc) is not str or len(enc)>4*((row['size']+2)//3):raise ValueError('BATCH_ENCODING')
        data=base64.b64decode(enc,validate=True)
        total+=len(data)
        if total>16*1024**2 or len(data)!=row['size'] or blob_sha(data)!=row['sha']:raise ValueError('BATCH_DIGEST_OR_LIMIT')
        verified[path]=data;selected.append(row)
    result=recover(selected,root,get_blob=lambda r:verified[r['path']])
    for r in result['rows']:
        if r['status'] in ('RECOVERED_VERIFIED','REUSED_VERIFIED'):
            r['sha256']=hashlib.sha256(verified[r['path']]).hexdigest()
    result['scope']='batch only; not a full checkout';return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('manifest',type=Path);p.add_argument('--tree-json',type=Path);p.add_argument('--source',type=Path,action='append',default=[]);p.add_argument('--network',action='store_true');p.add_argument('--limit',type=int,default=50);a=p.parse_args()
    if not a.tree_json and not a.network:p.error('Supply trusted tree JSON or explicit approved network')
    doc=json.loads(a.tree_json.read_text()) if a.tree_json else api_json('/git/trees/'+ROOT+'?recursive=1',4*1024**2)
    rows=verify_tree(doc,ROOT);r=recover(rows,a.root,sources=a.source,get_blob=fetch_blob if a.network else None,limit=a.limit);r['expected_root']=ROOT
    a.manifest.write_text(json.dumps(r,indent=2));print(json.dumps({k:v for k,v in r.items() if k!='rows'},indent=2))
