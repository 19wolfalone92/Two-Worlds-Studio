"""Private local staging primitive, not a network downloader or authorization service.
Caller must supply a trusted, already authorized project directory and immutable source.
Single trusted OS principal; concurrent untrusted filesystem writers are out of scope.
Never writes to another project's directory, publishes only pinned full content.
"""
import hashlib, os, pathlib, re, tempfile

def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def check_file(path, expected, size):
    if path.is_symlink() or not path.is_file() or path.stat().st_size!=size or digest(path)!=expected:raise ValueError('artifact digest/type/size mismatch')

def syncdir(path):
    fd=os.open(path,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW)
    try:os.fsync(fd)
    finally:os.close(fd)

def publish(directory,name,writer,expected,size):
    dest=directory/name
    if dest.exists() or dest.is_symlink():check_file(dest,expected,size);return False
    fd,tmp=tempfile.mkstemp(dir=directory,prefix='.pending-');tmp=pathlib.Path(tmp)
    try:
        with os.fdopen(fd,'wb') as f:writer(f);f.flush();os.fsync(f.fileno())
        check_file(tmp,expected,size)
        try:os.link(tmp,dest);created=True
        except FileExistsError:created=False
        check_file(dest,expected,size);syncdir(directory);return created
    finally:tmp.unlink(missing_ok=True)

def stage_verified(source,root,expected,size,*,chunk_size=4*1024**2,stop_after_chunks=None):
    source=pathlib.Path(source);root=pathlib.Path(root)
    if not isinstance(expected,str) or not re.fullmatch('[a-f0-9]{64}',expected) or type(size) is not int or size<=0 or type(chunk_size) is not int or not 1<=chunk_size<=16*1024**2:raise ValueError('invalid artifact specification')
    if not root.is_dir() or root.is_symlink():raise ValueError('invalid trusted project directory')
    check_file(source,expected,size)
    dest=root/expected; count=(size+chunk_size-1)//chunk_size
    if dest.exists() or dest.is_symlink():check_file(dest,expected,size);return {'sha256':expected,'bytes':size,'chunks':count,'new_chunks':0,'reused_chunks':0,'readback':True}
    chunkdir=root/(expected+'.chunks');chunkdir.mkdir(exist_ok=True,mode=0o700)
    if chunkdir.is_symlink() or not chunkdir.is_dir():raise ValueError('invalid chunk directory')
    records=[];new=reused=0; observed=hashlib.sha256()
    with source.open('rb') as f:
        for i in range(count):
            data=f.read(chunk_size);observed.update(data);sha=hashlib.sha256(data).hexdigest();n=min(chunk_size,size-i*chunk_size)
            if len(data)!=n:raise ValueError('source length changed')
            name=f'{i:08d}-{sha}'; path=chunkdir/name
            if publish(chunkdir,name,lambda out:out.write(data),sha,n):new+=1
            else:reused+=1
            records.append((path,sha,n))
            if stop_after_chunks is not None and i+1>=stop_after_chunks:raise InterruptedError('test stop at verified chunk boundary')
        if f.read(1) or observed.hexdigest()!=expected:raise ValueError('source changed during staging')
    def assemble(out):
        for path,sha,n in records:
            check_file(path,sha,n)
            with path.open('rb') as f:
                while block:=f.read(1024**2):out.write(block)
    publish(root,expected,assemble,expected,size);check_file(dest,expected,size)
    return {'sha256':expected,'bytes':size,'chunks':count,'new_chunks':new,'reused_chunks':reused,'readback':True}

# AGW38: HTTP Range transport inside the existing trusted staging boundary.
# External acquisition still requires an independently authorized network
# profile. Only the explicit loopback qualification entry point is enabled.
def stage_http_verified(root, spec, *, fixture_loopback=False):
    import fcntl, http.client, json, shutil, time
    from urllib.parse import urlsplit
    fields={'url','sha256','size','etag','source_revision','chunk_size','disk_budget_bytes'}
    if not isinstance(spec,dict) or set(spec)!=fields:raise ValueError('invalid acquisition spec')
    url,expected,size,etag,revision,chunk_size,budget=(spec[k] for k in ('url','sha256','size','etag','source_revision','chunk_size','disk_budget_bytes'))
    if not isinstance(url,str) or not isinstance(expected,str) or not re.fullmatch('[a-f0-9]{64}',expected) or type(size) is not int or size<=0 or type(chunk_size) is not int or not 1<=chunk_size<=16*1024**2 or type(budget) is not int or budget<2*size+65536:raise ValueError('invalid acquisition budget or pin')
    if not isinstance(etag,str) or not re.fullmatch(r'"[\x21\x23-\x7e]{1,256}"',etag) or not isinstance(revision,str) or not re.fullmatch(r'[A-Za-z0-9_.-]{1,128}',revision):raise ValueError('strong ETag and revision required')
    u=urlsplit(url)
    if not fixture_loopback or u.scheme!='http' or u.hostname!='127.0.0.1' or u.username or u.password or u.fragment or u.query or not u.port:raise ValueError('external acquisition authority not qualified')
    count=(size+chunk_size-1)//chunk_size
    if count>4096:raise ValueError('too many chunks')
    root=pathlib.Path(root)
    if not root.is_dir() or root.is_symlink():raise ValueError('invalid trusted project directory')
    stage=root/(expected+'.http');stage.mkdir(mode=0o700,exist_ok=True)
    if stage.is_symlink() or not stage.is_dir():raise ValueError('invalid staging directory')
    lock=os.open(stage/'.lock',os.O_CREAT|os.O_RDWR|os.O_NOFOLLOW,0o600)
    try:
        fcntl.flock(lock,fcntl.LOCK_EX)
        pin=json.dumps(spec,sort_keys=True,separators=(',',':')).encode()
        publish(stage,'spec.json',lambda f:f.write(pin),hashlib.sha256(pin).hexdigest(),len(pin))
        dest=root/expected
        if dest.exists() or dest.is_symlink():
            check_file(dest,expected,size)
            manifest_path=stage/'manifest.json'
            if manifest_path.is_symlink() or not manifest_path.is_file() or manifest_path.stat().st_size>count*160+2:raise ValueError('publication manifest missing or invalid')
            try:manifest=json.loads(manifest_path.read_bytes())
            except (ValueError,OSError) as exc:raise ValueError('publication manifest unreadable') from exc
            if not isinstance(manifest,list) or len(manifest)!=count:raise ValueError('publication manifest mismatch')
            with dest.open('rb') as f:
                for i,record in enumerate(manifest):
                    n=min(chunk_size,size-i*chunk_size);sha=hashlib.sha256(f.read(n)).hexdigest()
                    if record!={'index':i,'sha256':sha,'bytes':n}:raise ValueError('publication manifest mismatch')
            return {'sha256':expected,'bytes':size,'chunks':count,'new_chunks':0,'reused_chunks':count,'network_bytes':0,'readback':True,'scope':'LOOPBACK_HTTP_FIXTURE'}
        # Budget is for one object in a trusted root, not a global disk quota.
        used=sum(p.lstat().st_size for p in stage.iterdir() if p.is_file() and not p.is_symlink())
        if used+size>budget or shutil.disk_usage(root).free<size:raise ValueError('insufficient staging headroom')
        records=[];new=reused=network_bytes=0;deadline=time.monotonic()+120
        for i in range(count):
            begin=i*chunk_size;end=min(size,begin+chunk_size)-1;n=end-begin+1
            candidates=list(stage.glob(f'{i:08d}-*.part'))
            if candidates:
                if len(candidates)!=1 or not re.fullmatch(r'[0-9]{8}-[a-f0-9]{64}\.part',candidates[0].name):raise ValueError('ambiguous cached chunk')
                path=candidates[0];sha=path.name[9:-5];check_file(path,sha,n);reused+=1
            else:
                if used+n+size>budget or shutil.disk_usage(root).free<n+size:raise ValueError('acquisition disk budget exceeded')
                if time.monotonic()>=deadline:raise TimeoutError('acquisition deadline')
                conn=http.client.HTTPConnection(u.hostname,u.port,timeout=5)
                try:
                    conn.request('GET',u.path or '/',headers={'Range':f'bytes={begin}-{end}','If-Match':etag,'Accept-Encoding':'identity','Connection':'close'})
                    resp=conn.getresponse()
                    if resp.status!=206 or resp.getheader('ETag')!=etag or resp.getheader('Content-Range')!=f'bytes {begin}-{end}/{size}' or resp.getheader('Content-Length')!=str(n) or resp.getheader('Content-Encoding','identity')!='identity':raise ValueError('range identity mismatch')
                    data=bytearray()
                    while len(data)<n:
                        if time.monotonic()>=deadline:raise TimeoutError('acquisition deadline')
                        block=resp.read(min(65536,n-len(data)))
                        if not block:raise OSError('truncated range')
                        data.extend(block)
                    if resp.read(1):raise ValueError('oversized range')
                finally:conn.close()
                sha=hashlib.sha256(data).hexdigest();path=stage/f'{i:08d}-{sha}.part';publish(stage,path.name,lambda f:f.write(data),sha,n);new+=1;network_bytes+=n;used+=n
            records.append((path,sha,n))
        def assemble(out):
            for path,sha,n in records:
                check_file(path,sha,n)
                with path.open('rb') as f:
                    while block:=f.read(65536):out.write(block)
        manifest=json.dumps([{'index':i,'sha256':sha,'bytes':n} for i,(_,sha,n) in enumerate(records)],sort_keys=True,separators=(',',':')).encode()
        if used+size+len(manifest)>budget:raise ValueError('manifest budget exceeded')
        full=hashlib.sha256()
        for path,sha,n in records:
            check_file(path,sha,n)
            with path.open('rb') as f:
                while block:=f.read(65536):full.update(block)
        if full.hexdigest()!=expected:raise ValueError('source full digest mismatch')
        # Never publish a complete file before the publisher's full pin matches.
        publish(stage,'manifest.json',lambda f:f.write(manifest),hashlib.sha256(manifest).hexdigest(),len(manifest))
        publish(root,expected,assemble,expected,size)
        check_file(dest,expected,size)
        return {'sha256':expected,'bytes':size,'chunks':count,'new_chunks':new,'reused_chunks':reused,'network_bytes':network_bytes,'readback':True,'scope':'LOOPBACK_HTTP_FIXTURE'}
    finally:os.close(lock)
