"""Import an owner-supplied GitHub ZIP into the existing V824 SQLite quarantine.
No network, no inference, no source execution. Uses the existing verified blob
primitives from v822_restore_source; a full checkout is only reported after a
physical Git index write-tree matches the pinned root.
"""
from __future__ import annotations
import argparse, hashlib, json, os, sqlite3, stat, subprocess, tempfile, zipfile
from pathlib import Path
from v822_restore_source import ROOT, blob_sha, tree_hash, safe_path, read_blob, atomic_new

MANIFEST_SHA='7fb369b77a4d1ece6c814bd8c6c31be7c9083c160043c7e1137cb906ad5da9cd'

def load_manifest(manifest):
    raw=Path(manifest).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=MANIFEST_SHA: raise ValueError('MANIFEST_SHA')
    rows={}; dirs={'':[]}
    for line in raw.decode('utf-8').splitlines():
        mode,size,sha,path=line.split('\t',3)
        parts=path.split('/')
        if mode!='100644' or '\\' in path or any(p in ('','.','..','.git') for p in parts) or path in rows: raise ValueError('PIN_PATH_OR_MODE')
        row=dict(path=path,sha=sha,size=int(size),mode=mode); rows[path]=row
        for k in range(len(parts)): dirs.setdefault('/'.join(parts[:k]),[])
        dirs['/'.join(parts[:-1])].append(dict(name=parts[-1],sha=sha,mode=mode,type='blob'))
    if len(rows)!=697 or sum(r['size'] for r in rows.values())!=4989006: raise ValueError('MANIFEST_COUNT')
    trees={}
    for d in sorted(dirs,key=lambda d:(d.count('/')+bool(d)),reverse=True):
        digest=tree_hash(dirs[d]); trees[d]=digest
        if d:
            parent,_,name=d.rpartition('/'); dirs[parent].append(dict(name=name,sha=digest,mode='040000',type='tree'))
    if trees['']!=ROOT or len(trees)!=15: raise ValueError('MANIFEST_TREE')
    return rows,trees

def import_archive(archive, manifest, db, root, *, prefix, require_complete=True):
    rows,trees=load_manifest(manifest); root=Path(root); root.mkdir(mode=0o700,parents=True,exist_ok=True)
    if root.is_symlink() or not root.is_dir() or any(parent.is_symlink() for parent in root.absolute().parents): raise ValueError('ROOT')
    if prefix and (not prefix.endswith('/') or any(p in ('','.','..','.git') for p in prefix[:-1].split('/')) or '\\' in prefix): raise ValueError('PREFIX')
    archive=Path(archive)
    if archive.stat().st_size>64*1024**2: raise ValueError('ARCHIVE_LIMIT')
    archive_digest=hashlib.sha256(archive.read_bytes()).hexdigest()
    con=sqlite3.connect(db)
    try:
        dbrows=con.execute('SELECT path,mode,size,git_blob,status,sha256 FROM source').fetchall()
        if len(dbrows)!=len(rows) or any(p not in rows or (mode,n,g)!=(rows[p]['mode'],rows[p]['size'],rows[p]['sha']) for p,mode,n,g,_,_ in dbrows): raise ValueError('INDEX_PINS')
        for p,_,_,_,s,h in dbrows:
            if s=='RECOVERED_VERIFIED':
                b=read_blob(safe_path(root,p),rows[p]);
                if b is None or hashlib.sha256(b).hexdigest()!=h: raise ValueError('INDEX_CUSTODY:'+p)
        with zipfile.ZipFile(archive) as z:
            infos=z.infolist(); selected={}; allowed_dirs={d+'/' for d in trees if d}
            if len(infos)>1000: raise ValueError('ENTRY_LIMIT')
            for i in infos:
                n=i.filename
                if i.orig_filename!=n or '\x00' in n: raise ValueError('ZIP_NAME_TRUNCATED')
                if '\\' in n or n.startswith('/') or any(x in ('.','..','.git','') for x in n.rstrip('/').split('/')): raise ValueError('ZIP_PATH')
                if not n.startswith(prefix): raise ValueError('ZIP_PREFIX')
                rel=n[len(prefix):]; mode=(i.external_attr>>16)&0xffff
                kind=stat.S_IFMT(mode)
                if i.is_dir():
                    if rel and rel not in allowed_dirs: raise ValueError('UNEXPECTED_DIRECTORY')
                    if kind not in (0,stat.S_IFDIR): raise ValueError('DIRECTORY_TYPE')
                    continue
                if kind not in (0,stat.S_IFREG) or rel not in rows or rel in selected or i.flag_bits&1: raise ValueError('ZIP_ENTRY:'+rel)
                r=rows[rel]
                if i.file_size!=r['size'] or (mode&0o111): raise ValueError('ZIP_SIZE_OR_MODE:'+rel)
                b=z.read(i)
                if blob_sha(b)!=r['sha']: raise ValueError('ZIP_BLOB:'+rel)
                dest=safe_path(root,rel)
                if dest.exists() and read_blob(dest,r)!=b: raise ValueError('NO_OVERWRITE:'+rel)
                selected[rel]=b
            if require_complete and set(selected)!=set(rows): raise ValueError('ARCHIVE_INCOMPLETE')
            if not selected: raise ValueError('EMPTY_ARCHIVE')
        # Every ZIP member checked before writing. SQLite updated per verified object.
        new=reused=0
        for rel,b in selected.items():
            r=rows[rel]; dest=safe_path(root,rel)
            if dest.exists(): reused+=1
            else: atomic_new(dest,b,r['mode']);new+=1
            actual=read_blob(dest,r)
            if actual!=b: raise ValueError('READBACK:'+rel)
            con.execute("UPDATE source SET status='RECOVERED_VERIFIED',sha256=?,provenance=? WHERE path=? AND status!='RECOVERED_VERIFIED'",(hashlib.sha256(b).hexdigest(),'verified archive SHA256 '+archive_digest,rel)); con.commit()
        verified=[]
        for p,r in rows.items():
            b=read_blob(safe_path(root,p),r)
            if b is not None: verified.append(p)
        complete=len(verified)==len(rows); physical_tree=None
        # Build Git objects/index from verified bytes only, no checkout hooks or filters.
        with tempfile.TemporaryDirectory(prefix='studio-verified-index-') as tmp:
            subprocess.run(['git','init','--bare','-q',tmp],check=True)
            def git(*args, data=None):return subprocess.check_output(['git','--git-dir',tmp,*args],input=data).decode().strip()
            for p in verified:
                r=rows[p]; b=read_blob(safe_path(root,p),r); sha=git('hash-object','-w','--stdin',data=b)
                if sha!=r['sha']: raise ValueError('GIT_BLOB')
                git('update-index','--add','--cacheinfo',r['mode'],sha,p)
            physical_tree=git('write-tree'); git('fsck','--full')
        if complete and physical_tree!=ROOT: raise ValueError('PHYSICAL_ROOT_MISMATCH')
        return {'archive_sha256':archive_digest,'selected':len(selected),'new':new,'reused':reused,'verified':len(verified),'verified_bytes':sum(rows[p]['size'] for p in verified),'physical_tree':physical_tree,'full_checkout':complete,'expected_root':ROOT,'metadata_trees':len(trees),'sqlite_integrity':con.execute('PRAGMA integrity_check').fetchone()[0]}
    finally:con.close()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('archive',type=Path);p.add_argument('manifest',type=Path);p.add_argument('db',type=Path);p.add_argument('root',type=Path);p.add_argument('--prefix',required=True);a=p.parse_args();print(json.dumps(import_archive(a.archive,a.manifest,a.db,a.root,prefix=a.prefix),indent=2))
