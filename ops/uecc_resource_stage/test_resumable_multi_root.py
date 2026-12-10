import hashlib, io, json, os, signal, subprocess, sys, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
from segmented_cas import build_stream, IntegrityError
from resumable_multi_root import restore_composite, plan
from gitlab_transport import canonical, digest

H=lambda x: hashlib.sha256(x).hexdigest()

class Tests(unittest.TestCase):
    def setUp(self):
        self.t=tempfile.TemporaryDirectory(); self.p=Path(self.t.name); self.cas=self.p/'cas'
        self.data=[bytes(range(251))*521, bytes(range(199))*437]
        self.full=b''.join(self.data); self.roots=[]; off=0
        for b in self.data:
            raw,key,_=build_stream(io.BytesIO(b),self.cas,len(b),H(b)); self.roots.append((off,raw,key));off+=len(b)
        self.out=self.p/'model.fixture';self.identity=plan(self.roots,len(self.full),H(self.full))[1]
        self.partial=self.p/('.'+self.out.name+'.'+self.identity+'.partial')
    def tearDown(self): self.t.cleanup()
    def run_restore(self,roots=None,size=None,sha=None,**kw):
        return restore_composite(self.roots if roots is None else roots,len(self.full) if size is None else size,H(self.full) if sha is None else sha,self.cas,self.out,**kw)
    def put_partial(self,b): self.partial.write_bytes(b);self.partial.chmod(0o600)
    def verify(self):
        self.assertEqual(self.out.read_bytes(),self.full);self.assertFalse(self.partial.exists());self.assertEqual(self.out.stat().st_mode & 0o777,0o600)
    def child(self,hook):
        # Independent process, exact roots from pinned parent fixture; no model data.
        j=self.p/'roots.json';j.write_text(json.dumps([[s,r.decode(),k] for s,r,k in self.roots]))
        script='''import json,os,signal,sys\nfrom pathlib import Path\nfrom resumable_multi_root import restore_composite\np=Path(sys.argv[1]); roots=[(s,r.encode(),k) for s,r,k in json.loads((p/'roots.json').read_text())]\ndef die(*a): os.kill(os.getpid(),signal.SIGKILL)\nrestore_composite(roots,int(sys.argv[2]),sys.argv[3],p/'cas',p/'model.fixture',**{sys.argv[4]:die})'''
        r=subprocess.run([sys.executable,'-c',script,str(self.p),str(len(self.full)),H(self.full),hook],capture_output=True,timeout=10)
        self.assertEqual(r.returncode,-signal.SIGKILL,r.stderr); print('physical interruption',hook,'exit',r.returncode,flush=True)
    def test_exact(self):
        r=self.run_restore();self.assertEqual(r['copied_segments'],2);self.verify()
    def test_kill_after_first_root(self):
        self.child('after_segment');self.assertEqual(self.partial.read_bytes(),self.data[0]);self.assertFalse(self.out.exists());r=self.run_restore();self.assertEqual((r['reused_segments'],r['copied_segments']),(1,1));self.verify()
    def test_kill_before_publish(self):
        self.child('before_publish');self.assertFalse(self.out.exists());r=self.run_restore();self.assertEqual((r['reused_segments'],r['copied_segments']),(2,0));self.verify()
    def test_kill_after_publish(self):
        self.child('after_publish');self.assertTrue(os.path.samefile(self.out,self.partial));r=self.run_restore();self.assertEqual(r['status'],'ALREADY_PUBLISHED');self.verify()
    def test_partial_tail(self):
        self.put_partial(self.data[0]+self.data[1][:33]);r=self.run_restore();self.assertEqual(r['reused_segments'],1);self.verify()
    def test_corrupt_prefix(self):
        self.put_partial(b'X'+self.full[1:]);r=self.run_restore();self.assertEqual((r['reused_segments'],r['copied_segments']),(0,2));self.verify()
    def test_sparse_hole(self):
        self.put_partial(b'');os.truncate(self.partial,len(self.full));r=self.run_restore();self.assertEqual(r['reused_segments'],0);self.verify()
    def test_trailing_partial(self):
        self.put_partial(self.full+b'x');self.assertRaisesRegex(IntegrityError,'PARTIAL_TRAILING',self.run_restore);self.assertFalse(self.out.exists())
    def test_wrong_whole(self):
        self.assertRaisesRegex(IntegrityError,'WHOLE_DIGEST',lambda:self.run_restore(sha='0'*64));self.assertFalse(self.out.exists())
    def test_bad_root(self):
        roots=[(0,self.roots[0][1],'0'*64),self.roots[1]];self.assertRaisesRegex(IntegrityError,'ROOT_DIGEST',lambda:self.run_restore(roots=roots));self.assertFalse(self.out.exists())
    def test_root_payload_wrong(self):
        r=json.loads(self.roots[0][1]);r['sha256']='0'*64;raw=canonical(r);self.assertRaisesRegex(IntegrityError,'ROOT_PAYLOAD_DIGEST',lambda:self.run_restore(roots=[(0,raw,digest(raw)),self.roots[1]]));self.assertFalse(self.out.exists())
    def test_gap(self):
        self.assertRaisesRegex(IntegrityError,'ROOT_COVERAGE',lambda:self.run_restore(roots=[self.roots[0],(self.roots[1][0]+1,*self.roots[1][1:])]))
    def test_overlap(self):
        self.assertRaisesRegex(IntegrityError,'ROOT_COVERAGE',lambda:self.run_restore(roots=[self.roots[0],(self.roots[1][0]-1,*self.roots[1][1:])]))
    def test_missing_root(self): self.assertRaisesRegex(IntegrityError,'ROOT_GAP',lambda:self.run_restore(roots=self.roots[:1]))
    def test_empty_root(self):
        raw,key,_=build_stream(io.BytesIO(b''),self.cas,0,H(b''));self.assertRaisesRegex(IntegrityError,'EMPTY_ROOT',lambda:self.run_restore(roots=[(0,raw,key),*self.roots]))
    def test_corrupted_source(self):
        seg=json.loads(self.roots[1][1])['segments'][0];p=self.cas/(seg['manifest_sha256']+'.bin');p.write_bytes(b'X'+p.read_bytes()[1:]);self.assertRaisesRegex(IntegrityError,'CHUNK_DIGEST',self.run_restore);self.assertFalse(self.out.exists())
    def test_source_trailing(self):
        seg=json.loads(self.roots[0][1])['segments'][0];p=self.cas/(seg['manifest_sha256']+'.bin');p.write_bytes(p.read_bytes()+b'x');self.assertRaisesRegex(IntegrityError,'SEGMENT_TRAILING',self.run_restore);self.assertFalse(self.out.exists())
    def test_missing_source(self):
        seg=json.loads(self.roots[0][1])['segments'][0];(self.cas/(seg['manifest_sha256']+'.bin')).unlink();self.assertRaises(FileNotFoundError,self.run_restore);self.assertFalse(self.out.exists())
    def test_disk(self):
        with patch('resumable_multi_root.shutil.disk_usage') as m:
            m.return_value.free=0;self.assertRaisesRegex(IntegrityError,'DISK_BUDGET',self.run_restore)
        self.assertFalse(self.out.exists())
    def test_reserve_after_full_resume(self):
        self.put_partial(self.full)
        with patch('resumable_multi_root.shutil.disk_usage') as m:
            m.return_value.free=10;self.assertRaisesRegex(IntegrityError,'DISK_RESERVE_BEFORE_PUBLISH',lambda:self.run_restore(reserve_bytes=11))
        self.assertFalse(self.out.exists());self.assertEqual(self.partial.read_bytes(),self.full)
    def test_reserve_after_copy(self):
        with patch('resumable_multi_root.shutil.disk_usage') as m:
            from types import SimpleNamespace
            m.side_effect=[SimpleNamespace(free=len(self.full)+1024),SimpleNamespace(free=len(self.data[1])+1024),SimpleNamespace(free=0)]
            self.assertRaisesRegex(IntegrityError,'DISK_RESERVE_BEFORE_PUBLISH',lambda:self.run_restore(reserve_bytes=1024))
        self.assertFalse(self.out.exists());self.assertEqual(self.partial.read_bytes(),self.full)
    def test_existing_unrelated(self):
        self.out.write_bytes(b'X'*len(self.full));self.out.chmod(0o600);self.assertRaisesRegex(IntegrityError,'EXISTING_OUTPUT_MISMATCH',self.run_restore);self.assertEqual(self.out.read_bytes(),b'X'*len(self.full))
    def test_existing_exact(self):
        self.run_restore();r=self.run_restore();self.assertEqual(r['status'],'ALREADY_PUBLISHED');self.verify()
    def test_unrelated_partial_with_exact_output(self):
        self.run_restore();self.put_partial(b'x');self.assertRaisesRegex(IntegrityError,'UNRELATED_PARTIAL',self.run_restore);self.assertEqual(self.partial.read_bytes(),b'x')
    def test_partial_symlink(self):
        other=self.p/'other';other.write_bytes(b'keep');self.partial.symlink_to(other);self.assertRaises(OSError,self.run_restore);self.assertEqual(other.read_bytes(),b'keep')
    def test_no_clobber_race(self):
        def racer(): self.out.write_bytes(b'race')
        self.assertRaises(FileExistsError,lambda:self.run_restore(before_publish=racer));self.assertEqual(self.out.read_bytes(),b'race')
    def test_nonprivate_directory(self):
        self.p.chmod(0o755);self.assertRaisesRegex(IntegrityError,'PRIVATE_DIRECTORY',self.run_restore)
    def test_competing_cooperative_writer(self):
        import fcntl
        lock=self.p/('.'+self.out.name+'.lock');lock.touch(mode=0o600)
        with lock.open('r+b') as f:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);self.assertRaises(BlockingIOError,self.run_restore)
        self.assertFalse(self.out.exists())

if __name__=='__main__':unittest.main(verbosity=2)
