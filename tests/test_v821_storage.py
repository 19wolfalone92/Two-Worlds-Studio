import concurrent.futures, hashlib, os, stat, tempfile, unittest
from pathlib import Path
from studio.v821_local_storage import guarded_pack,guarded_restore,exclusive
from studio.v818_engine import GuardError
class Storage(unittest.TestCase):
 def setUp(self):
  self.t=tempfile.TemporaryDirectory();self.p=Path(self.t.name);self.c=self.p/'chunks';self.d=self.p/'dest';self.c.mkdir(mode=0o700);self.d.mkdir(mode=0o700);self.s=self.p/'input';self.s.write_bytes(os.urandom(24576));self.r=guarded_pack(self.s,self.c,chunk_size=8192)
 def tearDown(self):self.t.cleanup()
 def restore(self):return guarded_restore(self.c,self.r['manifest'],self.r['manifest_sha256'],self.d/'output')
 def test_exact_private(self):
  self.restore();o=self.d/'output';self.assertEqual(o.read_bytes(),self.s.read_bytes());self.assertEqual(stat.S_IMODE(o.stat().st_mode),0o600)
 def test_root_permissions(self):
  self.c.chmod(0o755);self.assertRaisesRegex(GuardError,'PRIVATE_ROOT_REQUIRED',self.restore)
 def test_chunk_permissions(self):
  next(self.c.glob('*.chunk')).chmod(0o644);self.assertRaisesRegex(GuardError,'CHUNK_CUSTODY',self.restore)
 def test_hardlink_rejected(self):
  q=next(self.c.glob('*.chunk'));os.link(q,self.p/'extra');self.assertRaisesRegex(GuardError,'CHUNK_CUSTODY',self.restore)
 def test_symlink_rejected(self):
  q=next(self.c.glob('*.chunk'));q.unlink();q.symlink_to(self.s);self.assertRaisesRegex(GuardError,'CHUNK_CUSTODY',self.restore)
 def test_recover_stale_temp(self):
  q=self.d/'.v818-restore-orphan';q.write_bytes(b'partial');q.chmod(0o600);self.restore();self.assertFalse(q.exists())
 def test_no_overwrite(self):
  self.restore();old=(self.d/'output').read_bytes();self.assertRaisesRegex(GuardError,'DESTINATION_EXISTS',self.restore);self.assertEqual(old,(self.d/'output').read_bytes())
 def test_lock(self):
  with exclusive(self.c):self.assertRaisesRegex(GuardError,'STORAGE_BUSY',self.restore)
 def test_corruption(self):
  q=next(self.c.glob('*.chunk'));q.write_bytes(b'corrupted');self.assertRaises(GuardError,self.restore);self.assertFalse((self.d/'output').exists());self.assertFalse(list(self.d.glob('.v818-restore-*')))
 def test_resume(self):
  r=guarded_pack(self.s,self.c,chunk_size=8192);self.assertEqual(r['reused_chunks'],3);self.assertEqual(r['manifest_sha256'],self.r['manifest_sha256'])
if __name__=='__main__':unittest.main()
