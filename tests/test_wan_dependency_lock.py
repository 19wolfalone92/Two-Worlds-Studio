import hashlib
import tempfile
import unittest
from pathlib import Path
from studio.wan_dependency_lock import parse_lock, inventory, load_lock
H=lambda x:hashlib.sha256(x).hexdigest()
class LockTests(unittest.TestCase):
    def setUp(self):
        t=tempfile.TemporaryDirectory();self.addCleanup(t.cleanup);self.p=Path(t.name)
        self.raw=f'demo==1.0 --hash=sha256:{H(b"original")}\n'.encode();self.rows=parse_lock(self.raw)
    def test_exact_bytes(self):
        (self.p/'demo-1.0-py3-none-any.whl').write_bytes(b'original')
        r=inventory(self.rows,[self.p]);self.assertTrue(r['complete']);self.assertFalse(r['dispatch_allowed'])
    def test_missing(self):self.assertEqual(inventory(self.rows,[self.p])['missing'],['demo'])
    def test_wrong_version(self):
        (self.p/'demo-2.0-py3-none-any.whl').write_bytes(b'original')
        self.assertFalse(inventory(self.rows,[self.p])['complete'])
    def test_same_version_corruption(self):
        (self.p/'demo-1.0-py3-none-any.whl').write_bytes(b'corrupt!')
        r=inventory(self.rows,[self.p]);self.assertFalse(r['complete']);self.assertEqual(len(r['same_version_digest_mismatch']),1)
    def test_duplicate_lock_rejected(self):
        with self.assertRaisesRegex(ValueError,'DUPLICATE'):parse_lock(self.raw*2)
    def test_unpinned_lock_rejected(self):
        f=self.p/'lock';f.write_bytes(self.raw)
        with self.assertRaisesRegex(ValueError,'DIGEST'):load_lock(f,'cpu')
    def test_symlink_wheel_rejected(self):
        q=self.p/'raw';q.write_bytes(b'original');(self.p/'demo-1.0-py3-none-any.whl').symlink_to(q)
        with self.assertRaisesRegex(ValueError,'UNSAFE_PATH'):inventory(self.rows,[self.p])
if __name__=='__main__':unittest.main()
