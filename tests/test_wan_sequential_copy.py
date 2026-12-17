import hashlib, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
from studio.wan_sequential_copy import assemble

class Sequential(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup); self.root=Path(self.tmp.name)
        self.rows=[]; pos=0; self.data=[b'a'*100,b'b'*200,b'c'*300]
        for i,b in enumerate(self.data):
            name=str(i); (self.root/name).write_bytes(b); self.rows.append(dict(name=name,start=pos,end=pos+len(b),bytes=len(b),sha256=hashlib.sha256(b).hexdigest())); pos+=len(b)
        self.target=self.root/'model'; self.sha=hashlib.sha256(b''.join(self.data)).hexdigest()
    def fetch(self,r): return self.root/r['name']
    def run_copy(self,fetch=None,**kw): return assemble(self.rows,self.target,self.sha,fetch or self.fetch,**kw)
    def test_exact(self):
        self.assertEqual(self.run_copy()['bytes'],600); self.assertEqual(self.target.read_bytes(),b''.join(self.data)); self.assertTrue(all(self.fetch(r).exists() for r in self.rows))
    def test_resume(self):
        def stop(r):
            if r['name']=='1': raise RuntimeError('interrupted')
            return self.fetch(r)
        with self.assertRaises(RuntimeError): self.run_copy(stop)
        self.assertEqual(self.run_copy()['resumed_bytes'],100)
    def test_partial_tail(self):
        self.target.with_suffix('.partial').write_bytes(self.data[0]+b'x'); self.assertEqual(self.run_copy()['resumed_bytes'],100)
    def test_corrupt(self):
        self.fetch(self.rows[1]).write_bytes(b'x'*200)
        with self.assertRaises(ValueError): self.run_copy()
        self.assertFalse(self.target.exists()); self.assertEqual(self.target.with_suffix('.partial').stat().st_size,100)
    def test_prefix(self):
        self.target.with_suffix('.partial').write_bytes(b'x'*100)
        with self.assertRaises(ValueError): self.run_copy()
    def test_budget(self):
        with self.assertRaises(OSError): self.run_copy(reserve_bytes=10**15)
    def test_reuse(self):
        self.run_copy(); self.assertTrue(self.run_copy(lambda r: self.fail('fetch'))['reused'])
    def test_wrong_final(self):
        self.target.write_bytes(b'wrong')
        with self.assertRaises(ValueError): self.run_copy()
    def test_symlink(self):
        self.target.with_suffix('.partial').symlink_to(self.fetch(self.rows[0]))
        with self.assertRaises(OSError): self.run_copy()
    def test_dotdot_target_rejected(self):
        nested=self.root/'nested'; nested.mkdir()
        with self.assertRaises(ValueError):
            assemble(self.rows,nested/'..'/'model',self.sha,self.fetch)
    def test_growing_source_rejected_without_writing_extra(self):
        import os
        src=self.fetch(self.rows[1]); original=os.fstat; grown=False; source_stats=0
        def fstat(fd):
            nonlocal grown, source_stats
            info=original(fd)
            if info.st_ino==src.stat().st_ino:
                source_stats+=1
                if source_stats==2:
                    grown=True
                    with src.open('ab') as out: out.write(b'overflow')
            return info
        with patch('studio.wan_sequential_copy.os.fstat',side_effect=fstat):
            with self.assertRaisesRegex(ValueError,'oversized segment'):
                self.run_copy()
        self.assertTrue(grown)
        self.assertEqual(self.target.with_suffix('.partial').read_bytes(),self.data[0])
    def test_reuse_identity_rejected(self):
        self.run_copy()
        with patch('studio.wan_sequential_copy._identity',side_effect=[(1,),(2,)]):
            with self.assertRaisesRegex(ValueError,'existing target mismatch'):
                self.run_copy()
