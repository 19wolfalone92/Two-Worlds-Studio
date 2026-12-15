"""Unit faults for new offline assembly; no model, provider or download."""
import hashlib,importlib.util,tempfile,unittest,zipfile
from pathlib import Path
spec=importlib.util.spec_from_file_location('install_release_first',Path(__file__).resolve().parents[1]/'tools/install_release_first.py');I=importlib.util.module_from_spec(spec);spec.loader.exec_module(I)

def pin(b):return {'bytes':len(b),'sha256':hashlib.sha256(b).hexdigest()}

class InstallerTests(unittest.TestCase):
    def setUp(self):self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.p=Path(self.tmp.name)
    def parts(self):
        rows=[]
        for n,b in [('part01',b'abc'),('part02',b'def')]:
            (self.p/n).write_bytes(b);rows.append({'name':n,**pin(b)})
        return rows
    def test_exact_join_and_no_clobber(self):
        rows=self.parts();p=self.p/'out';r=I.join_parts(self.p,rows,pin(b'abcdef'),p);self.assertEqual(p.read_bytes(),b'abcdef');self.assertEqual(r['parts'],2)
        with self.assertRaises(FileExistsError):I.join_parts(self.p,rows,pin(b'abcdef'),p)
        self.assertEqual(p.read_bytes(),b'abcdef')
    def test_corruption_missing_reorder_and_cleanup(self):
        rows=self.parts();p=self.p/'out';(self.p/'part02').write_bytes(b'xyz')
        with self.assertRaisesRegex(ValueError,'PART_DIGEST'):I.join_parts(self.p,rows,pin(b'abcdef'),p)
        self.assertFalse(p.exists());(self.p/'part02').unlink()
        with self.assertRaisesRegex(ValueError,'REGULAR_FILE'):I.join_parts(self.p,rows,pin(b'abcdef'),p)
        self.assertFalse(p.exists());(self.p/'part02').write_bytes(b'def')
        with self.assertRaisesRegex(ValueError,'COMPANION_DIGEST'):I.join_parts(self.p,rows[::-1],pin(b'abcdef'),p)
        self.assertFalse(p.exists())
    def test_archive_exact_member_and_digest(self):
        z=self.p/'archive.zip'
        with zipfile.ZipFile(z,'w') as f:f.writestr('abc.bin',b'abc')
        self.assertEqual(I.safe_zip_extract(z,self.p/'dest',expected={'abc.bin':pin(b'abc')}),1)
        self.assertEqual((self.p/'dest/abc.bin').read_bytes(),b'abc')
        with self.assertRaisesRegex(ValueError,'MEMBERS'):I.safe_zip_extract(z,self.p/'bad',expected={'xyz.bin':pin(b'abc')})
    def test_archive_rejects_traversal_and_link(self):
        z=self.p/'archive.zip'
        with zipfile.ZipFile(z,'w') as f:f.writestr('../outside',b'abc')
        with self.assertRaisesRegex(ValueError,'UNSAFE_MEMBER'):I.safe_zip_extract(z,self.p/'bad')
        self.assertFalse((self.p/'outside').exists());z.unlink()
        with zipfile.ZipFile(z,'w') as f:
            i=zipfile.ZipInfo('link');i.create_system=3;i.external_attr=0o120777<<16;f.writestr(i,'../outside')
        with self.assertRaisesRegex(ValueError,'UNSAFE_MEMBER'):I.safe_zip_extract(z,self.p/'bad2')
    def test_bad_manifest_no_destination_created(self):
        (self.p/'install-manifest.json').write_text('{}')
        with self.assertRaisesRegex(ValueError,'MANIFEST_DIGEST'):I.install(self.p,self.p,self.p/'install','0'*64)
        self.assertFalse((self.p/'install').exists())
