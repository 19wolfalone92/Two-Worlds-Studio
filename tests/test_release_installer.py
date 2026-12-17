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

    def test_wan_profile_requires_existing_explicit_roots(self):
        self.assertEqual(I.wan_roots(None,()),[])
        with self.assertRaisesRegex(ValueError,'PROFILE_REQUIRED'): I.wan_roots(None,[self.p])
        with self.assertRaisesRegex(ValueError,'INSTALL_WAN_PROFILE'): I.wan_roots('unknown',[self.p])
        with self.assertRaisesRegex(ValueError,'WHEEL_ROOTS'): I.wan_roots('cpu',[])
        with self.assertRaisesRegex(ValueError,'WHEEL_ROOTS'): I.wan_roots('cu128',[self.p/'missing'])
        self.assertEqual(I.wan_roots('cpu',[self.p]),[self.p.absolute()])
    def test_wan_roots_reject_symlink_and_duplicate(self):
        real=self.p/'real';real.mkdir();link=self.p/'link';link.symlink_to(real,target_is_directory=True)
        with self.assertRaisesRegex(ValueError,'WHEEL_ROOTS'): I.wan_roots('cpu',[link])
        with self.assertRaisesRegex(ValueError,'WHEEL_ROOTS'): I.wan_roots('cu128',[real,real])
    def test_wan_invalid_request_does_not_create_destination(self):
        with self.assertRaisesRegex(ValueError,'WHEEL_ROOTS'): I.install(self.p,self.p,self.p/'install','0'*64,wan_profile='cpu')
        self.assertFalse((self.p/'install').exists())
    def test_wan_incomplete_lock_stops_before_full_pip(self):
        import json
        from unittest.mock import patch
        dest=self.p/'dest';lock=dest/'python/lib/python3.12/site-packages/studio/wan_locks/cpu-offline.lock';lock.parent.mkdir(parents=True)
        lock.write_text('packaging==26.4 --hash=sha256:'+'1'*64+'\n');tmp=self.p/'tmp';tmp.mkdir();wh=self.p/'wh';wh.mkdir();orig=self.p/'orig';orig.mkdir()
        report={'required':72,'complete':False,'verified':71,'missing':['attrs'],'same_version_digest_mismatch':[]}
        with patch.object(I,'safe_zip_extract',return_value=1),patch.object(I,'run',side_effect=['',json.dumps(report)]) as run:
            with self.assertRaisesRegex(ValueError,'INCOMPLETE: attrs'):I.install_wan_runtime(Path('python'),dest,tmp,orig,wh,'cpu',[self.p])
            self.assertEqual(run.call_count,2)
