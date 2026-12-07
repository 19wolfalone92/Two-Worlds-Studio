import base64,tempfile,unittest,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from v822_restore_source import ingest_connector_batch,blob_sha,ROOT
class BatchTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name)
        self.data=b'hello\n';self.pin={'path':'a/b','sha':blob_sha(self.data),'size':len(self.data),'mode':'100644'}
        self.batch={'root':ROOT,'rows':[{**self.pin,'content_base64':base64.b64encode(self.data).decode()}]}
    def run_batch(self):return ingest_connector_batch(self.batch,[self.pin],self.root)
    def test_exact_and_resume(self):
        a=self.run_batch();self.assertEqual(a['verified'],1);self.assertEqual((self.root/'a/b').read_bytes(),self.data);self.assertEqual(self.run_batch()['fetch_calls'],0)
    def test_bad_bytes(self):
        self.batch['rows'][0]['content_base64']=base64.b64encode(b'wrong!').decode();self.assertRaises(ValueError,self.run_batch);self.assertFalse((self.root/'a/b').exists())
    def test_duplicate(self):self.batch['rows']*=2;self.assertRaises(ValueError,self.run_batch)
    def test_wrong_root(self):self.batch['root']='a'*40;self.assertRaises(ValueError,self.run_batch)
    def test_wrong_pin(self):self.batch['rows'][0]['sha']='a'*40;self.assertRaises(ValueError,self.run_batch)
    def test_conflict(self):
        (self.root/'a').mkdir();(self.root/'a/b').write_bytes(b'wrong');r=self.run_batch();self.assertFalse(r['complete']);self.assertEqual((self.root/'a/b').read_bytes(),b'wrong')
