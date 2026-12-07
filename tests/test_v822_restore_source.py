import tempfile,unittest,sys,subprocess
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from v822_restore_source import *

class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name);self.blob=b'actual bytes\n';self.entry={'path':'d/a.txt','mode':'100644','type':'blob','size':len(self.blob),'sha':blob_sha(self.blob)}
        child=tree_hash([{'name':'a.txt','mode':'100644','type':'blob','sha':self.entry['sha']}]);self.tree={'path':'d','mode':'040000','type':'tree','sha':child};self.expected=tree_hash([{'name':'d','mode':'040000','type':'tree','sha':child}]);self.doc={'sha':self.expected,'truncated':False,'tree':[self.tree,self.entry]}
    def tearDown(self):self.tmp.cleanup()
    def test_exact_git_tree(self):
        rows=verify_tree(self.doc,self.expected);r=recover(rows,self.root,get_blob=lambda _:self.blob);self.assertTrue(r['complete'])
        subprocess.run(['git','init','-q',str(self.root)],check=True);subprocess.run(['git','-C',str(self.root),'add','d/a.txt'],check=True);got=subprocess.check_output(['git','-C',str(self.root),'write-tree'],text=True).strip();self.assertEqual(got,self.expected)
    def test_resume_no_fetch(self):
        rows=verify_tree(self.doc,self.expected);recover(rows,self.root,get_blob=lambda _:self.blob);r=recover(rows,self.root,get_blob=lambda _:self.fail('duplicate read'));self.assertEqual(r['fetch_calls'],0);self.assertTrue(r['complete'])
    def test_wrong_blob(self):self.assertEqual(recover(verify_tree(self.doc,self.expected),self.root,get_blob=lambda _:b'x')['rows'][0]['status'],'DIGEST_REJECTED')
    def test_conflict(self):
        (self.root/'d').mkdir();(self.root/'d/a.txt').write_bytes(b'wrong');r=recover(verify_tree(self.doc,self.expected),self.root,get_blob=lambda _:self.blob);self.assertFalse(r['complete']);self.assertEqual((self.root/'d/a.txt').read_bytes(),b'wrong')
    def test_wrong_tree(self):self.doc['tree'][1]['sha']='f'*40;self.assertRaises(ValueError,verify_tree,self.doc,self.expected)
    def test_traversal(self):self.doc['tree'][1]['path']='d/../x';self.assertRaises(ValueError,verify_tree,self.doc,self.expected)
    def test_truncated(self):self.doc['truncated']=True;self.assertRaises(ValueError,verify_tree,self.doc,self.expected)
    def test_source_reuse(self):
        src=self.root/'source';(src/'d').mkdir(parents=True);(src/'d/a.txt').write_bytes(self.blob);r=recover(verify_tree(self.doc,self.expected),self.root/'out',sources=[src],get_blob=lambda _:self.fail('unnecessary download'));self.assertTrue(r['complete'])
    def test_existing_mode_mismatch(self):
        rows=verify_tree(self.doc,self.expected);recover(rows,self.root,get_blob=lambda _:self.blob)
        (self.root/'d/a.txt').chmod(0o700)
        r=recover(rows,self.root,get_blob=lambda _:self.fail('conflict must not overwrite'))
        self.assertEqual(r['rows'][0]['status'],'CONFLICT_NO_OVERWRITE');self.assertFalse(r['complete'])
