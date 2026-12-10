import hashlib,json,os,pathlib,subprocess,sys,tempfile,unittest
import cv2,numpy as np
from studio.v95_transport_index import Interval,index_ranges,advance_index,checkpoint
from studio.v95_synthetic_stage import PARTS,FULL,SIZE,stage
from studio.v95_temporal_diagnostics import diagnose
from studio.v822_tensor_stream import verify_weight_file
from studio.v818_engine import GuardError

def interval(a,b,idx='a',level='receiver',parent='p',owner=True):return Interval(a,b,'a'*64,idx,level,owner,parent)
class Transport(unittest.TestCase):
 def test_distinct_evidence_tiers(self):
  x=index_ranges([interval(0,2,'a','historical_probe',None,None),interval(2,5,'b'),interval(5,8,'c','sender_metadata')],full_bytes=10,parent='p')
  self.assertEqual(x['observed']['contiguous_prefix'],8);self.assertEqual(x['durable_receipt_coverage']['contiguous_prefix'],0);self.assertEqual(x['receiver_physical_receipt_coverage']['bytes'],3);self.assertFalse(x['whole_sha_computed']);self.assertFalse(x['write_authorized'])
 def test_overlap_duplicate_id_wrong_parent_and_owner(self):
  for rows in ([interval(0,3),interval(2,4,'b')],[interval(0,2),interval(2,3)],[interval(0,2,parent='wrong')],[interval(0,2,owner=False)]):
   with self.subTest(rows=rows),self.assertRaises(ValueError):index_ranges(rows,full_bytes=10,parent='p')
 def test_bad_digest_size_and_budget(self):
  for rows,budget in [([Interval(0,2,'bad','a','receiver',True,'p')],None),([interval(0,11)],None),([interval(0,2)],1)]:
   with self.subTest(rows=rows),self.assertRaises(ValueError):index_ranges(rows,full_bytes=10,parent='p',byte_budget=budget)
 def test_append_gaps_and_overlap(self):
  prior=[interval(0,2)];self.assertEqual(advance_index([interval(2,4,'b')],prior=prior,full_bytes=8,parent='p')['new_bytes'],2)
  for a in (1,3):
   with self.assertRaisesRegex(ValueError,'NONCONTIGUOUS_NEW'):advance_index([interval(a,4,'b')],prior=prior,full_bytes=8,parent='p')
 def test_append_probe_not_durable(self):
  with self.assertRaisesRegex(ValueError,"NEW_DURABLE_OWNER_PARENT_REQUIRED"):advance_index([interval(2,4,"b","historical_probe",None,None)],prior=[interval(0,2)],full_bytes=8,parent="p")
 def test_dryrun_and_atomic_no_clobber(self):
  with tempfile.TemporaryDirectory() as d:
   p=pathlib.Path(d)/'checkpoint.json';r={'x':1};a=checkpoint(r,p);self.assertFalse(p.exists());self.assertEqual(list(p.parent.iterdir()),[]);b=checkpoint(r,p,dry_run=False);self.assertEqual(a['sha256'],b['sha256']);old=p.read_bytes()
   with self.assertRaises(FileExistsError):checkpoint({'x':2},p,dry_run=False)
   self.assertEqual(p.read_bytes(),old);self.assertEqual(list(p.parent.iterdir()),[p])
class Staging(unittest.TestCase):
 def run_child(self,p,crash):return subprocess.run([sys.executable,'-m','studio.v95_synthetic_stage',str(p),'--crash-after',str(crash)],capture_output=True,text=True)
 def test_process_exit_and_recovery(self):
  with tempfile.TemporaryDirectory() as d:
   p=pathlib.Path(d);self.assertEqual(self.run_child(p,2).returncode,73);self.assertFalse((p/'synthetic.bin').exists());self.assertEqual(json.loads((p/'journal.json').read_text())['completed'],1);r=stage(p);self.assertEqual(r['rolled_back_uncommitted_bytes'],4096);self.assertEqual(r['resumed_parts'],1);self.assertEqual(r['sha256'],FULL);self.assertEqual((p/'synthetic.bin').read_bytes(),b''.join(PARTS));self.assertTrue(r['tmp_released']);self.assertTrue(r['journal_released']);self.assertEqual(stage(p)['status'],'REOPEN')
 def test_external_sigkill_and_recovery(self):
  import select
  with tempfile.TemporaryDirectory() as d:
   p=pathlib.Path(d);child=subprocess.Popen([sys.executable,"-m","studio.v95_synthetic_stage",str(p),"--pause-after","2"],stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
   try:
    self.assertTrue(select.select([child.stdout],[],[],5)[0]);self.assertEqual(json.loads(child.stdout.readline())["event"],"fsynced_uncommitted");child.kill();self.assertEqual(child.wait(timeout=5),-9);self.assertFalse((p/"synthetic.bin").exists());r=stage(p);self.assertEqual(r["rolled_back_uncommitted_bytes"],4096);self.assertEqual(r["sha256"],FULL)
   finally:
    if child.poll() is None:child.kill();child.wait()
    child.stdout.close();child.stderr.close()
 def test_hole_refusal(self):
  with tempfile.TemporaryDirectory() as d:
   p=pathlib.Path(d);self.assertEqual(self.run_child(p,2).returncode,73);(p/'synthetic.part').unlink()
   with (p/'synthetic.part').open('wb') as f:f.seek(8191);f.write(b'\0')
   with self.assertRaisesRegex(ValueError,'COMMITTED_DIGEST_OR_HOLE'):stage(p)
   self.assertFalse((p/'synthetic.bin').exists())
 def test_invalid_published_not_replaced(self):
  with tempfile.TemporaryDirectory() as d:
   p=pathlib.Path(d);(p/'synthetic.bin').write_bytes(b'wrong')
   with self.assertRaisesRegex(ValueError,'PUBLISHED_MISMATCH'):stage(p)
   self.assertEqual((p/'synthetic.bin').read_bytes(),b'wrong')
class Temporal(unittest.TestCase):
 def setUp(self):self.a=np.random.default_rng(942).integers(50,150,(64,80,3),dtype=np.uint8)
 def test_motion_light_separate(self):
  b=np.roll(self.a,3,axis=1);c=(b.astype(np.int16)+20).astype(np.uint8)
  r=diagnose([self.a,b,c],seams=(1,),intentional_light=(2,));a,z=r['rows'];self.assertAlmostEqual(a['motion_dx'],3,delta=.2);self.assertLess(abs(a['global_luma_delta']),1);self.assertAlmostEqual(z['global_luma_delta'],20,delta=.2);self.assertLess(z['motion_px'],.2);self.assertLess(z['motion_light_compensated_residual'],.5);self.assertIsNone(r['cinematic_pass']);self.assertFalse(r['threshold_calibrated'])
 def test_duplicate_and_unknown_motion(self):
  r=diagnose([self.a,self.a]);self.assertTrue(r['rows'][0]['adjacent_exact_duplicate']);r=diagnose([np.zeros_like(self.a),np.ones_like(self.a)*10]);self.assertEqual(r['rows'][0]['motion_status'],'UNRESOLVED')
 def test_geometry_and_annotation(self):
  for frames,kwargs in [([self.a,self.a[:32]],{}),([self.a,self.a],{'seams':(2,)})]:
   with self.assertRaises(ValueError):diagnose(frames,**kwargs)
class TinyStorageContract(unittest.TestCase):
 def verify(self,h,payload):
  raw=json.dumps(h,separators=(',',':')).encode();raw+=b' '*((-len(raw))%8);data=len(raw).to_bytes(8,'little')+raw+payload
  with tempfile.TemporaryDirectory() as d:
   p=pathlib.Path(d)/'synthetic.safetensors';p.write_bytes(data);return verify_weight_file(p,hashlib.sha256(data).hexdigest())
 def test_f16_fp8_scaled_schema(self):
  r=self.verify({'patch_embedding.weight':{'dtype':'F16','shape':[2,2],'data_offsets':[0,8]},'encoder.weight':{'dtype':'F8_E4M3','shape':[2,2],'data_offsets':[8,12]},'encoder.scale_weight':{'dtype':'F32','shape':[1],'data_offsets':[12,16]}},bytes(16));self.assertEqual(len(r['tensors']),3);self.assertFalse(r['inference_performed'])
 def test_unsupported_and_gap_and_nonfinite(self):
  for h,p in [({'x':{'dtype':'F8_BAD','shape':[1],'data_offsets':[0,1]}},bytes(1)),({'x':{'dtype':'F16','shape':[1],'data_offsets':[2,4]}},bytes(4)),({'x':{'dtype':'F8_E4M3','shape':[1],'data_offsets':[0,1]}},b'\x7f')]:
   with self.assertRaises(GuardError):self.verify(h,p)
if __name__=='__main__':unittest.main()
