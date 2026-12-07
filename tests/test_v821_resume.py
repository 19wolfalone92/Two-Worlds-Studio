"""New tests: cross-operation exclusivity, cooperative cancellation and recovery."""
import concurrent.futures, hashlib, os, pathlib, tempfile, threading, unittest
from unittest.mock import patch
from test_v818 import config
from studio.v818_engine import Config, AdmissionBlocked, GuardError, GIB
from studio.v821_engine_extensions import MediaEngine
from studio.v821_segments import assemble
from studio.v821_quality import measure
from studio.v821_stream_rgb_stage import recover_partial
P=pathlib.Path

class ResumeTests(unittest.TestCase):
 def setUp(self):
  self.t=tempfile.TemporaryDirectory();self.p=P(self.t.name);self.inp=self.p/'in';self.dst=self.p/'out';self.inp.mkdir(mode=0o700);self.dst.mkdir(mode=0o700)
  self.e=MediaEngine(Config.parse(config(RESOURCE_BUDGET={'max_ram_bytes':2*GIB,'max_vram_bytes':0,'min_free_disk_bytes':8*1024**2,'max_seconds':20})),self.p)
  raw=bytes(range(256))*12;self.src=self.inp/'source.rgb';self.src.write_bytes(raw);self.src.chmod(0o600);self.sha=hashlib.sha256(raw).hexdigest();self.rows=[{'file':self.src.name,'frames':4,'sha256':self.sha,'start':0}]
 def tearDown(self):self.t.cleanup()
 def assemble(self):return self.e.assemble_existing(self.inp,self.rows,self.dst/'output.rgb',width=16,height=16,frames=4,sha=self.sha)
 def evaluate(self):return self.e.evaluate_existing(self.src,self.sha,16,16,4)
 def test_actual_evaluation_and_digest(self):
  r=self.evaluate();self.assertEqual(r['input_sha256'],self.sha);self.assertEqual(r['frame_count'],4);self.assertEqual(self.e.get_progress()['local_media_status'],'DIAGNOSTIC_COMPLETE')
 def test_actual_assembly(self):
  r=self.assemble();self.assertEqual(r['sha256'],self.sha);self.assertEqual((self.dst/'output.rgb').read_bytes(),self.src.read_bytes())
 def test_assembly_exclusive_and_cancel(self):
  entered=threading.Event();proceed=threading.Event()
  def slow(*a,**kw):
   entered.set();assert proceed.wait(5);return assemble(*a,**kw)
  with patch('studio.v821_engine_extensions.assemble',side_effect=slow),concurrent.futures.ThreadPoolExecutor(1) as pool:
   fut=pool.submit(self.assemble)
   try:
    self.assertTrue(entered.wait(5));self.assertEqual(self.e.get_progress()['local_operation'],'VIDEO_SEGMENTATION')
    self.assertRaisesRegex(AdmissionBlocked,'LOCAL_JOB_BUSY',self.evaluate)
    self.assertRaisesRegex(AdmissionBlocked,'LOCAL_JOB_ACTIVE',self.e.release_resources)
    self.e.cancel()
   finally:proceed.set()
   self.assertRaisesRegex(AdmissionBlocked,'CANCELLED',fut.result,timeout=5)
   self.assertFalse((self.dst/'output.rgb').exists());self.assertFalse(list(self.dst.glob('.v821-assemble-*')))
 def test_eval_exclusive_and_cancel(self):
  entered=threading.Event();proceed=threading.Event()
  def slow(*a,**kw):
   entered.set();assert proceed.wait(5);return measure(*a,**kw)
  with patch('studio.v821_quality.measure',side_effect=slow),concurrent.futures.ThreadPoolExecutor(1) as pool:
   fut=pool.submit(self.evaluate)
   try:
    self.assertTrue(entered.wait(5));self.assertEqual(self.e.get_progress()['local_operation'],'QUALITY_EVALUATION')
    self.assertRaisesRegex(AdmissionBlocked,'LOCAL_JOB_BUSY',self.assemble);self.e.cancel()
   finally:proceed.set()
   self.assertRaisesRegex(AdmissionBlocked,'CANCELLED',fut.result,timeout=5)
 def test_assembly_midstream_guard(self):
  count=0
  def guard():
   nonlocal count
   count+=1
   if count==4:raise AdmissionBlocked('CANCELLED')
  self.assertRaisesRegex(AdmissionBlocked,'CANCELLED',assemble,self.inp,self.rows,self.dst/'output.rgb',width=16,height=16,expected_frames=4,expected_sha256=self.sha,guard=guard)
  self.assertFalse((self.dst/'output.rgb').exists());self.assertFalse(list(self.dst.glob('.v821-assemble-*')))
 def test_eval_wrong_digest(self):
  self.assertRaisesRegex(GuardError,'MEDIA_INPUT_NOT_VERIFIED',self.e.evaluate_existing,self.src,'0'*64,16,16,4)
 def test_cleanup_respects_live_lock(self):
  import fcntl
  out=self.dst/'out.mp4';tmp=self.dst/'.out.mp4.v821.partial';lock=self.dst/'.out.mp4.v821.lock';tmp.write_bytes(b'pending');tmp.chmod(0o600)
  fd=os.open(lock,os.O_CREAT|os.O_RDWR,0o600)
  try:
   fcntl.flock(fd,fcntl.LOCK_EX);self.assertFalse(recover_partial(out,wait=.05));self.assertTrue(tmp.exists())
  finally:os.close(fd)
  self.assertTrue(recover_partial(out));self.assertFalse(tmp.exists())
 def test_cleanup_after_atomic_link(self):
  out=self.dst/'out.mp4';tmp=self.dst/'.out.mp4.v821.partial';lock=self.dst/'.out.mp4.v821.lock';lock.touch(mode=0o600);tmp.write_bytes(b'committed');tmp.chmod(0o600);os.link(tmp,out)
  self.assertTrue(recover_partial(out));self.assertFalse(tmp.exists());self.assertEqual(out.read_bytes(),b'committed')
 def test_cleanup_rejects_symlink(self):
  out=self.dst/'out.mp4';tmp=self.dst/'.out.mp4.v821.partial';lock=self.dst/'.out.mp4.v821.lock';lock.touch(mode=0o600);tmp.symlink_to(self.src)
  self.assertFalse(recover_partial(out));self.assertTrue(tmp.is_symlink());self.assertEqual(hashlib.sha256(self.src.read_bytes()).hexdigest(),self.sha)
if __name__=='__main__':unittest.main()
