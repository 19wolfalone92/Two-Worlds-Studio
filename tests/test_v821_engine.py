import hashlib,pathlib,tempfile,unittest,os,sys,time,concurrent.futures
from unittest.mock import patch
from test_v818 import config
from studio.v818_engine import Config, AdmissionBlocked, GuardError, GIB
from studio.v821_engine_extensions import MediaEngine,MEDIA_OPERATIONS
class MediaTests(unittest.TestCase):
 def setUp(self):
  self.t=tempfile.TemporaryDirectory();self.p=pathlib.Path(self.t.name);self.e=MediaEngine(Config.parse(config(RESOURCE_BUDGET={'max_ram_bytes':2*GIB,'max_vram_bytes':0,'min_free_disk_bytes':8*1024**2,'max_seconds':20})),self.p)
 def tearDown(self):self.t.cleanup()
 def test_inference_still_blocked(self):
  for f in [self.e.load_model,self.e.generate_image,self.e.generate_video]:self.assertRaises(AdmissionBlocked,f)
  for op in ['TEXT_TO_IMAGE','TEXT_TO_VIDEO','CHARACTER_CONSISTENCY','UPSCALING']:
   self.assertFalse(self.e.media_plan(op,576,1024,49)['local_admitted'])
 def test_provenance(self):
  p=self.p/'input.rgb';raw=bytes((i%255 for i in range(32*32*3*3)));p.write_bytes(raw);h=hashlib.sha256(raw).hexdigest();r=self.e.encode_existing(p,self.p/'out.mp4',h,32,32,3);self.assertEqual(r['decoded_sha256'],h);self.assertFalse(r['inference_performed']);self.assertEqual(r['provenance'],'EXISTING_RGB24_POSTPROCESS')
 def test_cancelled(self):
  self.e.cancel();self.assertRaises(AdmissionBlocked,self.e.media_plan,'VIDEO_ENCODING',576,1024,49)
 def test_bad_geometry(self):self.assertRaises(GuardError,self.e.media_plan,'VIDEO_ENCODING',0,1024,49)
 def test_resource_provenance(self):
  r=self.e.media_plan('VIDEO_ENCODING',576,1024,49);self.assertIsNone(r['neural_ram']);self.assertIsNone(r['neural_vram']);self.assertFalse(r['live_admitted']);self.assertEqual(r['calculated_rgb24_bytes'],86704128)
 def test_low_budget(self):
  e=MediaEngine(Config.parse(config(RESOURCE_BUDGET={'max_ram_bytes':128*1024**2,'max_vram_bytes':0,'min_free_disk_bytes':0,'max_seconds':20})),self.p);self.assertFalse(e.media_plan('VIDEO_ENCODING',576,1024,49)['local_admitted'])
 def test_live_cancel_and_concurrency(self):
  p=self.p/'input.rgb';raw=b'x'*(32*32*3*3);p.write_bytes(raw);h=hashlib.sha256(raw).hexdigest();shimdir=self.p/'bin';shimdir.mkdir(mode=0o700);marker=self.p/'marker';shim=shimdir/'ffmpeg';shim.write_text('#!'+sys.executable+'\nimport pathlib,time\npathlib.Path('+repr(str(marker))+').touch()\ntime.sleep(60)\n');shim.chmod(0o700)
  with patch.dict(os.environ,{'PATH':str(shimdir)+os.pathsep+os.environ['PATH']}),concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
   fut=pool.submit(self.e.encode_existing,p,self.p/'out.mp4',h,32,32,3)
   until=time.monotonic()+8
   while not marker.exists() and not fut.done() and time.monotonic()<until:time.sleep(.025)
   self.assertTrue(marker.exists());self.assertEqual(self.e.get_progress()['local_media_status'],'RUNNING')
   self.assertRaisesRegex(AdmissionBlocked,'LOCAL_JOB_BUSY',self.e.encode_existing,p,self.p/'other.mp4',h,32,32,3)
   self.e.cancel();self.assertRaisesRegex(AdmissionBlocked,'CANCELLED',fut.result,timeout=10)
   self.assertEqual(self.e.get_progress()['local_media_status'],'CANCELLED');self.assertFalse((self.p/'out.mp4').exists());self.assertFalse(list(self.p.glob('*.partial')))
if __name__=='__main__':unittest.main()
