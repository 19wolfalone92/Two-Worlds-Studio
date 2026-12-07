import hashlib, pathlib, tempfile, unittest
from studio.v821_segments import assemble
from studio.v818_engine import GuardError
P=pathlib.Path
class SegmentTests(unittest.TestCase):
 def setUp(self):
  self.t=tempfile.TemporaryDirectory();self.root=P(self.t.name)/'in';self.dst=P(self.t.name)/'out';self.root.mkdir(mode=0o700);self.dst.mkdir(mode=0o700);self.output=self.dst/'out.rgb';self.seq=[bytes([i])*12 for i in range(5)];self.h=hashlib.sha256(b''.join(self.seq)).hexdigest();self.rows=[self.seg('one',0,self.seq[:3]),self.seg('two',2,self.seq[2:])]
 def tearDown(self):self.t.cleanup()
 def seg(self,name,start,frames):
  raw=b''.join(frames);p=self.root/name;p.write_bytes(raw);p.chmod(0o600);return {'file':name,'frames':len(frames),'sha256':hashlib.sha256(raw).hexdigest(),'start':start}
 def run_assembly(self):return assemble(self.root,self.rows,self.output,width=2,height=2,expected_frames=5,expected_sha256=self.h)
 def reject(self,reason):self.assertRaisesRegex(GuardError,reason,self.run_assembly);self.assertFalse(self.output.exists());self.assertFalse(list(self.dst.glob('.v821-assemble-*')))
 def test_exact(self):self.assertEqual(self.run_assembly()['frames'],5);self.assertEqual(self.output.read_bytes(),b''.join(self.seq))
 def test_bad_overlap(self):self.rows[1]=self.seg('two',2,[b'x'*12,*self.seq[3:]]);self.reject('OVERLAP_MISMATCH')
 def test_bad_hash(self):self.rows[1]['sha256']='0'*64;self.reject('SEGMENT_DIGEST')
 def test_order(self):self.rows.reverse();self.reject('SEGMENT_ORDER')
 def test_duplicate(self):self.rows[1]['file']='one';self.reject('DUPLICATE_SEGMENT')
 def test_output_hash(self):self.h='f'*64;self.reject('OUTPUT_DIGEST_OR_COUNT')
 def test_overwrite(self):self.run_assembly();self.assertRaisesRegex(GuardError,'OUTPUT_EXISTS',self.run_assembly)
 def test_resume_stale(self):
  q=self.dst/'.v821-assemble-orphan';q.write_bytes(b'partial');q.chmod(0o600);self.run_assembly();self.assertFalse(q.exists())
 def test_short(self):p=self.root/'two';p.write_bytes(b'bad');self.reject('SEGMENT_SIZE_OR_CUSTODY')
if __name__=='__main__':unittest.main()
