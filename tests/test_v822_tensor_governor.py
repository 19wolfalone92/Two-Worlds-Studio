import hashlib,json,struct,tempfile,unittest
from pathlib import Path
import numpy as np
from safetensors.numpy import save_file,load_file
from studio.v818_engine import Config,GuardError,GIB
from studio.v822_tensor_stream import verify_fp32
from studio.v822_resource_governor import *
from test_v818 import config

class TensorTests(unittest.TestCase):
    def setUp(self):
        self.t=tempfile.TemporaryDirectory();self.root=Path(self.t.name);self.p=self.root/'a.safetensors'
    def tearDown(self): self.t.cleanup()
    def sha(self):return hashlib.sha256(self.p.read_bytes()).hexdigest()
    def fixture(self):
        a=np.arange(4096,dtype=np.float32).reshape(16,256);save_file({'a':a,'empty':np.empty((0,),dtype=np.float32)},str(self.p));return a
    def test_exact(self):
        a=self.fixture();r=verify_fp32(self.p,self.sha(),chunk_bytes=68);self.assertEqual(r['tensors']['a']['sha256'],hashlib.sha256(a.tobytes()).hexdigest());self.assertEqual(r['tensors']['empty']['bytes'],0);self.assertFalse(r['inference_performed'])
    def test_digest(self):
        self.fixture();self.assertRaises(GuardError,verify_fp32,self.p,'0'*64)
    def test_corruption(self):
        self.fixture();sha=self.sha();with_data=bytearray(self.p.read_bytes());with_data[-1]^=1;self.p.write_bytes(with_data);self.assertRaises(GuardError,verify_fp32,self.p,sha)
    def test_nonfinite(self):
        save_file({'a':np.array([np.nan],np.float32)},str(self.p));self.assertRaisesRegex(GuardError,'NONFINITE',verify_fp32,self.p,self.sha())
    def test_wrong_dtype(self):
        save_file({'a':np.array([1],np.float16)},str(self.p));self.assertRaisesRegex(GuardError,'UNSUPPORTED',verify_fp32,self.p,self.sha())
    def test_trailing(self):
        self.fixture();self.p.write_bytes(self.p.read_bytes()+b'xxxx');self.assertRaises(GuardError,verify_fp32,self.p,self.sha())
    def test_duplicate_key(self):
        h=b'{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}';self.p.write_bytes(struct.pack('<Q',len(h))+h+b'\0'*4);self.assertRaises(GuardError,verify_fp32,self.p,self.sha())
    def test_symlink(self):
        self.fixture();link=self.root/'link';link.symlink_to(self.p);self.assertRaises(OSError,verify_fp32,link,self.sha())
    def test_cancel(self):
        self.fixture();n=[0]
        def guard():
            n[0]+=1
            if n[0]>2:raise GuardError('CANCELLED')
        self.assertRaisesRegex(GuardError,'CANCELLED',verify_fp32,self.p,self.sha(),chunk_bytes=64,guard=guard)
    def test_unknown_precision_and_chunk(self):
        self.fixture();self.assertRaises(GuardError,verify_fp32,self.p,self.sha(),chunk_bytes=3)

class GovernorTests(unittest.TestCase):
    def setUp(self):self.c=Config.parse(config());self.av={'effective_available_ram_bytes':16*GIB,'free_disk_bytes':40*GIB};self.stages=[StageEnvelope(s,Quantity(GIB,'MEASURED'),Quantity(0,'MEASURED'),Quantity(GIB,'CALCULATED')) for s in STAGES]
    def plan(self,stages=None,av=None):return stage_plan(self.c,self.av if av is None else av,self.stages if stages is None else stages,ram_reserve=GIB,disk_reserve=GIB)
    def test_no_dispatch_even_fit(self):
        r=self.plan();self.assertTrue(r['resource_fit_estimate']);self.assertFalse(r['dispatch_allowed']);self.assertEqual(r['permit_balance'],'UNKNOWN')
    def test_unknown(self):
        self.stages[3]=StageEnvelope(STAGES[3],Quantity(None,'UNKNOWN'),Quantity(0,'MEASURED'),Quantity(GIB,'CALCULATED'));self.assertFalse(self.plan()['resource_fit_estimate'])
    def test_low_ram(self):self.assertFalse(self.plan(av={**self.av,'effective_available_ram_bytes':GIB})['resource_fit_estimate'])
    def test_disk_reserve(self):self.assertFalse(self.plan(av={**self.av,'free_disk_bytes':20*GIB})['resource_fit_estimate'])
    def test_no_gpu(self):
        self.stages[2]=StageEnvelope(STAGES[2],Quantity(GIB,'MEASURED'),Quantity(GIB,'HISTORICAL'),Quantity(GIB,'CALCULATED'));self.assertFalse(self.plan()['resource_fit_estimate'])
    def test_order(self):self.assertRaises(GuardError,self.plan,list(reversed(self.stages)))
    def test_provenance(self):self.assertRaises(GuardError,Quantity,1,'UNKNOWN');self.assertRaises(GuardError,Quantity,None,'MEASURED')
    def test_native_shapes(self):
        self.assertEqual(geometry(self.c)['shape'],[1,48,13,64,36]);c=Config.parse(config(FRAME_COUNT=241));self.assertEqual(geometry(c)['shape'],[1,48,61,64,36]);self.assertEqual(geometry(c)['rgb24_bytes'],426442752)
    def test_frozen_minima(self):
        self.assertFalse(frozen_pair_limits({'effective_available_ram_bytes':4*GIB,'free_disk_bytes':29*GIB})['ram_pass']);self.assertFalse(frozen_pair_limits(self.av)['dispatch_allowed'])
