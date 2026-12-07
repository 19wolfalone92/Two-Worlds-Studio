import hashlib, os, struct, tempfile, unittest
from pathlib import Path
import numpy as np
from safetensors.numpy import save_file
from studio.v818_engine import GuardError
from studio.v822_tensor_stream import verify_fp32

class TensorCustodyTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.p=Path(self.tmp.name)/'weights.safetensors'
        save_file({'a':np.arange(100,dtype=np.float32)},str(self.p))
        self.sha=hashlib.sha256(self.p.read_bytes()).hexdigest()
    def test_path_replaced_while_original_fd_still_readable(self):
        other=self.p.with_name('replacement');other.write_bytes(b'changed')
        calls=0
        def swap():
            nonlocal calls
            calls+=1
            if calls==2:os.replace(other,self.p)
        with self.assertRaisesRegex(GuardError,'TENSOR_(CHANGED|PATH_CHANGED)'):
            verify_fp32(self.p,self.sha,chunk_bytes=32,guard=swap)
    def test_inplace_mutation(self):
        calls=0
        def change():
            nonlocal calls
            calls+=1
            if calls==2:
                with self.p.open('r+b') as f:f.seek(-4,2);f.write(b'\0'*4)
        with self.assertRaises(GuardError):verify_fp32(self.p,self.sha,chunk_bytes=32,guard=change)
    def test_truncate_during_scan(self):
        calls=0
        def change():
            nonlocal calls
            calls+=1
            if calls==2:
                with self.p.open('r+b') as f:f.truncate(20)
        with self.assertRaises(GuardError):verify_fp32(self.p,self.sha,chunk_bytes=32,guard=change)

class WeightScanTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.p=Path(self.tmp.name)/'weights.safetensors'
    def verify(self,guard=None):
        from studio.v822_tensor_stream import verify_weight_file
        return verify_weight_file(self.p,hashlib.sha256(self.p.read_bytes()).hexdigest(),chunk_bytes=32,guard=guard)
    def raw(self,dtype,shape,offsets,payload):
        import json
        h=json.dumps({'a':{'dtype':dtype,'shape':shape,'data_offsets':offsets}}).encode()
        self.p.write_bytes(struct.pack('<Q',len(h))+h+payload)
    def test_real_torch_serializations(self):
        import torch
        from safetensors.torch import save_file
        for name in ['float32','float64','float16','bfloat16','float8_e4m3fn','float8_e5m2','uint8','int8','int32','int64','bool']:
            with self.subTest(dtype=name):
                a=torch.ones(100,dtype=getattr(torch,name));save_file({'a':a},str(self.p));r=self.verify()
                self.assertEqual(r['tensors']['a']['shape'],[100]);self.assertTrue(r['tensors']['a']['finite']);self.assertFalse(r['inference_performed'])
    def test_mixed_types_and_empty(self):
        import torch
        from safetensors.torch import save_file
        save_file({'f':torch.ones(11,dtype=torch.float16),'b':torch.ones(9,dtype=torch.bfloat16),'i':torch.arange(5),'z':torch.empty(0)},str(self.p));r=self.verify()
        self.assertEqual(set(r['tensors']),{'f','b','i','z'});self.assertEqual(r['tensors']['z']['bytes'],0)
    def test_fp16_infinity(self):
        self.raw('F16',[1],[0,2],b'\x00\x7c');self.assertRaisesRegex(GuardError,'NONFINITE',self.verify)
    def test_bf16_nan(self):
        self.raw('BF16',[1],[0,2],b'\xc0\x7f');self.assertRaisesRegex(GuardError,'NONFINITE',self.verify)
    def test_e4m3_finite_max(self):
        self.raw('F8_E4M3',[1],[0,1],b'\x7e');self.assertTrue(self.verify()['tensors']['a']['finite'])
    def test_e4m3_nan(self):
        for b in (b'\x7f',b'\xff'):
            self.raw('F8_E4M3',[1],[0,1],b);self.assertRaisesRegex(GuardError,'NONFINITE',self.verify)
    def test_e5m2_infinity_nan(self):
        for b in (b'\x7c',b'\x7d',b'\xfc',b'\xff'):
            self.raw('F8_E5M2',[1],[0,1],b);self.assertRaisesRegex(GuardError,'NONFINITE',self.verify)
    def test_invalid_bool(self):
        self.raw('BOOL',[1],[0,1],b'\x02');self.assertRaisesRegex(GuardError,'NONFINITE',self.verify)
    def test_unknown_dtype(self):
        self.raw('U4',[2],[0,1],b'\0');self.assertRaisesRegex(GuardError,'UNSUPPORTED',self.verify)
    def test_overflow_offsets(self):
        self.raw('F32',[1],[0,2**64],b'\0'*4);self.assertRaisesRegex(GuardError,'TENSOR_SIZE',self.verify)
    def test_bad_header_length(self):
        self.p.write_bytes(struct.pack('<Q',2**64-1)+b'\0'*4);self.assertRaisesRegex(GuardError,'HEADER_LENGTH',self.verify)
    def test_truncated_payload(self):
        self.raw('F32',[2],[0,8],b'\0'*4);self.assertRaisesRegex(GuardError,'TENSOR_SIZE',self.verify)
    def test_unbound_bytes(self):
        self.raw('F16',[1],[0,2],b'\0'*4);self.assertRaisesRegex(GuardError,'UNBOUND',self.verify)
    def test_bad_chunk(self):
        from studio.v822_tensor_stream import verify_weight_file
        self.raw('F64',[1],[0,8],b'\0'*8);self.assertRaises(GuardError,verify_weight_file,self.p,hashlib.sha256(self.p.read_bytes()).hexdigest(),chunk_bytes=4)
