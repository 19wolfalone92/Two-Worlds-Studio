import hashlib,json,tempfile,unittest
from pathlib import Path
import numpy as np
from safetensors.numpy import save_file
from studio.v818_engine import GuardError
from studio.v823_weight_manifest import WeightPin,WAN, WAN_VAE,FLUX,inspect_pin,verify_shard_index

class ShardIndexTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name)
        self.pins=[]
        for i in [1,2]:
            name=f'model-{i}.safetensors';p=self.root/name;save_file({f'layer.{i}':np.ones((8,),np.float16)},str(p));self.pins.append(WeightPin('test/fixture','a'*40,name,p.stat().st_size,hashlib.sha256(p.read_bytes()).hexdigest()))
        self.doc={'weight_map':{f'layer.{i}':f'model-{i}.safetensors' for i in (1,2)},'metadata':{'total_size':32}}
        self.index=self.root/'index.json'
    def run_index(self,pins=None):
        self.index.write_text(json.dumps(self.doc));return verify_shard_index(self.root,self.index.name,hashlib.sha256(self.index.read_bytes()).hexdigest(),self.pins if pins is None else pins)
    def test_exact_shards(self):
        r=self.run_index();self.assertEqual(r['tensor_count'],2);self.assertEqual(r['payload_bytes'],32);self.assertFalse(r['inference_performed'])
    def test_wrong_tensor_mapping(self):
        self.doc['weight_map']={'layer.1':'model-2.safetensors','layer.2':'model-1.safetensors'};self.assertRaisesRegex(GuardError,'INDEX_TENSOR_MAP',self.run_index)
    def test_missing_shard(self):
        (self.root/'model-2.safetensors').unlink();self.assertRaisesRegex(GuardError,'INDEX_TENSOR_MAP',self.run_index)
    def test_corrupt_same_size(self):
        p=self.root/'model-2.safetensors';b=bytearray(p.read_bytes());b[-1]^=1;p.write_bytes(b);self.assertRaises(GuardError,self.run_index)
    def test_extra_shard(self):
        self.assertRaisesRegex(GuardError,'INDEX_SHARD_SET',self.run_index,self.pins+[self.pins[0]])
    def test_wrong_revision(self):
        p=self.pins[1];self.pins[1]=WeightPin(p.repo,'b'*40,p.path,p.size,p.sha256);self.assertRaisesRegex(GuardError,'INDEX_SHARD_SET',self.run_index)
    def test_path_escape(self):
        self.doc['weight_map']['layer.1']='../model-1.safetensors';self.assertRaises(GuardError,self.run_index)
    def test_symlink(self):
        p=self.root/'model-2.safetensors';q=self.root/'original';p.rename(q);p.symlink_to(q);self.assertRaisesRegex(GuardError,'MODEL_SYMLINK',self.run_index)
    def test_total_size(self):
        self.doc['metadata']['total_size']=33;self.assertRaisesRegex(GuardError,'INDEX_TOTAL_SIZE',self.run_index)
    def test_index_digest(self):
        self.index.write_text(json.dumps(self.doc));self.assertRaisesRegex(GuardError,'INDEX_DIGEST',verify_shard_index,self.root,self.index.name,'0'*64,self.pins)
    def test_duplicate_index_key(self):
        self.index.write_text('{"weight_map":{"a":"model-1.safetensors","a":"model-2.safetensors"}}');self.assertRaises(GuardError,verify_shard_index,self.root,self.index.name,hashlib.sha256(self.index.read_bytes()).hexdigest(),self.pins)
    def test_missing_actual_model_is_not_verified(self):
        self.assertEqual(inspect_pin(self.root,WAN_VAE)['status'],'MISSING')
        self.assertEqual(len(WAN),3);self.assertEqual(len(FLUX),4)
