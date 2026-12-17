from dataclasses import asdict
import hashlib
import json
import struct
from pathlib import Path
import tempfile
import unittest
from studio.v823_weight_manifest import WeightPin
from studio.wan_stage_readiness import reconcile,inventory,_checked_read,verified_completed

H=lambda b:hashlib.sha256(b).hexdigest()

class StageReadiness(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.pin=WeightPin('fixture/repo','a'*40,'fixture.safetensors',5,H(b'abcde'))
        self.rows=[{'name':'one.bin','bytes':2,'sha256':H(b'ab')},{'name':'two.bin','bytes':3,'sha256':H(b'cde')}]
        self.stage={'models':{'fixture':{'pin':asdict(self.pin),'volumes':self.rows}}}
        self.source={'models':{'fixture':{'publisher_pin':asdict(self.pin),'whole_sha256':self.pin.sha256,'bytes_read':5,'parts_verified':2,'parts':[{'name':r['name'],'size':r['bytes'],'sha256':r['sha256'],'start':a,'end':b,'source_id':f'source-{i}'} for i,(r,a,b) in enumerate(zip(self.rows,[0,2],[2,5]))]}}}
    def records(self):return reconcile(self.stage,self.source,{'fixture':self.pin})
    def plan(self,free=100):return inventory(self.records(),[self.root],free_bytes=free,reserve_bytes=10)
    def test_exact_original_order(self):self.assertEqual([x['start'] for x in self.records()['fixture']],[0,2])
    def test_legacy_vae_receipt_exact_size_and_digest(self):
        stage={'models':{'VAE':self.stage['models']['fixture']}}
        origin=self.source['models']['fixture'];origin['publisher_pin']={'size':5,'sha256':self.pin.sha256}
        source={'models':{'VAE':origin}}
        self.assertEqual(len(reconcile(stage,source,{'VAE':self.pin})['VAE']),2)
        origin['publisher_pin']['sha256']='0'*64
        with self.assertRaisesRegex(ValueError,'PIN'):reconcile(stage,source,{'VAE':self.pin})
    def test_wrong_range_rejected(self):
        self.source['models']['fixture']['parts'][1]['start']=3
        with self.assertRaisesRegex(ValueError,'RANGE'):self.records()
    def test_wrong_pin_rejected(self):
        self.stage['models']['fixture']['pin']['size']=6
        with self.assertRaisesRegex(ValueError,'PIN'):self.records()
    def test_duplicate_name_rejected(self):
        self.rows[1]['name']='one.bin'
        with self.assertRaisesRegex(ValueError,'SCHEMA'):self.records()
    def test_partial_then_resume(self):
        (self.root/'one.bin').write_bytes(b'ab');a=self.plan()
        self.assertEqual(a['remaining_transfer_bytes'],3);self.assertEqual(a['models']['fixture']['verified_local_names'],['one.bin'])
        (self.root/'two.bin').write_bytes(b'cde');b=self.plan()
        self.assertEqual(b['remaining_transfer_bytes'],0);self.assertEqual(b['local_segment_bytes'],5)
        self.assertFalse(b['assembly_performed']);self.assertFalse(b['dispatch_allowed'])
    def test_corruption_after_prior_read_rejected(self):
        p=self.root/'one.bin';p.write_bytes(b'ab');self.plan();p.write_bytes(b'zz')
        with self.assertRaisesRegex(ValueError,'DIGEST'):self.plan()
    def test_symlink_rejected(self):
        (self.root/'outside').write_bytes(b'ab');(self.root/'one.bin').symlink_to(self.root/'outside')
        with self.assertRaisesRegex(ValueError,'UNSAFE_PATH'):self.plan()
    def test_budget_counts_transfer_assembly_and_reserve(self):
        self.assertFalse(self.plan(19)['same_filesystem_fit_estimate']);self.assertTrue(self.plan(20)['same_filesystem_fit_estimate'])
        (self.root/'one.bin').write_bytes(b'ab');self.assertEqual(self.plan()['same_filesystem_additional_bytes'],18)
    def test_manifest_digest_required(self):
        p=self.root/'manifest.json';p.write_bytes(b'{}');self.assertEqual(_checked_read(p,H(b'{}'),10),{})
        with self.assertRaisesRegex(ValueError,'DIGEST'):_checked_read(p,'0'*64,10)
    def test_verified_final_model_skips_all_transfer_and_assembly(self):
        cache=self.root/'cache';cache.mkdir(mode=0o700)
        header=json.dumps({'sample':{'dtype':'F32','shape':[1],'data_offsets':[0,4]}}).encode()
        header+=b' '*(-len(header)%8)
        raw=struct.pack('<Q',len(header))+header+struct.pack('<f',1.)
        pin=WeightPin('fixture/repo','a'*40,'fixture.safetensors',len(raw),H(raw))
        (cache/pin.sha256).write_bytes(raw)
        receipt=verified_completed(cache,{'fixture':pin})
        rows={'fixture':[{'name':'absent.bin','bytes':len(raw),'sha256':H(raw),'source_id':'source'}]}
        r=inventory(rows,[self.root],free_bytes=10,reserve_bytes=10,completed=receipt)
        self.assertEqual(r['remaining_transfer_bytes'],0);self.assertEqual(r['remaining_assembly_bytes'],0)
        self.assertEqual(r['verified_assembled_bytes'],len(raw));self.assertTrue(r['same_filesystem_fit_estimate'])
        self.assertFalse(r['dispatch_allowed'])
        (cache/pin.sha256).write_bytes(b'x'*len(raw))
        with self.assertRaises(ValueError):verified_completed(cache,{'fixture':pin})
    def test_identical_duplicate_not_double_counted(self):
        p=self.root/'other';p.mkdir();(p/'one.bin').write_bytes(b'ab');(self.root/'one.bin').write_bytes(b'ab')
        r=inventory(self.records(),[self.root,p],free_bytes=100,reserve_bytes=10)
        self.assertEqual(r['local_segment_bytes'],2);self.assertEqual(r['models']['fixture']['duplicates_checked'],1)

if __name__=='__main__':unittest.main()
