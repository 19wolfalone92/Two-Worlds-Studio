import tempfile, unittest
from pathlib import Path
from studio.wan_runtime_audit import audit,check_node_inventory

class RuntimeAudit(unittest.TestCase):
    def test_missing_models_never_grants_admission(self):
        with tempfile.TemporaryDirectory() as d:
            r=audit(Path(d),source_commit='0'*40,source_tree='1'*40)
        self.assertFalse(r['dispatch_allowed']);self.assertFalse(r['source']['intent_matches_observed'])
        self.assertEqual([x['status'] for x in r['models']],['MISSING']*3)
        self.assertFalse(r['runtime']['transitive_dependencies_verified'])
    def test_symlink_root_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'link';p.symlink_to(d,target_is_directory=True)
            with self.assertRaisesRegex(ValueError,'MODEL_ROOT'):audit(p,source_commit='0'*40,source_tree='1'*40)
    def test_inventory_links_and_widget_range(self):
        g={'1':{'class_type':'A','inputs':{'count':3}},'2':{'class_type':'B','inputs':{'value':['1',0]}}}
        i={'A':{'input':{'required':{'count':['INT',{'min':1,'max':3}]}},'output':['IMAGE']},'B':{'input':{'required':{'value':['IMAGE']}},'output':[]}}
        self.assertEqual(check_node_inventory(g,i)['status'],'PASS_OFFLINE_SIGNATURES_ONLY')
        self.assertFalse(check_node_inventory(g,i)['runtime_attested'])
        g['1']['inputs']['count']=4;g['2']['inputs']['value']=['1',1]
        self.assertEqual(len(check_node_inventory(g,i)['problems']),2)
