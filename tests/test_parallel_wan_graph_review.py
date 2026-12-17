"""Static source and custody checks using the exact private archived inputs."""
import copy, json, os, unittest
from pathlib import Path
from studio.wan_runtime_audit import check_node_inventory
from tools.parallel_wan_graph_review import review, validate_graph, model_receipt

class ChoiceRegression(unittest.TestCase):
    def test_allowed_choice(self):
        graph={'1':{'class_type':'Loader','inputs':{'dtype':'default'}}}
        inventory={'Loader':{'input':{'required':{'dtype':[['default','fp8']]}},'output':['MODEL']}}
        self.assertEqual(check_node_inventory(graph,inventory)['problems'],[])
        graph['1']['inputs']['dtype']='unknown'
        self.assertEqual(check_node_inventory(graph,inventory)['problems'],['1:dtype:CHOICE_UNAVAILABLE'])

@unittest.skipUnless(all(os.environ.get(k) for k in ('TWS_COMFY_ARCHIVE','TWS_MODEL_MANIFEST','TWS_REFERENCE')),'Exact archived inputs required')
class StaticReview(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest=Path(os.environ['TWS_MODEL_MANIFEST']);cls.report=review(os.environ['TWS_COMFY_ARCHIVE'],os.environ['TWS_REFERENCE'],cls.manifest)
    def test_frozen_graph(self):
        r=self.report;self.assertEqual((r['nodes'],r['classes'],r['links']),(12,11,13));self.assertEqual(r['shape']['latent'],[1,48,61,64,36]);self.assertEqual((r['segments'],r['model_bytes']),(519,18144966705));self.assertFalse(r['dispatch_allowed']);self.assertFalse(r['live_object_info_verified'])
    def test_bad_port(self):
        g=copy.deepcopy(self.report['graph']);g['55']['inputs']['vae']=['37',0]
        with self.assertRaisesRegex(ValueError,'PORT_TYPE_MISMATCH'):validate_graph(g,self.report['inventory'])
    def test_disconnected_graph(self):
        g=copy.deepcopy(self.report['graph']);g['100']=copy.deepcopy(g['56'])
        with self.assertRaisesRegex(ValueError,'DISCONNECTED'):validate_graph(g,self.report['inventory'])
    def test_cycle(self):
        g=copy.deepcopy(self.report['graph']);g['48']['inputs']['model']=['48',0]
        with self.assertRaisesRegex(ValueError,'CYCLE'):validate_graph(g,self.report['inventory'])
    def test_changed_segment_boundary(self):
        d=json.loads(self.manifest.read_text());d['models']['UMT5']['parts'][1]['start']+=1
        with self.assertRaisesRegex(ValueError,'STAGE_RANGE_COVERAGE'):model_receipt(d)
    def test_changed_model_pin(self):
        d=json.loads(self.manifest.read_text());d['models']['TI2V']['publisher_pin']['sha256']='0'*64
        with self.assertRaisesRegex(ValueError,'STAGE_PUBLISHER_PIN'):model_receipt(d)
