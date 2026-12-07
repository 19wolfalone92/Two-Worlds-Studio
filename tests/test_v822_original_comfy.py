"""Tests of the physical original Studio modules, not extracted AST/shims.
No generation: the reference image below is only a validation fixture.
"""
import tempfile,unittest
from pathlib import Path
from PIL import Image
from studio.comfy_neural import MODEL_FILES,NEGATIVE,wan22_workflow,generate,NeuralBlocked,_server
from studio.v818_engine import Config,ComfyUIBackend,Unsupported,AdmissionBlocked
from studio.v822_resource_governor import PlannedInferenceEngine
from test_v818 import config

class PhysicalBridgeTests(unittest.TestCase):
    def setUp(self):self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
    def tearDown(self):self.tmp.cleanup()
    def test_graph_49(self):self.graph(49)
    def test_graph_121(self):self.graph(121)
    def test_graph_241(self):self.graph(241)
    def graph(self,frames):
        c=Config.parse(config(NEGATIVE_PROMPT=NEGATIVE,FRAME_COUNT=frames));b=ComfyUIBackend();r=b.prepare_workflow(c,'ref.png');self.assertEqual(r['graph'],wan22_workflow('ref.png',c['PROMPT'],c['SEED'],width=576,height=1024,frames=frames,steps=20));self.assertEqual(r['status'],'GRAPH_PREPARED_NO_EXECUTION');self.assertEqual(r['graph']['55']['inputs']['length'],frames);self.assertEqual(r['graph']['39']['inputs']['vae_name'],MODEL_FILES['wan22-5b'][1])
    def test_bad_path(self):
        c=Config.parse(config(NEGATIVE_PROMPT=NEGATIVE));self.assertRaises(ValueError,ComfyUIBackend().prepare_workflow,c,'../ref.png')
    def test_bad_negative(self):self.assertRaises(Unsupported,ComfyUIBackend().prepare_workflow,Config.parse(config()),'ref.png')
    def test_no_remote_server(self):self.assertRaises(ValueError,_server,'http://example.org:8188')
    def test_original_dryrun_no_output(self):
        ref=self.root/'ref.png';Image.new('RGB',(576,1024),(64,128,160)).save(ref);out=self.root/'out.mp4'
        kwargs=dict(reference=ref,output=out,prompt='A fox moves gently across a forest.',seed=42,host='http://127.0.0.1:8188',width=576,height=1024,frames=49,steps=20,timeout=60,execute=False)
        self.assertRaises(NeuralBlocked,generate,'wan22-5b',**kwargs)
        r=generate('wan22-5b',**kwargs,accepted_license=True);self.assertEqual(r['status'],'PLANNED_NO_GPU');self.assertFalse(r['gpu_executed']);self.assertFalse(out.exists())
    def test_inference_entry_points_still_blocked(self):
        e=PlannedInferenceEngine(Config.parse(config(NEGATIVE_PROMPT=NEGATIVE)),self.root)
        for f in (e.load_model,e.generate_image,e.generate_video):self.assertRaises(AdmissionBlocked,f)
