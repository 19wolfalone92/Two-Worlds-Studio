"""Local software/media contracts only. No neural or provider operation."""
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from PIL import Image
from studio.comfy_neural import generate, wan22_workflow, _probe, NeuralBlocked, import_take, NEGATIVE
from studio.model_install import inventory, install
from studio.v823_weight_manifest import WAN, WAN_VAE
from studio.v818_engine import ComfyUIBackend, Config
from studio.v822_resource_governor import geometry
from test_v818 import config

PROMPT = 'A cinematic landscape with coherent natural movement and light.'

class LocalMedia:
    def __init__(self, path): self.path=path
    def upload_image(self, path): return 'locked.png'
    def submit(self, graph): return 'local_fixture'
    def result(self, *a, **k): return {}
    def download_video(self, *a): return {'temporary': self.path}

class Contracts(unittest.TestCase):
    def setUp(self):
        t=tempfile.TemporaryDirectory(); self.addCleanup(t.cleanup); self.root=Path(t.name)
    def args(self,w,h,profile):
        ref=self.root/'ref.png'; Image.new('RGB',(w,h),(30,50,80)).save(ref)
        return dict(model='wan22-5b',reference=ref,output=self.root/'result.mp4',prompt=PROMPT,seed=1,host='http://127.0.0.1:8188',width=w,height=h,frames=17,steps=20,timeout=60,execute=False,accepted_license=True,profile=profile)
    def media(self,w,h):
        f=self.root/'fixture.mp4'
        subprocess.run(['ffmpeg','-v','error','-f','lavfi','-i',f'color=blue:s={w}x{h}:r=24','-frames:v','17','-c:v','libx264','-threads','1',str(f)],check=True,timeout=30)
        return f
    def test_upstream_landscape_binding_and_no_full_hd_claim(self):
        c=Config.parse(config(NEGATIVE_PROMPT=NEGATIVE,WIDTH=1280,HEIGHT=704,FRAME_COUNT=241))
        graph=ComfyUIBackend().prepare_workflow(c,'locked.png')['graph']
        self.assertEqual(graph,wan22_workflow('locked.png',c['PROMPT'],c['SEED'],width=1280,height=704,frames=241,steps=20,profile='landscape720'))
        self.assertEqual(geometry(c)['shape'],[1,48,61,44,80])
        self.assertEqual(graph['55']['inputs']['length'],241)
        for w,h in [(1920,1080),(1920,1088),(1280,720)]:
            with self.assertRaises(ValueError):wan22_workflow('locked.png',PROMPT,1,width=w,height=h,profile='landscape720')
    def test_landscape_reference_and_execution_gate(self):
        args=self.args(1280,704,'landscape720')
        result=generate(**args);self.assertEqual(result['reference']['orientation'],'20:11')
        self.assertEqual(result['status'],'PLANNED_NO_GPU')
        with self.assertRaises(NeuralBlocked):generate(**{**args,'execute':True})
        Image.new('RGB',(576,1024)).save(args['reference'])
        with self.assertRaisesRegex(ValueError,'landscape'):generate(**args)
    def test_real_media_same_aspect_wrong_resolution_rejected(self):
        args=self.args(576,1024,'portrait'); clip=self.media(288,512)
        with patch('studio.comfy_neural.require_authoritative_execution'):
            with self.assertRaisesRegex(NeuralBlocked,'geometry and frame clock'):
                generate(**{**args,'execute':True,'client':LocalMedia(clip)})
        self.assertFalse(args['output'].exists());self.assertFalse(args['output'].with_suffix('.receipt.json').exists())
    def test_landscape_exact_media_contract_and_receipt(self):
        args=self.args(1280,704,'landscape720');clip=self.media(1280,704)
        with patch('studio.comfy_neural.require_authoritative_execution'):
            result=generate(**{**args,'execute':True,'client':LocalMedia(clip)})
        self.assertEqual(result['video']['frames'],17)
        self.assertEqual(result['requested_geometry'],[1280,704,17,'24'])
        proof=Path(result['receipt']); imported=import_take(args['output'],proof,args['reference'],duration=17/24)
        self.assertEqual(imported['native_video']['width'],1280)
        data=json.loads(proof.read_text()); data['requested_geometry'][0]=1920;proof.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError,'requested native geometry'):
            import_take(args['output'],proof,args['reference'],duration=17/24)
    def test_frozen_vae_profile_does_not_require_other_weights(self):
        (self.root/'models').mkdir()
        report=inventory('wan-vae-c1c2',self.root)
        self.assertEqual(len(report['files']),1)
        self.assertEqual(report['files'][0]['expected_sha256'],WAN_VAE.sha256)
        self.assertEqual(report['required_bytes'],1409400960)
        self.assertEqual(report['disk_reserve_bytes'],20*1024**3)
        with self.assertRaises(PermissionError):install('wan-vae-c1c2',self.root,accept_license=True,execute=True)
    def test_bad_checkpoint_is_not_installed_and_pins_exact(self):
        f=self.root/'models/vae/wan2.2_vae.safetensors';f.parent.mkdir(parents=True);f.write_bytes(b'wrong')
        entries=inventory('wan22-5b',self.root)['files']
        self.assertEqual({(e['repo'],e['remote_path'],e['revision'],e['expected_bytes'],e['expected_sha256']) for e in entries},{(p.repo,p.path,p.revision,p.size,p.sha256) for p in WAN})
        row=next(e for e in entries if e['present']);self.assertFalse(row['installed']);self.assertEqual(row['integrity'],'INVALID')
        with self.assertRaises(PermissionError):install('wan22-5b',self.root,accept_license=True,execute=True)
        self.assertEqual(f.read_bytes(),b'wrong')

if __name__=='__main__':unittest.main()
