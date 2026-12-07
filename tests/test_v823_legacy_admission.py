"""RED/GREEN with non-networking tripwires; never runs a model.

These tests prove only that the recovered legacy client cannot admit work or
accept a late result while the authoritative controller is unavailable.
"""
import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from PIL import Image
from studio.comfy_neural import ComfyLocal, NeuralBlocked, generate, main, wan22_workflow


class TransportReached(RuntimeError):
    pass


class Tripwire:
    def __init__(self):
        self.calls = 0

    def __getattr__(self, _):
        def stop(*args, **kwargs):
            self.calls += 1
            raise TransportReached('would contact backend')
        return stop


class LegacyAdmissionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.ref = self.root / 'reference.png'
        Image.new('RGB', (288,512), (80,120,160)).save(self.ref)
        self.out = self.root / 'output.mp4'
        self.tripwire = Tripwire()
        self.client = ComfyLocal('http://127.0.0.1:8188', opener=self.tripwire)
        self.args = dict(reference=self.ref,output=self.out,prompt='A fox moves through a forest.',
                         seed=1,host='http://127.0.0.1:8188',width=576,height=1024,frames=49,
                         steps=20,timeout=60,execute=True,accepted_license=True,client=self.tripwire)
        self.graph = wan22_workflow('reference.png', self.args['prompt'], 1, frames=49, steps=20)

    def denied(self, fn, *args, **kwargs):
        with self.assertRaises(NeuralBlocked):
            fn(*args, **kwargs)
        self.assertEqual(self.tripwire.calls, 0)
        self.assertFalse(self.out.exists())
        self.assertFalse(self.out.with_suffix('.receipt.json').exists())

    def test_direct_generate_custom_client(self):
        self.denied(generate,'wan22-5b',**self.args)

    def test_direct_submit(self):
        self.denied(self.client.submit,self.graph)

    def test_direct_upload(self):
        self.denied(self.client.upload_image,self.ref)

    def test_generic_post(self):
        self.denied(self.client.json,'/prompt',{'prompt':self.graph})

    def test_raw_post(self):
        self.denied(self.client._read,'/prompt',data=b'{}')

    def test_generic_get_not_an_alternate_route(self):
        self.denied(self.client._read,'/history')

    def test_late_result(self):
        self.denied(self.client.result,'a'*36,max_wait=1,poll_s=0)

    def test_late_download(self):
        job={'outputs':{'58':{'videos':[{'type':'output','filename':'output.mp4','subfolder':''}]}}}
        self.denied(self.client.download_video,job,self.out)

    def test_payload_substitution_and_retry(self):
        self.graph['3']['inputs']['seed']=99
        for _ in range(2):
            self.denied(self.client.submit,self.graph)

    def test_dry_run_unchanged(self):
        r=generate('wan22-5b',**{**self.args,'execute':False})
        self.assertEqual(r['status'],'PLANNED_NO_GPU')
        self.assertFalse(r['gpu_executed']);self.assertEqual(self.tripwire.calls,0)

    def test_truthy_execution_value_never_grants(self):
        self.denied(generate,'wan22-5b',**{**self.args,'execute':1})
