"""Direct calls to the restored production functions must fail before model/provider activity."""
import importlib
import inspect
import json
from pathlib import Path
import unittest
from unittest.mock import Mock

class ModelBoundaries(unittest.TestCase):
    def test_denial_before_inputs_or_provider(self):
        targets = {
            'studio.kaggle_flux': [('GPUImageSession.__init__', {}), ('GPUImageSession.render', {})],
            'studio.offline_media': [('_load_flux', {}), ('real_image', {}), ('_load_qwen', {}), ('real_voice', {})],
            'studio.neural_motion': [(n,{}) for n in ('stage_weights','encode_directions','load_pipeline','render_clip')],
            'studio.neural_character': [(n,{}) for n in ('generate_take','_render_echo','_render_wan')],
            'studio.wan_animate2_run': [('generate',{'execute':True})],
            'studio.cloudflare_flux': [('request_image',{}),('render_one',{})],
            'studio.kaggle_shorts_worker': [('run_job',{'phase':'image'}),('run_job',{'phase':'voice'})],
            'studio.russian_qwen_tts': [('_get_model',{}),('synthesize',{})],
            'studio.kokoro_tts': [('synthesize',{})],
            'studio.subtitle_align': [('align_voice',{})],
            'studio.autonomous_factory': [('run_story',{'images':True,'voices':False}),('run_story',{'images':False,'voices':True})],
        }
        for module, functions in targets.items():
            for name, overrides in functions:
                with self.subTest(module=module,function=name,overrides=overrides):
                    fn=importlib.import_module(module)
                    for part in name.split('.'):
                        fn=getattr(fn,part)
                    signature=inspect.signature(fn)
                    args={k: overrides.get(k, None) for k,p in signature.parameters.items() if p.default is inspect.Parameter.empty or k in overrides}
                    with self.assertRaisesRegex(RuntimeError,'BLOCKED_AUTHORITATIVE_COMPUTE_LEASE_REQUIRED'):
                        fn(**args)

    def test_guard_dependency_packaged(self):
        from studio.kaggle_api import FILES
        from studio.kaggle_neural_video import FILESET
        from studio.kaggle_shorts import SOURCES
        for paths in (FILES, FILESET, SOURCES):
            self.assertIn('studio/v823_admission.py',paths)
