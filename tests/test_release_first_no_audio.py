"""Physical FFmpeg regression, synthetic inputs only; no neural claim."""
import json, shutil, subprocess, unittest
from studio.landscape_master import export
from studio.release_gate import sha256
import test_v828_landscape_master as fixture

@unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'), 'FFmpeg required')
class SilentMasterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixture.LandscapeMasterTests.setUpClass()
        cls.addClassCleanup(fixture.LandscapeMasterTests.doClassCleanups)
        cls.src,cls.wav,cls.root=fixture.LandscapeMasterTests.src,fixture.LandscapeMasterTests.wav,fixture.LandscapeMasterTests.root
        cls.pin=sha256(cls.src)

    def test_explicit_silent_master(self):
        out=self.root/'silent.mp4'
        r=export(self.src,None,out,source_sha256=self.pin,no_audio=True)
        streams=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_streams','-of','json',str(out)]))['streams']
        self.assertEqual([s['codec_type'] for s in streams],['video'])
        self.assertEqual(r['output_geometry']['frames'],240)
        self.assertEqual(r['output_geometry']['duration_s'],10)
        self.assertEqual(r['output_sha256'],sha256(out))
        self.assertIsNone(r['audio_sha256']); self.assertFalse(r['av']['audio_present'])
        self.assertFalse(r['inference_performed']); self.assertFalse(r['published'])
        self.assertEqual(json.loads(out.with_suffix('.receipt.json').read_text()),r)
        with self.assertRaises(FileExistsError): export(self.src,None,out,source_sha256=self.pin,no_audio=True)

    def test_no_implicit_silence_or_dropped_audio(self):
        out=self.root/'bad.mp4'
        for audio,digest,flag in [(None,None,False),(self.wav,sha256(self.wav),True),(None,'0'*64,True),(self.wav,None,False)]:
            with self.subTest(audio=audio,digest=digest,flag=flag):
                with self.assertRaises(ValueError): export(self.src,audio,out,source_sha256=self.pin,audio_sha256=digest,no_audio=flag)
        self.assertFalse(out.exists()); self.assertFalse(out.with_suffix('.receipt.json').exists())
