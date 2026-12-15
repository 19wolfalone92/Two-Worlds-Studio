import json,shutil,tempfile,unittest,wave
from pathlib import Path
import numpy as np
from studio.remaster_audio import write_wave
from studio.release_project import prepare_soundtrack
from studio.release_gate import sha256

@unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'),'FFmpeg required')
class SoundtrackTests(unittest.TestCase):
    def test_exact_pcm_draft_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);src=root/'stem.wav';out=root/'soundtrack.wav'
            rng=np.random.default_rng(42);write_wave(src,rng.normal(0,.1,(480000,2)))
            pin=sha256(src);r=prepare_soundtrack(src,out,pin)
            self.assertEqual(r['output_sha256'],sha256(out));self.assertEqual(json.loads(out.with_suffix('.receipt.json').read_text()),r)
            with wave.open(str(out),'rb') as f:self.assertEqual((f.getnframes(),f.getframerate(),f.getnchannels()),(480000,48000,2))
            self.assertFalse(r['artistic_approval_verified']);self.assertFalse(r['speech_generated'])
            with self.assertRaises(FileExistsError):prepare_soundtrack(src,out,pin)
            with self.assertRaisesRegex(ValueError,'SOURCE_PIN'):prepare_soundtrack(src,root/'bad.wav','0'*64)
