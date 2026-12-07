import json, shutil, subprocess, tempfile, unittest, wave
from pathlib import Path
from studio.landscape_master import export
from studio.release_gate import sha256

@unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'), 'FFmpeg required')
class LandscapeMasterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory();cls.addClassCleanup(cls.tmp.cleanup)
        cls.root=Path(cls.tmp.name);cls.src=cls.root/'source.mp4';cls.wav=cls.root/'audio.wav'
        subprocess.run(['ffmpeg','-hide_banner','-nostdin','-v','error','-n','-f','lavfi','-i','testsrc2=size=1280x704:rate=24','-frames:v','241','-c:v','libx264','-preset','ultrafast','-threads','2','-crf','24','-pix_fmt','yuv420p','-vf','setsar=1,setparams=range=limited:color_primaries=bt709:color_trc=bt709:colorspace=bt709','-x264-params','colorprim=bt709:transfer=bt709:colormatrix=bt709:fullrange=off','-movflags','+write_colr',str(cls.src)],check=True,timeout=60)
        subprocess.run(['ffmpeg','-hide_banner','-nostdin','-v','error','-n','-f','lavfi','-i','aevalsrc=0.16*sin(2*PI*440*t)|0.16*sin(2*PI*660*t):s=48000:d=10','-c:a','pcm_s16le',str(cls.wav)],check=True,timeout=30)
        cls.pins={'source_sha256':sha256(cls.src),'audio_sha256':sha256(cls.wav)}
    def test_real_241_to_240_fullhd_and_no_overwrite(self):
        target=self.root/'master.mp4'
        r=export(self.src,self.wav,target,**self.pins)
        self.assertEqual(r['native_input_geometry']['frames'],241);self.assertEqual(r['output_geometry']['frames'],240)
        self.assertEqual((r['output_geometry']['width'],r['output_geometry']['height'],r['output_geometry']['duration_s']),(1920,1080,10.0))
        self.assertEqual((r['encoder_duplicate_frames'],r['encoder_dropped_frames']),(0,0));self.assertFalse(r['inference_performed']);self.assertFalse(r['published'])
        self.assertEqual(r['output_sha256'],sha256(target));self.assertEqual(json.loads(target.with_suffix('.receipt.json').read_text()),r)
        with self.assertRaises(FileExistsError):export(self.src,self.wav,target,**self.pins)
        self.assertEqual(sha256(target),r['output_sha256'])
    def test_wrong_digest_and_short_audio_do_not_publish(self):
        target=self.root/'rejected.mp4'
        with self.assertRaisesRegex(ValueError,'digest'):export(self.src,self.wav,target,**{**self.pins,'source_sha256':'0'*64})
        short=self.root/'short.wav'
        with wave.open(str(short),'wb') as f:f.setparams((2,2,48000,0,'NONE','not compressed'));f.writeframes(bytes(48000*4))
        with self.assertRaisesRegex(ValueError,'10 seconds'):export(self.src,short,target,source_sha256=self.pins['source_sha256'],audio_sha256=sha256(short))
        self.assertFalse(target.exists());self.assertFalse(target.with_suffix('.receipt.json').exists())
    def test_wrong_frame_count_fails_before_export(self):
        short=self.root/'short.mp4'
        subprocess.run(['ffmpeg','-hide_banner','-nostdin','-v','error','-i',str(self.src),'-map','0:v:0','-c','copy','-frames:v','239',str(short)],check=True,timeout=30)
        target=self.root/'wrong-count.mp4'
        with self.assertRaisesRegex(ValueError,'frame clock'):export(short,self.wav,target,source_sha256=sha256(short),audio_sha256=self.pins['audio_sha256'])
        self.assertFalse(target.exists())
