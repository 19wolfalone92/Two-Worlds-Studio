"""Physical portrait-to-FHD matte, synthetic frames only."""
import json,shutil,subprocess,tempfile,unittest
from pathlib import Path
from studio.landscape_master import export
from studio.release_gate import sha256

@unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'),'FFmpeg required')
class PortraitMasterTests(unittest.TestCase):
    def test_preserves_portrait_geometry_and_clock(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);src=root/'source.mp4';dest=root/'master.mp4'
            subprocess.run(['ffmpeg','-hide_banner','-nostdin','-v','error','-n','-f','lavfi','-i','testsrc2=size=576x1024:rate=24',
                '-frames:v','241','-c:v','libx264','-preset','ultrafast','-threads','2','-crf','24','-pix_fmt','yuv420p',
                '-vf','setsar=1,setparams=range=limited:color_primaries=bt709:color_trc=bt709:colorspace=bt709',
                '-x264-params','colorprim=bt709:transfer=bt709:colormatrix=bt709:fullrange=off','-movflags','+write_colr',str(src)],check=True,timeout=60)
            with self.assertRaisesRegex(ValueError,'geometry'):export(src,None,dest,source_sha256=sha256(src),no_audio=True)
            r=export(src,None,dest,source_sha256=sha256(src),no_audio=True,profile='portrait-in-fhd')
            self.assertEqual(r['output_geometry']['frames'],240);self.assertEqual(r['output_geometry']['duration_s'],10)
            self.assertEqual(r['export_profile'],'portrait-in-fhd');self.assertFalse(r['inference_performed']);self.assertEqual(r['output_sha256'],sha256(dest))
            self.assertEqual((r['output_geometry']['width'],r['output_geometry']['height']),(1920,1080));self.assertEqual(json.loads(dest.with_suffix('.receipt.json').read_text()),r)
            pixels=subprocess.check_output(['ffmpeg','-v','error','-threads','1','-i',str(dest),'-frames:v','1','-pix_fmt','gray','-f','rawvideo','-threads','1','pipe:1'],timeout=20)
            self.assertEqual(len(pixels),1920*1080);self.assertLess(max(pixels[:600]),4)
            self.assertLess(max(pixels[1080//2*1920:1080//2*1920+600]),4);self.assertGreater(max(pixels[1080//2*1920+672:1080//2*1920+1248]),30)
