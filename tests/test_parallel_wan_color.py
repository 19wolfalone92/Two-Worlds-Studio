"""Synthetic media only: new sRGB compatibility contract."""
import subprocess, tempfile, unittest
from pathlib import Path
from studio.landscape_master import export
from studio.release_gate import sha256

class WanColor(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory(); cls.addClassCleanup(cls.tmp.cleanup)
        cls.root=Path(cls.tmp.name); cls.source=cls.root/'source.mp4'
        subprocess.run(['ffmpeg','-v','error','-f','lavfi','-i','color=c=gray:size=576x1024:rate=24','-frames:v','241','-vf','setsar=1,setparams=range=limited:color_primaries=bt709:color_trc=iec61966-2-1:colorspace=bt709','-c:v','libx264','-threads','2','-preset','ultrafast','-crf','12','-pix_fmt','yuv420p','-colorspace','bt709','-color_primaries','bt709','-color_trc','iec61966-2-1','-color_range','tv',str(cls.source)],check=True,timeout=60)
        cls.pins={'source_sha256':sha256(cls.source),'no_audio':True,'profile':'portrait-in-fhd'}
    def test_default_rejects_srgb(self):
        dst=self.root/'rejected.mp4'
        with self.assertRaisesRegex(ValueError,'expected transfer'): export(self.source,None,dst,**self.pins)
        self.assertFalse(dst.exists())
    def test_explicit_conversion_and_clock(self):
        dst=self.root/'master.mp4'
        r=export(self.source,None,dst,source_transfer='iec61966-2-1',**self.pins)
        self.assertEqual(r['color_conversion'],'zscale_srgb_to_bt709')
        self.assertEqual(r['output_geometry']['frames'],240)
        self.assertEqual(r['output_geometry']['duration_s'],10)
        self.assertEqual(r['native_input_geometry']['frames'],241)
        self.assertFalse(r['inference_performed'])
        def luma(path, prefix=""):
            b=subprocess.check_output(['ffmpeg','-v','error','-i',str(path),'-vf',prefix+'crop=2:2:(iw-2)/2:(ih-2)/2','-frames:v','1','-pix_fmt','yuv420p','-f','rawvideo','-'],timeout=20)
            return sum(b[:4])/4
        expected=luma(self.source,"zscale=transferin=iec61966-2-1:transfer=709:primariesin=709:primaries=709:matrixin=709:matrix=709:rangein=limited:range=limited,format=yuv420p,")
        self.assertGreater(abs(luma(self.source)-luma(dst)),3)
        self.assertAlmostEqual(expected,luma(dst),delta=2)
    def test_unknown_transfer_rejected(self):
        with self.assertRaisesRegex(ValueError,'Unsupported'): export(self.source,None,self.root/'invalid.mp4',source_transfer='unknown',**self.pins)
