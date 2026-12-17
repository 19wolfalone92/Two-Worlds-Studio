"""GUI-to-exporter integration on synthetic media; no provider or model load."""
import os, shutil, subprocess, tempfile, time, unittest, tkinter as tk
from pathlib import Path
from studio.release_gui import StudioWindow
from studio.release_gate import sha256

@unittest.skipUnless(os.environ.get('DISPLAY') and shutil.which('ffmpeg') and shutil.which('ffprobe'), 'Tk/FFmpeg required')
class WanGuiTransfer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory(); cls.addClassCleanup(cls.tmp.cleanup)
        cls.root=Path(cls.tmp.name); cls.src=cls.root/'srgb.mp4'
        subprocess.run(['ffmpeg','-v','error','-f','lavfi','-i',"color=c=gray:s=576x1024:r=24,geq=lum='16+mod(N,210)':cb=128:cr=128",'-frames:v','241','-vf','setsar=1,setparams=range=limited:color_primaries=bt709:color_trc=iec61966-2-1:colorspace=bt709','-c:v','libx264','-threads','2','-preset','ultrafast','-crf','12','-pix_fmt','yuv420p','-colorspace','bt709','-color_primaries','bt709','-color_trc','iec61966-2-1','-color_range','tv',str(cls.src)],check=True,timeout=60)
    def setUp(self):
        self.tk=tk.Tk(); self.addCleanup(self.tk.destroy); self.ui=StudioWindow(self.tk)
        self.out=self.root/(self._testMethodName+'.mp4')
        for k,v in [('native',self.src),('native_sha',sha256(self.src)),('master',self.out)]: self.ui.fields[k].set(str(v))
        self.ui.silent.set(True)
    def wait(self):
        deadline=time.monotonic()+240
        while self.ui._worker is not None and time.monotonic()<deadline: self.tk.update(); time.sleep(.025)
        self.assertIsNone(self.ui._worker)
    def test_selected_transfer_actual_export(self):
        self.ui.fields['source_transfer'].set('iec61966-2-1'); self.ui.export_buttons['export'].invoke(); self.wait()
        r=self.ui.result; self.assertIsNotNone(r,self.ui.status.get()); self.assertEqual(r['color_conversion'],'zscale_srgb_to_bt709'); self.assertEqual(r['output_geometry']['frames'],240); self.assertEqual(r['output_geometry']['duration_s'],10); self.assertEqual(r['output_sha256'],sha256(self.out)); self.assertFalse(r['inference_performed'])
    def test_default_does_not_guess(self):
        self.assertEqual(self.ui.get('source_transfer'),'bt709'); self.ui.export_buttons['export'].invoke(); self.wait(); self.assertIsNone(self.ui.result); self.assertIn('expected transfer',self.ui.status.get()); self.assertFalse(self.out.exists()); self.assertFalse(self.out.with_suffix('.receipt.json').exists())
    def test_invalid_selection_rejected_before_worker(self):
        self.ui.fields['source_transfer'].set('unknown'); self.ui.export_buttons['export'].invoke(); self.assertIsNone(self.ui._worker); self.assertIn('Unsupported source transfer',self.ui.status.get()); self.assertFalse(self.out.exists())
