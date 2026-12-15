"""Exercise actual Tk widgets in Xvfb; no neural inference or provider traffic."""
import copy,json,os,tempfile,time,unittest,shutil,subprocess
from pathlib import Path
import tkinter as tk
from studio.release_gui import StudioWindow
from studio.release_gate import sha256
from studio.scene_state import state_digest
import test_v834_cinematic_contracts as fixture

@unittest.skipUnless(os.environ.get('DISPLAY'),'Tk display required')
class GuiTests(unittest.TestCase):
    def setUp(self):
        self.root=tk.Tk(); self.addCleanup(self.root.destroy); self.ui=StudioWindow(self.root); self.root.update()
        self.f=fixture.Contracts('test_exact_native_graph'); self.f.setUp(); self.addCleanup(self.f.doCleanups)
        self.p=self.f.root; spec=copy.deepcopy(self.f.spec)
        a={'id':'S01','duration':8/24,'shot':'Actor remains still in a quiet room','palette':'earth','subjects':[fixture.BODY],
           'continuity':{'state':'pre','body':fixture.BODY,'occupant':'Mira'},'production_continuity':spec['scene']['continuity'],
           'neural_camera_plan':spec['camera'],'neural_shot_contract':spec}
        b=copy.deepcopy(a); b['id']='S02'; b['neural_shot_contract']['shot_id']='S02'; b['neural_shot_contract']['scene']['scene_id']='S02'; b['neural_shot_contract']['scene_sha256']=state_digest(b['neural_shot_contract']['scene'])
        self.ep={'id':'EP1','fps':24,'continuity_start':'pre','continuity_end':'pre','scenes':[a,b]}
        (self.p/'episode.json').write_text(json.dumps(self.ep)); (self.p/'registry.json').write_text(json.dumps(self.f.reg))
        for k,v in [('episode',self.p/'episode.json'),('registry',self.p/'registry.json'),('assets',self.p),('project',self.p/'rev1.json')]: self.ui.fields[k].set(str(v))
        self.ui.project_buttons['load'].invoke()
    def test_widget_project_reopen_and_edit_new_revision(self):
        self.assertEqual(len(self.ui.tabs.tabs()),4); self.assertTrue(self.root.winfo_viewable())
        self.ui.project_buttons['validate'].invoke(); self.assertEqual(self.ui.result['scene_count'],2); self.assertEqual(len(self.ui.scene_summary.get_children()),2)
        self.ui.project_buttons['save'].invoke(); pin=self.ui.get('project_sha'); self.assertEqual(pin,sha256(self.p/'rev1.json'))
        self.ui.project_buttons['open'].invoke(); self.assertEqual(self.ui.result['status'],'LOCAL_PLAN_REOPENED')
        edit=copy.deepcopy(self.ep); edit['scenes'][1]['neural_shot_contract']['geometry']['seed']=99
        self.ui.set_json(self.ui.episode,edit); self.ui.fields['project'].set(str(self.p/'rev2.json')); self.ui.project_buttons['save'].invoke()
        self.assertNotEqual(self.ui.get('project_sha'),pin); self.assertEqual(sha256(self.p/'rev1.json'),pin)
        self.ui.project_buttons['save'].invoke(); self.assertIsNone(self.ui.result); self.assertIn('PROJECT_REVISION',self.ui.status.get())
    def test_errors_and_protected_compute_buttons(self):
        self.ui.episode.delete('1.0','end');self.ui.episode.insert('1.0','{"a":1,"a":2}')
        self.ui.project_buttons['validate'].invoke(); self.assertIn('DUPLICATE',self.ui.status.get());self.assertIsNone(self.ui.result)
        self.ui.first_buttons['guard'].invoke(); self.assertIn('BLOCKED_AUTHORITATIVE_COMPUTE_LEASE_REQUIRED',self.ui.status.get())
        self.ui.fields['reference'].set(str(self.p/'front.png'));self.ui.first_buttons['plan'].invoke();self.assertIn('RELEASE_REFERENCE_DIGEST',self.ui.status.get());self.assertIsNone(self.ui._photo)
    def test_voice_routes_only(self):
        self.ui.audio_buttons['voice'].invoke();self.assertFalse(self.ui.result['synthesis_executed']);self.assertEqual(self.ui.result['engine'],'kokoro')
        self.ui.fields['lang'].set('ru'); self.ui.audio_buttons['voice'].invoke();self.assertFalse(self.ui.result['synthesis_executed']);self.assertEqual(self.ui.result['engine'],'qwen')
    def test_actual_reference_widget_when_present(self):
        ref=os.environ.get('TWS_ACCEPTANCE_REFERENCE')
        if not ref:self.skipTest('Original reference supplied separately')
        self.ui.fields['reference'].set(ref);self.ui.first_buttons['plan'].invoke();self.assertTrue(self.ui.result['reference']['physically_verified']);self.assertFalse(self.ui.result['dispatch_allowed']);self.assertIsNotNone(self.ui._photo)
        self.ui.fields['reference'].set(str(self.p/'front.png'));self.ui.first_buttons['plan'].invoke();self.assertIsNone(self.ui._photo);self.assertIsNone(self.ui.result)
    @unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'),'FFmpeg required')
    def test_export_button_real_media_and_rejected_overwrite(self):
        src=self.p/'native.mp4';out=self.p/'master.mp4'
        subprocess.run(['ffmpeg','-hide_banner','-nostdin','-v','error','-n','-f','lavfi','-i',"color=c=black:s=576x1024:r=24,geq=lum='16+mod(N,210)':cb=128:cr=128",'-frames:v','241','-c:v','libx264','-preset','ultrafast','-threads','2','-crf','24','-pix_fmt','yuv420p','-vf','setsar=1,setparams=range=limited:color_primaries=bt709:color_trc=bt709:colorspace=bt709','-x264-params','colorprim=bt709:transfer=bt709:colormatrix=bt709:fullrange=off','-movflags','+write_colr',str(src)],check=True,timeout=60)
        for k,v in [('native',src),('native_sha',sha256(src)),('master',out)]: self.ui.fields[k].set(str(v))
        self.ui.silent.set(True); self.ui.export_buttons['export'].invoke()
        self.assertIsNotNone(self.ui._worker)
        deadline=time.monotonic()+300
        while self.ui._worker is not None and time.monotonic()<deadline: self.root.update();time.sleep(.03)
        self.assertIsNone(self.ui._worker); self.assertEqual(self.ui.result['output_geometry']['frames'],240);self.assertEqual(self.ui.result['output_geometry']['duration_s'],10);self.assertFalse(self.ui.result['inference_performed']);self.assertEqual(self.ui.result['output_sha256'],sha256(out))
        self.ui.export_buttons['export'].invoke()
        self.assertIsNone(self.ui._worker); self.assertIsNone(self.ui.result);self.assertTrue(out.is_file());self.assertIn('Destination already contains',self.ui.status.get())
    @unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'),'FFmpeg required')
    def test_multiscene_montage_from_existing_media(self):
        from PIL import Image,ImageDraw
        for i,col in enumerate(('#254d75','#9d4535')):
            image=Image.new('RGB',(288,512),col);ImageDraw.Draw(image).ellipse((40,90,220,280),fill='#dca87f');image.save(self.p/f'montage{i}.png')
        subprocess.run(['ffmpeg','-nostdin','-v','error','-n','-f','lavfi','-i','sine=frequency=330:sample_rate=48000:duration=2','-af','volume=2','-ac','2',str(self.p/'test-tone.wav')],check=True,timeout=20)
        m=self.p/'montage.json';out=self.p/'preview.mp4';m.write_text(json.dumps({'schema':1,'width':288,'height':512,'fps':12,'sound_stems':[{'path':'test-tone.wav','bus':'ambience','start':0,'gain':1.0}],'shots':[{'image':f'montage{i}.png','duration':1,'camera':'push_in','caption':f'Сцена {i+1}'} for i in range(2)]}))
        for k,v in [('montage',m),('montage_sha',sha256(m)),('montage_output',out)]:self.ui.fields[k].set(str(v))
        self.ui.montage_buttons['render'].invoke();deadline=time.monotonic()+120
        while self.ui._worker is not None and time.monotonic()<deadline:self.root.update();time.sleep(.03)
        self.assertIsNotNone(self.ui.result,self.ui.status.get());self.assertEqual(self.ui.result['shots'],2);self.assertEqual(self.ui.result['duration_seconds'],2);self.assertFalse(self.ui.result['inference_performed']);self.assertEqual(self.ui.result['video_sha256'],sha256(out));self.assertTrue(out.with_suffix('.srt').is_file());self.assertEqual(json.loads(out.with_suffix('.json').read_text()),self.ui.result)
        self.ui.montage_buttons['render'].invoke();self.assertIn('DESTINATION_EXISTS',self.ui.status.get())
        self.assertEqual(len(self.ui.scene_summary.get_children()),0)
        self.ui.fields['montage_output'].set(str(self.p/'bad.mp4')); self.ui.fields['montage_sha'].set('0'*64)
        self.ui.montage_buttons['render'].invoke();deadline=time.monotonic()+10
        while self.ui._worker is not None and time.monotonic()<deadline:self.root.update();time.sleep(.03)
        self.assertIn('MONTAGE_MANIFEST_PIN',self.ui.status.get());self.assertFalse((self.p/'bad.mp4').exists())
