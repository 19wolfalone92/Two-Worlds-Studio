"""New installed GUI authoring, review and retake tests; no neural inference."""
import copy,json,os,unittest
from pathlib import Path
import tkinter as tk
from PIL import Image
from studio.release_gui import StudioWindow, APPEARANCE_FIELDS
from studio.release_gate import sha256
from studio.scene_state import state_digest
import test_v834_cinematic_contracts as fixture

@unittest.skipUnless(os.environ.get('DISPLAY'),'Tk display required')
class CharacterRetakeTests(unittest.TestCase):
    def setUp(self):
        self.root=tk.Tk();self.addCleanup(self.root.destroy);self.ui=StudioWindow(self.root);self.root.update()
        self.f=fixture.Contracts('test_exact_native_graph');self.f.setUp();self.addCleanup(self.f.doCleanups);self.p=self.f.root
        self.ui.set_json(self.ui.registry,self.f.reg);self.ui.fields['assets'].set(str(self.p));self.ui.fields['body_id'].set(fixture.BODY)
        self.ui.character_buttons['load'].invoke();self.root.update()
    def select(self,i):
        self.ui.reference_list.selection_set(str(i));self.root.update()
    def test_existing_character_preview_and_verified_registry(self):
        self.assertEqual(len(self.ui.reference_list.get_children()),4);self.select(0)
        self.assertIsNotNone(self.ui._character_photo)
        self.ui.character_buttons['verify'].invoke();self.assertEqual(self.ui.result['identity_sha256'],self.f.identity['identity_sha256']);self.assertFalse(self.ui.result['visual_identity_verified'])
        self.ui.fields['appearance_hair'].set('red hair')
        self.ui.character_buttons['apply'].invoke();self.assertIn('NEW_VERSION_REQUIRED',self.ui.status.get());self.assertEqual(self.ui.text_json(self.ui.registry),self.f.reg)
        self.ui.fields['body_version'].set('MIRA_EARTH_B01_v002');self.ui.character_buttons['apply'].invoke();self.assertTrue(self.ui.result['scene_rebinding_required']);self.assertNotEqual(self.ui.result['identity_sha256'],self.f.identity['identity_sha256'])
        self.assertEqual(self.ui.text_json(self.ui.registry)['bodies'][fixture.BODY]['appearance']['hair'],'red hair')
        self.assertFalse(self.ui.result['dispatch_allowed'])
    def test_stale_form_and_tampered_reference_clear_preview(self):
        self.select(0);self.assertIsNotNone(self.ui._character_photo)
        Image.new('RGB',(576,1024),(25,16,10)).save(self.p/'front.png')
        self.ui.invoke(self.ui.preview_character_reference);self.assertIsNone(self.ui._character_photo);self.assertIn('SHA-256',self.ui.status.get())
        reg=copy.deepcopy(self.f.reg);reg['documentation']='Edited in raw registry';self.ui.set_json(self.ui.registry,reg)
        self.ui.character_buttons['apply'].invoke();self.assertIn('FORM_STALE',self.ui.status.get());self.assertEqual(self.ui.text_json(self.ui.registry),reg)
    def test_new_character_draft_does_not_approve_or_delete_image(self):
        self.ui.fields['body_id'].set('fox_new');self.ui.character_buttons['load'].invoke();self.ui.fields['body_version'].set('fox_v001')
        for key in APPEARANCE_FIELDS:self.ui.fields['appearance_'+key].set('0.5' if key=='height_m' else 'authored description')
        for k,v in [('character_ref',self.p/'front.png'),('character_view','front'),('character_rights','original'),('character_rights_note','Original test fixture only')]:self.ui.fields[k].set(str(v))
        self.ui.ref_buttons['add'].invoke();self.assertEqual(self.ui.result['review_status'],'unreviewed')
        self.ui.ref_buttons['add'].invoke();self.assertIn('DUPLICATE_REFERENCE',self.ui.status.get())
        self.ui.character_buttons['apply'].invoke();self.assertIn('DRAFT_REQUIRES',self.ui.result['status']);self.assertIsNone(self.ui.result['identity_sha256']);self.assertEqual(self.ui.text_json(self.ui.registry)['bodies']['fox_new']['references'][0]['review_status'],'unreviewed')
        self.select(0);self.ui.ref_buttons['remove'].invoke();self.assertTrue((self.p/'front.png').exists());self.assertEqual(len(self.ui.reference_list.get_children()),0)
        self.ui.character_buttons['apply'].invoke();self.assertIn('NEW_VERSION_REQUIRED',self.ui.status.get())
    def test_manual_review_requires_current_preview_and_explicit_declaration(self):
        self.ui.fields['body_id'].set('fox_new');self.ui.character_buttons['load'].invoke()
        for k,v in [('character_ref',self.p/'front.png'),('character_view','front'),('character_rights','original'),('character_rights_note','Original test fixture only')]:self.ui.fields[k].set(str(v))
        self.ui.ref_buttons['add'].invoke();self.select(0)
        self.ui.ref_buttons['review'].invoke();self.assertIn('EXPLICIT_VIEW_REVIEW_REQUIRED',self.ui.status.get());self.assertEqual(self.ui._character_refs[0]['review_status'],'unreviewed')
        self.ui.author_review.set(True);self.ui.ref_buttons['review'].invoke();self.assertEqual(self.ui.result['review_status'],'approved');self.assertFalse(self.ui.result['reviewer_identity_verified']);self.assertFalse(self.ui.result['visual_identity_verified']);self.assertFalse(self.ui.author_review.get())
    def test_character_tab_controls_visible(self):
        self.ui.tabs.select(1);self.root.update()
        self.assertTrue(self.ui.ref_buttons['review'].winfo_viewable())
        b=self.ui.ref_buttons['review'];self.assertLessEqual(b.winfo_rooty()+b.winfo_height(), self.root.winfo_rooty()+self.root.winfo_height())
        self.ui.tabs.select(5);self.root.update();self.assertTrue(self.ui.retake_buttons['plan'].winfo_viewable())
    def test_result_preview_exact_bytes_and_no_provenance(self):
        path=self.p/'profile.png';self.ui.fields['result_image'].set(str(path));self.ui.fields['result_image_sha'].set(sha256(path));self.ui.result_buttons['image'].invoke()
        self.assertIsNotNone(self.ui._result_photo);self.assertFalse(self.ui.result['neural_provenance_verified']);self.assertFalse(self.ui.result['artistic_approval'])
        self.ui.fields['result_image_sha'].set('0'*64);self.ui.result_buttons['image'].invoke();self.assertIsNone(self.ui._result_photo);self.assertIn('RESULT_IMAGE_DIGEST',self.ui.status.get())
    def test_retake_proposal_and_unknown_denied(self):
        a,b,d=self.f.retake()
        for name,val in [('retake_previous',a),('retake_candidate',b),('retake_defect',d),('retake_history',[])]:
            path=self.p/(name+'.json');path.write_text(json.dumps(val));self.ui.fields[name].set(str(path))
        self.ui.retake_buttons['plan'].invoke();self.assertEqual(self.ui.result['status'],'RETAKE_PROPOSAL_ONLY');self.assertFalse(self.ui.result['dispatch_allowed']);self.assertFalse(self.ui.result['independent_terminal_verified'])
        d['terminal_state']='UNKNOWN';(self.p/'retake_defect.json').write_text(json.dumps(d));self.ui.retake_buttons['plan'].invoke();self.assertIn('UNKNOWN',self.ui.status.get());self.assertIsNone(self.ui.result)
        self.ui.retake_buttons['run'].invoke();self.assertIn('BLOCKED_AUTHORITATIVE',self.ui.status.get())
    def test_all_neural_buttons_fail_closed_and_status_truthful(self):
        for name in ('flux','i2v','t2v'):
            self.ui.first_buttons[name].invoke();self.assertIsNone(self.ui.result);self.assertIn('BLOCKED_AUTHORITATIVE',self.ui.status.get())
        self.ui.result_buttons['state'].invoke();self.assertFalse(self.ui.result['live_provider_state_verified']);self.assertFalse(self.ui.result['dispatch_allowed'])
