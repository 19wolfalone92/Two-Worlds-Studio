"""Offline two-scene integration, not real identity or native inference."""
import copy,json,subprocess,sys,unittest
from pathlib import Path
from PIL import Image
from studio.release_project import compile_project,save_project,reopen_project,first_video_plan,read_json,REFERENCE_SHA,FOX_PROMPT
from studio.scene_state import state_digest
from studio.release_gate import sha256
from studio.v823_admission import require_authoritative_execution
import test_v834_cinematic_contracts as fixture

class ProjectTests(unittest.TestCase):
    def setUp(self):
        f=fixture.Contracts('test_exact_native_graph');f.setUp();self.addCleanup(f.doCleanups)
        self.root,self.registry=f.root,f.reg
        s=copy.deepcopy(f.spec);s['geometry']['frames']=241;s['resources']['disk_bytes']=1024**3
        s['camera']=fixture.camera(241);s['motion'][fixture.BODY]=fixture.motion(f.identity['identity_sha256'],241)
        s['camera_audit']['subjects'][fixture.BODY]=[[0.,1.,0.]]*241
        a={'id':'S01','duration':10,'shot':'Actor remains still in a quiet room','palette':'earth','subjects':[fixture.BODY],
           'continuity':{'state':'pre','body':fixture.BODY,'occupant':'Mira'},'production_continuity':s['scene']['continuity'],
           'neural_camera_plan':s['camera'],'neural_shot_contract':s}
        b=copy.deepcopy(a);b['id']='S02';b['neural_shot_contract']['shot_id']='S02';b['neural_shot_contract']['scene']['scene_id']='S02'
        b['neural_shot_contract']['scene_sha256']=state_digest(b['neural_shot_contract']['scene'])
        self.ep={'id':'EP1','fps':24,'continuity_start':'pre','continuity_end':'pre','scenes':[a,b]}
    def test_create_save_reopen_two_scenes_and_revalidate_bytes(self):
        dest=self.root/'project.json';saved=save_project(self.ep,self.registry,self.root,dest)
        self.assertEqual(saved['sha256'],sha256(dest));r=reopen_project(dest,self.root,saved['sha256']);p=r['plan']['director']
        self.assertEqual(p['seconds'],20);self.assertEqual(len(p['shots']),2)
        self.assertEqual([x['neural_camera_plan']['frames'] for x in p['shots']],[241,241]);self.assertEqual(len(p['neural_production_plan']['steps']),16)
        self.assertTrue(all(not s['dispatch_allowed'] for s in p['neural_production_plan']['steps']));self.assertFalse(r['release_approved'])
        with self.assertRaises(FileExistsError):save_project(self.ep,self.registry,self.root,dest)
        with self.assertRaisesRegex(ValueError,'PROJECT_FILE_DIGEST'):reopen_project(dest,self.root,'0'*64)
        Image.new('RGB',(576,1024),(5,5,5)).save(self.root/'front.png')
        with self.assertRaisesRegex(ValueError,'SHA-256'):reopen_project(dest,self.root,saved['sha256'])
    def test_new_process_reopen_and_revision(self):
        dest=self.root/'rev1.json';saved=save_project(self.ep,self.registry,self.root,dest)
        r=subprocess.run([sys.executable,'-m','studio.release_project','reopen','--project',str(dest),'--assets',str(self.root),'--sha256',saved['sha256']],capture_output=True,check=True,text=True,timeout=30)
        self.assertEqual(json.loads(r.stdout)['plan_sha256'],saved['plan_sha256'])
        revision=copy.deepcopy(self.ep);revision['scenes'][1]['neural_shot_contract']['geometry']['seed']=99
        new=save_project(revision,self.registry,self.root,self.root/'rev2.json')
        self.assertNotEqual(new['plan_sha256'],saved['plan_sha256']);self.assertEqual(sha256(dest),saved['sha256'])
    def test_reject_incomplete_scene_and_duplicate_json(self):
        ep=copy.deepcopy(self.ep);del ep['scenes'][1]['neural_shot_contract']
        with self.assertRaises(ValueError):compile_project(ep,self.registry,self.root)
        p=self.root/'dup.json';p.write_text('{"a":1,"a":2}')
        with self.assertRaisesRegex(ValueError,'DUPLICATE'):read_json(p)
    def test_frozen_release_profile_and_hard_denial(self):
        p=first_video_plan('release-first-001','primary');self.assertEqual(p['reference']['sha256'],REFERENCE_SHA)
        self.assertFalse(p['reference']['physically_verified']);self.assertEqual(p['graph']['6']['inputs']['text'],FOX_PROMPT)
        self.assertEqual(p['graph']['55']['inputs']['length'],241);self.assertEqual(p['native_geometry'],[576,1024,241,24])
        self.assertEqual(p['delivery']['geometry'],[1920,1080,240,24]);self.assertFalse(p['dispatch_allowed']);self.assertEqual(p['execution_admission'],'NOT_ISSUED')
        self.assertEqual(sum(x['pinned_model_bytes'] for x in p['staging']),34109179319)
        with self.assertRaisesRegex(ValueError,'REFERENCE_DIGEST'):first_video_plan('release-first-001','primary',self.root/'front.png')
        with self.assertRaisesRegex(RuntimeError,'BLOCKED_AUTHORITATIVE'):require_authoritative_execution()
    def test_exact_pilot_source_and_intent_pins(self):
        original=json.loads((Path(__file__).resolve().parents[1]/'ops/studio_v81_wan_pilot_plan.json').read_text());p=first_video_plan('release-first-001','secondary')
        self.assertEqual(p['reference']['sha256'],original['reference']['sha256']);self.assertEqual(p['graph']['6']['inputs']['text'],original['pilot']['prompt'])
        self.assertEqual(p['graph']['3']['inputs']['seed'],original['pilot']['seed']);self.assertEqual(p['graph']['3']['inputs']['steps'],original['pilot']['steps'])
        self.assertEqual({x['sha256'] for x in p['intent']['model_files']},{x['sha256'] for x in original['model']['components']})
