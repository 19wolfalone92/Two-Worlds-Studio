"""Diagnostic fixtures only. No models, provider calls, or neural inference."""
import copy, hashlib, json, math, os, tempfile, unittest
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
from studio.identity_qc import identity_contract
from studio.scene_state import state_digest
from studio.camera_plan import build, audit_plan
from studio.motion_plan import validate_motion
from studio.conditioning import compile_shot, verify_graph_binding
from studio.visual_director import planned_shots
from studio.comfy_neural import generate, NeuralBlocked, wan22_workflow
from studio.v822_resource_governor import PlanningReservations, request_vector, reserve_compiled_shot
from studio.autonomous_factory import plan_neural_factory
from studio.quality_hub import paired_rgb_metrics, plan_targeted_retake

A='a'*64; B='b'*64; C='c'*64; BODY='earth_mira'; VERSION='MIRA_EARTH_B01_v001'

def resources(**patch):return {'cpu_threads':1,'ram_bytes':32*1024**2,'vram_bytes':0,'disk_bytes':1024**2,'jobs':1,**patch}

def motion(sha, frames=9):
    return {'body_id':BODY,'identity_sha256':sha,'fps':24,'frames':frames,'joints':['root','foot'],
        'bones':[{'parent':'root','child':'foot','length_m':1.,'tolerance_m':.001}],
        'samples':[{'frame':i,'positions_m':{'root':[0.,1.,0.],'foot':[0.,0.,0.]}} for i in range(frames)],
        'contacts':[{'joint':'foot','start':0,'end':frames-1}],
        'limits':{'max_speed_m_s':4.,'max_accel_m_s2':30.,'contact_slip_m':.02,'ground_y_m':0.,'ground_tolerance_m':.005}}

def camera(frames=9):
    return {'kind':'static','fps':24,'frames':frames,'sensor_width_mm':36.,'keyframes':[
        {'frame':f,'position_m':[0.,1.,4.],'target_m':[0.,1.,0.],'focal_mm':50.,'focus_m':4.,'f_number':2.8} for f in (0,frames-1)]}

def limits():return {'max_speed_m_s':5.,'max_accel_m_s2':100.,'max_jerk_m_s3':10000.,'clearance_m':.01}

def scene(sha):
    x={'lighting':'window','time_of_day':'morning','weather':'clear','palette':'warm','materials_sha256':A,'actors':{BODY:[0.,1.,0.]},'props':{}}
    return {'scene_id':'S01','continuity':{'location':{'id':'room','layout_sha256':A},'cast':[{'body_id':BODY,'age_variant':'adult','reference_sha256':sha,'wardrobe_id':'coat'}],'props':[],'scene_state':{'entry':x,'exit':copy.deepcopy(x)}}}

class Contracts(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name)
        refs=[]
        for i,v in enumerate(('front','profile','three_quarter','full_body')):
            p=self.root/(v+'.png');Image.new('RGB',(576,1024),(i*25+5,10,20)).save(p)
            refs.append({'file':p.name,'view':v,'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'review_status':'approved','rights':'original','rights_note':'Synthetic test fixture only'})
        app={k:'authored fixture' for k in ('face_geometry','body_proportions','hair','eyes','skin','clothing','accessories','distinguishing_features','age_appearance')};app['height_m']=1.7
        self.reg={'schema':1,'bodies':{BODY:{'version':VERSION,'references':refs,'appearance':app}}}
        self.identity=identity_contract(BODY,VERSION,self.reg,self.root)
        st=scene(refs[0]['sha256']);m=motion(self.identity['identity_sha256']);c=camera()
        self.spec={'shot_id':'S01','scene':st,'scene_sha256':state_digest(st),'identity_versions':{BODY:VERSION},'reference':dict(refs[0]),'camera':c,
            'camera_audit':{'limits':limits(),'obstacles':[],'subjects':{BODY:[[0.,1.,0.]]*9}},'motion':{BODY:m},
            'composition':{'shot_size':'medium','framing':'central','lighting':'window light','focus':'actor','screen_direction':'neutral'},
            'prompt':'Actor remains still in a quiet room.','requested_native':['start_image','prompt','seed'],'geometry':{'width':576,'height':1024,'frames':9,'fps':24,'seed':42,'steps':12,'profile':'portrait'},
            'resources':resources(disk_bytes=20*1024**2)}
    def compile(self,s=None):
        return compile_shot(s or self.spec,registry=self.reg,assets=self.root,expected_scene_sha256=self.spec['scene_sha256'])
    def test_identity_reference_bytes_and_order(self):
        self.assertEqual(len(self.identity['references']),4);self.assertFalse(self.identity['visual_identity_verified'])
        self.reg['bodies'][BODY]['references'].reverse();self.assertEqual(identity_contract(BODY,VERSION,self.reg,self.root)['identity_sha256'],self.identity['identity_sha256'])
    def test_identity_changed_bytes(self):
        Image.new('RGB',(576,1024),(1,1,1)).save(self.root/'front.png')
        with self.assertRaisesRegex(ValueError,'SHA-256'):self.compile()
    def test_identity_missing_full_body(self):
        self.reg['bodies'][BODY]['references'].pop()
        with self.assertRaisesRegex(ValueError,'FULL_BODY'):self.compile()
    def test_identity_appearance_invalid(self):
        self.reg['bodies'][BODY]['appearance']['height_m']=True
        with self.assertRaisesRegex(ValueError,'IDENTITY_HEIGHT'):self.compile()
    def test_identity_unapproved(self):
        self.reg['bodies'][BODY]['references'][0]['review_status']='unreviewed'
        with self.assertRaisesRegex(ValueError,'not artist-approved'):self.compile()
    def test_exact_native_graph(self):
        c=self.compile();g=c['geometry'];p=c['graph']['6']['inputs']['text']
        self.assertEqual(c['graph'],wan22_workflow('pending.png',p,g['seed'],width=g['width'],height=g['height'],frames=g['frames'],steps=g['steps']))
        self.assertEqual(set(c['graph']['55']['inputs']),{'width','height','length','batch_size','vae','start_image'})
        self.assertFalse(c['dispatch_allowed']);self.assertFalse(c['neural_motion_verified'])
        self.assertEqual(c['contract_sha256'],self.compile()['contract_sha256'])
    def test_unsupported_native_channels(self):
        for k in ('pose','camera_trajectory','identity_embedding','lora','ip_adapter','multi_view','reference_attention'):
            s=copy.deepcopy(self.spec);s['requested_native'].append(k)
            with self.subTest(k=k),self.assertRaisesRegex(ValueError,'UNSUPPORTED_NATIVE'):self.compile(s)
    def test_stale_scene(self):
        s=copy.deepcopy(self.spec);s['scene']['continuity']['scene_state']['entry']['lighting']='moon'
        with self.assertRaisesRegex(ValueError,'STALE_SCENE'):self.compile(s)
    def test_motion_identity_mismatch(self):
        s=copy.deepcopy(self.spec);s['motion'][BODY]['identity_sha256']=B
        with self.assertRaisesRegex(ValueError,'MOTION_IDENTITY'):self.compile(s)
    def test_motion_world_mismatch(self):
        s=copy.deepcopy(self.spec)
        for f in s['motion'][BODY]['samples']:
            for p in f['positions_m'].values():p[0]=1.
        with self.assertRaisesRegex(ValueError,'MOTION_WORLD'):self.compile(s)
    def test_camera_motion_mismatch(self):
        s=copy.deepcopy(self.spec);s['camera_audit']['subjects'][BODY]=[[1.,1.,0.]]*9
        with self.assertRaisesRegex(ValueError,'CAMERA_MOTION'):self.compile(s)
    def test_disk_request_rejected(self):
        s=copy.deepcopy(self.spec);s['resources']['disk_bytes']=1
        with self.assertRaisesRegex(ValueError,'RAW_FRAME_BUDGET'):self.compile(s)
    def test_integration_director_and_existing_comfy_prepare(self):
        ep={'id':'EP1','fps':24,'continuity_start':'pre','continuity_end':'pre','scenes':[{'id':'S01','duration':8/24,'shot':'Actor remains still in a quiet room','palette':'earth','subjects':[BODY], 'continuity':{'state':'pre','body':BODY,'occupant':'Mira'},'production_continuity':self.spec['scene']['continuity'],'neural_camera_plan':self.spec['camera'],'neural_shot_contract':self.spec}]}
        c=planned_shots(ep,identity_registry=self.reg,reference_assets=self.root)['shots'][0]['neural_shot_contract'];self.assertEqual(c,self.compile())
        p=c['graph']['6']['inputs']['text'];args=dict(reference=self.root/'front.png',output=self.root/'candidate.mp4',prompt=p,seed=42,host='http://127.0.0.1:8188',width=576,height=1024,frames=9,steps=12,timeout=60,accepted_license=True,compiled_shot=c)
        result=generate('wan22-5b',execute=False,**args);self.assertEqual(result['conditioning_contract_sha256'],c['contract_sha256']);self.assertFalse((self.root/'candidate.mp4').exists())
        with self.assertRaisesRegex(NeuralBlocked,'BLOCKED_AUTHORITATIVE'):generate('wan22-5b',execute=True,**args)
        args['seed']=43
        with self.assertRaisesRegex(ValueError,'BINDING'):generate('wan22-5b',execute=False,**args)
    def test_director_refuses_changed_script_cast(self):
        ep={'id':'EP1','fps':24,'continuity_start':'pre','continuity_end':'pre','scenes':[{'id':'S01','duration':8/24,'shot':'Quiet room','palette':'earth','subjects':['earth_eli'],'continuity':{'state':'pre'},'production_continuity':self.spec['scene']['continuity'],'neural_camera_plan':self.spec['camera'],'neural_shot_contract':self.spec}]}
        with self.assertRaisesRegex(ValueError,'changes script cast'):planned_shots(ep,identity_registry=self.reg,reference_assets=self.root)
    def test_reference_orientation_checked_at_compile(self):
        s=copy.deepcopy(self.spec);p=self.root/'wide.png';Image.new('RGB',(1024,576),(1,3,5)).save(p)
        s['reference'].update(file=p.name,sha256=hashlib.sha256(p.read_bytes()).hexdigest())
        with self.assertRaisesRegex(ValueError,'portrait'):self.compile(s)
    def test_factory_dependencies_and_isolated_retake_ids(self):
        a=self.compile();s=copy.deepcopy(self.spec);s['shot_id']='S02';s['scene']['scene_id']='S02';s['scene_sha256']=state_digest(s['scene'])
        b=compile_shot(s,registry=self.reg,assets=self.root,expected_scene_sha256=s['scene_sha256'])
        plan={'episode':'EP1','source':'work_authored_locked_scenes_only','script_sha256':A,'shots':[{'scene':'S01','duration':8/24,'neural_shot_contract':a},{'scene':'S02','duration':8/24,'neural_shot_contract':b}]}
        p=plan_neural_factory(plan);self.assertEqual(len(p['steps']),16);self.assertTrue(all(not r['dispatch_allowed'] for r in p['steps']))
        edit=next(x for x in p['steps'] if x['id']=='edit');self.assertEqual(len(edit['depends_on']),2)
        s['geometry']['seed']=99;c=compile_shot(s,registry=self.reg,assets=self.root,expected_scene_sha256=s['scene_sha256']);plan['shots'][1]['neural_shot_contract']=c
        q=plan_neural_factory(plan);self.assertEqual([x for x in p['steps'] if x['id'].startswith('S01-')],[x for x in q['steps'] if x['id'].startswith('S01-')]);self.assertNotEqual(p['factory_plan_sha256'],q['factory_plan_sha256'])
    def test_factory_rejects_missing_shot(self):
        p={'episode':'EP1','source':'work_authored_locked_scenes_only','script_sha256':A,'shots':[{'scene':'S01','duration':8/24}]}
        with self.assertRaisesRegex(ValueError,'INCOMPLETE'):plan_neural_factory(p)
    def test_compiler_to_resource_ledger(self):
        c=self.compile();cap={**c['resource_request'],'jobs':2}
        with PlanningReservations(self.root/'compiled.sqlite',cap) as r:
            a=reserve_compiled_shot(r,c,workspace=self.root);self.assertEqual(a['plan_sha256'],c['contract_sha256']);self.assertFalse(a['dispatch_allowed'])
    def retake(self):
        a=self.compile();s=copy.deepcopy(self.spec);s['geometry']['seed']=43;b=self.compile(s)
        d={'shot_id':'S01','artifact_sha256':A,'evidence_sha256':B,'source_contract_sha256':a['contract_sha256'],'terminal_state':'COMPLETED_VERIFIED','category':'motion','review_status':'REJECTED'}
        return a,b,d
    def test_targeted_retake_plan(self):
        a,b,d=self.retake();r=plan_targeted_retake(a,b,d,[],max_attempts=2);self.assertTrue(r['changes']['seed_changed']);self.assertFalse(r['dispatch_allowed']);self.assertFalse(r['independent_terminal_verified'])
    def test_unknown_retake_and_history_rejected(self):
        a,b,d=self.retake();d['terminal_state']='UNKNOWN'
        with self.assertRaisesRegex(ValueError,'UNKNOWN'):plan_targeted_retake(a,b,d,[],max_attempts=2)
        d['terminal_state']='COMPLETED_VERIFIED';h=[{'shot_id':'S01','attempt':1,'contract_sha256':C,'terminal_state':'UNKNOWN','evidence_sha256':B}]
        with self.assertRaisesRegex(ValueError,'HISTORY_UNKNOWN'):plan_targeted_retake(a,b,d,h,max_attempts=2)
    def test_retake_budget_and_duplicate(self):
        a,b,d=self.retake();h=[{'shot_id':'S01','attempt':1,'contract_sha256':b['contract_sha256'],'terminal_state':'COMPLETED_VERIFIED','evidence_sha256':B}]
        with self.assertRaisesRegex(ValueError,'BUDGET_OR_DUPLICATE'):plan_targeted_retake(a,b,d,h,max_attempts=2)
        with self.assertRaisesRegex(ValueError,'NO_CHANGE'):plan_targeted_retake(a,a,d,[],max_attempts=2)

class MotionTests(unittest.TestCase):
    def test_static_contact_contract(self):
        r=validate_motion(motion(A,241));self.assertEqual(r['frames'],241);self.assertEqual(r['contact_samples'],241);self.assertEqual(r['max_sample_speed_m_s'],0);self.assertFalse(r['neural_motion_verified'])
    def test_nonstatic_ground_contact_keeps_bone_length(self):
        m=motion(A,241)
        for i,s in enumerate(m['samples']):
            angle=.15*math.sin(math.pi*i/240);s['positions_m']['root']=[math.sin(angle),math.cos(angle),0.]
        r=validate_motion(m);self.assertGreater(r['max_sample_speed_m_s'],0);self.assertEqual(r['contact_samples'],241)
    def test_bone_length_rejected(self):
        m=motion(A);m['samples'][3]['positions_m']['foot'][1]=.4
        with self.assertRaisesRegex(ValueError,'BONE_LENGTH'):validate_motion(m)
    def test_contact_sliding_rejected(self):
        m=motion(A)
        for i,s in enumerate(m['samples']):
            for p in s['positions_m'].values():p[0]=i*.01
        with self.assertRaisesRegex(ValueError,'CONTACT_SLIP'):validate_motion(m)
    def test_teleport_rejected(self):
        m=motion(A);m['samples'][4]['positions_m']={'root':[10.,1.,0.],'foot':[10.,0.,0.]}
        with self.assertRaisesRegex(ValueError,'MOTION_SPEED'):validate_motion(m)
    def test_ground_penetration_rejected(self):
        m=motion(A);m['samples'][0]['positions_m']={'root':[0.,.9,0.],'foot':[0.,-.1,0.]}
        with self.assertRaisesRegex(ValueError,'GROUND_PENETRATION'):validate_motion(m)
    def test_duplicate_contact_rejected(self):
        m=motion(A);m['contacts']*=2
        with self.assertRaisesRegex(ValueError,'CONTACT_OVERLAP'):validate_motion(m)
    def test_bone_cycle_rejected(self):
        m=motion(A);m['joints'].append('head');m['bones']=[{'parent':'head','child':'foot','length_m':1.,'tolerance_m':.01},{'parent':'foot','child':'head','length_m':1.,'tolerance_m':.01}]
        with self.assertRaisesRegex(ValueError,'BONE_TREE'):validate_motion(m)
    def test_acceleration_rejected(self):
        m=motion(A);m['contacts']=[];m['limits']['max_speed_m_s']=100.;m['limits']['max_accel_m_s2']=10.
        m['samples'][2]['positions_m']={'root':[.05,1.,0.],'foot':[.05,0.,0.]}
        with self.assertRaisesRegex(ValueError,'ACCELERATION'):validate_motion(m)

class CameraAuditTests(unittest.TestCase):
    def test_declared_occlusion_not_visual(self):
        p=build(camera());s={BODY:[[0,1,0]]*9};r=audit_plan(p,limits=limits(),obstacles=[{'min_m':[-.1,.9,1.9],'max_m':[.1,1.1,2.1]}],subjects=s,aspect_ratio=9/16)
        self.assertEqual(r['subject_diagnostics'][BODY]['declared_aabb_occlusion_samples'],9);self.assertFalse(r['visual_occlusion_verified'])
    def test_swept_segment_collision(self):
        s=camera();s['kind']='dolly';s['keyframes'][1]['position_m']=[0,1,3];s['keyframes'][1]['focus_m']=3;p=build(s)
        with self.assertRaisesRegex(ValueError,'DECLARED_OBSTACLE'):audit_plan(p,limits={**limits(),'max_speed_m_s':100.,'max_accel_m_s2':10000.,'max_jerk_m_s3':100000.},obstacles=[{'min_m':[-.1,.9,3.55],'max_m':[.1,1.1,3.56]}],subjects={},aspect_ratio=1)
    def test_speed_limit(self):
        s=camera();s['kind']='dolly';s['keyframes'][1]['position_m']=[0,1,3];p=build(s)
        with self.assertRaisesRegex(ValueError,'KINEMATIC_LIMIT'):audit_plan(p,limits={**limits(),'max_speed_m_s':.1},obstacles=[],subjects={},aspect_ratio=1)
    def test_behind_camera(self):
        p=build(camera());r=audit_plan(p,limits=limits(),obstacles=[],subjects={BODY:[[0.,1.,5.]]*9},aspect_ratio=1)
        self.assertEqual(r['subject_diagnostics'][BODY]['point_in_frustum_samples'],0)
    def test_digest_mismatch(self):
        p=build(camera());p['samples'][0]['position_m'][0]=2
        with self.assertRaisesRegex(ValueError,'PLAN_DIGEST'):audit_plan(p,limits=limits(),obstacles=[],subjects={},aspect_ratio=1)

class ReservationTests(unittest.TestCase):
    def setUp(self):self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name);self.db=self.root/'planning.sqlite';self.cap=resources(cpu_threads=2,ram_bytes=64*1024**2,disk_bytes=2*1024**2,jobs=2)
    def test_idempotent_request_and_release(self):
        with PlanningReservations(self.db,self.cap) as r:
            a=r.reserve('job1',A,resources(),workspace=self.root);b=r.reserve('job1',A,resources(),workspace=self.root);self.assertEqual(a['local_reservation_id'],b['local_reservation_id']);self.assertTrue(b['reused']);self.assertFalse(a['authoritative_permit']);self.assertIsNone(a['enforced']);self.assertEqual(a['observed']['scope'],'HOST_PREFLIGHT_NOT_WORKER_USAGE');self.assertEqual(r.snapshot()['logical_active']['jobs'],1)
            r.abandon_unstarted_plan('job1',a['local_reservation_id']);self.assertEqual(r.snapshot()['logical_active']['jobs'],0)
            self.assertEqual(r.reserve('job1',A,resources(),workspace=self.root)['state'],'RELEASED')
    def test_changed_request_rejected(self):
        with PlanningReservations(self.db,self.cap) as r:
            r.reserve('job1',A,resources(),workspace=self.root)
            with self.assertRaisesRegex(ValueError,'DUPLICATE_CONFLICT'):r.reserve('job1',B,resources(),workspace=self.root)
    def test_unknown_held_after_reopen(self):
        with PlanningReservations(self.db,self.cap) as r:
            a=r.reserve('job1',A,resources(),workspace=self.root);r.hold_unknown('job1',a['local_reservation_id'])
        with PlanningReservations(self.db,self.cap) as r:
            self.assertEqual(r.snapshot()['logical_active']['jobs'],1)
            with self.assertRaisesRegex(ValueError,'STALE_OR_UNKNOWN'):r.abandon_unstarted_plan('job1',a['local_reservation_id'])
    def test_capacity_change_rejected(self):
        with PlanningReservations(self.db,self.cap):pass
        with self.assertRaisesRegex(ValueError,'CAPACITY_CHANGED'):PlanningReservations(self.db,{**self.cap,'jobs':3})
    def test_concurrent_budget(self):
        with PlanningReservations(self.db,self.cap):pass
        def f(i):
            try:
                with PlanningReservations(self.db,self.cap) as r:r.reserve(f'job{i}',A,resources(),workspace=self.root)
                return True
            except ValueError as e:
                if 'CAPACITY' not in str(e):raise
                return False
        with ThreadPoolExecutor(max_workers=5) as pool:out=list(pool.map(f,range(5)))
        self.assertEqual(sum(out),2)
    def test_vram_unverified(self):
        cap={**self.cap,'vram_bytes':1024**2}
        with PlanningReservations(self.db,cap) as r:
            with self.assertRaisesRegex(ValueError,'VRAM_UNVERIFIED'):r.reserve('job1',A,resources(vram_bytes=1),workspace=self.root)
    def test_stale_release_token(self):
        with PlanningReservations(self.db,self.cap) as r:
            r.reserve('job1',A,resources(),workspace=self.root)
            with self.assertRaisesRegex(ValueError,'STALE_OR_UNKNOWN'):r.abandon_unstarted_plan('job1','wrong')
    def test_process_death_rolls_back_uncommitted_reservation(self):
        import subprocess,sys,signal
        with PlanningReservations(self.db,self.cap):pass
        code="""import sqlite3,sys; c=sqlite3.connect(sys.argv[1],isolation_level=None); c.execute('BEGIN IMMEDIATE'); c.execute('INSERT INTO planning_reservations VALUES(?,?,?,?,?,NULL)',('ghost','a'*64,'dead',sys.argv[2],'RESERVED'));print('READY',flush=True);input()"""
        p=subprocess.Popen([sys.executable,'-c',code,str(self.db),json.dumps(resources())],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
        try:
            self.assertEqual(p.stdout.readline().strip(),'READY');p.send_signal(signal.SIGKILL);self.assertEqual(p.wait(timeout=5),-signal.SIGKILL)
        finally:
            if p.poll() is None:p.kill();p.wait(timeout=5)
            p.stdin.close();p.stdout.close()
        with PlanningReservations(self.db,self.cap) as r:self.assertEqual(r.snapshot()['logical_active']['jobs'],0)
    def test_boolean_vector_rejected(self):
        with self.assertRaises(ValueError):request_vector(resources(jobs=True))

class QualityTests(unittest.TestCase):
    def test_aligned_identical_and_known_offset(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'a.png';q=Path(d)/'b.png';Image.new('RGB',(32,32),(100,100,100)).save(p);Image.new('RGB',(32,32),(110,110,110)).save(q)
            r=paired_rgb_metrics(p,p);self.assertTrue(r['psnr_infinite']);self.assertEqual(r['ssim'],1);self.assertFalse(r['visual_quality_approved'])
            r=paired_rgb_metrics(p,q);self.assertAlmostEqual(r['mae_0_1'],10/255);self.assertAlmostEqual(r['psnr_db'],20*math.log10(255/10));self.assertAlmostEqual(r['ssim'],(2*100*110+(.01*255)**2)/(100**2+110**2+(.01*255)**2),places=9)
    def test_unaligned_and_alpha_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'a.png';q=Path(d)/'b.png';Image.new('RGB',(32,32)).save(p);Image.new('RGB',(33,32)).save(q)
            with self.assertRaisesRegex(ValueError,'ALIGNMENT'):paired_rgb_metrics(p,q)
            Image.new('RGBA',(32,32)).save(q)
            with self.assertRaisesRegex(ValueError,'RGB_GEOMETRY'):paired_rgb_metrics(p,q)

if __name__=='__main__':unittest.main()
