"""Authored metadata/trajectory fixtures, not video inference."""
import copy,math,unittest
from studio.continuity_ledger import audit
from studio.scene_state import canonical_state,state_digest
from studio.camera_plan import build
from studio.visual_director import planned_shots

A='a'*64;B='b'*64;C='c'*64

def state(x=0,light='window'):
    return {'lighting':light,'time_of_day':'morning','weather':'clear','palette':'warm','materials_sha256':A,
            'actors':{'actor':[x,0,1]},'props':{'chair':[1,0,1]}}

def shot(name,entry=None,end=None,**extra):
    e=entry or state();z=end or copy.deepcopy(e)
    return {'scene_id':name,'continuity':{'location':{'id':'room','layout_sha256':A},
      'cast':[{'body_id':'actor','age_variant':'adult','reference_sha256':B,'wardrobe_id':'coat'}],
      'props':[{'id':'chair','reference_sha256':C}],
      'scene_state':{'entry':e,'exit':z,**extra}}}

def h(s):return state_digest(canonical_state(s,['actor'],['chair']))

def camera(kind='dolly',end=None,target=None):
    return {'kind':kind,'fps':24,'frames':241,'sensor_width_mm':36,'keyframes':[
        {'frame':0,'position_m':[0,0,4],'target_m':[0,0,0],'focal_mm':50,'focus_m':4,'f_number':2.8},
        {'frame':240,'position_m':end or [0,0,2],'target_m':target or [0,0,0],'focal_mm':50,'focus_m':2,'f_number':2.8}]}

class SceneTests(unittest.TestCase):
    def test_motion_state_chain(self):
        r=audit([shot('s1',state(),state(1),change_reason='Actor walks toward chair'),shot('s2',state(1))],strict=True,require_scene_state=True)
        self.assertTrue(r['scene_state']['declared_state_chain_complete']);self.assertFalse(r['scene_state']['visual_consistency_verified'])
    def test_unexplained_teleport_rejected(self):
        with self.assertRaisesRegex(ValueError,'UNRECONCILED_CUT'):audit([shot('s1'),shot('s2',state(1))])
    def test_unexplained_lighting_rejected(self):
        with self.assertRaisesRegex(ValueError,'UNRECONCILED_CUT'):audit([shot('s1'),shot('s2',state(light='moon'))])
    def test_cut_bound_exact_states(self):
        cut={'from_sha256':h(state()),'to_sha256':h(state(1)),'reason':'Approved transition after offscreen movement','reviewed_by':'editor'}
        r=audit([shot('s1'),shot('s2',state(1),cut=cut)],require_scene_state=True);self.assertTrue(r['scene_state']['reports'][1]['cut_declared']);self.assertFalse(r['scene_state']['reviewer_identity_verified'])
        cut['to_sha256']=C
        with self.assertRaises(ValueError):audit([shot('s1'),shot('s2',state(1),cut=cut)])
    def test_missing_state_gap_and_required(self):
        mid=shot('s2');del mid['continuity']['scene_state']
        with self.assertRaisesRegex(ValueError,'INCOMPLETE'):audit([shot('s1'),mid],require_scene_state=True)
        with self.assertRaisesRegex(ValueError,'UNRECONCILED_CUT'):audit([shot('s1'),mid,shot('s3')])
    def test_invalid_nonfinite_and_missing_actor(self):
        for val in (float('nan'),True):
            s=state();s['actors']['actor'][0]=val
            with self.assertRaises(ValueError):audit([shot('s1',s)])
        s=state();s['actors']={}
        with self.assertRaises(ValueError):audit([shot('s1',s)])
    def test_in_shot_change_requires_reason(self):
        with self.assertRaises(ValueError):audit([shot('s1',state(),state(1))])
    def test_duplicate_subject_denied(self):
        s=shot('s1');s['continuity']['cast']*=2
        with self.assertRaisesRegex(ValueError,'DUPLICATE_SUBJECT'):audit([s])

class CameraTests(unittest.TestCase):
    def test_deterministic_241_sample_clock_and_fov(self):
        spec=camera();r=build(spec);self.assertEqual(r['plan_sha256'],build(spec)['plan_sha256']);self.assertEqual(len(r['samples']),241)
        self.assertEqual(r['samples'][-1]['time_seconds'],10);self.assertEqual(r['samples'][0]['position_m'],[0.,0.,4.]);self.assertEqual(r['samples'][-1]['position_m'],[0.,0.,2.]);self.assertAlmostEqual(r['samples'][120]['position_m'][2],3.);self.assertAlmostEqual(r['samples'][0]['horizontal_fov_deg'],39.5977527);self.assertFalse(r['rendered_motion_verified'])
        for row in r['samples']:
            basis=row['basis_rows']
            for i in range(3):
                for j in range(3):self.assertAlmostEqual(sum(x*y for x,y in zip(basis[i],basis[j])),float(i==j),places=10)
    def test_orbit_preserves_radius_not_linear_chord(self):
        r=build(camera('orbit',[4,0,0]));self.assertAlmostEqual(r['samples'][120]['position_m'][0],math.sqrt(8));self.assertTrue(all(abs(math.hypot(s['position_m'][0],s['position_m'][2])-4)<1e-9 for s in r['samples']))
    def test_invalid_dolly_axis_and_static(self):
        with self.assertRaisesRegex(ValueError,'AXIS'):build(camera('dolly',[2,0,2]))
        with self.assertRaisesRegex(ValueError,'STATIC_CHANGED'):build(camera('static'))
    def test_focus_pull_requires_stationary_optics_except_focus(self):
        r=build(camera('focus_pull',[0,0,4]));self.assertEqual(r['samples'][120]['focus_m'],3)
        with self.assertRaises(ValueError):build(camera('focus_pull'))
    def test_continuous_singularity_between_samples(self):
        s=camera('dolly',[0,0,-1]);s['frames']=2;s['keyframes'][1]['frame']=1
        with self.assertRaisesRegex(ValueError,'SINGULARITY'):build(s)
    def test_rotation_no_translation(self):
        with self.assertRaisesRegex(ValueError,'ROTATION_TRANSLATION'):build(camera('pan',[1,0,4],[1,0,0]))
    def test_director_real_integration_authored_clock(self):
        ep={'id':'EP1','fps':24,'continuity_start':'pre','continuity_end':'pre','scenes':[{'id':'S01','duration':10,'shot':'Camera looks across room','palette':'earth','continuity':{'state':'pre'},'neural_camera_plan':camera()}]}
        r=planned_shots(ep);self.assertEqual(r['shots'][0]['neural_camera_plan']['frames'],241);self.assertFalse(r['shots'][0]['neural_camera_plan']['dispatch_allowed'])
        ep['scenes'][0]['duration']=9
        with self.assertRaisesRegex(ValueError,'sample clock'):planned_shots(ep)

if __name__=='__main__':unittest.main()
