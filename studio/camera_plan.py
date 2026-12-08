"""Deterministic authored 3D camera conditioning plan; no renderer or neural backend.
Coordinates: right-handed world, meters, +Y up, camera looks toward target.
No claim of achieved optical effects, camera motion or model support.
"""
import math
from .scene_state import state_digest

KINDS={'static','dolly','truck','pedestal','pan','tilt','orbit','crane','tracking','handheld','focus_pull'}

def _scalar(v,lo,hi):
    if type(v) not in (int,float) or not math.isfinite(v) or not lo<=v<=hi:raise ValueError('CAMERA_NUMBER')
    return float(v)

def _vec(v):
    if type(v) is not list or len(v)!=3:raise ValueError('CAMERA_VECTOR')
    return [_scalar(x,-10000,10000) for x in v]

def _lerp(a,b,t):return [x+(y-x)*t for x,y in zip(a,b)]
def _norm(v):return math.sqrt(sum(x*x for x in v))
def _delta(a,b):return [x-y for x,y in zip(a,b)]
def _dot(a,b):return sum(x*y for x,y in zip(a,b))
def _cross(a,b):return [a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]]
def _normalize(v):
    n=_norm(v)
    if n<1e-8:raise ValueError('CAMERA_DEGENERATE_BASIS')
    return [x/n for x in v]

def _basis(position,target):
    forward=_normalize(_delta(target,position));right=_normalize(_cross(forward,[0.,1.,0.]));up=_cross(right,forward)
    return [right,up,[-x for x in forward]]

def build(spec):
    fields={'kind','fps','frames','sensor_width_mm','keyframes'}
    if type(spec) is not dict or set(spec)!=fields or not isinstance(spec['kind'],str) or spec['kind'] not in KINDS:raise ValueError('CAMERA_SPEC')
    fps,frames=spec['fps'],spec['frames']
    if type(fps) is not int or type(frames) is not int or not 1<=fps<=120 or not 2<=frames<=241:raise ValueError('CAMERA_CLOCK')
    sensor=_scalar(spec['sensor_width_mm'],4,70);keys=spec['keyframes']
    if type(keys) is not list or not 2<=len(keys)<=frames:raise ValueError('CAMERA_KEYFRAMES')
    cooked=[]
    for key in keys:
        if type(key) is not dict or set(key)!={'frame','position_m','target_m','focal_mm','focus_m','f_number'}:raise ValueError('CAMERA_KEYFRAME')
        frame=key['frame']
        if type(frame) is not int or not 0<=frame<frames or cooked and frame<=cooked[-1]['frame']:raise ValueError('CAMERA_KEY_ORDER')
        position,target=_vec(key['position_m']),_vec(key['target_m']);_basis(position,target)
        cooked.append({'frame':frame,'position_m':position,'target_m':target,'focal_mm':_scalar(key['focal_mm'],8,400),
                       'focus_m':_scalar(key['focus_m'],.05,10000),'f_number':_scalar(key['f_number'],.7,64)})
    if cooked[0]['frame']!=0 or cooked[-1]['frame']!=frames-1:raise ValueError('CAMERA_KEY_COVERAGE')
    kind=spec['kind'];first=cooked[0]
    fixed_pose=all(k['position_m']==first['position_m'] and k['target_m']==first['target_m'] for k in cooked)
    if kind=='static' and any(any(k[f]!=first[f] for f in ('position_m','target_m','focal_mm','focus_m','f_number')) for k in cooked):raise ValueError('CAMERA_STATIC_CHANGED')
    if kind=='focus_pull' and (not fixed_pose or len({k['focus_m'] for k in cooked})<2 or any(k['focal_mm']!=first['focal_mm'] or k['f_number']!=first['f_number'] for k in cooked)):raise ValueError('CAMERA_FOCUS_PULL_CONTRACT')
    if kind in {'pan','tilt'} and any(k['position_m']!=first['position_m'] for k in cooked):raise ValueError('CAMERA_ROTATION_TRANSLATION')
    if kind not in {'static','focus_pull'} and fixed_pose:raise ValueError('CAMERA_NO_POSE_CHANGE')
    if kind in {'dolly','truck','pedestal','orbit','crane','tracking','handheld'} and all(k['position_m']==first['position_m'] for k in cooked):raise ValueError('CAMERA_NO_TRANSLATION')
    # Verify the authored translation relative to the initial camera basis.
    right,up,back=_basis(first['position_m'],first['target_m'])
    if kind in {'dolly','truck','pedestal'}:
        axis={'dolly':back,'truck':right,'pedestal':[0.,1.,0.]}[kind]
        for k in cooked:
            d=_delta(k['position_m'],first['position_m']);along=_dot(d,axis)
            if _norm(_delta(d,[along*x for x in axis]))>1e-5:raise ValueError('CAMERA_TRANSLATION_AXIS')
    if kind=='crane' and all(k['position_m'][1]==first['position_m'][1] for k in cooked):raise ValueError('CAMERA_CRANE_HEIGHT')
    if kind=='tracking' and all(k['target_m']==first['target_m'] for k in cooked):raise ValueError('CAMERA_TRACKING_TARGET')
    if kind=='pan':
        y=_normalize(_delta(first['target_m'],first['position_m']))[1]
        if any(abs(_normalize(_delta(k['target_m'],k['position_m']))[1]-y)>1e-5 for k in cooked):raise ValueError('CAMERA_PAN_ELEVATION')
    if kind=='tilt':
        f=_delta(first['target_m'],first['position_m']);horizontal=_normalize([f[0],0.,f[2]])
        for k in cooked:
            v=_delta(k['target_m'],k['position_m']);h=_normalize([v[0],0.,v[2]])
            if _norm(_delta(h,horizontal))>1e-5:raise ValueError('CAMERA_TILT_AZIMUTH')
    orbit_radius=None
    if kind=='orbit':
        target=first['target_m'];v=_delta(first['position_m'],target);orbit_radius=math.hypot(v[0],v[2]);height=v[1]
        if orbit_radius<1e-6:raise ValueError('CAMERA_ORBIT_RADIUS')
        for k in cooked:
            v=_delta(k['position_m'],target)
            if k['target_m']!=target or abs(math.hypot(v[0],v[2])-orbit_radius)>1e-5 or abs(v[1]-height)>1e-5:raise ValueError('CAMERA_ORBIT_GEOMETRY')
    else:
        # No continuous segment may cross a coincident target or the up-axis,
        # even when the singularity falls between two sampled frames.
        for a,b in zip(cooked,cooked[1:]):
            x=_delta(a['target_m'],a['position_m']);y=_delta(b['target_m'],b['position_m'])
            x=[x[0],0.,x[2]];y=[y[0],0.,y[2]];d=_delta(y,x);n=_dot(d,d)
            t=min(1.,max(0.,-_dot(x,d)/n)) if n else 0.
            if _norm(_lerp(x,y,t))<1e-8:raise ValueError('CAMERA_CONTINUOUS_SINGULARITY')
    # Piecewise quintic ease gives zero velocity and acceleration at authored keyframes.
    samples=[];j=0
    for i in range(frames):
        while j<len(cooked)-2 and i>cooked[j+1]['frame']:j+=1
        a,b=cooked[j:j+2];t=(i-a['frame'])/(b['frame']-a['frame']);q=t**3*(10+t*(-15+6*t))
        pos,target=_lerp(a['position_m'],b['position_m'],q),_lerp(a['target_m'],b['target_m'],q)
        if orbit_radius is not None:
            va,vb=_delta(a['position_m'],target),_delta(b['position_m'],target)
            aa,ab=math.atan2(va[2],va[0]),math.atan2(vb[2],vb[0]);step=(ab-aa+math.pi)%(2*math.pi)-math.pi
            if abs(abs(step)-math.pi)<1e-7:raise ValueError('CAMERA_ORBIT_AMBIGUOUS_ARC')
            angle=aa+step*q;pos=[target[0]+orbit_radius*math.cos(angle),target[1]+va[1],target[2]+orbit_radius*math.sin(angle)]
            if i==a['frame']:pos=list(a['position_m'])
            if i==b['frame']:pos=list(b['position_m'])
        focal=a['focal_mm']+(b['focal_mm']-a['focal_mm'])*q
        samples.append({'frame':i,'time_seconds':i/fps,'position_m':pos,'target_m':target,'basis_rows':_basis(pos,target),
                        'focal_mm':focal,'horizontal_fov_deg':math.degrees(2*math.atan(sensor/(2*focal))),
                        'focus_m':a['focus_m']+(b['focus_m']-a['focus_m'])*q,'f_number':a['f_number']+(b['f_number']-a['f_number'])*q})
    return {'scope':'AUTHORED_CAMERA_CONDITIONING_PLAN_ONLY','kind':kind,'fps':fps,'frames':frames,'samples':samples,
            'plan_sha256':state_digest(samples),'model_conditioning_verified':False,'rendered_motion_verified':False,'dispatch_allowed':False}


def audit_plan(plan, *, limits, obstacles, subjects, aspect_ratio):
    """Diagnostics of sampled authored camera paths; no image/depth inference.
    Obstacles are declared world-space AABBs. Segment intersection is checked,
    but true curved-path continuous collision and real occlusion are unverified.
    """
    if plan.get('plan_sha256')!=state_digest(plan.get('samples')):raise ValueError('CAMERA_PLAN_DIGEST')
    fps=plan['fps'];samples=plan['samples']
    if len(samples)!=plan['frames'] or any(s['frame']!=i or s['time_seconds']!=i/fps for i,s in enumerate(samples)):raise ValueError('CAMERA_PLAN_CLOCK')
    if type(limits) is not dict or set(limits)!={'max_speed_m_s','max_accel_m_s2','max_jerk_m_s3','clearance_m'}:raise ValueError('CAMERA_AUDIT_LIMITS')
    vmax=_scalar(limits['max_speed_m_s'],.001,1000);amax=_scalar(limits['max_accel_m_s2'],.001,10000);jmax=_scalar(limits['max_jerk_m_s3'],.001,100000);margin=_scalar(limits['clearance_m'],0,10)
    ar=_scalar(aspect_ratio,.1,10)
    if type(obstacles) is not list or len(obstacles)>128 or type(subjects) is not dict or len(subjects)>8:raise ValueError('CAMERA_AUDIT_WORLD')
    boxes=[]
    for box in obstacles:
        if type(box) is not dict or set(box)!={'min_m','max_m'}:raise ValueError('CAMERA_AUDIT_BOX')
        a,b=_vec(box['min_m']),_vec(box['max_m'])
        if any(x>=y for x,y in zip(a,b)):raise ValueError('CAMERA_AUDIT_BOX')
        boxes.append(([x-margin for x in a],[x+margin for x in b]))
    def intersects(a,b,lo,hi):
        t0,t1=0.,1.
        for x,y,l,h in zip(a,b,lo,hi):
            d=y-x
            if abs(d)<1e-12:
                if x<l or x>h:return False
            else:
                u,v=sorted(((l-x)/d,(h-x)/d));t0=max(t0,u);t1=min(t1,v)
                if t0>t1:return False
        return True
    p=[_vec(s['position_m']) for s in samples]
    v=[[(y-x)*fps for x,y in zip(a,b)] for a,b in zip(p,p[1:])]
    a=[[(y-x)*fps for x,y in zip(a,b)] for a,b in zip(v,v[1:])]
    j=[[(y-x)*fps for x,y in zip(a,b)] for a,b in zip(a,a[1:])]
    peaks=[max((_norm(x) for x in seq),default=0.) for seq in (v,a,j)]
    if any(x>y+1e-9 for x,y in zip(peaks,(vmax,amax,jmax))):raise ValueError('CAMERA_KINEMATIC_LIMIT')
    if any(intersects(a,b,lo,hi) for a,b in zip(p,p[1:]) for lo,hi in boxes):raise ValueError('CAMERA_DECLARED_OBSTACLE')
    visibility={}
    for name,trajectory in subjects.items():
        from .continuity_ledger import _identifier
        _identifier(name,'camera subject')
        if type(trajectory) is not list or len(trajectory)!=len(samples):raise ValueError('CAMERA_SUBJECT_CLOCK')
        visible=0;occluded=0
        for row,point in zip(samples,trajectory):
            point=_vec(point);delta=_delta(point,row['position_m']);right,up,back=row['basis_rows'];depth=-_dot(delta,back)
            if depth<=1e-8:continue
            tangent=math.tan(math.radians(row['horizontal_fov_deg']/2))
            if abs(_dot(delta,right))<=depth*tangent and abs(_dot(delta,up))<=depth*tangent/ar:
                visible+=1
                if any(intersects(row['position_m'],point,lo,hi) for lo,hi in boxes):occluded+=1
        visibility[name]={'point_in_frustum_samples':visible,'declared_aabb_occlusion_samples':occluded,'total':len(samples)}
    return {'plan_sha256':plan['plan_sha256'],'sample_peak_speed_m_s':peaks[0],'sample_peak_accel_m_s2':peaks[1],'sample_peak_jerk_m_s3':peaks[2],
            'subject_diagnostics':visibility,'scope':'SAMPLED_PLAN_AND_DECLARED_GEOMETRY_ONLY','visual_occlusion_verified':False,'dispatch_allowed':False}
