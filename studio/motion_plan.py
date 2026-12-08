"""Authored world-space joint sequence diagnostics. No pose inference or model execution."""
from __future__ import annotations
import math
from .scene_state import state_digest, _point
from .continuity_ledger import _identifier


def number(v,lo,hi):
    if type(v) not in (int,float) or not math.isfinite(v) or not lo<=v<=hi:raise ValueError('MOTION_NUMERIC')
    return float(v)


def validate_motion(spec):
    fields={'body_id','identity_sha256','fps','frames','joints','bones','samples','contacts','limits'}
    if type(spec) is not dict or set(spec)!=fields:raise ValueError('MOTION_SCHEMA')
    from .continuity_ledger import _hash
    _identifier(spec['body_id'],'motion body');_hash(spec['identity_sha256'],'identity')
    fps,n=spec['fps'],spec['frames']
    if type(fps) is not int or fps!=24 or type(n) is not int or not 9<=n<=241 or (n-1)%4:raise ValueError('MOTION_CLOCK')
    joints=spec['joints']
    if type(joints) is not list or not 2<=len(joints)<=64 or len(set(_identifier(j,'joint') for j in joints))!=len(joints) or 'root' not in joints:raise ValueError('MOTION_JOINTS')
    bones=spec['bones'];parents={}
    if type(bones) is not list or len(bones)!=len(joints)-1:raise ValueError('MOTION_BONES')
    for b in bones:
        if type(b) is not dict or set(b)!={'parent','child','length_m','tolerance_m'}:raise ValueError('MOTION_BONE_SCHEMA')
        p,c=b['parent'],b['child']
        if p not in joints or c not in joints or c=='root' or c==p or c in parents:raise ValueError('MOTION_BONE_TREE')
        parents[c]=(p,number(b['length_m'],.001,5),number(b['tolerance_m'],0,.10))
    for j in joints:
        seen=set();cur=j
        while cur!='root':
            if cur in seen or cur not in parents:raise ValueError('MOTION_BONE_TREE')
            seen.add(cur);cur=parents[cur][0]
    limits=spec['limits']
    if type(limits) is not dict or set(limits)!={'max_speed_m_s','max_accel_m_s2','contact_slip_m','ground_y_m','ground_tolerance_m'}:raise ValueError('MOTION_LIMITS')
    speed=number(limits['max_speed_m_s'],.01,100);acc=number(limits['max_accel_m_s2'],.01,1000)
    slip=number(limits['contact_slip_m'],0,.2);ground=number(limits['ground_y_m'],-10000,10000);tol=number(limits['ground_tolerance_m'],0,.1)
    samples=spec['samples'];positions=[];max_speed=max_accel=0.
    if type(samples) is not list or len(samples)!=n:raise ValueError('MOTION_SAMPLE_COUNT')
    for i,s in enumerate(samples):
        if type(s) is not dict or set(s)!={'frame','positions_m'} or type(s['frame']) is not int or s['frame']!=i or type(s['positions_m']) is not dict or set(s['positions_m'])!=set(joints):raise ValueError('MOTION_SAMPLE_SCHEMA')
        pose={j:_point(s['positions_m'][j]) for j in joints}
        for c,(p,length,tolerance) in parents.items():
            if abs(math.dist(pose[p],pose[c])-length)>tolerance+1e-9:raise ValueError('MOTION_BONE_LENGTH')
        for j in joints:
            if pose[j][1]<ground-tol:raise ValueError('MOTION_GROUND_PENETRATION')
            if i:
                v=math.dist(pose[j],positions[-1][j])*fps;max_speed=max(max_speed,v)
                if v>speed+1e-9:raise ValueError('MOTION_SPEED')
            if i>=2:
                a=math.sqrt(sum((x-2*y+z)**2 for x,y,z in zip(pose[j],positions[-1][j],positions[-2][j])))*fps**2
                max_accel=max(max_accel,a)
                if a>acc+1e-9:raise ValueError('MOTION_ACCELERATION')
        positions.append(pose)
    contacts=spec['contacts'];occupied=set()
    if type(contacts) is not list or len(contacts)>512:raise ValueError('MOTION_CONTACTS')
    for c in contacts:
        if type(c) is not dict or set(c)!={'joint','start','end'} or c['joint'] not in joints or type(c['start']) is not int or type(c['end']) is not int or not 0<=c['start']<c['end']<n:raise ValueError('MOTION_CONTACT_SCHEMA')
        j,a,b=c['joint'],c['start'],c['end'];p=positions[a][j]
        for i in range(a,b+1):
            if (j,i) in occupied:raise ValueError('MOTION_CONTACT_OVERLAP')
            occupied.add((j,i));q=positions[i][j]
            if abs(q[1]-ground)>tol or math.dist(p,q)>slip+1e-9:raise ValueError('MOTION_CONTACT_SLIP')
    return {'motion_sha256':state_digest(spec),'body_id':spec['body_id'],'identity_sha256':spec['identity_sha256'],'fps':fps,'frames':n,
            'root_entry_m':positions[0]['root'],'root_exit_m':positions[-1]['root'],'max_sample_speed_m_s':max_speed,'max_sample_accel_m_s2':max_accel,
            'contact_samples':len(occupied),'scope':'AUTHORED_SAMPLED_SKELETON_ONLY','neural_motion_verified':False,'dispatch_allowed':False}
