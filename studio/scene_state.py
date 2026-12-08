"""Authored spatial/environment continuity, not visual or model qualification."""
from __future__ import annotations
import hashlib,json,math,re

SHA=re.compile(r'[0-9a-f]{64}')
ID=re.compile(r'[A-Za-z0-9_][A-Za-z0-9_.-]{1,80}')


def state_digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()).hexdigest()


def _text(value):
    if not isinstance(value,str) or not 1<=len(value.strip())<=200 or value!=value.strip():
        raise ValueError('SCENE_STATE_TEXT')
    return value


def _point(value):
    if type(value) is not list or len(value)!=3 or any(type(x) not in (int,float) or not math.isfinite(x) or abs(x)>100000 for x in value):
        raise ValueError('SCENE_STATE_POSITION_METERS')
    return [float(x) if x else 0.0 for x in value]


def _positions(value,expected):
    if type(value) is not dict or set(value)!=set(expected) or any(not ID.fullmatch(k) for k in value):
        raise ValueError('SCENE_STATE_SUBJECT_SET')
    return {k:_point(v) for k,v in sorted(value.items())}


def canonical_state(value, actors, props):
    if type(value) is not dict or set(value)!={'lighting','time_of_day','weather','palette','materials_sha256','actors','props'}:
        raise ValueError('SCENE_STATE_SCHEMA')
    if not isinstance(value['materials_sha256'],str) or not SHA.fullmatch(value['materials_sha256']):
        raise ValueError('SCENE_STATE_MATERIALS')
    return {**{k:_text(value[k]) for k in ('lighting','time_of_day','weather','palette')},
            'materials_sha256':value['materials_sha256'],
            'actors':_positions(value['actors'],actors),'props':_positions(value['props'],props)}


class SceneLedger:
    def __init__(self):
        self.last={};self.gaps=set();self.count=0;self.reports=[]
    def missing(self,scene):
        self.gaps.update(self.last);self.reports.append({'scene':scene,'status':'UNVERIFIED_MISSING_STATE'})
    def record(self,scene,location,cast,props,value):
        if not isinstance(location,dict) or not isinstance(location.get('id'),str):
            raise ValueError('SCENE_STATE_REQUIRES_LOCATION')
        lid=location['id'];actors=[x['body_id'] for x in cast];objects=[x['id'] for x in props]
        if len(set(actors))!=len(actors) or len(set(objects))!=len(objects):
            raise ValueError('SCENE_STATE_DUPLICATE_SUBJECT')
        if type(value) is not dict or not {'entry','exit'}<=set(value) or set(value)-{'entry','exit','cut','change_reason'}:
            raise ValueError('SCENE_STATE_SCHEMA')
        entry=canonical_state(value['entry'],actors,objects);end=canonical_state(value['exit'],actors,objects)
        before,after=state_digest(entry),state_digest(end)
        prior=self.last.get(lid)
        cut=value.get('cut')
        if prior is not None and (before!=prior or lid in self.gaps):
            if type(cut) is not dict or set(cut)!={'from_sha256','to_sha256','reason','reviewed_by'} or cut['from_sha256']!=prior or cut['to_sha256']!=before or len(_text(cut['reason']))<12 or len(_text(cut['reviewed_by']))<3:
                raise ValueError('SCENE_STATE_UNRECONCILED_CUT')
        elif cut is not None:
            raise ValueError('SCENE_STATE_UNUSED_CUT')
        if before!=after:
            if len(_text(value.get('change_reason')))<12:
                raise ValueError('SCENE_STATE_CHANGE_REASON')
        elif value.get('change_reason') is not None:
            raise ValueError('SCENE_STATE_UNUSED_CHANGE_REASON')
        # A missing state invalidates any previous location chain, not just the next shot.
        self.last[lid]=after;self.gaps.discard(lid);self.count+=1
        self.reports.append({'scene':scene,'location':lid,'entry_sha256':before,'exit_sha256':after,
                             'status':'DECLARED_STATE_CHAIN_CHECKED','cut_declared':cut is not None})
    def result(self,total):
        return {'coverage':self.count,'total':total,'declared_state_chain_complete':self.count==total,
                'visual_consistency_verified':False,'reviewer_identity_verified':False,'reports':self.reports}
