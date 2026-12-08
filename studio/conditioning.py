"""Compile an authored shot into the existing Wan2.2 TI2V I2V graph.

Only graph inputs present in the pinned ComfyUI source are emitted. Camera,
pose, multi-view identity and world-state metadata are audit anchors, not native
conditioning channels. This module never executes or grants permission.
"""
from __future__ import annotations
from pathlib import Path
from .scene_state import state_digest, canonical_state
from .continuity_ledger import _identifier, _hash, audit
from .identity_qc import identity_contract, verify_reference
from .camera_plan import build, audit_plan
from .motion_plan import validate_motion
from .comfy_neural import wan22_workflow, NEGATIVE
from .v818_engine import COMFY_SHA
from .premium_assets import resolve_asset

CAPABILITY_SCOPE='PINNED_COMFY_SOURCE_AND_EXISTING_I2V_GRAPH_ONLY'
NATIVE={'start_image','prompt','negative','seed','width','height','frames','steps'}
UNSUPPORTED={'identity_embedding','multi_view','pose','camera_trajectory','motion_embedding','lora','ip_adapter','scene_geometry','reference_attention'}
SIZES={'establishing','wide','medium','close_up','extreme_close_up','over_shoulder','pov','reaction','tracking'}


def _text(v,maximum=160):
    if not isinstance(v,str) or not 1<=len(v)<=maximum or v!=v.strip() or any(ord(c)<32 for c in v):raise ValueError('CONDITIONING_TEXT')
    return v


def compile_shot(spec, *, registry, assets: Path, expected_scene_sha256):
    fields={'shot_id','scene','scene_sha256','identity_versions','reference','camera','camera_audit','motion','composition','prompt','requested_native','geometry','resources'}
    if type(spec) is not dict or set(spec)!=fields:raise ValueError('CONDITIONING_SCHEMA')
    sid=_identifier(spec['shot_id'],'shot');scene=spec['scene']
    if type(scene) is not dict or scene.get('scene_id')!=sid:raise ValueError('CONDITIONING_SCENE_ID')
    if spec['scene_sha256']!=_hash(expected_scene_sha256,'expected scene') or state_digest(scene)!=expected_scene_sha256:raise ValueError('CONDITIONING_STALE_SCENE')
    audit([scene],strict=True,require_scene_state=True)
    cont=scene['continuity'];cast=cont['cast'];props=cont.get('props',[])
    actor_ids={x['body_id'] for x in cast}
    versions=spec['identity_versions']
    if type(versions) is not dict or set(versions)!=actor_ids:raise ValueError('CONDITIONING_CAST')
    identities={k:identity_contract(k,v,registry,assets) for k,v in sorted(versions.items())}
    for actor in cast:
        ident=identities[actor['body_id']]
        if actor['reference_sha256'] not in {x['sha256'] for x in ident['references']}:raise ValueError('CONDITIONING_IDENTITY_ANCHOR')
    # The shot start image is a composition reference, not one image per actor.
    ref=spec['reference'];ref_fields={'file','view','sha256','review_status','rights','rights_note'}
    if type(ref) is not dict or set(ref)!=ref_fields or ref['view'] not in {'front','three_quarter','profile','full_body','expression'}:raise ValueError('CONDITIONING_REFERENCE')
    ref_checked=verify_reference(ref,assets,strict=True)
    requested=spec['requested_native']
    if type(requested) is not list or any(not isinstance(x,str) for x in requested) or len(requested)!=len(set(requested)) or not set(requested)<=NATIVE or not {'start_image','prompt'}<=set(requested):raise ValueError('CONDITIONING_UNSUPPORTED_NATIVE_INPUT')
    g=spec['geometry'];gf={'width','height','frames','fps','seed','steps','profile'}
    if type(g) is not dict or set(g)!=gf or type(g['fps']) is not int or g['fps']!=24:raise ValueError('CONDITIONING_GEOMETRY')
    camera=build(spec['camera'])
    if (camera['fps'],camera['frames'])!=(g['fps'],g['frames']):raise ValueError('CONDITIONING_CAMERA_CLOCK')
    if type(g['width']) is not int or type(g['height']) is not int or g['width']<=0 or g['height']<=0:raise ValueError('CONDITIONING_GEOMETRY')
    ca=spec['camera_audit']
    if type(ca) is not dict or set(ca)!={'limits','obstacles','subjects'} or type(ca['subjects']) is not dict or set(ca['subjects'])!=actor_ids:raise ValueError('CONDITIONING_CAMERA_AUDIT')
    cam_check=audit_plan(camera,**ca,aspect_ratio=g['width']/g['height'])
    motions=spec['motion'];motion_reports={}
    if type(motions) is not dict or set(motions)!=actor_ids:raise ValueError('CONDITIONING_MOTION_CAST')
    entry=canonical_state(cont['scene_state']['entry'],actor_ids,[x['id'] for x in props]);end=canonical_state(cont['scene_state']['exit'],actor_ids,[x['id'] for x in props])
    for body,motion in motions.items():
        r=validate_motion(motion)
        if r['body_id']!=body or r['identity_sha256']!=identities[body]['identity_sha256']:raise ValueError('CONDITIONING_MOTION_IDENTITY')
        if (r['fps'],r['frames'])!=(g['fps'],g['frames']):raise ValueError('CONDITIONING_MOTION_CLOCK')
        if r['root_entry_m']!=entry['actors'][body] or r['root_exit_m']!=end['actors'][body]:raise ValueError('CONDITIONING_MOTION_WORLD_CONFLICT')
        if any(list(point)!=row['positions_m']['root'] for point,row in zip(ca['subjects'][body],motion['samples'])):raise ValueError('CONDITIONING_CAMERA_MOTION_CONFLICT')
        motion_reports[body]=r
    comp=spec['composition'];cf={'shot_size','framing','lighting','focus','screen_direction'}
    if type(comp) is not dict or set(comp)!=cf or comp['shot_size'] not in SIZES or comp['screen_direction'] not in {'left_to_right','right_to_left','neutral'}:raise ValueError('CONDITIONING_COMPOSITION')
    for k in cf:_text(comp[k])
    base=_text(spec['prompt'],1800)
    # Every human-readable instruction has authored provenance. No new narrative events.
    # Camera kind and identity descriptors are soft text guidance only.
    descriptions=[]
    for body,identity in identities.items():
        # Height is not a native input; include explicit visual text only.
        descriptions.append(body+': '+', '.join(f'{k}={v}' for k,v in sorted(identity['appearance'].items())))
    prompt='; '.join([base, 'shot='+comp['shot_size'], 'framing='+comp['framing'], 'lighting='+comp['lighting'], 'focus='+comp['focus'], 'screen direction='+comp['screen_direction'], 'camera='+camera['kind'], *descriptions])
    if len(prompt)>1800:raise ValueError('CONDITIONING_PROMPT_OVERFLOW')
    graph=wan22_workflow('pending.png',prompt,g['seed'],width=g['width'],height=g['height'],frames=g['frames'],steps=g['steps'],profile=g['profile'])
    from .video_ai_plan import _reference
    _reference(resolve_asset(assets,ref['file']),orientation='20:11' if g['profile']=='landscape720' else '9:16')
    from .v822_resource_governor import request_vector
    resource=request_vector(spec['resources'])
    if resource['disk_bytes']<g['width']*g['height']*g['frames']*3:raise ValueError('CONDITIONING_RAW_FRAME_BUDGET')
    payload={'schema':1,'shot_id':sid,'scene_sha256':expected_scene_sha256,'spec_sha256':state_digest(spec),'model':'wan22-5b','comfy_revision':COMFY_SHA,'scope':CAPABILITY_SCOPE,
        'reference_sha256':ref_checked['sha256'],'identities':identities,'camera_sha256':camera['plan_sha256'],'camera_diagnostics':cam_check,'motion_diagnostics':motion_reports,
        'geometry':dict(g),'resource_request':resource,'graph':graph,'graph_sha256':state_digest(graph),'native_inputs':sorted(NATIVE),
        'unsupported_native_inputs':sorted(UNSUPPORTED),'metadata_binding_only':True,'visual_identity_verified':False,'neural_motion_verified':False,'model_execution_verified':False,'dispatch_allowed':False}
    return {**payload,'contract_sha256':state_digest(payload)}


def verify_graph_binding(contract, *, reference_sha256, prompt, seed, width, height, frames, steps, profile):
    """Check consistency of a *local* compiler receipt, not origin/authorization.
    Consumers must still use authoritative admission and validate their assets.
    """
    if type(contract) is not dict:raise ValueError('CONDITIONING_CONTRACT')
    p={k:v for k,v in contract.items() if k!='contract_sha256'}
    if contract.get('contract_sha256')!=state_digest(p) or p.get('dispatch_allowed') is not False or p.get('scope')!=CAPABILITY_SCOPE or p.get('model')!='wan22-5b' or p.get('comfy_revision')!=COMFY_SHA:raise ValueError('CONDITIONING_CONTRACT_DIGEST')
    if p.get('reference_sha256')!=reference_sha256 or p.get('geometry')!={'width':width,'height':height,'frames':frames,'fps':24,'seed':seed,'steps':steps,'profile':profile}:raise ValueError('CONDITIONING_BINDING')
    g=wan22_workflow('pending.png',prompt,seed,width=width,height=height,frames=frames,steps=steps,profile=profile)
    if p.get('graph')!=g or p.get('graph_sha256')!=state_digest(g):raise ValueError('CONDITIONING_GRAPH_BINDING')
    return g
