"""Offline research preflight only. Never starts a model or grants authority."""
from pathlib import Path
import hashlib
import json
from jsonschema import Draft202012Validator

def validate(scene, identities, assets):
    """assets maps stable asset IDs to owner-supplied local paths; registry is original format.
    Caller must independently authorize private assets. No paths from scene JSON are opened.
    """
    schema=json.loads(Path(__file__).with_name('scene_spec.schema.json').read_text())
    Draft202012Validator(schema).validate(scene)
    ids=set()
    for char in scene['characters']:
        ident=char['identity_id']
        if ident in ids: raise ValueError('duplicate identity')
        ids.add(ident)
        body=identities['bodies'].get(ident)
        if body is None or body['version']!=char['registry_version']: raise ValueError('identity version mismatch')
        pins={(r['view'],r['sha256']) for r in body['references'] if r.get('review_status')=='approved'}
        used=set()
        for ref in char['references']:
            if ref['asset_id'] in used: raise ValueError('duplicate reference')
            used.add(ref['asset_id'])
            if (ref['view'],ref['sha256']) not in pins: raise ValueError('reference not registered and approved')
            path=Path(assets[ref['asset_id']])
            if not path.is_file() or path.is_symlink() or path.stat().st_size>64*1024**2: raise ValueError('invalid local reference')
            with path.open('rb') as f: digest=hashlib.file_digest(f,'sha256').hexdigest()
            if digest!=ref['sha256']: raise ValueError('reference digest mismatch')
    cursor=0
    for shot in scene['timeline']:
        if shot['start_frame']!=cursor or shot['end_frame_exclusive']<=cursor: raise ValueError('timeline gap or overlap')
        if not set(shot['present_subject_ids'])<=ids: raise ValueError('unknown subject')
        if shot['camera']['position_m']==shot['camera']['target_m']: raise ValueError('zero camera viewing vector')
        cursor=shot['end_frame_exclusive']
    if cursor!=scene['frame_count']: raise ValueError('timeline frame count mismatch')
    return {'schema_valid':True,'identity_references_hash_checked':True,'frame_count':cursor,'inference_performed':False,'execution_authorized':False,'quality_verified':False}
