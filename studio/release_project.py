"""Private project planning and immutable reopen of existing Studio components.

This is an offline authoring interface, not a provider, lease, or inference route.
All real model entry points remain behind v823_admission.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import hashlib
import os
import re
import stat

from .scene_state import state_digest
from .visual_director import planned_shots
from .v95_transport_index import checkpoint
from .v823_admission import build_studio_wan_intent
from .v823_weight_manifest import WAN, FLUX
from .comfy_neural import wan22_workflow
from .camera_plan import build
from .release_gate import sha256
from .v818_engine import COMFY_SHA

MAX_JSON = 16 * 1024 * 1024
HEX = re.compile(r'[a-f0-9]{64}\Z')
REFERENCE_SHA = '92a8b53d6c6186942ebefc9fbb6607438d07fbebd07a64a91af2594753db275e'
REFERENCE_BYTES = 1061081
FOX_PROMPT = ('A young red fox beneath an oak in rain breathes gently, blinks, '
              'turns its head and flicks its ears. Natural wet fur, steady camera, coherent raindrops.')


def _pairs(items):
    out = {}
    for key, value in items:
        if key in out:
            raise ValueError('PROJECT_DUPLICATE_JSON_KEY')
        out[key] = value
    return out


def read_json(path: Path):
    path = Path(path).absolute()
    if any(p.is_symlink() for p in (path, *path.parents)) or not path.is_file():
        raise ValueError('PROJECT_INPUT_FILE')
    with path.open('rb') as f:
        raw = f.read(MAX_JSON + 1)
    return parse_json(raw)


def parse_json(raw: bytes):
    """Use the same strict input parser for files and editable GUI text."""
    if type(raw) is not bytes or len(raw) > MAX_JSON:
        raise ValueError('PROJECT_JSON_SIZE')
    def bad_constant(_):
        raise ValueError('PROJECT_NONFINITE_JSON')
    return json.loads(raw, object_pairs_hook=_pairs, parse_constant=bad_constant)


def private_directory(path: Path) -> Path:
    p = Path(path).absolute()
    source = Path(__file__).resolve().parents[1]
    if ('..' in p.parts or any(x.is_symlink() for x in (p, *p.parents))
            or not p.is_dir() or p == source or source in p.parents
            or p.stat().st_mode & 0o077):
        raise ValueError('PROJECT_PRIVATE_DIRECTORY_REQUIRED')
    return p


def compile_project(episode: dict, registry: dict, assets: Path) -> dict:
    """Existing script, identity, scene, camera, motion and factory in one contract."""
    assets = private_directory(assets)
    result = planned_shots(episode, identity_registry=registry, reference_assets=assets)
    if 'neural_production_plan' not in result:
        raise ValueError('PROJECT_REQUIRES_COMPLETE_NEURAL_SHOT_CONTRACTS')
    # The Work fingerprint omits planning fields. Bind the complete authored input
    # and compiled plan; neither this digest nor an editable JSON is approval.
    return {'schema': 'studio-project-plan/v1', 'episode': episode, 'identity_registry': registry,
            'director': result, 'authored_input_sha256': state_digest({'episode': episode, 'registry': registry}),
            'scope': 'LOCAL_AUTHORED_PLANNING_ONLY', 'dispatch_allowed': False,
            'editorial_approval_verified': False, 'inference_performed': False,
            'release_approved': False}


def save_project(episode: dict, registry: dict, assets: Path, destination: Path) -> dict:
    destination = Path(destination).absolute()
    private_directory(destination.parent)
    if destination.suffix != '.json' or os.path.lexists(destination):
        raise FileExistsError('PROJECT_REVISION_MUST_BE_NEW_JSON')
    plan = compile_project(episode, registry, assets)
    envelope = {'plan': plan, 'plan_sha256': state_digest(plan)}
    raw = (json.dumps(envelope, sort_keys=True, indent=2, allow_nan=False) + '\n').encode()
    if len(raw) > MAX_JSON:
        raise ValueError('PROJECT_JSON_SIZE')
    receipt = checkpoint(envelope, destination, dry_run=False)
    if sha256(destination) != receipt['sha256']:
        raise ValueError('PROJECT_SAVE_READBACK_MISMATCH')
    return {**receipt, 'plan_sha256': envelope['plan_sha256'], 'status': 'LOCAL_PLAN_SAVED',
            'dispatch_allowed': False, 'release_approved': False}


def reopen_project(path: Path, assets: Path, expected_file_sha256: str) -> dict:
    path = Path(path).absolute()
    private_directory(path.parent)
    if (type(expected_file_sha256) is not str or not HEX.fullmatch(expected_file_sha256)
            or path.is_symlink() or not path.is_file() or sha256(path) != expected_file_sha256):
        raise ValueError('PROJECT_FILE_DIGEST')
    env = read_json(path)
    if type(env) is not dict or set(env) != {'plan', 'plan_sha256'} or state_digest(env['plan']) != env['plan_sha256']:
        raise ValueError('PROJECT_PLAN_DIGEST')
    prior = env['plan']
    rebuilt = compile_project(prior['episode'], prior['identity_registry'], assets)
    if rebuilt != prior or sha256(path) != expected_file_sha256:
        raise ValueError('PROJECT_RECOMPILE_MISMATCH')
    return {'status': 'LOCAL_PLAN_REOPENED', 'plan_sha256': env['plan_sha256'],
            'file_sha256': expected_file_sha256, 'plan': rebuilt,
            'dispatch_allowed': False, 'release_approved': False}


def first_video_plan(request_id: str, account_alias: str, reference: Path | None = None) -> dict:
    """Preserve original approved portrait and motion prompt; no upload or lease.

    This is not a full identity compiler result: the original reference is a
    single shot, and no additional approved reference views are implied.
    """
    intent = build_studio_wan_intent(request_id, account_alias)
    if intent['reference_sha256'] != REFERENCE_SHA:
        raise ValueError('RELEASE_REFERENCE_PIN_CHANGED')
    verified = False
    if reference is not None:
        from PIL import Image
        ref = Path(reference).absolute()
        if (any(p.is_symlink() for p in (ref, *ref.parents)) or not ref.is_file()
                or ref.stat().st_size != REFERENCE_BYTES or sha256(ref) != REFERENCE_SHA):
            raise ValueError('RELEASE_REFERENCE_DIGEST')
        with Image.open(ref) as image:
            if image.format != 'PNG' or image.size != (576, 1024):
                raise ValueError('RELEASE_REFERENCE_GEOMETRY')
            image.load()
        if sha256(ref) != REFERENCE_SHA:
            raise ValueError('RELEASE_REFERENCE_CHANGED')
        verified = True
    graph = wan22_workflow('v8_fox_reference.png', FOX_PROMPT, 20261205,
                           width=576, height=1024, frames=241, steps=20, profile='portrait')
    # This is a fixed-camera proposal, not measured scene geometry. The actual
    # supported native graph consumes only the prompt and the original image.
    camera = build({'kind': 'static', 'fps': 24, 'frames': 241, 'sensor_width_mm': 36,
                    'keyframes': [{'frame': f, 'position_m': [0, 1, 4], 'target_m': [0, 1, 0],
                                   'focal_mm': 50, 'focus_m': 4, 'f_number': 2.8} for f in (0, 240)]})
    def weight(pin):
        return {'repo': pin.repo, 'revision': pin.revision, 'path': pin.path,
                'size': pin.size, 'sha256': pin.sha256}
    # Do not sum mutually exclusive model families as the required resident RAM.
    # Disk staging is a proposal; actual offload and private storage must be measured.
    stages = [{'family': name, 'model_files': [weight(p) for p in pins],
               'pinned_model_bytes': sum(p.size for p in pins),
               'runtime_fit_verified': False} for name, pins in [('FLUX', FLUX), ('WAN', WAN)]]
    return {'schema': 'studio-first-video-plan/v1', 'intent': intent,
            'reference': {'sha256': REFERENCE_SHA, 'bytes': REFERENCE_BYTES, 'dimensions': [576, 1024],
                          'physically_verified': verified, 'single_reference_only': True},
            'graph': graph, 'graph_sha256': state_digest(graph), 'comfy_revision': COMFY_SHA,
            'camera': camera, 'camera_scope': 'AUTHORED_STATIC_PROPOSAL_SOFT_PROMPT_ONLY',
            'native_geometry': [576, 1024, 241, 24],
            'delivery': {'geometry': [1920, 1080, 240, 24], 'duration_seconds': 10,
                         'profile': 'portrait-in-fhd', 'composition_review_required': True,
                         'audio': 'RAIN_AMBIENCE_OR_EXPLICIT_SILENCE_REQUIRES_REVIEW',
                         'no_dialogue_in_source_prompt': True},
            'staging': stages, 'staging_order': ['optional FLUX image stage; release working copies after verified private persistence',
                                                'Wan original image conditioning; text encoder; denoising; VAE decode; verified frame return'],
            'staging_scope': 'MODEL_PINS_AND_SEQUENCE_ONLY_NO_RUNTIME_MEMORY_CLAIM',
            't2v': 'FLUX_TO_WAN_REQUIRES_MISSING_FLUX_WEIGHTS_AND_ADMISSION',
            'reference_identity_qualified': False, 'execution_admission': 'NOT_ISSUED',
            'dispatch_allowed': False, 'inference_performed': False,
            'release_approved': False}


def prepare_soundtrack(source: Path, output: Path, expected_sha256: str) -> dict:
    """Use existing audio bus/master on a pinned ten-second ambience stem.

    This is a technical draft, not an artistic approval or generated voice.
    Publication is atomic and never replaces an existing soundtrack.
    """
    import wave
    from .audio_master import mix_timeline
    from .media_output import staged_media
    source, output = Path(source).absolute(), Path(output).absolute()
    private_directory(source.parent); private_directory(output.parent)
    if (source.suffix.lower() != '.wav' or output.suffix.lower() != '.wav'
            or type(expected_sha256) is not str or not HEX.fullmatch(expected_sha256)
            or source.is_symlink() or not source.is_file() or source.stat().st_size > 32*1024**2
            or sha256(source) != expected_sha256 or source == output):
        raise ValueError('SOUNDTRACK_SOURCE_PIN')
    def pcm(path):
        with wave.open(str(path), 'rb') as wav:
            if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth(), wav.getnframes(), wav.getcomptype()) != (48000, 2, 2, 480000, 'NONE'):
                raise ValueError('SOUNDTRACK_PCM_CLOCK')
            if len(wav.readframes(480000)) != 480000*4:
                raise ValueError('SOUNDTRACK_TRUNCATED')
    pcm(source)
    with staged_media(output, receipt=True) as staged:
        report = mix_timeline([{'bus': 'ambience', 'path': source, 'start': 0,
                               'duration': 10, 'gain': 1.}], 10, staged)
        pcm(staged)
        if sha256(source) != expected_sha256:
            raise ValueError('SOUNDTRACK_SOURCE_CHANGED')
        measured = report['mastered_pcm']
        if not -17.5 <= measured['integrated_lufs'] <= -14.5 or measured['true_peak_dbtp'] > -1.6:
            raise ValueError('SOUNDTRACK_LOUDNESS_GATE')
        result = {'status': 'LOCAL_AMBIENCE_DRAFT_TECHNICAL_PASS', 'source_sha256': expected_sha256,
                  'output_sha256': sha256(staged), 'sample_rate': 48000, 'channels': 2,
                  'samples_per_channel': 480000, 'duration_seconds': 10, 'mix': report,
                  'artistic_approval_verified': False, 'speech_generated': False,
                  'inference_performed': False, 'published': False}
        staged.with_suffix('.receipt.json').write_text(json.dumps(result, indent=2)+'\n')
    return result


def prepare_montage(manifest: Path, output: Path, expected_sha256: str) -> dict:
    """Existing hybrid compositor, pinned inputs and private preview return.

    This is not a neural render or artistic acceptance. Publish only after
    rechecking the immutable authored manifest and its local source bytes.
    """
    import tempfile
    from .hybrid_master import check_manifest, produce, shot_sources
    manifest, output = Path(manifest).absolute(), Path(output).absolute()
    private_directory(manifest.parent); private_directory(output.parent)
    if (manifest.suffix != '.json' or output.suffix.lower() != '.mp4'
            or manifest.is_symlink() or not manifest.is_file()
            or type(expected_sha256) is not str or not HEX.fullmatch(expected_sha256)
            or sha256(manifest) != expected_sha256):
        raise ValueError('MONTAGE_MANIFEST_PIN')
    targets = [output.with_suffix('.srt'), output.with_suffix('.json'), output]
    if any(os.path.lexists(p) for p in targets):
        raise FileExistsError('MONTAGE_DESTINATION_EXISTS')
    data = read_json(manifest)
    plan = check_manifest(data, manifest.parent, master=False)
    inputs = {manifest, *[p for shot in plan['shots'] for p in shot_sources(shot) if p is not None]}
    if plan['music']: inputs.add(plan['music'])
    inputs.update(s['path'] for s in plan['sound_stems'])
    if any(manifest.parent not in p.parents or not p.is_file() or any(q.is_symlink() for q in (p, *p.parents)) for p in inputs):
        raise ValueError('MONTAGE_INPUT_CUSTODY')
    pins = {p: sha256(p) for p in inputs}
    if pins[manifest] != expected_sha256:
        raise ValueError('MONTAGE_MANIFEST_CHANGED')
    with tempfile.TemporaryDirectory(prefix='.montage-', dir=output.parent) as temp:
        staged = Path(temp)/output.name
        result = produce(manifest, staged, master=False, quality_check=True)
        if any(sha256(p) != h for p, h in pins.items()) or result['source_sha256'] != expected_sha256:
            raise ValueError('MONTAGE_INPUT_CHANGED')
        if result['video_sha256'] != sha256(staged): raise ValueError('MONTAGE_OUTPUT_DIGEST')
        result.update(status='LOCAL_MULTISCENE_PREVIEW_TECHNICAL_PASS_REVIEW_REQUIRED',
                      inference_performed=False, neural_provenance_verified=False,
                      source_pins={str(p.relative_to(manifest.parent)): h for p,h in sorted(pins.items())},
                      release_approved=False)
        staged.with_suffix('.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
        committed=[]
        try:
            for source, target in zip((staged.with_suffix('.srt'), staged.with_suffix('.json'), staged),targets):
                os.link(source,target);committed.append(target)
        except BaseException:
            for target in committed: target.unlink()
            raise
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='operation', required=True)
    s = sub.add_parser('save'); s.add_argument('--episode', type=Path, required=True)
    s.add_argument('--registry', type=Path, required=True); s.add_argument('--assets', type=Path, required=True)
    s.add_argument('--output', type=Path, required=True)
    r = sub.add_parser('reopen'); r.add_argument('--project', type=Path, required=True)
    r.add_argument('--assets', type=Path, required=True); r.add_argument('--sha256', required=True)
    f = sub.add_parser('first-video'); f.add_argument('--request-id', required=True)
    f.add_argument('--account', choices=('primary', 'secondary'), required=True); f.add_argument('--reference', type=Path)
    t = sub.add_parser('soundtrack'); t.add_argument('--source', type=Path, required=True)
    t.add_argument('--output', type=Path, required=True); t.add_argument('--sha256', required=True)
    a = p.parse_args(argv)
    if a.operation == 'save':
        result = save_project(read_json(a.episode), read_json(a.registry), a.assets, a.output)
    elif a.operation == 'reopen':
        result = reopen_project(a.project, a.assets, a.sha256)
    elif a.operation == 'soundtrack':
        result = prepare_soundtrack(a.source, a.output, a.sha256)
    else:
        result = first_video_plan(a.request_id, a.account, a.reference)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
