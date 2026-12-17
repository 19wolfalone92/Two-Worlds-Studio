"""Read-only Wan release preflight. Never contacts a provider or grants admission.
Optional object_info is an offline inventory, not attested runtime evidence.
"""
from __future__ import annotations
import argparse
import importlib.metadata as md
import json
from pathlib import Path
import shutil
import sys
from .release_project import first_video_plan, read_json
from .v823_weight_manifest import WAN, inspect_pin
from .v818_engine import COMFY_SHA, GuardError, resources
from .v822_resource_governor import frozen_pair_limits

# Direct requirements of the exact archived Comfy revision; not a transitive lock.
REQUIREMENTS = ('comfyui-frontend-package==1.61.13','comfyui-workflow-templates==0.11.125',
 'comfyui-embedded-docs==0.5.18','torch','torchsde','torchvision','numpy>=1.25.0','einops',
 'transformers>=4.50.3','tokenizers>=0.13.3','sentencepiece','safetensors>=0.4.2',
 'aiohttp>=3.11.8','yarl>=1.18.0','pyyaml','Pillow>=10.1.0','scipy','tqdm','psutil',
 'alembic','SQLAlchemy>=2.0.0','filelock','av>=17.1.0','comfy-aimdo==0.6.0',
 'comfy-kitchen==0.2.42','requests','simpleeval>=1.0.0','blake3')

def check_node_inventory(graph, inventory):
    """Check exported Comfy API widget/port signatures, without node execution."""
    problems = []
    if not isinstance(inventory, dict):
        raise ValueError('NODE_INVENTORY_SCHEMA')
    for key, node in graph.items():
        name = node['class_type']
        entry = inventory.get(name)
        if not isinstance(entry, dict):
            problems.append(f'{key}:{name}:MISSING_NODE'); continue
        groups = entry.get('input', {})
        if not isinstance(groups, dict) or any(not isinstance(groups.get(g, {}), dict) for g in ('required','optional')):
            problems.append(f'{key}:{name}:INVALID_INPUT_SCHEMA'); continue
        required = groups.get('required', {})
        fields = {**required, **groups.get('optional', {})}
        for field in sorted(set(required) - node['inputs'].keys()):
            problems.append(f'{key}:{field}:MISSING_REQUIRED_INPUT')
        for field, value in node['inputs'].items():
            spec = fields.get(field)
            if not isinstance(spec, list) or not spec:
                problems.append(f'{key}:{field}:UNKNOWN_INPUT'); continue
            kind = spec[0]
            if isinstance(value, list):
                if len(value) != 2 or not isinstance(value[0], str) or type(value[1]) is not int or value[0] not in graph or value[1] < 0:
                    problems.append(f'{key}:{field}:INVALID_LINK'); continue
                source = inventory.get(graph[value[0]]['class_type'], {})
                outputs = source.get('output', []) if isinstance(source, dict) else []
                if not isinstance(outputs, list) or value[1] >= len(outputs) or outputs[value[1]] != kind:
                    problems.append(f'{key}:{field}:PORT_TYPE_MISMATCH')
            elif isinstance(kind, list):
                if value not in kind:
                    problems.append(f'{key}:{field}:CHOICE_UNAVAILABLE')
            elif isinstance(kind, str):
                expected = {'INT': (int,), 'FLOAT': (int,float), 'STRING': (str,), 'BOOLEAN': (bool,)}.get(kind)
                if expected is not None and type(value) not in expected:
                    problems.append(f'{key}:{field}:WIDGET_TYPE_MISMATCH')
                elif expected is None:
                    problems.append(f'{key}:{field}:UNKNOWN_WIDGET_TYPE')
                elif type(value) in (int,float) and len(spec)>1 and isinstance(spec[1],dict):
                    opts=spec[1]
                    if ('min' in opts and value < opts['min']) or ('max' in opts and value > opts['max']):
                        problems.append(f'{key}:{field}:WIDGET_RANGE')
            else:
                problems.append(f'{key}:{field}:UNSUPPORTED_SCHEMA')
    return {'status': 'FAIL' if problems else 'PASS_OFFLINE_SIGNATURES_ONLY', 'problems':problems,
            'nodes_checked':len(graph),'runtime_attested':False}

def audit(root: Path, *, source_commit: str, source_tree: str, reference: Path | None = None,
          inventory: dict | None = None, verify_weights: bool = False, account: str = 'primary'):
    root=Path(root).absolute()
    if not root.is_dir() or any(p.is_symlink() for p in (root,*root.parents)):
        raise ValueError('MODEL_ROOT')
    plan=first_video_plan('parallel-wan-audit-01',account,reference)
    models=[]
    for pin in WAN:
        row={'path':pin.path,'repo':pin.repo,'revision':pin.revision,'bytes':pin.size,'sha256':pin.sha256}
        path=root/pin.path
        try:
            if not path.exists(): row['status']='MISSING'
            elif any(p.is_symlink() for p in (path,*path.parents)): row['status']='SYMLINK_REJECTED'
            elif not path.is_file() or path.stat().st_size != pin.size: row['status']='SIZE_OR_TYPE_MISMATCH'
            elif verify_weights:
                proof=inspect_pin(root,pin)
                row['status']=proof['status']
                row['tensor_count']=len(proof.get('tensors',{}))
            else: row['status']='SIZE_ONLY_NOT_VERIFIED'
        except (OSError,GuardError,ValueError) as e:
            row['status']='VERIFY_FAILED';row['error']=str(e)
        models.append(row)
    from packaging.requirements import Requirement
    versions={}; constraints={}
    for raw in REQUIREMENTS:
        req=Requirement(raw); name=req.name
        try: versions[name]=md.version(name)
        except md.PackageNotFoundError: versions[name]=None
        constraints[name]={'requirement':raw,'status':'MISSING' if versions[name] is None else ('VERSION_MATCH' if req.specifier.contains(versions[name],prereleases=True) else 'VERSION_MISMATCH')}
    intent=plan['intent']; res=resources(root)
    return {'schema':'studio-wan-runtime-audit/v1','status':'BLOCKED_AUTHORITATIVE_COMPUTE_LEASE_REQUIRED',
            'source':{'observed_commit':source_commit,'observed_tree':source_tree,
                      'intent_commit':intent['source_commit'],'intent_tree':intent['source_tree'],
                      'intent_matches_observed':(source_commit,source_tree)==(intent['source_commit'],intent['source_tree']),
                      'source_values_caller_supplied':True},
            'models':models,'model_bytes':sum(x['bytes'] for x in models),
            'runtime':{'python':sys.version.split()[0],'packages':versions,
                       'missing_packages':[k for k,v in versions.items() if v is None],
                       'direct_requirement_status':constraints, 'transitive_dependencies_verified':False,
                       'binaries':{k:bool(shutil.which(k)) for k in ('ffmpeg','ffprobe','nvidia-smi','kaggle')},
                       'comfy_revision_required':COMFY_SHA,'runtime_lock_verified':False,
                       'cuda_operators_verified':False},
            'reference':plan['reference'],'graph_sha256':plan['graph_sha256'],
            'graph_inventory':check_node_inventory(plan['graph'],inventory) if inventory is not None else {'status':'UNVERIFIED_NO_INVENTORY'},
            'resources':res,'frozen_limits':frozen_pair_limits(res),
            'separate_capture_reservation_verified':False,'account_alias':account,
            'account_quota_verified':False,'dispatch_allowed':False,'inference_performed':False,
            'gpu_used':False,'network_used':False,'release_approved':False}

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--models',type=Path,required=True);p.add_argument('--source-commit',required=True);p.add_argument('--source-tree',required=True)
    p.add_argument('--reference',type=Path);p.add_argument('--object-info',type=Path);p.add_argument('--verify-weights',action='store_true')
    p.add_argument('--account',choices=('primary','secondary'),default='primary');a=p.parse_args(argv)
    result=audit(a.models,source_commit=a.source_commit,source_tree=a.source_tree,reference=a.reference,
                 inventory=read_json(a.object_info) if a.object_info else None,verify_weights=a.verify_weights,account=a.account)
    print(json.dumps(result,indent=2)); return 2  # diagnostics never grant admission

if __name__=='__main__': raise SystemExit(main())
