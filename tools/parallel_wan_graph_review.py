"""Read-only static review of the frozen Wan graph and original custody manifest.
Never imports ComfyUI, opens weight tensors, contacts a provider or grants a lease.
"""
from __future__ import annotations
import argparse, ast, hashlib, json, math, re, zipfile
from pathlib import Path
from studio.release_project import first_video_plan, read_json
from studio.scene_state import state_digest
from studio.v823_weight_manifest import WAN
from studio.v818_engine import COMFY_SHA
from studio.wan_runtime_audit import check_node_inventory

COMFY_ARCHIVE_SHA='ef340d7efb5bbea2fe53b2d653ec2f423198c206e73c8e80a42eeb62397fa837'
MANIFEST_SHA='0ab12185283429e8661e5ddc122f69bb97d17f458d9d8b1a1fb9cac539825fa2'
FROZEN_GRAPH_SHA='e54449ee40ee23c9982711bb888bc3d88dd5527b9f4c95a2da0e821dc4ba7198'
FILES={'Wan22ImageToVideoLatent':'comfy_extras/nodes_wan.py','ModelSamplingSD3':'comfy_extras/nodes_model_advanced.py','CreateVideo':'comfy_extras/nodes_video.py','SaveVideo':'comfy_extras/nodes_video.py'}


def digest(p):
    with Path(p).open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()


def cls(tree,name):
    return next(x for x in tree.body if isinstance(x,ast.ClassDef) and x.name==name)


def method(c,name):
    return next(x for x in c.body if isinstance(x,ast.FunctionDef) and x.name==name)


def assignment(tree,name):
    return next(x.value for x in tree.body if isinstance(x,ast.Assign) and any(isinstance(t,ast.Name) and t.id==name for t in x.targets))


def dict_nodes(node):
    if not isinstance(node,ast.Dict): raise ValueError('STATIC_EXPECTED_DICT')
    return {ast.literal_eval(k):v for k,v in zip(node.keys,node.values)}


def returned(fn):
    return next(x.value for x in fn.body if isinstance(x,ast.Return))


def keyword(node,key,default=None):
    return next((x.value for x in node.keywords if x.arg==key),default)


def bounds(node):
    result={}
    for key in ('min','max','step'):
        val=keyword(node,key)
        if isinstance(val,ast.Constant) and type(val.value) in (float,int):result[key]=val.value
        elif isinstance(val,ast.Attribute) and ast.unparse(val)=='nodes.MAX_RESOLUTION':result[key]=16384
    return result


def inventory_from_source(read,graph):
    """Normalize only the 11 known class interfaces; file menus are planned pins."""
    trees={}; sources={}; names={n['class_type'] for n in graph.values()}
    def tree(file):
        if file not in trees:
            raw=read(file); trees[file]=ast.parse(raw,filename=file);sources[file]=hashlib.sha256(raw).hexdigest()
        return trees[file]
    result={}
    sampler=tree('comfy/samplers.py')
    samplers=assignment(sampler,'SAMPLER_NAMES')
    if not isinstance(samplers,ast.BinOp) or not isinstance(samplers.op,ast.Add) or ast.unparse(samplers.left)!='KSAMPLER_NAMES':raise ValueError('STATIC_SAMPLERS')
    sampler_names=ast.literal_eval(assignment(sampler,'KSAMPLER_NAMES'))+ast.literal_eval(samplers.right)
    schedulers=list(dict_nodes(assignment(sampler,'SCHEDULER_HANDLERS')))
    # These are manifest-bound candidates, not an observed live filesystem.
    candidates={'UNETLoader':{'unet_name':[Path(p.path).name for p in WAN if '/diffusion_models/' in p.path]},
                'CLIPLoader':{'clip_name':[Path(p.path).name for p in WAN if '/text_encoders/' in p.path]},
                'VAELoader':{'vae_name':[Path(p.path).name for p in WAN if '/vae/' in p.path]},
                'LoadImage':{'image':['v8_fox_reference.png']},
                'KSampler':{'sampler_name':sampler_names,'scheduler':schedulers}}
    for name in sorted(names):
        c=cls(tree(FILES.get(name,'nodes.py')),name)
        result[name]={'input':{'required':{},'optional':{}},'output':[]}
        r=result[name]
        if name in ('Wan22ImageToVideoLatent','CreateVideo','SaveVideo'):
            schema=returned(method(c,'define_schema'))
            if ast.unparse(schema.func)!='io.Schema':raise ValueError('STATIC_V3_SCHEMA')
            for call in keyword(schema,'inputs').elts:
                func=ast.unparse(call.func)
                if func=='_save_video_codec_input':
                    # Top-level hidden legacy codec option; nested format.codec
                    # normalization still requires live Comfy runtime validation.
                    k='codec'; kind=ast.literal_eval(call.args[0]); optional=ast.literal_eval(keyword(call,'optional',ast.Constant(False)))
                else:
                    if not func.startswith('io.') or not func.endswith('.Input'):raise ValueError('STATIC_V3_INPUT')
                    k=ast.literal_eval(call.args[0]); kind=func.split('.')[1].upper();optional=ast.literal_eval(keyword(call,'optional',ast.Constant(False)))
                    if kind=='COMBO':
                        opts=keyword(call,'options')
                        if opts is not None:
                            try:kind=ast.literal_eval(opts)
                            except (ValueError,TypeError):kind='UNRESOLVED_OPTIONAL_COMBO'
                    if kind=='DYNAMICCOMBO':kind=[ast.literal_eval(x.args[0]) for x in keyword(call,'options').elts]
                r['input']['optional' if optional else 'required'][k]=[kind,bounds(call)]
            r['output']=[ast.unparse(x.func).split('.')[1].upper() for x in keyword(schema,'outputs').elts]
        else:
            spec=dict_nodes(returned(method(c,'INPUT_TYPES')))
            for group in ('required','optional'):
                if group not in spec:continue
                for k,v in dict_nodes(spec[group]).items():
                    typ=v.elts[0]
                    if k in candidates.get(name,{}):kind=candidates[name][k]
                    elif isinstance(typ,ast.Attribute) and ast.unparse(typ).startswith('IO.'):kind=typ.attr
                    else:kind=ast.literal_eval(typ)
                    opts={}
                    if len(v.elts)>1 and isinstance(v.elts[1],ast.Dict):
                        for key,val in dict_nodes(v.elts[1]).items():
                            if key in ('min','max','step'):opts[key]=ast.literal_eval(val)
                    r['input'][group][k]=[kind,opts]
            for x in assignment(c,'RETURN_TYPES').elts:
                r['output'].append(x.attr if isinstance(x,ast.Attribute) and ast.unparse(x).startswith('IO.') else ast.literal_eval(x))
    return result,sources


def validate_graph(graph,inventory):
    result=check_node_inventory(graph,inventory)
    if result['problems']:raise ValueError('STATIC_NODE_SIGNATURE:'+','.join(result['problems']))
    visiting=set(); done=set(); links=0
    def visit(k):
        nonlocal links
        if k in visiting:raise ValueError('STATIC_GRAPH_CYCLE')
        if k in done:return
        visiting.add(k)
        for v in graph[k]['inputs'].values():
            if isinstance(v,list): links+=1;visit(v[0])
        visiting.remove(k);done.add(k)
    visit('58')
    if done!=set(graph):raise ValueError('STATIC_GRAPH_DISCONNECTED')
    return links


def model_receipt(doc):
    by_name={'TI2V':next(p for p in WAN if '/diffusion_models/' in p.path),'UMT5':next(p for p in WAN if '/text_encoders/' in p.path),'VAE':next(p for p in WAN if '/vae/' in p.path)}
    models=[]
    for name,p in by_name.items():
        rec=doc['models'][name]; pin=rec['publisher_pin']; parts=rec['parts']
        if pin['size']!=p.size or pin['sha256']!=p.sha256 or rec['whole_sha256']!=p.sha256:raise ValueError('STAGE_PUBLISHER_PIN')
        for k in ('repo','revision','path'):
            if k in pin and pin[k]!=getattr(p,k):raise ValueError('STAGE_PUBLISHER_PIN')
        offset=0
        for seg in parts:
            n=seg['size']
            if type(n) is not int or n<=0 or seg['start']!=offset or seg['end']!=offset+n or not re.fullmatch('[a-f0-9]{64}',seg['sha256']) or not seg.get('source_id'):raise ValueError('STAGE_RANGE_COVERAGE')
            offset+=n
        if offset!=p.size or rec['parts_verified']!=len(parts) or rec['bytes_read']!=p.size:raise ValueError('STAGE_RANGE_COVERAGE')
        models.append({'role':name,'publisher_pin':{'repo':p.repo,'revision':p.revision,'path':p.path,'size':p.size,'sha256':p.sha256},'target':str(Path('models',*Path(p.path).parts[1:])),'parts':len(parts),'bytes':offset,'payload_reassembled_here':False})
    return models


def review(archive, reference, manifest):
    archive=Path(archive);manifest=Path(manifest)
    if digest(archive)!=COMFY_ARCHIVE_SHA:raise ValueError('STATIC_COMFY_ARCHIVE_DIGEST')
    if digest(manifest)!=MANIFEST_SHA:raise ValueError('STAGE_MANIFEST_DIGEST')
    plan=first_video_plan('parallel-wan-ii-review','primary',Path(reference));graph=plan['graph']
    if state_digest(graph)!=FROZEN_GRAPH_SHA:raise ValueError('STATIC_FROZEN_GRAPH')
    with zipfile.ZipFile(archive) as z:
        prefix='ComfyUI-'+COMFY_SHA+'/'
        read=lambda file:z.read(prefix+file)
        inv,sources=inventory_from_source(read,graph)
        # Verify the exact named flags without executing argparse or upstream code.
        cli=read('comfy/cli_args.py');sources['comfy/cli_args.py']=hashlib.sha256(cli).hexdigest(); tree=ast.parse(cli)
        flag_map={ast.literal_eval(x.args[0]):ast.literal_eval(keyword(x,'help',ast.Constant(''))) for x in ast.walk(tree) if isinstance(x,ast.Call) and isinstance(x.func,ast.Attribute) and x.func.attr=='add_argument' and x.args and isinstance(x.args[0],ast.Constant) and isinstance(x.args[0].value,str) and x.args[0].value in ('--lowvram','--cpu-vae','--reserve-vram','--disable-dynamic-vram','--disable-smart-memory')}
    links=validate_graph(graph,inv); models=model_receipt(read_json(manifest))
    w,h,n,fps=plan['native_geometry'];shape=[1,48,(n-1)//4+1,h//16,w//16]
    if w%32 or h%32 or (n-1)%4:raise ValueError('STATIC_WAN_SHAPE')
    return {'status':'PASS_STATIC_ONLY','graph_sha256':FROZEN_GRAPH_SHA,'comfy_archive_sha256':COMFY_ARCHIVE_SHA,'comfy_source_files':sources,'classes':len(inv),'nodes':len(graph),'links':links,'inventory':inv,'graph':graph,'reference':plan['reference'],'model_manifest_sha256':MANIFEST_SHA,'models':models,'model_bytes':sum(x['bytes'] for x in models),'segments':sum(x['parts'] for x in models),'shape':{'latent':shape,'latent_fp32_bytes':math.prod(shape)*4,'decoded_rgb_fp32_bytes':w*h*n*3*4,'not_peak_ram_vram':True},'offload_source_flags':flag_map,'offload_scope':'lowvram alone is ineffective with dynamic VRAM; candidate flags for provider review only; not approved or measured','source_intent_pin':{k:plan['intent'][k] for k in ('source_commit','source_tree')},'live_object_info_verified':False,'runtime_qualified':False,'dispatch_allowed':False,'inference_performed':False,'lease':'NOT_ISSUED'}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--comfy-archive',required=True,type=Path);p.add_argument('--reference',required=True,type=Path);p.add_argument('--model-manifest',required=True,type=Path);a=p.parse_args();print(json.dumps(review(a.comfy_archive,a.reference,a.model_manifest),indent=2,ensure_ascii=False))

if __name__=='__main__':main()
