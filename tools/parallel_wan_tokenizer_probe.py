"""Read exact archived UMT5 header/tail and run tokenizer only. No weights/inference."""
import argparse, hashlib, importlib.util, json, struct
from pathlib import Path

def digest(data): return hashlib.sha256(data).hexdigest()

def run(header, tail, source):
    h,t,s=(Path(p).read_bytes() for p in (header,tail,source))
    for blob, expected in zip((h,t,s),('7774fa5cf5c8b408ed29de5e022f553805389e34120d6c3d456cd002be8bf6fa','31b0bbcc44ab743dbfdfdfaae98a2b5f8e3498e1692feff9b4d50faa4ee87aec','300de9904c109171b2270524a35c372e6b8c145b88b3f9d242613d45c2bb559f')):
        if digest(blob)!=expected: raise ValueError('EXACT_ORIGINAL_MISMATCH')
    n=struct.unpack('<Q',h[:8])[0]; item=json.loads(h[8:8+n])['spiece_model']
    a,b=(8+n+x for x in item['data_offsets']); start=6710951936
    if item['dtype']!='U8' or item['shape']!=[4548313] or (a,b)!=(6731358584,6735906897): raise ValueError('TOKENIZER_TENSOR_CONTRACT')
    model=t[a-start:b-start]
    if digest(model)!='e3909a67b780650b35cf529ac782ad2b6b26e6d1f849d3fbb6a872905f452458': raise ValueError('TOKENIZER_DIGEST')
    import sentencepiece as sp
    spec=importlib.util.spec_from_file_location('exact_comfy_spiece',source); mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    tok=mod.SPieceTokenizer(model); direct=sp.SentencePieceProcessor(model_proto=model,add_bos=False,add_eos=True)
    from studio.release_project import first_video_plan
    graph=first_video_plan('parallel-wan-audit-01','primary')['graph']
    inputs={'frozen_positive':graph['6']['inputs']['text'],'frozen_negative':graph['7']['inputs']['text'],'ru_diagnostic':'Лиса под дождём медленно поворачивает голову.','empty':''}
    rows=[]
    for label,text in inputs.items():
        ids=tok(text)['input_ids']; expected=direct.encode(text)
        if ids!=expected or ids[-1]!=1: raise ValueError('TOKEN_PARITY')
        rows.append({'id':label,'token_count':len(ids),'sha256':digest(json.dumps(ids,separators=(',',':')).encode()),'eos':ids[-1],'parity':True})
    if tok.serialize_model().numpy().tobytes()!=model or (direct.vocab_size(),direct.eos_id(),direct.pad_id())!=(256000,1,0): raise ValueError('SERIALIZATION_OR_VOCAB')
    return {'scope':'tokenizer only, exact archived segments','tokenizer_sha256':digest(model),'tokenizer_bytes':len(model),'vocab_size':direct.vocab_size(),'eos_id':1,'pad_id':0,'tests':rows,'serialize_exact':True,'inference_performed':False,'dispatch_allowed':False}

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('header',type=Path);p.add_argument('tail',type=Path);p.add_argument('source',type=Path);a=p.parse_args();print(json.dumps(run(a.header,a.tail,a.source),indent=2))
