"""CPU diagnostic scan of BF16/FP8 Safetensors shards; never a model forward."""
import hashlib,json,os,resource,struct,subprocess,sys,tempfile,time
from pathlib import Path

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1024**2),b''):h.update(b)
    return h.hexdigest()

def fixture(root):
    result=[]
    for name,dtype,n,pattern in [('bf16','BF16',128*1024**2,b'\x80\x3f'),('fp8','F8_E4M3',128*1024**2,b'\x38')]:
        path=root/(name+'.safetensors');h=hashlib.sha256();d=hashlib.sha256()
        head=json.dumps({name:{'dtype':dtype,'shape':[n//len(pattern)],'data_offsets':[0,n]}},separators=(',',':')).encode();head+=b' '*((-len(head))%8)
        with path.open('xb') as f:
            prefix=struct.pack('<Q',len(head))+head;f.write(prefix);h.update(prefix)
            b=pattern*(1024**2//len(pattern))
            for _ in range(n//len(b)):f.write(b);h.update(b);d.update(b)
        result.append({'name':name,'path':str(path),'dtype':dtype,'payload_bytes':n,'file_sha256':h.hexdigest(),'tensor_sha256':d.hexdigest()})
    return result

def worker(manifest,mode):
    import torch,numpy as np
    from safetensors.torch import load_file
    from studio.v822_tensor_stream import verify_weight_file
    rows=json.loads(manifest.read_text());start=time.monotonic();cpu=time.process_time();baseline=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss;actual={}
    if mode=='eager':
        # Load all shards as tensors, keep them live until all checks finish.
        tensors=[load_file(r['path'],device='cpu') for r in rows]
        for r,t in zip(rows,tensors):
            assert sha(r['path'])==r['file_sha256'];a=t[r['name']]
            raw=a.view(torch.uint8).numpy();assert raw.nbytes==r['payload_bytes']
            if r['dtype']=='BF16':assert ((raw.view('<u2') & 0x7f80)!=0x7f80).all()
            else:assert ((raw & 0x7f)!=0x7f).all()
            actual[r['name']]=hashlib.sha256(memoryview(raw)).hexdigest()
    elif mode=='stream':
        for r in rows:
            x=verify_weight_file(Path(r['path']),r['file_sha256']);actual[r['name']]=x['tensors'][r['name']]['sha256']
    else:raise ValueError(mode)
    assert actual=={r['name']:r['tensor_sha256'] for r in rows}
    return {'mode':mode,'elapsed_s':time.monotonic()-start,'cpu_s':time.process_time()-cpu,'import_peak_rss_kib':baseline,'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'tensor_digests':actual}

def run(manifest,mode):
    p=subprocess.Popen([sys.executable,__file__,'worker',str(manifest),mode],stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True);peak=0;begin=time.monotonic()
    try:
        while p.poll() is None:
            try:peak=max(peak,int(next(x.split()[1] for x in Path(f'/proc/{p.pid}/smaps_rollup').read_text().splitlines() if x.startswith('Pss:'))))
            except (OSError,StopIteration,ValueError):pass
            if time.monotonic()-begin>45:raise TimeoutError(mode)
            time.sleep(.015)
        out,err=p.communicate(timeout=2)
        if p.returncode:raise RuntimeError(err[-3000:])
        return {**json.loads(out),'sampled_peak_pss_kib':peak,'subprocess_wall_s':time.monotonic()-begin,'exit_code':p.returncode}
    finally:
        if p.poll() is None:p.kill();p.wait()

if __name__=='__main__':
    if sys.argv[1]=='worker':print(json.dumps(worker(Path(sys.argv[2]),sys.argv[3])));sys.exit()
    out=Path(sys.argv[1]);
    with tempfile.TemporaryDirectory(prefix='v823-diagnostic-') as d:
        root=Path(d);rows=fixture(root);m=root/'manifest.json';m.write_text(json.dumps(rows))
        results=[run(m,mode) for mode in ('eager','stream','stream','eager')]
        for r in rows:r.pop('path')
        out.write_text(json.dumps({'scope':'controlled 256MiB BF16/FP8 diagnostic, no model weights/inference; same torch imports both workers','fixture':rows,'runs':results},indent=2));print(out.read_text())
