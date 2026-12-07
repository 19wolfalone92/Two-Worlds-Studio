"""Reproducible bounded checkpoint scan benchmark; no model weights/inference."""
import argparse,hashlib,json,os,resource,struct,subprocess,sys,time,zipfile
from pathlib import Path

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1024**2),b''):h.update(b)
    return h.hexdigest()

def fixture(path):
    import numpy as np
    # 96 x 1024 x 1024 x 4 = 384MiB, written without a full allocation.
    shape=[96,1024,1024]; n=96*1024*1024*4
    header=json.dumps({'data':{'dtype':'F32','shape':shape,'data_offsets':[0,n]}},separators=(',',':')).encode();header+=b' '*((-len(header))%8)
    h=hashlib.sha256();d=hashlib.sha256()
    with open(path,'xb') as f:
        b=struct.pack('<Q',len(header))+header;f.write(b);h.update(b)
        rng=np.random.default_rng(20261207)
        for _ in range(96):
            a=rng.standard_normal((1024,1024),dtype=np.float32);b=memoryview(a).cast('B');f.write(b);h.update(b);d.update(b)
        f.flush();os.fsync(f.fileno())
    return {'file_sha256':h.hexdigest(),'tensor_sha256':d.hexdigest(),'shape':shape,'payload_bytes':n,'file_bytes':path.stat().st_size}

def worker(path,expected,mode):
    import numpy as np
    from safetensors import safe_open
    from safetensors.numpy import load_file
    from studio.v822_tensor_stream import verify_fp32
    start=time.monotonic()
    if mode=='stream':
        r=verify_fp32(path,expected);digests={k:v['sha256'] for k,v in r['tensors'].items()}
    else:
        assert sha(path)==expected
        digests={}
        if mode=='eager':
            tensors=load_file(str(path))
            for k,a in tensors.items():
                assert np.isfinite(a).all();digests[k]=hashlib.sha256(memoryview(a).cast('B') if a.size else b'').hexdigest()
        elif mode=='slice':
            with safe_open(str(path),framework='np') as f:
                for k in f.keys():
                    sl=f.get_slice(k);s=sl.get_shape();h=hashlib.sha256()
                    if not s: a=f.get_tensor(k);assert np.isfinite(a).all();h.update(a.tobytes())
                    else:
                        for i in range(s[0]):
                            a=sl[i:i+1];assert np.isfinite(a).all();h.update(memoryview(a).cast('B') if a.size else b'')
                    digests[k]=h.hexdigest()
        else: raise ValueError(mode)
    return {'mode':mode,'file_sha256':expected,'tensor_sha256':digests,'elapsed_s':time.monotonic()-start,'ru_maxrss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}

def pss(pid):
    try:return int(next(x.split()[1] for x in Path(f'/proc/{pid}/smaps_rollup').read_text().splitlines() if x.startswith('Pss:')))
    except (OSError,StopIteration,ValueError):return 0

def run_worker(path,expected,mode):
    p=subprocess.Popen([sys.executable,__file__,'--worker',mode,str(path),expected],stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
    peak=0;start=time.monotonic()
    try:
        while p.poll() is None:
            peak=max(peak,pss(p.pid))
            if time.monotonic()-start>30:raise TimeoutError(mode)
            time.sleep(.01)
        out,err=p.communicate(timeout=2)
        if p.returncode:raise RuntimeError(f'{mode} exit {p.returncode}: {err[-2000:]}')
        return {**json.loads(out),'sampled_peak_pss_kib':peak,'subprocess_wall_s':time.monotonic()-start,'exit_code':p.returncode}
    finally:
        if p.poll() is None:p.kill();p.wait()

if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='--worker':
        print(json.dumps(worker(Path(sys.argv[3]),sys.argv[4],sys.argv[2])));sys.exit()
    p=argparse.ArgumentParser();p.add_argument('work',type=Path);p.add_argument('original_zip',type=Path);p.add_argument('output',type=Path);args=p.parse_args();args.work.mkdir(mode=0o700,parents=True,exist_ok=True)
    fp=args.work/'diagnostic.safetensors';orig=args.work/'original.latent'
    try:
        f=fixture(fp)
        with zipfile.ZipFile(args.original_zip) as z,orig.open('xb') as dst:dst.write(z.read('v83_recovery/v82_verified.latent'))
        expected='ba02e2134d043a153ea444b5bfc6494190b617fb35c82247474616d352e72d1c';assert sha(orig)==expected
        rows=[run_worker(fp,f['file_sha256'],m) for m in ['eager','slice','stream','stream','slice','eager']]
        assert all(r['tensor_sha256']=={'data':f['tensor_sha256']} for r in rows)
        real=[run_worker(orig,expected,m) for m in ['eager','stream']];assert real[0]['tensor_sha256']==real[1]['tensor_sha256']
        result={'scope':'synthetic FP32 checkpoint scan and actual historical latent byte verification; no model computation','fixture':f,'diagnostic_runs':rows,'historical_runs':real,'numerical_exact':True,'new_model_runs':0}
        args.output.write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
    finally:
        fp.unlink(missing_ok=True);orig.unlink(missing_ok=True)
