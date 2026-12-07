"""Local Stage E research only: verified RGB24 disk input -> lossless MP4.
No model loading, network, GPU, authorization or modification of V816.
Use an isolated directory; output is published only after exact decoded SHA.
"""
import argparse, hashlib, json, os, pathlib, resource, signal, subprocess, tempfile, time
P=pathlib.Path

def sha_file(p):
    with open(p,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def stop(p):
    if p.poll() is None:
        os.killpg(p.pid,signal.SIGTERM)
        try:p.wait(timeout=2)
        except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait(timeout=2)

def encode(source,output,expected,width,height,frames,mode):
    source=P(source);output=P(output);size=width*height*3
    if not (1<=width<=2048 and 1<=height<=2048 and 1<=frames<=241):raise ValueError('GEOMETRY')
    if source.is_symlink() or not source.is_file() or source.stat().st_size!=size*frames:raise ValueError('INPUT_SIZE')
    if output.exists() or output.is_symlink():raise ValueError('OUTPUT_EXISTS')
    if len(expected)!=64 or sha_file(source)!=expected:raise ValueError('INPUT_SHA')
    fd,tmp=tempfile.mkstemp(suffix='.mp4',dir=output.parent);os.close(fd);tmp=P(tmp)
    t=time.monotonic();h=hashlib.sha256();n=0
    try:
        with tempfile.TemporaryFile() as logs:
            p=subprocess.Popen(['ffmpeg','-nostdin','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{width}x{height}','-r','24','-i','pipe:0','-an','-c:v','libx264rgb','-crf','0','-preset','ultrafast','-threads','2','-frames:v',str(frames),str(tmp)],stdin=subprocess.PIPE,stdout=subprocess.DEVNULL,stderr=logs,start_new_session=True)
            try:
                with source.open('rb') as f:
                    if mode=='bulk':
                        raw=f.read();h.update(raw);n=len(raw);p.stdin.write(raw)
                    else:
                        while b:=f.read(size):
                            if len(b)!=size:raise ValueError('SHORT_FRAME')
                            h.update(b);n+=len(b);p.stdin.write(b)
                p.stdin.close();rc=p.wait(timeout=60)
                if rc:raise RuntimeError('ENCODER_EXIT_'+str(rc))
            finally:stop(p)
        if n!=size*frames or h.hexdigest()!=expected:raise ValueError('INPUT_CHANGED')
        # Independent FFmpeg process, count decoded bytes and compare exact RGB24.
        d=subprocess.Popen(['ffmpeg','-nostdin','-v','error','-threads','2','-i',str(tmp),'-map','0:v:0','-f','rawvideo','-pix_fmt','rgb24','pipe:1'],stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,start_new_session=True)
        h2=hashlib.sha256();n2=0
        try:
            while b:=d.stdout.read(size):h2.update(b);n2+=len(b)
            if d.wait(timeout=60):raise RuntimeError('DECODE_EXIT')
        finally:stop(d)
        if n2!=n or h2.hexdigest()!=expected:raise ValueError('DECODE_MISMATCH')
        with tmp.open('rb') as f:os.fsync(f.fileno())
        os.link(tmp,output)
        return {'mode':mode,'input_sha256':expected,'decoded_sha256':h2.hexdigest(),'bytes':n,'frames':n2//size,'output_bytes':output.stat().st_size,'output_sha256':sha_file(output),'python_peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'max_child_peak_rss_kib':resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,'elapsed_s':time.monotonic()-t,'scope':'postprocess historical RGB, not inference','status':'PASS'}
    finally:tmp.unlink(missing_ok=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source');p.add_argument('output');p.add_argument('sha');p.add_argument('--width',type=int,default=576);p.add_argument('--height',type=int,default=1024);p.add_argument('--frames',type=int,default=49);p.add_argument('--mode',choices=['bulk','stream'],default='stream');a=p.parse_args();print(json.dumps(encode(a.source,a.output,a.sha,a.width,a.height,a.frames,a.mode),indent=2))
