"""CPU classical optical flow diagnostic; not VBench or perceptual rating."""
import argparse, hashlib, json, cv2, numpy as np, pathlib, time

def measure(source,width,height,frames,guard=lambda:None):
    if not all(type(v) is int for v in (width,height,frames)) or not(4<=width<=2048 and 4<=height<=2048 and 2<=frames<=241):raise ValueError('GEOMETRY')
    cv2.setNumThreads(2);size=width*height*3;prev=None;rows=[];hashes=[];digest=hashlib.sha256();t=time.monotonic()
    with open(source,'rb') as f:
        for i in range(frames):
            guard()
            data=f.read(size)
            if len(data)!=size:raise ValueError('SHORT_FRAME')
            digest.update(data);hashes.append(hashlib.sha256(data).hexdigest());rgb=np.frombuffer(data,dtype=np.uint8).reshape(height,width,3)
            gray=cv2.resize(cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY),(width//4,height//4),interpolation=cv2.INTER_AREA)
            if prev is not None:
                # Forward and backward consistency on downsampled grayscale; current pixel grid maps to previous frame.
                back=cv2.calcOpticalFlowFarneback(gray,prev,None,.5,3,15,3,5,1.2,0)
                forward=cv2.calcOpticalFlowFarneback(prev,gray,None,.5,3,15,3,5,1.2,0)
                yy,xx=np.mgrid[:gray.shape[0],:gray.shape[1]].astype(np.float32);mx=xx+back[...,0];my=yy+back[...,1]
                warped=cv2.remap(prev,mx,my,cv2.INTER_LINEAR);fwd=cv2.remap(forward,mx,my,cv2.INTER_LINEAR)
                valid=(mx>=0)&(mx<gray.shape[1]-1)&(my>=0)&(my<gray.shape[0]-1)&(np.linalg.norm(back+fwd,axis=2)<1.0)
                delta=np.abs(gray.astype(np.float32)-warped.astype(np.float32));uncomp=np.abs(gray.astype(np.float32)-prev.astype(np.float32));mag=np.linalg.norm(back,axis=2)
                if not valid.any():raise ValueError('NO_VALID_FLOW')
                rows.append({'transition':[i-1,i],'valid_fraction':float(valid.mean()),'mean_flow_px_downsampled':float(mag[valid].mean()),'raw_mae_valid_0_255':float(uncomp[valid].mean()),'warped_mae_valid_0_255':float(delta[valid].mean())})
            prev=gray
        if f.read(1):raise ValueError('EXTRA_DATA')
    return {'scope':'existing frames; optical flow residual diagnostic only, not VBench/flicker/identity PASS','input_sha256':digest.hexdigest(),'opencv':cv2.__version__,'analysis_size':[width//4,height//4],'frame_count':frames,'unique_sha256_frames':len(set(hashes)),'transitions':rows,'mean_raw_mae':float(np.mean([x['raw_mae_valid_0_255'] for x in rows])),'mean_warped_mae':float(np.mean([x['warped_mae_valid_0_255'] for x in rows])),'mean_valid_fraction':float(np.mean([x['valid_fraction'] for x in rows])),'elapsed_s':time.monotonic()-t}
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('source');p.add_argument('--width',type=int,default=576);p.add_argument('--height',type=int,default=1024);p.add_argument('--frames',type=int,default=49);a=p.parse_args();print(json.dumps(measure(a.source,a.width,a.height,a.frames),indent=2))
