"""Independent diagnostic axes for decoded RGB frames. No cinematic pass threshold.
Seam candidates, motion and global light changes are not interchangeable.
"""
import hashlib, math
import cv2
import numpy as np

def diagnose(frames, *, seams=(), intentional_light=()):
    seams=set(seams); intentional_light=set(intentional_light);rows=[];hashes=[];prev=None;shape=None
    cv2.setNumThreads(1)
    for i,frame in enumerate(frames):
        if not isinstance(frame,np.ndarray) or frame.dtype!=np.uint8 or frame.ndim!=3 or frame.shape[2]!=3 or min(frame.shape[:2])<16:raise ValueError('RGB_FRAME')
        if shape is None:shape=frame.shape
        if frame.shape!=shape:raise ValueError('GEOMETRY_CHANGED')
        hashes.append(hashlib.sha256(frame.tobytes()).hexdigest())
        gray=cv2.cvtColor(frame,cv2.COLOR_RGB2GRAY).astype(np.float32)
        if prev is not None:
            # Estimate translation on mean-centered images; photometric and geometric axes separate.
            (dx,dy),response=cv2.phaseCorrelate(prev-prev.mean(),gray-gray.mean())
            reliable=bool(np.isfinite([dx,dy,response]).all() and response>=0.15)
            if reliable:
                yy,xx=np.mgrid[:gray.shape[0],:gray.shape[1]].astype(np.float32)
                mx=xx-dx;my=yy-dy;valid=(mx>=0)&(my>=0)&(mx<gray.shape[1]-1)&(my<gray.shape[0]-1)
                warped=cv2.remap(prev,mx,my,cv2.INTER_LINEAR)
                delta=gray[valid]-warped[valid]; reliable=bool(delta.size>=gray.size*.25)
            if not reliable:
                delta=None
            raw=gray-prev; global_delta=float(np.median(delta)) if reliable else float(np.median(raw))
            residual=float(np.mean(np.abs(delta-global_delta))) if reliable else None
            # A separate local-flow estimate after median brightness compensation.
            base=np.clip(prev-prev.mean()+128,0,255).astype(np.uint8)
            curr=np.clip(gray-gray.mean()+128,0,255).astype(np.uint8)
            flow=cv2.calcOpticalFlowFarneback(base,curr,None,.5,3,15,3,5,1.2,0)
            back=cv2.calcOpticalFlowFarneback(curr,base,None,.5,3,15,3,5,1.2,0)
            yy,xx=np.mgrid[:gray.shape[0],:gray.shape[1]].astype(np.float32)
            xf=xx+flow[...,0];yf=yy+flow[...,1]
            rev=cv2.remap(back,xf,yf,cv2.INTER_LINEAR)
            local_valid=(xf>=0)&(yf>=0)&(xf<gray.shape[1]-1)&(yf<gray.shape[0]-1)&(np.linalg.norm(flow+rev,axis=2)<1.0)
            mag=np.linalg.norm(flow,axis=2)[local_valid]
            local_observable=bool(base.std()>1 and curr.std()>1 and mag.size>=gray.size*.25)
            rows.append({'transition':[i-1,i],'declared_seam':i in seams,'declared_intentional_light':i in intentional_light,
                'raw_mae':float(np.mean(np.abs(raw))),'global_luma_delta':global_delta,
                'motion_dx':float(dx) if reliable else None,'motion_dy':float(dy) if reliable else None,
                'motion_px':float(math.hypot(dx,dy)) if reliable else None,'phase_response':float(response) if np.isfinite(response) else None,
                'valid_fraction':float(valid.mean()) if reliable else None,'motion_light_compensated_residual':residual,
                'local_flow_valid_fraction':float(local_valid.mean()),'local_flow_median_px':float(np.median(mag)) if local_observable else None,
                'local_flow_p90_px':float(np.quantile(mag,.90)) if local_observable else None,
                'motion_status':'ESTIMATE' if reliable else 'UNRESOLVED', 'light_intent_status':'DECLARED_NOT_PROVEN' if i in intentional_light else 'UNANNOTATED',
                'adjacent_exact_duplicate':hashes[-1]==hashes[-2]})
        prev=gray
    if len(hashes)<2 or any(type(x) is not int or not 1<=x<len(hashes) for x in seams|intentional_light):raise ValueError('FRAME_OR_ANNOTATION_RANGE')
    # Compare each declared assembly seam with neighbouring ordinary transitions; never infer intent.
    seam_diagnostics=[]
    for i,r in enumerate(rows):
        if not r['declared_seam']:continue
        neighbors=[q for q in rows[max(0,i-2):i+3] if not q['declared_seam']]
        metrics={}
        for k in ('raw_mae','global_luma_delta','motion_px','local_flow_p90_px','motion_light_compensated_residual'):
            values=[abs(q[k]) for q in neighbors if q[k] is not None]
            med=float(np.median(values)) if values else None
            metrics[k]={'at_seam_abs':None if r[k] is None else abs(r[k]),'neighbor_median_abs':med,'difference':None if med is None or r[k] is None else abs(r[k])-med}
        seam_diagnostics.append({'transition':r['transition'],'neighbor_count':len(neighbors),'metrics':metrics,'gate':'UNSET'})
    return {'scope':'diagnostic only; translation and local optical-flow estimates; no identity or release gate','frames':len(hashes),'frame_sha256':hashes,
            'geometry':list(shape),'rows':rows,'seam_rows':[r for r in rows if r['declared_seam']],
            'light_rows':[r for r in rows if r['declared_intentional_light']], 'seam_diagnostics':seam_diagnostics, 'cinematic_pass':None,'threshold_calibrated':False}
