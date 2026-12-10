"""Deterministic procedural controls and optional historical decoded clip diagnostics.
No model, rendering, release threshold, or new video. Controls are not training data.
"""
import argparse,hashlib,json,random,subprocess,sys
from pathlib import Path
import cv2,numpy as np
from studio.v95_temporal_diagnostics import diagnose

def controls():
    groups=[]
    for seed in (942,943,944,945):
        g=np.random.default_rng(seed);a=g.integers(40,150,(64,80,3),dtype=np.uint8)
        other=g.integers(40,150,a.shape,dtype=np.uint8)
        def make(xs,ls):return [(np.roll(a,x,axis=1).astype(np.int16)+l).astype(np.uint8) for x,l in zip(xs,ls)]
        groups.extend([(seed,'translation',make(range(7),[0]*7),[],[]),
            (seed,'intentional_light',make([0]*7,[0,4,8,12,16,20,24]),[],list(range(1,7))),
            (seed,'unannotated_flicker',make([0]*7,[0,18,0,18,0,18,0]),[],[]),
            (seed,'motion_and_light',make(range(7),[0,4,8,12,16,20,24]),[],list(range(1,7))),
            (seed,'discontinuous_seam',make([0,1,2,10,11,12,13],[0]*7),[3],[]),
            (seed,'smooth_seam',make(range(7),[0]*7),[3],[]),
            (seed,'freeze',[a.copy() for _ in range(7)],[],[]),
            (seed,'cut',[a,a,a,other,other,other,other],[3],[])])
    random.Random(9501).shuffle(groups);raw=[];labels={}
    # Measurement receives no labels and no declared seams/light for first pass.
    for i,(seed,kind,frames,seams,lights) in enumerate(groups):
        case=f'control-{i:02}';d=diagnose(frames);raw.append({'case':case,'measurements':d});labels[case]=(seed,kind,seams,lights,frames)
    results=[]
    for r in raw:
        seed,kind,seams,lights,frames=labels[r['case']];rows=r['measurements']['rows'];dx=[q['motion_dx'] for q in rows];l=[q['global_luma_delta'] for q in rows];annotated=diagnose(frames,seams=seams,intentional_light=lights)
        metrics=('raw_mae','global_luma_delta','motion_dx','motion_dy','motion_px','motion_light_compensated_residual','local_flow_p90_px')
        invariant=all(a[k]==b[k] for a,b in zip(rows,annotated['rows']) for k in metrics)
        # Fixed assertions for synthetic ground truth only, not release thresholds.
        if kind=='translation': ok=all(x is not None and abs(x-1)<.25 for x in dx) and max(map(abs,l))<1
        elif kind=='intentional_light':ok=all(abs(x-4)<.5 for x in l) and all(x is not None and abs(x)<.25 for x in dx)
        elif kind=='unannotated_flicker':ok=all(abs(x-([18,-18]*3)[j])<.5 for j,x in enumerate(l)) and not annotated['light_rows']
        elif kind=='motion_and_light':ok=all(x is not None and abs(x-1)<.25 for x in dx) and all(abs(x-4)<.5 for x in l)
        elif kind in ('smooth_seam','discontinuous_seam'):
            diff=annotated['seam_diagnostics'][0]['metrics']['motion_px']['difference'];ok=diff is not None and (abs(diff)<.4 if kind=='smooth_seam' else diff>6)
        elif kind=='freeze':ok=all(q['adjacent_exact_duplicate'] for q in rows)
        else:ok=rows[2]['raw_mae']>10 and rows[2]['raw_mae']>max(rows[1]['raw_mae'],rows[3]['raw_mae'])
        results.append({'case':r['case'],'seed':seed,'truth':kind,'annotation_metrics_invariant':invariant,'assertion_pass':bool(ok and invariant),'seam_diagnostics':annotated['seam_diagnostics'],'light_annotation_status':[q['light_intent_status'] for q in annotated['light_rows']]})
    return {'scope':'synthetic blind first-pass controls, no cinematic thresholds','fixed_seed_order':9501,'measurements':raw,'reveal_and_assertions':results,'count':len(results),'pass':sum(x['assertion_pass'] for x in results),'release_threshold':None}

def pilot(path):
    p=Path(path);digest=hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
    if digest!='cb09e7407e50826b47b7146f34014429b20675e9d4ba2362d99cc10680c73231':raise ValueError('HISTORICAL_PILOT_PIN')
    probe=subprocess.run(['ffprobe','-v','error','-show_streams','-show_format','-of','json',str(p)],check=True,capture_output=True,text=True)
    cmd=['ffmpeg','-nostdin','-v','error','-threads','1','-i',str(p),'-map','0:v:0','-vf','scale=144:256:flags=area','-f','rawvideo','-pix_fmt','rgb24','-threads','1','pipe:1']
    r=subprocess.run(cmd,capture_output=True,check=True);n=144*256*3
    if len(r.stdout)!=49*n:raise ValueError('DECODE_BYTES')
    frames=np.frombuffer(r.stdout,dtype=np.uint8).reshape(49,256,144,3);d=diagnose(frames)
    return {'scope':'historical V8.2 pilot; not a current approved candidate; not 10 seconds','source_bytes':p.stat().st_size,'source_sha256':digest,'probe_exit':probe.returncode,'probe':json.loads(probe.stdout),'decode_exit':r.returncode,'decode_stderr':r.stderr.decode(),'decode_command':cmd,'decoded_downscaled_rgb_bytes':len(r.stdout),'decoded_downscaled_rgb_sha256':hashlib.sha256(r.stdout).hexdigest(),'diagnostics':d,'seam_provenance':'UNAVAILABLE','intentional_light_annotations':'UNAVAILABLE','identity_gate':'UNVERIFIED','release_gate':'BLOCKED'}
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--pilot');a=p.parse_args();d=controls();report={'synthetic':d,'numpy':np.__version__,'opencv':cv2.__version__};
 if a.pilot:report['historical_pilot']=pilot(a.pilot)
 Path(a.output).write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');print(json.dumps({'controls':d['count'],'pass':d['pass'],'historical_frames':report.get('historical_pilot',{}).get('diagnostics',{}).get('frames'),'release_threshold':None}));sys.exit(0 if d['pass']==d['count'] else 1)
