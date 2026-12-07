"""V8.2: exactly one private, owner-approved Wan I2V pilot."""
import base64, hashlib, io, json, os, shutil, subprocess, sys, threading, time, zipfile
from pathlib import Path
OUT=Path("/kaggle/working")
TEMP=Path("/kaggle/temp/v82_wan")
COMFY=TEMP/"ComfyUI"
REF_SHA="92a8b53d6c6186942ebefc9fbb6607438d07fbebd07a64a91af2594753db275e"
PLAN_B64="__V82_PLAN__"
SOURCE_B64="__V82_SOURCE__"
COMFY_REV="66c6fd4c0416e0db7b2d86df626ee7fb5b6b0d68"
os.environ["CUDA_VISIBLE_DEVICES"]="0"
os.environ["HF_HUB_DISABLE_XET"]="1"
def digest(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def run(cmd,timeout=600,**kw):
    return subprocess.run(cmd,check=True,timeout=timeout,**kw)
def main():
    OUT.mkdir(exist_ok=True,parents=True);TEMP.mkdir(exist_ok=True,parents=True)
    state={"stage":"PREFLIGHT","reference_sha256":REF_SHA,"owner_reference_approved":True,
           "owner_pilot_approved":False,"inference_performed":False,"published":False,"paid_api":False,
           "comfy_revision":COMFY_REV,"attempts":0,"weights":[]}
    start=time.monotonic()
    def save(stage):
        state.update(stage=stage,elapsed_s=round(time.monotonic()-start,3))
        p=OUT/"v82_pilot_receipt.json";q=p.with_suffix(".tmp")
        q.write_text(json.dumps(state,indent=2,sort_keys=True));q.replace(p)
        print("V82_STAGE",stage,flush=True)
    stop=threading.Event();server=None;log=None
    def monitor():
        with (OUT/"v82_gpu_metrics.jsonl").open("a") as f:
            while not stop.is_set():
                try:
                    line=subprocess.check_output(["nvidia-smi","--query-gpu=index,name,memory.used,memory.total,utilization.gpu","--format=csv,noheader,nounits"],text=True,timeout=10)
                    mem={}
                    for row in Path("/proc/meminfo").read_text().splitlines():
                        if row.startswith(("MemTotal:","MemAvailable:")):
                            k,v=row.split(":",1);mem[k]=int(v.split()[0])*1024
                    f.write(json.dumps({"elapsed_s":round(time.monotonic()-start,2),"gpu":line.strip().splitlines(),"ram":mem,"disk_free_bytes":shutil.disk_usage(TEMP).free})+"\n");f.flush()
                except Exception:pass
                stop.wait(5)
    thread=threading.Thread(target=monitor,daemon=True);thread.start()
    try:
        save("PREFLIGHT")
        plan=json.loads(base64.b64decode(PLAN_B64));p=plan["pilot"]
        assert plan["reference"]["owner_approved"] and plan["reference"]["sha256"]==REF_SHA
        assert (p["native_width"],p["native_height"],p["native_frames"],p["fps"],p["steps"],p["seed"])==(576,1024,49,24,20,20261205)
        matches=[x for x in Path("/kaggle/input").rglob("v8_fox_reference.png") if x.is_file() and x.stat().st_size==1061081 and digest(x)==REF_SHA]
        if len(matches)!=1:raise RuntimeError("APPROVED_REFERENCE_MOUNT_MISSING_OR_AMBIGUOUS")
        reference=TEMP/"v8_fox_reference.png";shutil.copyfile(matches[0],reference)
        assert reference.stat().st_size==1061081 and digest(reference)==REF_SHA
        src=TEMP/"studio_src";src.mkdir()
        with zipfile.ZipFile(io.BytesIO(base64.b64decode(SOURCE_B64))) as z:
            for n in z.namelist():
                pp=Path(n);assert not pp.is_absolute() and ".." not in pp.parts and pp.parts[0]=="studio"
            z.extractall(src)
        sys.path.insert(0,str(src))
        import torch
        assert torch.cuda.is_available() and torch.cuda.device_count()==1
        free,total=torch.cuda.mem_get_info(0)
        state["gpu"]={"name":torch.cuda.get_device_name(0),"free_bytes":free,"total_bytes":total,"capability":list(torch.cuda.get_device_capability(0))}
        state["torch"]=torch.__version__
        state["ram_bytes"]=os.sysconf("SC_PHYS_PAGES")*os.sysconf("SC_PAGE_SIZE")
        state["temp_disk_free_bytes"]=shutil.disk_usage(TEMP).free
        assert free>=12*1024**3 and state["temp_disk_free_bytes"]>=plan["model"]["total_bytes"]+4*1024**3
        save("RUNTIME_INSTALL")
        run(["git","init",str(COMFY)])
        run(["git","-C",str(COMFY),"fetch","--depth=1","https://github.com/Comfy-Org/ComfyUI.git",COMFY_REV],timeout=300)
        run(["git","-C",str(COMFY),"checkout","--detach","FETCH_HEAD"])
        assert subprocess.check_output(["git","-C",str(COMFY),"rev-parse","HEAD"],text=True).strip()==COMFY_REV
        run([sys.executable,"-m","pip","install","-q","-r",str(COMFY/"requirements.txt"),"huggingface_hub","Pillow"],timeout=900)
        from PIL import Image
        with Image.open(reference) as im:assert im.size==(576,1024);im.verify()
        from huggingface_hub import hf_hub_download
        from studio.comfy_neural import ComfyLocal,generate,wan22_workflow
        graph=wan22_workflow("v8_fox_reference.png",p["prompt"],p["seed"],width=576,height=1024,frames=49,steps=20)
        assert hashlib.sha256(json.dumps(graph,sort_keys=True).encode()).hexdigest()==p["graph_sha256"]
        save("WEIGHTS_STAGING")
        for item in plan["model"]["components"]:
            name=Path(item["path"]).name;kind=item["path"].split("/")[-2]
            target=COMFY/"models"/kind/name;target.parent.mkdir(parents=True,exist_ok=True)
            # Mounted cache is reused only when both published size and digest match.
            cached=[]
            for candidate in Path("/kaggle/input").rglob(name):
                if candidate.is_file() and candidate.stat().st_size==item["bytes"] and digest(candidate)==item["sha256"]:cached.append(candidate)
            if len(cached)>1:raise RuntimeError("AMBIGUOUS_VERIFIED_CACHE")
            if cached:
                shutil.copyfile(cached[0],target);source="verified_mounted_cache"
            else:
                raw=Path(hf_hub_download(repo_id=item["repo"],filename=item["path"],revision=item["revision"],local_dir=TEMP/"hf"/item["repo"].replace("/","__")))
                assert raw.stat().st_size==item["bytes"] and digest(raw)==item["sha256"]
                os.link(raw,target);source="pinned_download"
            assert target.stat().st_size==item["bytes"] and digest(target)==item["sha256"]
            state["weights"].append({**item,"source":source});save("WEIGHT_VERIFIED")
        state["weights_verified"]=True
        state["runtime_args"]=["--lowvram","--cpu-vae","--reserve-vram","2.5"]
        save("COMFY_START")
        log=(OUT/"v82_comfy.log").open("wb")
        server=subprocess.Popen([sys.executable,"main.py","--listen","127.0.0.1","--port","8188","--disable-auto-launch",*state["runtime_args"]],cwd=COMFY,stdout=log,stderr=subprocess.STDOUT)
        client=ComfyLocal("http://127.0.0.1:8188",timeout=30)
        deadline=time.monotonic()+300
        while time.monotonic()<deadline:
            if server.poll() is not None:raise RuntimeError("COMFY_START_FAILED")
            try:client.json("/system_stats");break
            except Exception:time.sleep(3)
        else:raise TimeoutError("COMFY_START_TIMEOUT")
        state["attempts"]=1;save("NEURAL_INFERENCE")
        clip=OUT/"v82_fox_wan_pilot.mp4"
        result=generate("wan22-5b",reference=reference,output=clip,prompt=p["prompt"],seed=p["seed"],
                        host="http://127.0.0.1:8188",width=576,height=1024,frames=49,steps=20,
                        timeout=5700,accepted_license=True,execute=True,client=client)
        assert result["inference_performed"] and result["reference_sha256"]==REF_SHA
        state.update(inference_performed=True,clip_sha256=digest(clip),video=result["video"],prompt_id=result["prompt_id"],graph_sha256=result["workflow_sha256"])
        save("DECODE_QA")
        run(["ffmpeg","-v","error","-xerror","-i",str(clip),"-f","null","-"],timeout=120)
        raw=subprocess.check_output(["ffmpeg","-v","error","-i",str(clip),"-map","0:v:0","-pix_fmt","rgb24","-f","rawvideo","-"],timeout=120)
        import numpy as np
        frames=np.frombuffer(raw,dtype=np.uint8).reshape((-1,1024,576,3))
        assert len(frames)==49 and result["video"]["fps"]=="24"
        diff=np.abs(np.diff(frames.astype(np.int16),axis=0)).mean(axis=(1,2,3))
        exact=int((diff==0).sum());near=int((diff<0.25).sum())
        state["qc"]={"decoded_frames":len(frames),"exact_duplicate_pairs":exact,"near_duplicate_pairs":near,"mean_rgb_delta":float(diff.mean()),"max_rgb_delta":float(diff.max()),"all_frames_decoded":True,"visual_review_required":True}
        # Contact sheet is only a review aid; all video remains private.
        sheet=Image.new("RGB",(5*288,3*512))
        for j,i in enumerate(range(0,49,4)):
            sheet.paste(Image.fromarray(frames[i]).resize((288,512)),((j%5)*288,(j//5)*512))
        sheet.save(OUT/"v82_contact_sheet.jpg",quality=90)
        if exact or near>24:save("MOTION_QA_REJECTED");raise RuntimeError("MOTION_GATE")
        save("PILOT_TECHNICAL_PASS_OWNER_REVIEW_REQUIRED")
    except BaseException as exc:
        state["error_class"]=type(exc).__name__;state["failed_at"]=state["stage"];save("FAILED");raise
    finally:
        if server is not None and server.poll() is None:
            server.terminate()
            try:server.wait(timeout=20)
            except subprocess.TimeoutExpired:server.kill()
        if log:log.close()
        stop.set();thread.join(timeout=12)
if __name__=="__main__":main()
