"""V8 private fox reference. One real local CUDA inference; never publish."""
import gc
import hashlib
import importlib.metadata
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

OUT=Path("/kaggle/working")
CACHE_SLUG="__V8_CACHE_SLUG__"
MODEL="black-forest-labs/FLUX.2-klein-4B"
REVISION="e7b7dc2"
SEED=20261204
WIDTH,HEIGHT,STEPS=576,1024,4
PROMPT=("Single photorealistic wildlife cinema still, vertical 9:16. A young red fox cub "
        "sheltering beneath the exposed roots of an old oak during gentle rain, resting naturally "
        "on all four limbs, anatomically correct fox proportions and pointed ears, bushy wet tail, "
        "rich individual damp auburn and cream fur strands, tiny clear droplets on whiskers, "
        "dark moist forest soil and green moss, ferns, rain beyond shelter, soft overcast natural "
        "light, realistic shadow and specular highlights, 85mm wildlife film lens, shallow depth "
        "of field, restrained natural colors, sharply focused eyes and muzzle, no text, no CGI.")

def sha(path):
    with open(path,"rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def write(state):
    p=OUT/"v8_reference_receipt.json"
    tmp=p.with_suffix(".tmp")
    tmp.write_text(json.dumps(state,indent=2,sort_keys=True))
    tmp.replace(p)
    print("V8_REFERENCE_STAGE",state["stage"],flush=True)

def main():
    start=time.monotonic()
    state={"stage":"PREFLIGHT","model":MODEL,"revision_requested":REVISION,"seed":SEED,
           "width":WIDTH,"height":HEIGHT,"steps":STEPS,"guidance_scale":1.0,
           "inference_performed":False,"owner_artistic_approval":False,"published":False,
           "paid_api":False,"source_cache":CACHE_SLUG,"prompt":PROMPT}
    OUT.mkdir(exist_ok=True,parents=True)
    write(state)
    try:
        import torch
        if not torch.cuda.is_available():raise RuntimeError("CUDA_NOT_AVAILABLE")
        state["gpu"]=[{"name":torch.cuda.get_device_name(i),
                       "vram_bytes":torch.cuda.get_device_properties(i).total_memory}
                      for i in range(torch.cuda.device_count())]
        state["ram_bytes"]=os.sysconf("SC_PHYS_PAGES")*os.sysconf("SC_PAGE_SIZE")
        state["disk_free_bytes"]=shutil.disk_usage(OUT).free
        state["torch"]=torch.__version__
        state["stage"]="GPU_READY"
        write(state)
        os.environ["HF_HUB_DISABLE_XET"]="1"
        subprocess.run([sys.executable,"-m","pip","install","-q","diffusers","transformers","accelerate","safetensors","huggingface_hub"],check=True,timeout=600)
        from diffusers import Flux2KleinPipeline
        from huggingface_hub import HfApi,snapshot_download
        for package in ("diffusers","transformers","accelerate","huggingface_hub"):
            state[package]=importlib.metadata.version(package)
        state["stage"]="MODEL_LOADING"
        write(state)
        if CACHE_SLUG and not CACHE_SLUG.startswith("__"):
            slug=CACHE_SLUG.split("/")[-1]
            roots=[p.parent for p in Path("/kaggle/input").rglob("model_index.json")
                   if slug in p.parts and json.loads(p.read_text()).get("_class_name")=="Flux2KleinPipeline"]
            if len(roots)!=1:raise RuntimeError("CACHE_MISSING_OR_AMBIGUOUS")
            root=roots[0]
            files=[p for p in root.rglob("*") if p.is_file() and ".cache" not in p.parts]
            if any(not (root/d).is_dir() for d in ("transformer","text_encoder","vae","scheduler","tokenizer")):
                raise RuntimeError("CACHE_INCOMPLETE")
            size=sum(p.stat().st_size for p in files)
            target=Path("/kaggle/temp/v8_flux")
            if shutil.disk_usage(target.parent).free<size+512*1024**2:raise RuntimeError("CACHE_STAGING_DISK_INSUFFICIENT")
            shutil.copytree(root,target)
            # Byte-level comparison against mounted source, not a claim of upstream weight provenance.
            manifest=[{"path":p.relative_to(root).as_posix(),"bytes":p.stat().st_size,"sha256":sha(p)} for p in files]
            for item in manifest:
                q=target/item["path"]
                if q.stat().st_size!=item["bytes"] or sha(q)!=item["sha256"]:raise RuntimeError("CACHE_COPY_MISMATCH")
            state["cache_manifest"]=manifest
            state["cache_reused"]=True
            info=HfApi().model_info(MODEL,revision=REVISION,files_metadata=True)
            official={x.rfilename:x for x in info.siblings if x.rfilename=="model_index.json" or x.rfilename.split("/")[0] in {"transformer","text_encoder","vae","scheduler","tokenizer"}}
            for name,meta in official.items():
                q=target/name
                if not q.is_file():raise RuntimeError("CACHE_OFFICIAL_FILE_MISSING")
                lfs=getattr(meta,"lfs",None)
                expected=getattr(lfs,"sha256",None) if lfs is not None else None
                if expected:
                    if sha(q)!=expected:raise RuntimeError("CACHE_UPSTREAM_SHA_MISMATCH")
                else:
                    blob=getattr(meta,"blob_id",None)
                    if not blob:raise RuntimeError("CACHE_UPSTREAM_HASH_UNAVAILABLE")
                    h=hashlib.sha1()
                    h.update(("blob "+str(q.stat().st_size)+"\0").encode())
                    with q.open("rb") as stream:
                        while data:=stream.read(8*1024**2):h.update(data)
                    if h.hexdigest()!=blob:raise RuntimeError("CACHE_UPSTREAM_BLOB_MISMATCH")
            state["model_revision"]=info.sha
            state["cache_upstream_verified"]=True
            model_path=str(target)
        else:
            revision=HfApi().model_info(MODEL,revision=REVISION).sha
            state["model_revision"]=revision
            model_path=snapshot_download(MODEL,revision=revision,cache_dir="/kaggle/temp/v8_hf",
                allow_patterns=["model_index.json","scheduler/*","text_encoder/*","tokenizer/*","transformer/*","vae/*"])
            state["cache_reused"]=False
        dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        pipe=Flux2KleinPipeline.from_pretrained(model_path,torch_dtype=dtype,local_files_only=True)
        if callable(getattr(pipe.vae,"enable_tiling",None)):pipe.vae.enable_tiling()
        if callable(getattr(pipe.vae,"enable_slicing",None)):pipe.vae.enable_slicing()
        if state["gpu"][0]["vram_bytes"]<20*1024**3:
            pipe.enable_sequential_cpu_offload()
            state["offload"]="sequential_cpu_offload"
        else:
            pipe.enable_model_cpu_offload()
            state["offload"]="model_cpu_offload"
        state["dtype"]=str(dtype)
        state["stage"]="INFERENCE"
        write(state)
        torch.cuda.reset_peak_memory_stats()
        image=pipe(prompt=PROMPT,width=WIDTH,height=HEIGHT,num_inference_steps=STEPS,
                   guidance_scale=1.0,generator=torch.Generator("cpu").manual_seed(SEED)).images[0]
        torch.cuda.synchronize()
        if image.size!=(WIDTH,HEIGHT):raise RuntimeError("WRONG_NATIVE_DIMENSIONS")
        p=OUT/"v8_fox_reference.png"
        if p.exists():raise RuntimeError("REFUSE_OVERWRITE")
        temp=OUT/"v8_fox_reference.tmp.png";image.save(temp)
        from PIL import Image
        with Image.open(temp) as im:im.verify()
        if temp.stat().st_size<10000:raise RuntimeError("INVALID_REFERENCE_SIZE")
        temp.replace(p)
        state.update(stage="REFERENCE_REVIEW_REQUIRED",inference_performed=True,
                     image_sha256=sha(p),image_bytes=p.stat().st_size,
                     peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                     peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                     elapsed_s=round(time.monotonic()-start,3))
        write(state)
        del pipe;gc.collect();torch.cuda.empty_cache()
    except BaseException as exc:
        state.update(stage="FAILED",error_class=type(exc).__name__,elapsed_s=round(time.monotonic()-start,3))
        write(state)
        raise

if __name__=="__main__":main()
