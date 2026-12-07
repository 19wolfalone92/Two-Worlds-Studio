"""Real, local LTX image-to-video; separates CPU staging from CUDA inference.

Only the original 2B distilled checkpoint is selected, never the 13B model.
Text embeddings are prepared on CPU before the GPU pass, so T5 XXL never has
to share a 16GB T4 with the video transformer. Artistic approval stays manual.
"""
from __future__ import annotations
import gc
import hashlib
import json
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

REPO = 'Lightricks/LTX-Video'
CHECKPOINT = 'ltxv-2b-0.9.6-distilled-04-25.safetensors'
VAE_REPO = 'Lightricks/LTX-Video-0.9.5'
# The primary implementation's linear-quadratic 8-step distilled schedule.
SIGMAS = [1.0,.99375,.9875,.98125,.975,.909375,.725,.421875]


def import_take(clip: Path, record: Path, reference: Path, length: float, *, end_reference: Path | None = None) -> dict:
    """Consume an existing local take with the LTX worker's artifact receipt."""
    if record.stat().st_size > 64 * 1024:
        raise ValueError("I2V receipt is too large")
    data = json.loads(record.read_text(encoding="utf-8"))
    if (not isinstance(data, dict) or data.get("model") != REPO
            or data.get("checkpoint") != CHECKPOINT
            or data.get("source_image_sha256") != _digest(reference)
            or data.get("end_image_sha256") != (_digest(end_reference) if end_reference else None)
            or data.get("sha256") != _digest(clip)
            or type(data.get("actual_neural_frames")) is not int):
        raise ValueError("I2V take is not bound to the selected reference and LTX worker")
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
         "-show_entries", "stream=width,height,duration,nb_read_frames", "-of", "json", str(clip)],
        check=True, capture_output=True, text=True, timeout=90,
    )
    streams = json.loads(result.stdout).get("streams", [])
    if len(streams) != 1:
        raise ValueError("I2V take contains no usable picture")
    stream = streams[0]
    try:
        actual_frames = int(stream["nb_read_frames"])
        duration = float(stream["duration"])
    except (KeyError, ValueError) as exc:
        raise ValueError("I2V take has no decoded frame clock") from exc
    if (result.stderr or actual_frames != data["actual_neural_frames"] or actual_frames < 2
            or not length <= duration <= 60
            or any(stream.get(key) != data.get(key) for key in ("width", "height"))):
        raise ValueError("I2V take has the wrong length, dimensions or frame count")
    return {"model": REPO, "checkpoint": CHECKPOINT, "source_frames": actual_frames,
            "sha256": data["sha256"], "provenance": "imported_worker_receipt",
            "character_review": "required"}


def distilled_scheduler(base):
    """Keep the trained schedule when an I2V pipeline supplies uniform sigmas.

    Current Diffusers computes uniform sigmas unconditionally, so passing its
    timesteps argument as well raises before the first actual denoising step.
    A scheduler specialization preserves the original distilled 8-step method.
    """
    class OriginalDistilledScheduler(base):
        def set_timesteps(self,num_inference_steps=None,device=None,sigmas=None,mu=None,timesteps=None,**kwargs):
            if (num_inference_steps not in (None,len(SIGMAS)) or
                    any(values is not None and len(values) != len(SIGMAS) for values in (timesteps, sigmas))):
                raise ValueError('This original distilled checkpoint requires eight steps')
            return super().set_timesteps(sigmas=SIGMAS,device=device)
    return OriginalDistilledScheduler


def _digest(path: Path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def _json(path: Path, data: dict):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data,ensure_ascii=False,indent=2))
    temp.replace(path)


def stage_weights(dest: Path) -> dict:
    """Download each authorized public shard once and retain compact FP16 files.

    Large original FP32 shards live in transient scratch, not persisted output.
    They are converted one at a time; duplicate raw checkpoints are removed.
    """
    from studio.v823_admission import require_authoritative_execution
    require_authoritative_execution(RuntimeError)
    import torch
    from huggingface_hub import HfApi, hf_hub_download
    from safetensors import safe_open
    from safetensors.torch import save_file
    from diffusers import LTXVideoTransformer3DModel
    dest = Path(dest)
    dest.mkdir(parents=True,exist_ok=True)
    receipt = {'model':REPO,'checkpoint':CHECKPOINT,'gpu_used':False,
               'precision_on_disk':'float16','paid_services':False,'published':False,'sources':[]}
    api = HfApi()
    with tempfile.TemporaryDirectory(prefix='tw-public-ltx-') as temp:
        tmp = Path(temp)
        def component(repo, subfolder):
            info = api.model_info(repo,files_metadata=True)
            files = [f for f in info.siblings if f.rfilename.startswith(subfolder+'/')]
            safe = [f for f in files if f.rfilename.endswith('.safetensors')]
            if not safe:
                raise RuntimeError('Public component has no reviewed safetensors shards: '+subfolder)
            if sum(f.size or 0 for f in safe)>22*1024**3:
                raise RuntimeError('Unexpectedly large public model component')
            selected = safe + [f for f in files if f.rfilename.endswith('.json')]
            for f in selected:
                target = dest/f.rfilename
                if target.is_file():
                    continue
                raw = Path(hf_hub_download(repo,f.rfilename,revision=info.sha,local_dir=tmp/'downloads'))
                target.parent.mkdir(parents=True,exist_ok=True)
                if raw.suffix=='.safetensors':
                    tensors = {}
                    with safe_open(raw,framework='pt',device='cpu') as sf:
                        for key in sf.keys():
                            value = sf.get_tensor(key)
                            if value.is_floating_point():
                                value = value.to(torch.float16)
                                if not torch.isfinite(value).all():
                                    raise RuntimeError('Weight cannot safely be represented in FP16')
                            tensors[key] = value.contiguous()
                    save_file(tensors,str(target),metadata={'format':'pt','source_revision':info.sha})
                    del tensors,value
                    gc.collect()
                else:
                    shutil.copy2(raw,target)
                raw.unlink()
            receipt['sources'].append({'repo':repo,'revision':info.sha,'component':subfolder})
        component(REPO,'text_encoder')
        info = api.model_info(REPO,files_metadata=True)
        raw = Path(hf_hub_download(REPO,CHECKPOINT,revision=info.sha,local_dir=tmp/'checkpoint'))
        if raw.stat().st_size>7*1024**3:
            raise RuntimeError('Refuse a checkpoint larger than the selected original 2B model')
        receipt['original_checkpoint_sha256'] = _digest(raw)
        with safe_open(raw,framework='pt',device='cpu') as sf:
            metadata=sf.metadata() or {}
        if 'config' in metadata:
            _json(dest/'original_checkpoint_config.json',json.loads(metadata['config']))
        transformer = LTXVideoTransformer3DModel.from_single_file(str(raw),
            config=VAE_REPO,subfolder='transformer',torch_dtype=torch.float16)
        if sum(p.numel() for p in transformer.parameters())>3_000_000_000:
            raise RuntimeError('Unexpected transformer size; this worker is explicitly limited to 2B')
        transformer.save_pretrained(dest/'transformer',safe_serialization=True)
        receipt['transformer_parameters']=sum(p.numel() for p in transformer.parameters())
        del transformer
        gc.collect()
        raw.unlink()
        component(VAE_REPO,'vae')
        tokenizer_files=[f for f in api.list_repo_files(REPO,revision=info.sha) if f.startswith('tokenizer/')]
        for name in tokenizer_files:
            raw=Path(hf_hub_download(REPO,name,revision=info.sha,local_dir=tmp/'tokenizer'))
            target=dest/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(raw,target)
        raw=Path(hf_hub_download(REPO,'LTX-Video-Open-Weights-License-0.X.txt',revision=info.sha,local_dir=tmp/'license'))
        shutil.copy2(raw,dest/'LTX-Video-Open-Weights-License-0.X.txt')
        receipt['sources'].append({'repo':REPO,'revision':info.sha,'component':CHECKPOINT})
    receipt['staged_bytes']=sum(p.stat().st_size for p in dest.rglob('*') if p.is_file())
    if receipt['staged_bytes']>18*1024**3:
        raise RuntimeError('Persistent model output would exceed the production cache budget')
    _json(dest/'stage_receipt.json',receipt)
    return receipt


def encode_directions(source: Path, model_dir: Path, output: Path) -> dict:
    """One CPU T5 load, all private scene directions, no GPU time consumed."""
    from studio.v823_admission import require_authoritative_execution
    require_authoritative_execution(RuntimeError)
    import torch
    from transformers import T5EncoderModel,T5Tokenizer
    from safetensors import safe_open, SafetensorError
    from safetensors.torch import save_file
    torch.set_num_threads(min(8,torch.get_num_threads()))
    tokenizer=T5Tokenizer.from_pretrained(model_dir/'tokenizer',local_files_only=True)
    encoder=T5EncoderModel.from_pretrained(model_dir/'text_encoder',torch_dtype=torch.float32,
                                         low_cpu_mem_usage=True,local_files_only=True).eval()
    output.mkdir(parents=True,exist_ok=True)
    model_proof = model_dir / 'stage_receipt.json'
    stage_hash = _digest(model_proof) if model_proof.is_file() else None
    count=0
    for story in range(13,19):
        path=source/'production_queue'/str(story)/'motion_direction.json'
        directions=json.loads(path.read_text())
        for scene,item in directions['scenes'].items():
            target=output/f'{story}_{int(scene):02d}.safetensors'
            prompt_hash = hashlib.sha256(item['prompt'].encode()).hexdigest()
            if target.is_file():
                try:
                    with safe_open(str(target), framework='pt', device='cpu') as cached:
                        valid = (stage_hash is not None and (cached.metadata() or {}).get('stage_sha256') == stage_hash
                                 and (cached.metadata() or {}).get('source_sha256') == prompt_hash
                                 and set(cached.keys()) == {'prompt_embeds', 'prompt_attention_mask'}
                                 and cached.get_slice('prompt_embeds').get_shape() == [1, 256, encoder.config.d_model]
                                 and cached.get_slice('prompt_attention_mask').get_shape() == [1, 256]
                                 and torch.isfinite(cached.get_tensor('prompt_embeds')).all())
                    if valid:
                        count += 1
                        continue
                except (SafetensorError, OSError):
                    pass  # Rebuild this derived cache from the original direction.
            values=tokenizer(item['prompt'],padding='max_length',max_length=256,truncation=True,return_tensors='pt')
            with torch.inference_mode():
                embeddings=encoder(input_ids=values.input_ids,attention_mask=values.attention_mask).last_hidden_state
            if not torch.isfinite(embeddings).all():
                raise RuntimeError('Non-finite CPU text embeddings')
            with tempfile.TemporaryDirectory(dir=output) as staging:
                staged = Path(staging) / target.name
                save_file({'prompt_embeds':embeddings.contiguous(),
                           'prompt_attention_mask':values.attention_mask.contiguous()},str(staged),
                          metadata={'source_sha256':prompt_hash, 'stage_sha256':stage_hash or 'unverified'})
                staged.replace(target)
            count+=1
            _json(output/'embedding_status.json',{'scenes':count,'gpu_used':False})
    del encoder
    gc.collect()
    return {'scenes':count,'gpu_used':False}


def load_pipeline(model_dir: Path,*,memory_mode='cpu_offload',vae_tile=512, multi_keyframe=False):
    from studio.v823_admission import require_authoritative_execution
    require_authoritative_execution(RuntimeError)
    import torch
    from diffusers import LTXImageToVideoPipeline,LTXVideoTransformer3DModel,AutoencoderKLLTXVideo,FlowMatchEulerDiscreteScheduler
    if not torch.cuda.is_available():
        raise RuntimeError('A real CUDA device is required for character video generation')
    # FP32 avoids BF16-only kernels and FP16 overflows on the actual T4.
    transformer=LTXVideoTransformer3DModel.from_pretrained(model_dir/'transformer',
                    torch_dtype=torch.float32,local_files_only=True)
    vae=AutoencoderKLLTXVideo.from_pretrained(model_dir/'vae',torch_dtype=torch.float32,local_files_only=True)
    scheduler=distilled_scheduler(FlowMatchEulerDiscreteScheduler)(num_train_timesteps=1000,shift=1.0,
                    use_dynamic_shifting=False,stochastic_sampling=True)
    pipeline_class = LTXImageToVideoPipeline
    if multi_keyframe:
        from diffusers import LTXConditionPipeline
        pipeline_class = LTXConditionPipeline
    pipe=pipeline_class(transformer=transformer,vae=vae,scheduler=scheduler,
                                text_encoder=None,tokenizer=None)
    if vae_tile not in {256,512}:raise ValueError('Unreviewed VAE tile geometry')
    pipe.vae.enable_tiling(tile_sample_min_height=vae_tile,tile_sample_min_width=vae_tile,
                          tile_sample_stride_height=vae_tile-64,tile_sample_stride_width=vae_tile-64)
    pipe._tw_vae_tile=vae_tile
    meminfo=Path('/proc/meminfo').read_text()
    pipe._tw_host_ram_gib=round(int(meminfo.split('MemTotal:')[1].split()[0])/1024**2,3)
    if memory_mode not in {'resident','cpu_offload'}:raise ValueError('Unknown bounded motion memory policy')
    free,_=torch.cuda.mem_get_info()
    if memory_mode=='resident' and free>=13.25*1024**3:
        pipe.to('cuda:0');pipe._tw_memory_mode='resident'
    else:
        pipe.enable_model_cpu_offload();pipe._tw_memory_mode='cpu_offload'
    gc.collect()
    # Release large temporary FP16-to-FP32 conversion arenas before another
    # independent worker loads its model in the same host RAM budget.
    import ctypes
    try:ctypes.CDLL(None).malloc_trim(0)
    except AttributeError:pass
    return pipe


def keyframe_inputs(image, end_image, width, height, frames):
    from PIL import Image, ImageOps
    def native(path):
        with Image.open(path) as source:
            return ImageOps.fit(source.convert('RGB'), (width, height), method=Image.Resampling.LANCZOS)
    first = native(image)
    if end_image is None:
        return {'image': first}
    from diffusers.pipelines.ltx.pipeline_ltx_condition import LTXVideoCondition
    return {'conditions': [LTXVideoCondition(image=first, frame_index=0),
                           LTXVideoCondition(image=native(end_image), frame_index=frames - 1)]}


def render_clip(pipe, embeddings: Path, image: Path, dest: Path, *, seed: int,
                width=512,height=896,frames=121,fps=24,end_image: Path | None = None) -> dict:
    from studio.v823_admission import require_authoritative_execution
    require_authoritative_execution(RuntimeError)
    import torch
    import numpy as np
    from safetensors.torch import load_file
    from diffusers.utils import export_to_video
    if dest.exists() or width%32 or height%32 or (frames-1)%8 or not 49<=frames<=257:
        raise ValueError('Existing destination or invalid bounded LTX dimensions')
    values=load_file(str(embeddings))
    # The precomputed CPU embeddings bypass the text encoder. Diffusers keeps
    # their original device, while model offload moves the transformer to T4.
    values={name:tensor.to('cuda:0') for name,tensor in values.items()}
    start=time.monotonic()
    call_args=dict(**keyframe_inputs(image, end_image, width, height, frames), prompt_embeds=values['prompt_embeds'],
                prompt_attention_mask=values['prompt_attention_mask'],width=width,height=height,
                num_frames=frames,frame_rate=fps,guidance_scale=1.0,
                num_inference_steps=len(SIGMAS),
                decode_timestep=.05,decode_noise_scale=.025,
                generator=torch.Generator(device='cuda:0').manual_seed(seed))
    fallback=False;result=None
    try:result=pipe(**call_args).frames[0]
    except torch.cuda.OutOfMemoryError:
        if getattr(pipe,'_tw_memory_mode',None)!='resident':raise
        fallback=True
    if fallback:
        # A measured full-residency trial may return to the already proven
        # offload path; never reduce frame count, size or source fidelity.
        pipe.to('cpu');gc.collect();torch.cuda.empty_cache();pipe.enable_model_cpu_offload()
        pipe._tw_memory_mode='cpu_offload'
        call_args['generator']=torch.Generator(device='cuda:0').manual_seed(seed)
        result=pipe(**call_args).frames[0]
    if len(result)!=frames:
        raise RuntimeError('Neural model returned the wrong number of actual frames')
    samples=[np.asarray(result[i],dtype=np.float32)/255 for i in [0,len(result)//2,len(result)-1]]
    if any(not np.isfinite(a).all() or a.std()<.01 for a in samples):
        raise RuntimeError('Neural model returned blank or non-finite video')
    from studio.media_output import staged_media
    with staged_media(dest, receipt=True) as staged:
        export_to_video(result,str(staged),fps=fps,macro_block_size=1,quality=8)
        receipt={'model':REPO,'checkpoint':CHECKPOINT,'actual_neural_frames':frames,
                 'source_image_sha256':_digest(image), 'end_image_sha256':_digest(end_image) if end_image else None,
                 'embeddings_sha256':_digest(embeddings), 'fps':fps,
                 'seconds':frames/fps,'width':width,'height':height,'seed':seed,
                 'gpu':torch.cuda.get_device_name(0),'gpu_memory_pooled':False,
                 'compute_dtype':'float32','elapsed_s':round(time.monotonic()-start,2),
                 'memory_mode':getattr(pipe,'_tw_memory_mode','cpu_offload'),'resident_trial_fell_back':fallback,
                 'vae_tile_pixels':getattr(pipe,'_tw_vae_tile',512),'host_ram_gib':getattr(pipe,'_tw_host_ram_gib',None),
                 'inference_sigmas':SIGMAS,
                 'gpu_peak_allocated_gib':round(torch.cuda.max_memory_allocated()/1024**3,3),
                 'sha256':_digest(staged),
                 'character_motion_review':'pending','artistic_review':'pending','published':False}
        _json(staged.with_suffix('.receipt.json'),receipt)
        import_take(staged, staged.with_suffix('.receipt.json'), image, frames / fps - 1e-5, end_reference=end_image)
    return receipt
