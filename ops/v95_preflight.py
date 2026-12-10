"""Read-only source/provenance and resource snapshot. No model bytes or inference."""
import argparse, ast, hashlib, importlib.metadata as md, json, os, platform, shutil, subprocess, sys, sysconfig, zipfile
from datetime import datetime,timezone
from pathlib import Path
from studio.v818_engine import resources
from studio.v823_weight_manifest import WAN,FLUX
G=1024**3

def sha(b):return hashlib.sha256(b).hexdigest()
def readhash(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def evidence(root,out):
 root=Path(root);out=Path(out);out.mkdir(exist_ok=True,parents=True)
 base=root/'v835_inputs'; old=root/'Two_Worlds_Studio_V835_Evidence.zip';z=zipfile.ZipFile(old);m=json.loads(z.read('manifest.json'))
 assert readhash(old)=='09deb9f273a9a9cf9357a7af3c7e17351df7ca7a63aea5941f9753ba013786d8'
 assert z.testzip() is None and all(len(z.read(k))==v['bytes'] and sha(z.read(k))==v['sha256'] for k,v in m.items()); frozen=z.read('frozen_contract.json');f=json.loads(frozen)
 assert len(m)==23
 out.joinpath('frozen_contract_original.json').write_bytes(frozen)
 # Selected original source files only: re-check static contract and immutable source blobs.
 archive=base/'ComfyUI-66c6fd4c0416e0db7b2d86df626ee7fb5b6b0d68.zip';cz=zipfile.ZipFile(archive);prefix='ComfyUI-66c6fd4c0416e0db7b2d86df626ee7fb5b6b0d68/'
 mz=zipfile.ZipFile(base/'Two_Worlds_Studio_V828_Evidence.zip');cm={x['path']:x for x in json.loads(mz.read('comfy_physical_manifest.json'))}
 paths=set(f['source_blobs'])|{'LICENSE','comfy/model_detection.py','comfy/supported_models.py','comfy/text_encoders/wan.py','comfy/text_encoders/umt5_config_xxl.json','comfy/latent_formats.py','comfy/utils.py','comfy/quant_ops.py','comfy/text_encoders/spiece_tokenizer.py'}
 source={}
 for name in sorted(paths):
  b=cz.read(prefix+name);h=sha(b);blob=hashlib.sha1(f'blob {len(b)}\0'.encode()+b).hexdigest();row=cm[name]
  assert (len(b),h,blob)==(row['size'],row['sha256'],row['sha1']),(name,'SOURCE_BYTES')
  if name in f['source_blobs']:assert blob==f['source_blobs'][name],(name,'FROZEN_BLOB')
  if name.endswith('.py'):ast.parse(b.decode())
  source[name]={'bytes':len(b),'sha256':h,'git_blob_sha1':blob,'frozen_blob_match':name in f['source_blobs'],'ast_parse':'PASS' if name.endswith('.py') else None}
 lic=cz.read(prefix+'LICENSE');out.joinpath('COMFYUI_LICENSE_ORIGINAL.txt').write_bytes(lic)
 checks={'comfy/supported_models.py':['class WAN22_T2V','"out_dim": 48','latent_formats.Wan22'], 'comfy/sd.py':['elif wan22_layout:  # Wan 2.2 VAE','self.latent_channels = 48','self.upscale_index_formula = (4, 16, 16)'], 'comfy/model_detection.py':['head.modulation','head.head.weight','patch_embedding.weight'], 'comfy/text_encoders/wan.py':['class UMT5XXlModel','class UMT5XXlTokenizer','embedding_size=4096','SPieceTokenizer','pad_token=0'], 'comfy/utils.py':['scaled_fp8_key','torch.float8_e4m3fn','.scale_weight'], 'comfy/quant_ops.py':['"float8_e4m3fn"']}
 anchors={}
 for name,terms in checks.items():
  lines=cz.read(prefix+name).decode().splitlines();anchors[name]={s:[i+1 for i,l in enumerate(lines) if s in l] for s in terms};assert all(anchors[name].values())
 config=json.loads(cz.read(prefix+'comfy/text_encoders/umt5_config_xxl.json'));assert config['d_model']==4096 and config['model_type']=='umt5' and config['vocab_size']==256384
 rr=resources(root);mountinfo=[s for s in Path('/proc/self/mountinfo').read_text().splitlines() if ' /sys/fs/cgroup ' in s or ' /dev/shm ' in s];
 versions={}
 for n in ('torch','torchvision','numpy','safetensors','diffusers','transformers','accelerate','tokenizers','onnxruntime','sglang','sentencepiece','huggingface_hub','opencv-python','pillow','filelock'):
  try:versions[n]=md.version(n)
  except md.PackageNotFoundError:versions[n]=None
 portable=root/'studio_wheelhouse_r2/input/cpython-3.12.16+20261208-x86_64-unknown-linux-gnu-install_only_stripped.tar.gz';delta=root/'studio_flux_delta_v86/input/STUDIO_V86_FLUX_CP312_EXACT_DELTA.zip'
 pins=[(portable,30506565,'540c6895268822c90e4e285ce22badfce6846c3b36cf8aef62be97cd081a6b0b'),(delta,13481999,'8ae34e3f5a9994897ee0918ca496a83a4b7d7d6e18fe2982a1a7056ad75ca434')]
 assets=[]
 for p,size,h in pins:
  actual=readhash(p);assert p.stat().st_size==size and actual==h;assets.append({'name':p.name,'bytes':size,'sha256':actual,'status':'SAME_HOME_ARCHIVE_MATCH'})
 prior_r= root/'studio_flux_delta_v86/STUDIO_FLUX_DELTA_RECEIVER_RECEIPT.json';assert readhash(prior_r)=='98a543a74bcfceff44985922ae835e99a512641e04ce2c234951559f54a31b20';pr=json.loads(prior_r.read_bytes());lock=pr['selected_lock']['text'].encode();assert sha(lock)==pr['selected_lock']['sha256'];out.joinpath('FLUX_34_LOCK_ORIGINAL.txt').write_bytes(lock)
 oldparts=[]
 for x in pr['prior_assets']['same_home_archive_parts']:
  p=Path(x['path']);oldparts.append({'name':p.name,'exists':p.exists(),'size_observed':p.stat().st_size if p.exists() else None,'prior_receipt_sha256':x['sha256'],'rehashed_this_run':False})
 ff=subprocess.run(['ffmpeg','-L'],capture_output=True,text=True,check=True);out.joinpath('ffmpeg_license.log').write_text(ff.stdout+ff.stderr)
 state={'utc':datetime.now(timezone.utc).isoformat(),'source_checkpoint':{'commit':'6055aeae23a7fef0e04755b3ea996d23873be22d','tree':'e8c83f888dad1e24eae1a0531674952ef84ca8b1','manifest_verified':len(m),'frozen_contract_sha256':sha(frozen),'frozen_source_blobs_match':len(f['source_blobs'])},'resources':rr,'cpu_max':Path('/sys/fs/cgroup/cpu.max').read_text().strip(),'mounts':mountinfo,'disk_working_min_bytes':20*G,'capture_min_bytes':6*G,'memory_min_bytes':12*G,'wan_memory_pass':rr['effective_available_ram_bytes']>=12*G,'local_disk_ge_26GiB_arithmetic_only':rr['free_disk_bytes']>=26*G,'separate_capture_reserved':False,'flux_ge_2GiB_before_staging_only':rr['free_disk_bytes']>=2*G,'authoritative_admission':False,'owner_read_only_not_machine_identity':True,'exact_provider_free_quota':None,'ui_historical':'~88.79 GB historical; not current API quota; 18 GiB not applicable','python':sys.version,'soabi':sysconfig.get_config_var('SOABI'),'platform':platform.platform(),'global_package_versions_metadata_only':versions,'historical_flux_exact_versions':pr['repeat_audit']['actual']['versions'],'archive_assets':assets,'base_wheel_parts':oldparts,'prior_venvs_present':{str(p):p.exists() for p in (root/'studio_flux_delta_v86/flux/venv/bin/python',root/'studio_wheelhouse_r2/received/studio-cpu/bin/python')},'current_exact_runtime_reopened':False,'license':{'comfy_source_license':'GPL v3 text; exact local bytes','comfy_license_sha256':sha(lic),'ffmpeg_build_license':'GPL v2 or later; ffmpeg -L evidence','pinned_wan_umt5_flux_model_license':'UNVERIFIED; pinned HF README/LICENSE retrieval inaccessible; no raw license bytes','redistribution':'NOT AUTHORIZED BY THIS CHECK'},'static_vendor_source':{'revision':'66c6fd4c0416e0db7b2d86df626ee7fb5b6b0d68','source_files':source,'anchors':anchors,'umt5_config':config,'wan_pins':[vars(p) for p in WAN],'flux_vae_pin':vars(FLUX[-1]),'scope':'static source mapping only; no model bytes read; no approved architecture match on actual full checkpoints'},'model_bytes_read':0,'model_runs':0,'gpu_ci_codex_used':False,'additional_cost_usd':0}
 out.joinpath('preflight.json').write_text(json.dumps(state,indent=2,allow_nan=False)+'\n');print(json.dumps({'source_files':len(source),'frozen_source_blobs':len(f['source_blobs']),'prior_venvs_present':state['prior_venvs_present'],'resources':rr,'wan_memory_pass':state['wan_memory_pass'],'exact_provider_free_quota':None}))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--out',required=True);a=p.parse_args();evidence(a.root,a.out)
