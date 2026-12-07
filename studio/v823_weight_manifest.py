"""Read-only inspection of exact historical Wan and official FLUX component pins.

No network, no download, no model load, no execution permit. Actual bytes
must match both independently pinned size and SHA-256 before any claim.
"""
from dataclasses import dataclass
from pathlib import Path
import hashlib,json,os,re,stat
from .v818_engine import GuardError, valid_sha
from .v822_tensor_stream import verify_weight_file, _unique_pairs

@dataclass(frozen=True)
class WeightPin:
    repo: str
    revision: str
    path: str
    size: int
    sha256: str
    def __post_init__(self):
        if not re.fullmatch(r'[A-Za-z0-9._-]+/[A-Za-z0-9._-]+', self.repo) or not re.fullmatch(r'[0-9a-f]{40}',self.revision):
            raise GuardError('MODEL_PIN_REPO_REVISION')
        _relative(self.path)
        if type(self.size) is not int or self.size <= 0 or not valid_sha(self.sha256):
            raise GuardError('MODEL_PIN_DIGEST_SIZE')


def _relative(path):
    if not isinstance(path,str) or not path or '\\' in path or '\0' in path or any(x in ('','.','..') for x in path.split('/')):
        raise GuardError('UNSAFE_MODEL_PATH')
    return path


def _path(root, name):
    p=Path(root).absolute()
    if p.is_symlink() or not p.is_dir():raise GuardError('MODEL_ROOT')
    for component in _relative(name).split('/'):
        p=p/component
        if p.is_symlink():raise GuardError('MODEL_SYMLINK')
    return p


WAN_REPO='Comfy-Org/Wan_2.2_ComfyUI_Repackaged'
WAN_REV='5df3a4a3ed0628002308022198249dbbbd045d09'
WAN_VAE=WeightPin(WAN_REPO,WAN_REV,'split_files/vae/wan2.2_vae.safetensors',1409400960,'e40321bd36b9709991dae2530eb4ac303dd168276980d3e9bc4b6e2b75fed156')
WAN=(WAN_VAE,WeightPin(WAN_REPO,WAN_REV,'split_files/diffusion_models/wan2.2_ti2v_5B_fp16.safetensors',9999658848,'456f901338bd9eadbded3828b819109a9b68e8a525ca5cf8d0049a69fcfeca1e'),WeightPin('Comfy-Org/Wan_2.1_ComfyUI_repackaged','d6258323e18f14c60d37899da97ca555f3118259','split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors',6735906897,'c3355d30191f1f066b26d93fba017ae9809dce6c627dda5f6a66eaa651204f68'))
FLUX_REPO='black-forest-labs/FLUX.2-klein-4B'
FLUX_REV='e7b7dc27f91deacad38e78976d1f2b499d76a294'
FLUX=tuple(WeightPin(FLUX_REPO,FLUX_REV,path,size,sha) for path,size,sha in (
 ('transformer/diffusion_pytorch_model.safetensors',7751109744,'9f29f9edcfdae452a653ffb51a534ca4decd389952c225724ff3b94042612a6e'),
 ('text_encoder/model-00001-of-00002.safetensors',4967215360,'8c0506e7f4936fa7e26183a4fd8da4e2bdbc5990ba64ae441f965d51228f36ea'),
 ('text_encoder/model-00002-of-00002.safetensors',3077766632,'82f2bd839378541b0557bfabaf37c7d3d637071fdcb73302dedd7cf61162ce07'),
 ('vae/diffusion_pytorch_model.safetensors',168120878,'ca70d2202afe6415bdbcb8793ba8cd99fd159cfe6192381504d6c4d3036e0f04')))


def inspect_pin(root,pin:WeightPin,*,guard=None):
    path=_path(root,pin.path)
    if not path.exists():return {'status':'MISSING','expected_bytes':pin.size,'expected_sha256':pin.sha256,'inference_performed':False}
    s=path.stat(follow_symlinks=False)
    if not stat.S_ISREG(s.st_mode) or s.st_size!=pin.size:raise GuardError('WEIGHT_SIZE_OR_TYPE')
    return verify_weight_file(path,pin.sha256,guard=guard)


def verify_shard_index(root,index_name,index_sha,pins,*,guard=None):
    """Strictly compare every tensor name to an independently pinned index.

    Index and shards must already exist in a private immutable directory.
    Only flat shard names in the index directory are accepted. No download.
    """
    if not valid_sha(index_sha):raise GuardError('INDEX_DIGEST')
    root=Path(root);idx=_path(root,index_name)
    if not idx.is_file() or idx.stat().st_size>4*1024**2:raise GuardError('INDEX_SIZE')
    fd=os.open(idx,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
    with os.fdopen(fd,'rb') as f:
        before=os.fstat(f.fileno());raw=f.read(4*1024**2+1);after=os.fstat(f.fileno())
    ident=lambda s:(s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns)
    if len(raw)>4*1024**2 or ident(before)!=ident(after) or ident(after)!=ident(idx.stat(follow_symlinks=False)) or hashlib.sha256(raw).hexdigest()!=index_sha:raise GuardError('INDEX_DIGEST')
    try:doc=json.loads(raw,object_pairs_hook=_unique_pairs)
    except (ValueError,UnicodeError,RecursionError) as e:raise GuardError('INDEX_JSON') from e
    mapping=doc.get('weight_map') if type(doc) is dict else None
    if type(mapping) is not dict or not mapping:raise GuardError('INDEX_MAP')
    relparent=Path(index_name).parent
    expected={}
    for name,file in mapping.items():
        if not name or not isinstance(file,str) or '/' in _relative(file) or not file.endswith('.safetensors'):raise GuardError('INDEX_PATH')
        expected.setdefault(str(relparent/file),set()).add(name)
    pins=list(pins);by_path={p.path:p for p in pins}
    if len(by_path)!=len(pins) or set(expected)!=set(by_path) or len({(p.repo,p.revision) for p in pins})!=1:raise GuardError('INDEX_SHARD_SET')
    count=0;total=0;reports={}
    for file,names in sorted(expected.items()):
        r=inspect_pin(root,by_path[file],guard=guard)
        if r['status']!='CHECKPOINT_BYTES_VERIFIED' or set(r['tensors'])!=names:raise GuardError('INDEX_TENSOR_MAP_MISMATCH')
        count+=len(names);total+=sum(t['bytes'] for t in r['tensors'].values());reports[file]=r
    meta=doc.get('metadata',{})
    if type(meta) is not dict or ('total_size' in meta and (type(meta['total_size']) is not int or meta['total_size']!=total)):raise GuardError('INDEX_TOTAL_SIZE')
    return {'status':'SHARD_BYTES_AND_INDEX_VERIFIED','tensor_count':count,'payload_bytes':total,'files':reports,'inference_performed':False}
