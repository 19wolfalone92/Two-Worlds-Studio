import concurrent.futures, copy, hashlib, json, os, tempfile, unittest
from pathlib import Path
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
from PIL import Image
from studio.v818_engine import *
from studio.v818_storage import pack, restore
from studio.v818_research import ResearchLedger


def config(**changes):
    v=dict(MODEL_ID=WAN,MODEL_DIGEST='a'*64,BACKEND_ID=COMFY,BACKEND_VERSION=COMFY_SHA,PROMPT='A natural walking fox in a forest',NEGATIVE_PROMPT='',SEED=42,WIDTH=576,HEIGHT=1024,FRAME_COUNT=49,FPS=24,SAMPLER='uni_pc',SCHEDULER='simple',STEPS=20,GUIDANCE=5.0,PRECISION='FP16',ATTENTION_BACKEND='SDPA_MATH',OFFLOAD_CONFIG={'mode':'cpu','vae_cpu':True},RESOURCE_BUDGET={'max_ram_bytes':12*GIB,'max_vram_bytes':15*GIB,'min_free_disk_bytes':20*GIB,'max_seconds':1200})
    v.update(changes);return v


class Case(unittest.TestCase):
    def setUp(self):self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
    def tearDown(self):self.tmp.cleanup()
    def engine(self,**changes):return Engine(Config.parse(config(**changes)),self.root)
    def file(self,name='test.bin',data=b'abc'):
        p=self.root/name;p.write_bytes(data);return p


class ConfigTests(Case):
    def test_roundtrip(self):
        c=Config.parse(config());self.assertEqual(c.sha,digest(config()));self.assertEqual(Config.parse(c.as_dict()),c)
    def test_frozen(self):
        c=Config.parse(config());d=c.as_dict();d['OFFLOAD_CONFIG']['mode']='none';self.assertEqual(c['OFFLOAD_CONFIG']['mode'],'cpu')
    def test_unknown_field(self):
        with self.assertRaises(GuardError):Config.parse(config(UNKNOWN=True))
    def test_missing_field(self):
        d=config();del d['MODEL_DIGEST'];self.assertRaises(GuardError,Config.parse,d)
    def test_bad_digest(self):self.assertRaises(GuardError,Config.parse,config(MODEL_DIGEST='no'))
    def test_unknown_model(self):self.assertRaises(GuardError,Config.parse,config(MODEL_ID='Wan14B'))
    def test_bool_seed(self):self.assertRaises(GuardError,Config.parse,config(SEED=True))
    def test_geometry(self):self.assertRaises(GuardError,Config.parse,config(WIDTH=560))
    def test_frame_clock(self):self.assertRaises(GuardError,Config.parse,config(FRAME_COUNT=48))
    def test_bad_guidance(self):
        for v in (float('nan'),float('inf'),10**1000,True):
            with self.subTest(v=str(v)[:20]):self.assertRaises(GuardError,Config.parse,config(GUIDANCE=v))
    def test_bad_budget(self):self.assertRaises(GuardError,Config.parse,config(RESOURCE_BUDGET={}))
    def test_fixed_comfy(self):
        for key,val in [('FPS',25),('GUIDANCE',4.0),('SAMPLER','euler'),('SCHEDULER','normal')]:
            with self.subTest(key=key):self.assertRaises(Unsupported,self.engine,**{key:val})
    def test_wrong_version(self):self.assertRaises(GuardError,self.engine,BACKEND_VERSION='main')
    def test_sglang_wan_registered_source_only(self):
        e=self.engine(BACKEND_ID=SGL,BACKEND_VERSION=SG_SHA);self.assertEqual(e.validate_config()['status'],'NATIVE_MODEL_REGISTERED_SOURCE_ONLY');self.assertFalse(e.get_capabilities()['GPU_QUALIFIED'])
    def test_sglang_flux(self):
        c=config(MODEL_ID=FLUX,BACKEND_ID=SGL,BACKEND_VERSION=SG_SHA,FRAME_COUNT=1,FPS=None,GUIDANCE=1)
        self.assertEqual(Engine(Config.parse(c),self.root).validate_config()['status'],'NATIVE_MODEL_REGISTERED_SOURCE_ONLY');c['GUIDANCE']=5
        self.assertRaises(Unsupported,Engine,Config.parse(c),self.root)
    def test_diffusers_schema_only(self):
        e=self.engine(BACKEND_ID=DIFF,BACKEND_VERSION='0.37.0');self.assertEqual(e.validate_config()['status'],'DIFFUSERS_SCHEMA_ONLY')
    def test_operation_capability_count(self):
        self.assertEqual(set(self.engine().get_capabilities()['operations']),set(OPERATIONS))


class EngineTests(Case):
    def test_live_dispatch_blocked_every_adapter(self):
        for b,v in [(COMFY,COMFY_SHA),(SGL,SG_SHA),(DIFF,'0.37.0')]:
            e=self.engine(BACKEND_ID=b,BACKEND_VERSION=v)
            for call in (e.load_model,e.generate_image,e.generate_video):self.assertRaises(AdmissionBlocked,call)
    def test_cancel_blocks_operations(self):
        e=self.engine();e.cancel();self.assertEqual(e.get_progress()['state'],'CANCELLED');self.assertRaises(AdmissionBlocked,e.generate_video)
    def test_release(self):
        e=self.engine();e.release_resources();self.assertRaises(AdmissionBlocked,e.preflight)
    def test_no_inference_claim(self):self.assertFalse(self.engine().collect_metrics()['inference_performed'])
    def test_input_valid(self):
        p=self.root/'safe.png';Image.new('RGB',(32,32),(2,3,4)).save(p);r=self.engine().prepare_input(p.name,file_sha(p));self.assertEqual(r['width'],32)
    def test_input_wrong_digest(self):
        p=self.file();self.assertRaises(GuardError,self.engine().prepare_input,p.name,'0'*64)
    def test_input_path_traversal(self):self.assertRaises(GuardError,self.engine().prepare_input,'../test.bin','0'*64)
    def test_input_symlink(self):
        p=self.file();(self.root/'link').symlink_to(p);self.assertRaises(GuardError,self.engine().prepare_input,'link',file_sha(p))
    def test_artifact_not_generation(self):
        p=self.file();r=self.engine().save_artifact(p.name,file_sha(p));self.assertEqual(r['provenance'],'EXISTING_FILE_NOT_GENERATION')
    def test_manifest(self):
        p=self.file();m={'model_id':WAN,'files':[{'path':p.name,'bytes':3,'sha256':file_sha(p)}]};e=self.engine(MODEL_DIGEST=digest(m));self.assertFalse(e.verify_model(m)['actual_runtime_loaded']);p.write_bytes(b'bad');self.assertRaises(GuardError,e.verify_model,m)
    def test_manifest_wrong_model(self):
        p=self.file();m={'model_id':FLUX,'files':[{'path':p.name,'bytes':3,'sha256':file_sha(p)}]};self.assertRaises(GuardError,self.engine(MODEL_DIGEST=digest(m)).verify_model,m)
    def test_duplicate_manifest_path(self):
        p=self.file();f={'path':p.name,'bytes':3,'sha256':file_sha(p)};m={'model_id':WAN,'files':[f,f]};self.assertRaises(GuardError,verify_model_manifest,self.root,m,digest(m))
    def test_checkpoint_roundtrip(self):
        e=self.engine();p=self.root/'checkpoint';h=e.checkpoint(p);r=Engine.resume(e.c,self.root,p,h);self.assertEqual(r.state,'PREPARED');self.assertIsNone(r.model);self.assertIsNone(r.input)
    def test_checkpoint_tamper(self):
        e=self.engine();p=self.root/'checkpoint';h=e.checkpoint(p);p.write_bytes(b'{}');self.assertRaises(GuardError,Engine.resume,e.c,self.root,p,h)
    def test_checkpoint_config_mismatch(self):
        e=self.engine();p=self.root/'checkpoint';h=e.checkpoint(p);self.assertRaises(GuardError,Engine.resume,Config.parse(config(SEED=43)),self.root,p,h)
    def test_checkpoint_no_overwrite(self):
        e=self.engine();p=self.root/'checkpoint';h=e.checkpoint(p);self.assertRaises(FileExistsError,e.checkpoint,p);self.assertEqual(h,file_sha(p))
    def test_checkpoint_outside_root(self):self.assertRaises(GuardError,self.engine().checkpoint,self.root.parent/'forbidden-v818')
    def test_cancelled_checkpoint_blocked(self):
        e=self.engine();e.cancel();self.assertRaises(AdmissionBlocked,e.checkpoint,self.root/'checkpoint')
    def test_actual_cpu_preflight(self):
        r=self.engine().preflight();self.assertEqual(r['cpu_sdpa']['FP32'],'PASS');self.assertFalse(r['dispatch_allowed']);self.assertFalse(r['generated'])


class StorageTests(Case):
    def setup_pack(self,raw=None):
        raw=raw or os.urandom(5000);src=self.file(data=raw);chunks=self.root/'chunks';chunks.mkdir(mode=0o700);r=pack(src,chunks,chunk_size=1024);return src,chunks,r
    def test_roundtrip(self):
        src,chunks,r=self.setup_pack();out=self.root/'restored';x=restore(chunks,r['manifest'],r['manifest_sha256'],out);self.assertTrue(x['exact_bytes_match']);self.assertEqual(src.read_bytes(),out.read_bytes())
    def test_resume_reuses_chunks(self):
        src,chunks,r=self.setup_pack();again=pack(src,chunks,chunk_size=1024);self.assertEqual(again['reused_chunks'],len(r['manifest']['chunks']));self.assertEqual(again['manifest_sha256'],r['manifest_sha256'])
    def test_corruption(self):
        src,chunks,r=self.setup_pack();(chunks/r['manifest']['chunks'][0]['file']).write_bytes(b'corrupt');out=self.root/'restored';self.assertRaises(GuardError,restore,chunks,r['manifest'],r['manifest_sha256'],out);self.assertFalse(out.exists())
    def test_manifest_tamper(self):
        src,chunks,r=self.setup_pack();r['manifest']['source_bytes']+=1;self.assertRaises(GuardError,restore,chunks,r['manifest'],r['manifest_sha256'],self.root/'out')
    def test_chunk_path_traversal(self):
        src,chunks,r=self.setup_pack();m=r['manifest'];m['chunks'][0]['file']='../test.bin';self.assertRaises(GuardError,restore,chunks,m,digest(m),self.root/'out')
    def test_destination_exists(self):
        src,chunks,r=self.setup_pack();self.assertRaises(GuardError,restore,chunks,r['manifest'],r['manifest_sha256'],src)
    def test_budget(self):
        src,chunks,r=self.setup_pack();self.assertRaises(GuardError,pack,src,chunks,max_total=4)
    def test_stored_budget(self):
        src,chunks,r=self.setup_pack();self.assertRaises(GuardError,pack,src,chunks,chunk_size=1024,max_total=5000)
        self.assertRaises(GuardError,restore,chunks,r['manifest'],r['manifest_sha256'],self.root/'out',max_total=5000)
    def test_raw_codec(self):
        src,chunks,r=self.setup_pack();p=pack(src,chunks,chunk_size=1024,codec='raw');o=self.root/'raw';restore(chunks,p['manifest'],p['manifest_sha256'],o);self.assertEqual(file_sha(o),file_sha(src))
    def test_dedup(self):
        src,chunks,r=self.setup_pack(b'a'*4096);self.assertEqual(len(list(chunks.glob('*.chunk'))),1);self.assertEqual(r['reused_chunks'],3)


class ResearchTests(Case):
    def setUp(self):
        super().setUp();self.key=Ed25519PrivateKey.generate();self.pub=self.key.public_key().public_bytes(Encoding.Raw,PublicFormat.Raw);self.ledger=self.make()
    def make(self,**kw):
        a={'baseline':Config.parse(config()),'input_sha':'b'*64,'evaluator_sha':'c'*64,'reviewer_public_key':self.pub,'reviewer_id':'reviewer','budget_seconds':1000};a.update(kw);return ResearchLedger(self.root/'research.sqlite',**a)
    def register(self,steps=21,budget=100):return self.ledger.register(Config.parse(config(STEPS=steps)),'researcher',budget)
    def attach(self):
        i=self.register()['id'];self.ledger.attach_external_evidence(i,'d'*64,'e'*64);return i
    def test_register(self):self.assertFalse(self.register()['dispatch_allowed'])
    def test_duplicate(self):self.register();self.assertRaises(GuardError,self.register)
    def test_frozen_input(self):self.assertRaises(GuardError,self.make,input_sha='f'*64)
    def test_frozen_evaluator(self):self.assertRaises(GuardError,self.make,evaluator_sha='f'*64)
    def test_frozen_budget(self):self.assertRaises(GuardError,self.make,budget_seconds=2000)
    def test_immutable_prompt(self):self.assertRaises(GuardError,self.ledger.register,Config.parse(config(PROMPT='Different prompt')),'researcher',100)
    def test_immutable_seed(self):self.assertRaises(GuardError,self.ledger.register,Config.parse(config(SEED=43)),'researcher',100)
    def test_budget(self):self.register(budget=900);self.assertRaises(GuardError,self.register,22,101)
    def test_reviewer_separation(self):self.assertRaises(GuardError,self.ledger.register,Config.parse(config(STEPS=21)),'reviewer',100)
    def test_review_signature(self):
        i=self.attach();p=self.ledger.review_payload(i,'ACCEPT_CANDIDATE');r=self.ledger.review(i,p,self.key.sign(canonical(p)));self.assertFalse(r['production_approved']);self.assertFalse(r['execution_verified'])
    def test_review_tampering(self):
        i=self.attach();p=self.ledger.review_payload(i,'ACCEPT_CANDIDATE');sig=self.key.sign(canonical(p));p['artifact_sha256']='f'*64;self.assertRaises(GuardError,self.ledger.review,i,p,sig)
    def test_wrong_signer(self):
        i=self.attach();p=self.ledger.review_payload(i,'ACCEPT_CANDIDATE');self.assertRaises(GuardError,self.ledger.review,i,p,Ed25519PrivateKey.generate().sign(canonical(p)))
    def test_review_replay(self):
        i=self.attach();p=self.ledger.review_payload(i,'ACCEPT_CANDIDATE');sig=self.key.sign(canonical(p));self.ledger.review(i,p,sig);self.assertRaises(GuardError,self.ledger.review,i,p,sig)
    def test_no_untrusted_execution_claim(self):
        i=self.register()['id'];self.assertRaises(GuardError,self.ledger.attach_external_evidence,i,'d'*64,'e'*64,execution_verified=True)
    def test_evidence_no_overwrite(self):
        i=self.attach();self.assertRaises(GuardError,self.ledger.attach_external_evidence,i,'f'*64,'e'*64)
    def test_concurrent_duplicate(self):
        def attempt(_):
            try:self.register();return True
            except GuardError:return False
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:self.assertEqual(sum(ex.map(attempt,range(8))),1)
    def test_concurrent_budget(self):
        def attempt(step):
            try:self.register(steps=step,budget=600);return True
            except GuardError:return False
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:self.assertEqual(sum(ex.map(attempt,[21,22])),1)

if __name__=='__main__':unittest.main()
