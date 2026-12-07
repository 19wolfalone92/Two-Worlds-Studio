"""Reproduce the cross-operation admission race on old/new research trees."""
import concurrent.futures,hashlib,json,pathlib,sys,tempfile,threading
from unittest.mock import patch
P=pathlib.Path
root=P(sys.argv[1]).resolve(); sys.path[:0]=[str(root),str(root/'tests')]
from test_v818 import config
from studio.v818_engine import Config,AdmissionBlocked,GIB
from studio.v821_engine_extensions import MediaEngine
from studio.v821_segments import assemble
with tempfile.TemporaryDirectory() as td:
 p=P(td);src=p/'src';dst=p/'dst';src.mkdir(mode=0o700);dst.mkdir(mode=0o700)
 raw=bytes(range(256))*12;f=src/'input.rgb';f.write_bytes(raw);f.chmod(0o600);h=hashlib.sha256(raw).hexdigest();rows=[{'file':f.name,'frames':4,'sha256':h,'start':0}]
 engine=MediaEngine(Config.parse(config(RESOURCE_BUDGET={'max_ram_bytes':2*GIB,'max_vram_bytes':0,'min_free_disk_bytes':8*1024**2,'max_seconds':20})),p)
 entered=threading.Event();proceed=threading.Event()
 def slow(*args,**kw):
  entered.set();assert proceed.wait(5);return assemble(*args,**kw)
 with patch('studio.v821_engine_extensions.assemble',side_effect=slow),concurrent.futures.ThreadPoolExecutor(1) as pool:
  fut=pool.submit(engine.assemble_existing,src,rows,dst/'out.rgb',width=16,height=16,frames=4,sha=h)
  try:
   assert entered.wait(5)
   current=engine.get_progress()
   try:
    r=engine.evaluate_existing(f,h,16,16,4);second='ADMITTED';assert r['frame_count']==4
   except AdmissionBlocked as e:second=str(e)
  finally:proceed.set()
  r=fut.result(timeout=5);assert r['sha256']==h
  report={'assembly_started':True,'registered_operation':current['local_operation'],'concurrent_evaluation':second,'assembly_result_sha256':r['sha256']}
  print(json.dumps(report,indent=2));assert (second=='ADMITTED')==(sys.argv[2]=='baseline')
