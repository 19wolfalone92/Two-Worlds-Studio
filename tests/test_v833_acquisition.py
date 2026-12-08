"""Actual file and loopback I/O; no neural model instantiated."""
import hashlib,json,os,struct,tempfile,threading,unittest
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch
from studio import model_acquisition as a
from studio.model_install import accept_model_return,install
from studio.v823_weight_manifest import WeightPin

H=lambda b:hashlib.sha256(b).hexdigest()
BUDGET=16*1024**2
class Acquisition(unittest.TestCase):
    def setUp(self):
        self.t=tempfile.TemporaryDirectory();self.addCleanup(self.t.cleanup)
        self.base=Path(self.t.name);self.root=self.base/'cache';self.root.mkdir(mode=0o700)
        self.src=self.base/'parts';self.src.mkdir(mode=0o700)
        head=json.dumps({'sample':{'dtype':'F32','shape':[1024],'data_offsets':[0,4096]}}).encode()
        head+=b' '*(-len(head)%8)
        self.raw=struct.pack('<Q',len(head))+head+struct.pack('<1024f',*range(1024))
        self.pin=WeightPin('fixture/repo','a'*40,'diagnostic.safetensors',len(self.raw),H(self.raw));self.key=(self.pin.repo,self.pin.revision,self.pin.path)
        self.patch=patch.object(a,'PINS',{self.key:self.pin});self.patch.start();self.addCleanup(self.patch.stop)
        self.vol=[]
        for i,b in enumerate((self.raw[:300],self.raw[300:])):
            name=f'part{i}';(self.src/name).write_bytes(b);self.vol.append({'name':name,'bytes':len(b),'sha256':H(b)})
    def accept(self,vol=None,**kw):
        return accept_model_return(self.root,*self.key,self.src,self.vol if vol is None else vol,
                accept_license=kw.pop('accept_license',True),cache_budget_bytes=kw.pop('cache_budget_bytes',BUDGET),disk_reserve_bytes=kw.pop('disk_reserve_bytes',0),**kw)
    def test_multivolume_original_full_digest_and_tensor_validation(self):
        r=self.accept();self.assertEqual(r['tensor_count'],1);self.assertEqual(r['new_payload_bytes'],len(self.raw));self.assertFalse(r['dispatch_allowed']);self.assertFalse(r['inference_performed']);self.assertEqual((self.root/self.pin.sha256).read_bytes(),self.raw)
        self.assertEqual(r['manifest_volume_count'],2);self.assertTrue(all((self.src/x['name']).exists() for x in self.vol))
    def test_dedup_and_lost_ack_recovery(self):
        self.accept();p=self.root/(self.pin.sha256+'.volumes.json');p.unlink() # test-only crash boundary
        r=self.accept();self.assertTrue(r['reused']);self.assertEqual(r['new_payload_bytes'],0);self.assertTrue(p.is_file());self.assertEqual(self.accept()['manifest_sha256'],r['manifest_sha256'])
    def test_corrupted_volume_no_publication(self):
        (self.src/'part0').write_bytes(b'x'*300)
        with self.assertRaisesRegex(ValueError,'CORRUPT'):self.accept()
        self.assertFalse((self.root/self.pin.sha256).exists());self.assertFalse(list(self.root.glob('.pending-*')))
    def test_wrong_order_rejected_even_when_each_part_valid(self):
        with self.assertRaises(ValueError):self.accept(list(reversed(self.vol)))
        self.assertFalse((self.root/self.pin.sha256).exists())
    def test_input_path_traversal_and_duplicate_rejected(self):
        for v in ([{**self.vol[0],'name':'../x'},self.vol[1]],[self.vol[0],{**self.vol[1],'name':'part0'}]):
            with self.assertRaises(ValueError):self.accept(v)
    def test_no_symlink_part(self):
        p=self.src/'part0';p.rename(self.src/'real');p.symlink_to(self.src/'real')
        with self.assertRaises(OSError):self.accept()
    def test_wrong_manifest_rejected_without_overwrite(self):
        self.accept();p=self.root/(self.pin.sha256+'.volumes.json');p.write_text('{}')
        with self.assertRaises(ValueError):self.accept()
        self.assertEqual(p.read_text(),'{}')
    def test_corrupted_destination_not_repaired_by_overwrite(self):
        self.accept();p=self.root/self.pin.sha256;p.write_bytes(b'x'*len(self.raw))
        with self.assertRaises(ValueError):self.accept()
        self.assertEqual(p.read_bytes(),b'x'*len(self.raw))
    def test_budget_and_disk_reserve(self):
        with self.assertRaises(OSError):self.accept(cache_budget_bytes=len(self.raw))
        with self.assertRaises(OSError):self.accept(disk_reserve_bytes=2**62)
        self.assertFalse((self.root/self.pin.sha256).exists())
    def test_aggregate_existing_file_counts(self):
        (self.root/'retained').write_bytes(b'x'*1024)
        with self.assertRaises(OSError):self.accept(cache_budget_bytes=len(self.raw)+a.META_RESERVE+512)
        self.assertEqual((self.root/'retained').stat().st_size,1024)
    def test_concurrent_same_pin_published_once(self):
        with ThreadPoolExecutor(max_workers=2) as ex:res=list(ex.map(lambda _:self.accept(),range(2)))
        self.assertEqual(sum(r['new_payload_bytes'] for r in res),len(self.raw));self.assertEqual(sum(r['reused'] for r in res),1)
    def test_unpinned_and_license_denied(self):
        with self.assertRaises(PermissionError):self.accept(accept_license=False)
        with self.assertRaises(ValueError):a.accept_volumes(self.root,*('fixture/repo','b'*40,self.pin.path),self.src,self.vol,cache_budget_bytes=BUDGET,disk_reserve_bytes=0)
    def test_live_install_still_denied(self):
        comfy=self.base/'comfy';(comfy/'models').mkdir(parents=True)
        with self.assertRaisesRegex(PermissionError,'BLOCKED_AUTHORITATIVE'):install('wan22-5b',comfy,accept_license=True,execute=True)
    def test_capacity_plan_no_claim_of_admission(self):
        r=a.plan(self.root,cache_budget_bytes=BUDGET,disk_reserve_bytes=0);self.assertEqual(r['missing_bytes'],len(self.raw));self.assertTrue(r['all_fit_without_eviction']);self.assertFalse(r['dispatch_allowed'])
        self.accept();self.assertEqual(a.plan(self.root,cache_budget_bytes=BUDGET,disk_reserve_bytes=0)['missing_bytes'],0)
    def test_public_cache_denied(self):
        self.root.chmod(0o755)
        with self.assertRaisesRegex(ValueError,'PRIVATE_ROOT'):self.accept()
    def test_real_process_death_after_publish_before_manifest(self):
        import multiprocessing,signal
        def child():
            with patch.object(a,'_volume_manifest',side_effect=lambda *args:os.kill(os.getpid(),signal.SIGKILL)):
                self.accept()
        proc=multiprocessing.get_context('fork').Process(target=child);proc.start();proc.join(10)
        if proc.is_alive():proc.kill();proc.join();self.fail('child timeout')
        self.assertEqual(proc.exitcode,-signal.SIGKILL)
        self.assertEqual((self.root/self.pin.sha256).read_bytes(),self.raw)
        self.assertFalse((self.root/(self.pin.sha256+'.volumes.json')).exists())
        self.assertTrue(self.accept()['reused'])
    def test_real_file_size_failure_then_resume(self):
        import multiprocessing,resource,signal
        def child():
            signal.signal(signal.SIGXFSZ,signal.SIG_IGN)
            resource.setrlimit(resource.RLIMIT_FSIZE,(1024,1024))
            try:self.accept()
            except OSError:return
            raise AssertionError('write limit not enforced')
        proc=multiprocessing.get_context('fork').Process(target=child);proc.start();proc.join(10)
        if proc.is_alive():proc.kill();proc.join();self.fail('child timeout')
        self.assertEqual(proc.exitcode,0);self.assertFalse((self.root/self.pin.sha256).exists())
        self.assertEqual(self.accept()['new_payload_bytes'],len(self.raw))
    def test_nonloopback_denied_without_network(self):
        spec=dict(url='https://example.com/model',sha256=self.pin.sha256,size=len(self.raw),etag='"v1"',source_revision=self.pin.revision,chunk_size=512,disk_budget_bytes=2*len(self.raw)+65536)
        with self.assertRaisesRegex(ValueError,'external acquisition'):a.loopback_qualification(self.root,*self.key,spec,cache_budget_bytes=BUDGET,disk_reserve_bytes=0)
    def test_real_http206_interruption_resume_and_lost_ack(self):
        raw=self.raw;requests=[]; state={'break':True}
        class Handler(BaseHTTPRequestHandler):
            def log_message(self,*args):pass
            def do_GET(self):
                start,end=map(int,self.headers['Range'][6:].split('-'));requests.append(start)
                data=raw[start:end+1]
                self.send_response(206);self.send_header('ETag','"v1"');self.send_header('Content-Range',f'bytes {start}-{end}/{len(raw)}');self.send_header('Content-Length',str(len(data)));self.end_headers()
                if start==512 and state['break']:self.wfile.write(data[:32]);self.close_connection=True
                else:self.wfile.write(data)
        server=ThreadingHTTPServer(('127.0.0.1',0),Handler);thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        self.addCleanup(server.server_close);self.addCleanup(thread.join,2);self.addCleanup(server.shutdown)
        spec=dict(url=f'http://127.0.0.1:{server.server_port}/model',sha256=self.pin.sha256,size=len(raw),etag='"v1"',source_revision=self.pin.revision,chunk_size=512,disk_budget_bytes=2*len(raw)+65536)
        def run():return a.loopback_qualification(self.root,*self.key,spec,cache_budget_bytes=BUDGET,disk_reserve_bytes=0)
        with self.assertRaises(OSError):run()
        self.assertFalse((self.root/self.pin.sha256).exists());state['break']=False
        r=run();self.assertEqual(r['reused_chunks'],1);self.assertEqual(requests.count(0),1);self.assertFalse(r['external_acquisition_verified']);self.assertEqual(run()['network_bytes'],0)

if __name__=='__main__':unittest.main()
