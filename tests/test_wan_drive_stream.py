import hashlib
import io
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch, Mock

from studio.wan_drive_stream import WanDriveSource, _LiveReader
from studio.wan_sequential_copy import assemble_stream


class Transport(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.data=b'abc'*100
        self.row=dict(name='original.bin', source_id='drive_file_id', start=0,
                      end=len(self.data), bytes=len(self.data), sha256=hashlib.sha256(self.data).hexdigest())
        self.check=Mock(); self.token=Mock(return_value='token-fixture')
        with patch('studio.wan_drive_stream._checked_read'), patch('studio.wan_drive_stream.reconcile',return_value={'TI2V':[self.row]}):
            self.source=WanDriveSource('stage','receipt',self.root,token_supplier=self.token,check_live=self.check)
        self.response=Mock(); self.response.status=200
        self.response.getheaders.return_value=[('Content-Length',str(len(self.data)))]
        self.response.read=io.BytesIO(self.data).read
        self.response.fileno.side_effect=OSError('not a file')
        self.conn=Mock(); self.conn.getresponse.return_value=self.response
        self.factory=patch('studio.wan_drive_stream.http.client.HTTPSConnection',return_value=self.conn)
        self.factory_mock=self.factory.start(); self.addCleanup(self.factory.stop)

    def run_copy(self):
        return assemble_stream([self.row],self.root/'target',self.row['sha256'],self.source.open_segment)

    def test_exact_stream(self):
        self.assertEqual(self.run_copy()['bytes'],len(self.data))
        self.assertEqual((self.root/'target').read_bytes(),self.data)
        self.assertEqual(list(self.root.iterdir()),[self.root/'target'])
        self.conn.request.assert_called_once_with('GET','/drive/v3/files/drive_file_id?alt=media&supportsAllDrives=true',headers={'Authorization':'Bearer token-fixture','Accept-Encoding':'identity'})
        self.assertTrue(self.factory_mock.call_args.kwargs['context'].check_hostname)
        self.response.close.assert_called_once(); self.conn.close.assert_called_once()

    def test_unknown_row_rejected_before_credentials(self):
        with self.assertRaisesRegex(ValueError,'UNKNOWN_ROW'):
            with self.source.open_segment({**self.row,'source_id':'other'}): pass
        self.token.assert_not_called(); self.conn.request.assert_not_called()

    def test_redirect_rejected(self):
        self.response.status=302
        with self.assertRaisesRegex(OSError,'HTTP_302'): self.run_copy()
        self.assertEqual(self.conn.request.call_count,1)
        self.assertFalse((self.root/'target').exists())

    def test_permission_denial_no_retry(self):
        self.response.status=403
        with self.assertRaisesRegex(OSError,'HTTP_403'): self.run_copy()
        self.assertEqual(self.conn.request.call_count,1)
        self.response.close.assert_called_once(); self.conn.close.assert_called_once()

    def test_quota_no_retry(self):
        self.response.status=429
        with self.assertRaisesRegex(OSError,'HTTP_429'): self.run_copy()
        self.assertEqual(self.conn.request.call_count,1)

    def test_bad_headers(self):
        for headers in [[('Content-Length','1')],[('Content-Encoding','gzip')],
                        [('Content-Length','300'),('Content-Length','300')],
                        [('Content-Length','300'),('Transfer-Encoding','chunked')]]:
            with self.subTest(headers=headers):
                self.response.getheaders.return_value=headers
                with self.assertRaisesRegex(ValueError,'RESPONSE_HEADERS'): self.run_copy()
                self.assertEqual((self.root/'target.partial').stat().st_size,0)

    def test_chunked_exact(self):
        self.response.getheaders.return_value=[('Transfer-Encoding','chunked')]
        self.assertEqual(self.run_copy()['bytes'],300)

    def test_corrupt_content(self):
        self.response.read=io.BytesIO(b'x'*300).read
        with self.assertRaisesRegex(ValueError,'corrupt segment'): self.run_copy()
        self.assertFalse((self.root/'target').exists())
        self.assertEqual((self.root/'target.partial').stat().st_size,0)

    def test_short_content(self):
        self.response.read=io.BytesIO(b'x').read
        with self.assertRaisesRegex(ValueError,'short segment'): self.run_copy()
        self.assertEqual((self.root/'target.partial').stat().st_size,0)

    def test_revocation_rolls_back(self):
        def read(n): self.check.side_effect=RuntimeError('revoked'); return self.data[:n]
        self.response.read=read
        with self.assertRaisesRegex(RuntimeError,'revoked'): self.run_copy()
        self.assertEqual((self.root/'target.partial').stat().st_size,0)
        self.response.close.assert_called_once(); self.conn.close.assert_called_once()

    def test_token_injection_rejected(self):
        self.token.return_value='token\r\nHost: evil'
        with self.assertRaisesRegex(ValueError,'TOKEN_FORMAT'): self.run_copy()
        self.conn.request.assert_not_called()

    def test_local_library_original(self):
        self.row['source_id']='libfile_original'; (self.root/self.row['name']).write_bytes(self.data)
        with patch('studio.wan_drive_stream._checked_read'), patch('studio.wan_drive_stream.reconcile',return_value={'TI2V':[self.row]}):
            self.source=WanDriveSource('stage','receipt',self.root,token_supplier=self.token,check_live=self.check)
        self.assertEqual(self.run_copy()['bytes'],300)
        self.token.assert_not_called(); self.conn.request.assert_not_called()
        self.assertTrue((self.root/self.row['name']).exists())

    def test_pin_is_copied_and_immutable(self):
        self.row['source_id']='changed'
        with self.assertRaisesRegex(ValueError,'UNKNOWN_ROW'): self.run_copy()
        with self.assertRaises(TypeError): self.source._by_name['original.bin']['source_id']='changed'
        self.token.assert_not_called(); self.conn.request.assert_not_called()

    def test_bound(self):
        reader=_LiveReader(io.BytesIO(self.data),self.check)
        for n in (0,-1,1024**2+1,True):
            with self.assertRaisesRegex(ValueError,'READ_BOUND'): reader.read(n)
        self.assertEqual(reader.read(1),b'a')

    def test_actual_pinned_manifests(self):
        root=os.getenv('TWS_R16_MANIFEST_ROOT')
        if not root: self.skipTest('Original R16 archive is external to source')
        root=Path(root)
        src=WanDriveSource(root/'stage-wan-volumes.json',root/'original-segments-verified.json',root/'gap_originals',token_supplier=self.token,check_live=self.check)
        self.assertEqual({k:len(v) for k,v in src._rows.items()},{'TI2V':301,'UMT5':203,'VAE':15})
        self.assertEqual(sum(r['bytes'] for r in src._by_name.values()),18144966705)
        for name in ('a.resume','b.resume','umt5-xxl.prefix.bin','wan2.2-ti2v-5b.prefix.bin'):
            row=dict(src._by_name[name]); digest=hashlib.sha256()
            with src.open_segment(row) as stream:
                while data:=stream.read(1024**2): digest.update(data)
            self.assertEqual(digest.hexdigest(),row['sha256'])
        self.token.assert_not_called()


class TLSStream(unittest.TestCase):
    """Real loopback TLS and HTTP framing, with synthetic payloads only."""
    def setUp(self):
        import http.server
        import ssl
        import shutil
        import subprocess
        import threading
        if not shutil.which('openssl'):
            self.skipTest('openssl is required for the local TLS fixture')
        self.tmp=tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        cert,key=self.root/'cert.pem',self.root/'key.pem'
        subprocess.run(['openssl','req','-x509','-newkey','rsa:2048','-nodes','-days','1',
                        '-subj','/CN=localhost','-addext','subjectAltName=DNS:localhost',
                        '-keyout',str(key),'-out',str(cert)],check=True,
                       stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        self.parts=[b'a'*(1024**2+17),b'b'*231]
        self.rows=[]; pos=0
        for i,b in enumerate(self.parts):
            self.rows.append(dict(name=f'{i}.bin',source_id=f'fixture_{i}',start=pos,end=pos+len(b),
                                  bytes=len(b),sha256=hashlib.sha256(b).hexdigest())); pos+=len(b)
        self.digest=hashlib.sha256(b''.join(self.parts)).hexdigest()
        self.calls=[]; self.interrupt=False
        fixture=self
        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self,*args): pass
            def do_GET(self):
                index=int(self.path.split('/')[4].split('?')[0].split('_')[1]); fixture.calls.append(index)
                if self.headers.get('Authorization')!='Bearer fixture-token':
                    self.send_error(403); return
                payload=fixture.parts[index]
                self.send_response(200); self.send_header('Content-Length',str(len(payload))); self.end_headers()
                if fixture.interrupt and index==1: payload=payload[:17]
                self.wfile.write(payload)
        self.server=http.server.ThreadingHTTPServer(('127.0.0.1',0),Handler)
        context=ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER); context.load_cert_chain(cert,key)
        self.server.socket=context.wrap_socket(self.server.socket,server_side=True)
        thread=threading.Thread(target=self.server.serve_forever,daemon=True); thread.start()
        def stop(): self.server.shutdown(); self.server.server_close(); thread.join(timeout=3)
        self.addCleanup(stop)
        self.host=patch('studio.wan_drive_stream._HOST',f'localhost:{self.server.server_port}'); self.host.start(); self.addCleanup(self.host.stop)
        self.check=Mock()
        with patch('studio.wan_drive_stream._checked_read'), patch('studio.wan_drive_stream.reconcile',return_value={'TI2V':self.rows}):
            self.source=WanDriveSource('stage','receipt',self.root,token_supplier=lambda:'fixture-token',check_live=self.check,timeout=5)
        self.fixture_tls=ssl.create_default_context(cafile=str(cert))

    def run_copy(self):
        with patch.dict('studio.wan_drive_stream.PIN_MAP',{'TI2V':Mock(sha256=self.digest)}):
            return self.source.assemble_model('TI2V',self.root/'assembled',reserve_bytes=0)

    def test_real_tls_exact_and_no_spool(self):
        self.source._tls=self.fixture_tls
        self.assertEqual(self.run_copy()['bytes'],sum(len(b) for b in self.parts))
        self.assertEqual(self.calls,[0,1]); self.assertEqual((self.root/'assembled').read_bytes(),b''.join(self.parts))
        self.assertEqual({p.name for p in self.root.iterdir()},{'assembled','cert.pem','key.pem'})

    def test_real_tls_untrusted_certificate_denied(self):
        import ssl
        with self.assertRaises(ssl.SSLCertVerificationError): self.run_copy()
        self.assertEqual(self.calls,[]); self.assertFalse((self.root/'assembled').exists())

    def test_real_tls_interruption_then_resume(self):
        self.source._tls=self.fixture_tls; self.interrupt=True
        with self.assertRaises((ValueError,OSError)): self.run_copy()
        self.assertEqual((self.root/'assembled.partial').stat().st_size,len(self.parts[0]))
        self.interrupt=False; self.calls.clear()
        self.assertEqual(self.run_copy()['resumed_bytes'],len(self.parts[0])); self.assertEqual(self.calls,[1])
        self.assertEqual((self.root/'assembled').read_bytes(),b''.join(self.parts))
