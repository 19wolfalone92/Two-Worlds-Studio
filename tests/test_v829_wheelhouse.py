import hashlib
import base64
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile
from tools import v829_wheelhouse as w


def item(name, version, host=None, sha='a'*64, filename=None):
    host = host or ('download.pytorch.org' if name in ('torch','torchvision') else 'files.pythonhosted.org')
    filename = filename or f'{name.replace("-", "_")}-{version}-py3-none-any.whl'
    return {'metadata':{'name':name,'version':version},'download_info':{'url':f'https://{host}/{filename}', 'archive_info':{'hashes':{'sha256':sha}}}}


def flux_report():
    return {'install':[item(k,v) for k,v in {**w.EXACT,'diffusers':'0.37.0'}.items()]}


class WheelhouseTests(unittest.TestCase):
    def test_exact_pins(self):
        rows=w.validate_report(flux_report(),'flux-vae-cpu')
        self.assertEqual(len(rows),5)
        self.assertIn('torch==2.11.0+cpu --hash=sha256:',w.lock_text(rows))

    def test_wrong_version(self):
        r=flux_report(); r['install'][0]=item('torch','2.10.0+cpu')
        with self.assertRaises(ValueError): w.validate_report(r,'flux-vae-cpu')

    def test_wrong_index(self):
        r=flux_report(); r['install'][0]=item('torch','2.11.0+cpu',host='files.pythonhosted.org')
        with self.assertRaises(ValueError): w.validate_report(r,'flux-vae-cpu')

    def test_missing_hash(self):
        r=flux_report(); r['install'][0]=item('torch','2.11.0+cpu',sha='')
        with self.assertRaises(ValueError): w.validate_report(r,'flux-vae-cpu')

    def test_wrong_abi(self):
        r=flux_report(); r['install'][0]=item('torch','2.11.0+cpu',filename='torch-2.11.0+cpu-cp27-cp27m-win32.whl')
        with self.assertRaises(ValueError): w.validate_report(r,'flux-vae-cpu')

    def test_missing_direct(self):
        with self.assertRaises(ValueError): w.validate_report(flux_report(),'flux-vae-cpu',['Pillow'])

    def test_duplicate(self):
        r=flux_report(); r['install'].append(r['install'][0])
        with self.assertRaises(ValueError): w.validate_report(r,'flux-vae-cpu')

    def test_yanked(self):
        r=flux_report(); r['install'][0]['is_yanked']=True
        with self.assertRaises(ValueError): w.validate_report(r,'flux-vae-cpu')

    def test_physical_metadata_and_corrupt_preserved(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'demo-1.0-py3-none-any.whl'
            with zipfile.ZipFile(p,'w') as z:
                z.writestr('demo-1.0.dist-info/METADATA','Name: demo\nVersion: 1.0\nRequires-Dist: numpy\n')
            row={'name':'demo','version':'1.0','filename':p.name,'sha256':w.digest(p)}
            self.assertEqual(w.wheel_metadata(p,row)['requires_dist'],['numpy'])
            p.write_bytes(b'wrong')
            with self.assertRaises(ValueError): w.fetch(row,Path(d))
            self.assertEqual(p.read_bytes(),b'wrong')

    def test_wrong_internal_metadata(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'demo.whl'
            with zipfile.ZipFile(p,'w') as z:
                z.writestr('demo-1.0.dist-info/METADATA','Name: other\nVersion: 1.0\n')
            with self.assertRaises(ValueError): w.wheel_metadata(p,{'name':'demo','version':'1.0','sha256':w.digest(p)})

    def test_frozen_requirements_reject_unpinned(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'requirements.txt'; p.write_text('torch\n')
            with self.assertRaises(ValueError): w.profile_requirements('wan-exact-cpu',p)

    def test_source_redirect_policy(self):
        with self.assertRaises(ValueError): w.validate_url('https://files.pythonhosted.org.evil.invalid/a.whl','demo')
        with self.assertRaises(ValueError): w.validate_url('http://files.pythonhosted.org/a.whl','demo')
        with self.assertRaises(ValueError): w.validate_url('https://user@files.pythonhosted.org/a.whl','demo')

    def test_publisher_index_mismatch(self):
        from io import BytesIO
        class Response(BytesIO):
            def geturl(self): return "https://pypi.org/pypi/demo/1.0/json"
        row={"name":"demo","version":"1.0","filename":"demo-1.0-py3-none-any.whl","sha256":"a"*64,"url":"https://files.pythonhosted.org/demo-1.0-py3-none-any.whl"}
        payload={"urls":[{"filename":row["filename"],"digests":{"sha256":"b"*64},"url":row["url"],"size":100}]}
        with patch.object(w.urllib.request,"urlopen",return_value=Response(json.dumps(payload).encode())):
            with self.assertRaises(ValueError): w.verify_published_digest(row)
        payload["urls"][0]["digests"]["sha256"]="a"*64
        with patch.object(w.urllib.request,"urlopen",return_value=Response(json.dumps(payload).encode())):
            self.assertEqual(w.verify_published_digest(row)["size_bytes"],100)

    def test_bounded_download_rejects_before_publication(self):
        from io import BytesIO
        class Response(BytesIO):
            def geturl(self): return "https://files.pythonhosted.org/demo-1.0-py3-none-any.whl"
        class Opener:
            def open(self,*args,**kwargs): return Response(b'oversized')
        with tempfile.TemporaryDirectory() as d:
            row={"name":"demo","version":"1.0","filename":"demo-1.0-py3-none-any.whl","url":"https://files.pythonhosted.org/demo-1.0-py3-none-any.whl","sha256":"a"*64}
            with patch.object(w.urllib.request,"build_opener",return_value=Opener()):
                with self.assertRaisesRegex(ValueError,"budget exceeded"): w.fetch(row,Path(d),4)
            self.assertEqual(list(Path(d).iterdir()),[])

    def test_actual_two_offline_installations_of_fixture_wheel(self):
        # A tiny local wheel created for this test only; never count as a model wheel.
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); wheels=root/'wheels'; wheels.mkdir()
            name='studio-wheel-fixture'; base='studio_wheel_fixture-1.0.dist-info'
            p=wheels/'studio_wheel_fixture-1.0-py3-none-any.whl'
            files={'studio_wheel_fixture/__init__.py':b'__version__ = "1.0"\n',f'{base}/METADATA':b'Metadata-Version: 2.1\nName: studio-wheel-fixture\nVersion: 1.0\n',f'{base}/WHEEL':b'Wheel-Version: 1.0\nGenerator: studio-test-fixture\nRoot-Is-Purelib: true\nTag: py3-none-any\n'}
            records=[]
            for k,v in files.items():
                h=base64.urlsafe_b64encode(hashlib.sha256(v).digest()).decode().rstrip('=')
                records.append(f'{k},sha256={h},{len(v)}')
            records.append(f'{base}/RECORD,,')
            files[f'{base}/RECORD']=('\n'.join(records)+'\n').encode()
            with zipfile.ZipFile(p,'w') as z:
                for k,v in files.items(): z.writestr(k,v)
            rows=[{'name':name,'version':'1.0','sha256':w.digest(p)}]
            (root/'requirements.lock').write_text(w.lock_text(rows))
            result=w.offline_install_check(root,rows)
            self.assertEqual(result['status'],'TWO_OFFLINE_INSTALLS_MATCH')
            self.assertIn((name,'1.0'),result['packages'])
            self.assertFalse(result['model_execution'])
