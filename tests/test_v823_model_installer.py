import tempfile,unittest,sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from studio.model_install import install

class InstallerBoundaryTests(unittest.TestCase):
    def test_no_unpinned_download_even_with_license(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'models').mkdir()
            calls=[]
            def tripwire(*args,**kw):calls.append(1);raise AssertionError('would access live HF')
            with patch.dict(sys.modules,{'huggingface_hub':SimpleNamespace(HfApi=tripwire,hf_hub_download=tripwire)}):
                with self.assertRaises(PermissionError):install('wan22-5b',root,accept_license=True,execute=True)
            self.assertEqual(calls,[])
