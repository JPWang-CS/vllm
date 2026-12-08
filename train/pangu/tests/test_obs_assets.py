import importlib.util, json, sys, tempfile, types, unittest
from pathlib import Path

spec=importlib.util.spec_from_file_location('obs_assets',Path(__file__).resolve().parents[1]/'scripts/obs_assets.py'); module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)

class ObsAssetsTests(unittest.TestCase):
    def test_parse_uri(self): self.assertEqual(module.parse_uri('obs://bucket/path/image.tar.gz'),('bucket','path/image.tar.gz'))
    def test_download_uses_sdk_and_atomic_file(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); cred=root/'cred.json'; cred.write_text(json.dumps({'ak':'a','sk':'s','token':'t','endpoint':'http://obs'})); out=root/'image.tar.gz'
            class Client:
                def __init__(self,**kw): self.kw=kw
                def getObject(self,bucket,key,downloadPath): Path(downloadPath).write_bytes(b'abc'); return types.SimpleNamespace(status=200)
                def close(self): pass
            old=sys.modules.get('obs'); sys.modules['obs']=types.SimpleNamespace(ObsClient=Client)
            try:
                result=module.download('obs://b/k',out,cred,expected_size=3)
            finally:
                if old is None: sys.modules.pop('obs',None)
                else: sys.modules['obs']=old
            self.assertEqual(result['bytes'],3); self.assertEqual(out.read_bytes(),b'abc'); self.assertFalse(cred.exists())
    def test_bundle_reads_credentials_once_for_multiple_objects(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); cred=root/'cred.json'; cred.write_text(json.dumps({'ak':'a','sk':'s','token':'','endpoint':'http://obs'})); spec=root/'assets.json'; spec.write_text(json.dumps({'objects':[{'uri':'obs://b/a','output':str(root/'a')},{'uri':'obs://b/b','output':str(root/'b')}]}))
            class Client:
                def __init__(self,**kw): pass
                def getObject(self,bucket,key,downloadPath): Path(downloadPath).write_bytes(key.encode()); return types.SimpleNamespace(status=200)
                def close(self): pass
            old=sys.modules.get('obs'); sys.modules['obs']=types.SimpleNamespace(ObsClient=Client)
            try: result=module.download_bundle(spec,cred)
            finally:
                if old is None: sys.modules.pop('obs',None)
                else: sys.modules['obs']=old
            self.assertEqual(len(result['objects']),2); self.assertEqual((root/'a').read_bytes(),b'a'); self.assertFalse(cred.exists())

if __name__=='__main__': unittest.main()
