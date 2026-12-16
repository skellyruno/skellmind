import hashlib, pathlib, sys, tempfile, unittest, zipfile, tarfile, io
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/'tools'))
from model_launcher import verify, unpack, assets

class LauncherTests(unittest.TestCase):
    def test_hash(self):
        with tempfile.TemporaryDirectory() as td:
            p=pathlib.Path(td)/'asset';p.write_bytes(b'fixture')
            self.assertEqual(verify(p,hashlib.sha256(b'fixture').hexdigest()),p)
            with self.assertRaises(RuntimeError):verify(p,'0'*64)
            with self.assertRaises(RuntimeError):verify(p.with_name('missing'),'0'*64)
    def test_archive(self):
        with tempfile.TemporaryDirectory() as td:
            root=pathlib.Path(td);z=root/'good.zip';dest=root/'out';dest.mkdir()
            with zipfile.ZipFile(z,'w') as f:f.writestr('bin/server',b'fixture')
            unpack(z,dest);self.assertEqual((dest/'bin/server').read_bytes(),b'fixture')
            with zipfile.ZipFile(z,'w') as f:f.writestr('../escape',b'bad')
            with self.assertRaises(ValueError):unpack(z,dest)
            self.assertFalse((root/'escape').exists())
            tar=root/'good.tar.gz'
            with tarfile.open(tar,'w:gz') as f:
                item=tarfile.TarInfo('server');item.size=7;f.addfile(item,io.BytesIO(b'fixture'))
            unpack(tar,dest);self.assertEqual((dest/'server').read_bytes(),b'fixture')
            with tarfile.open(tar,'w:gz') as f:
                item=tarfile.TarInfo('bad');item.type=tarfile.SYMTYPE;item.linkname='/etc/passwd';f.addfile(item)
            with self.assertRaises(ValueError):unpack(tar,dest)
    def test_manifest(self):
        m,p=assets(pathlib.Path('cache'))
        self.assertEqual(m['id'],'skellmind-qwen3-0.6b');self.assertEqual(len(p),2)
        for _,url,sha in p:self.assertTrue(url.startswith('https://'));self.assertEqual(len(sha),64)

if __name__=='__main__':unittest.main()
