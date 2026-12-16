"""Explicit pinned SkellLang runner; no model-generated code or shell execution."""
import hashlib
import pathlib
import subprocess
import tempfile


class NativeBridge:
    def __init__(self, executable, sha256):
        self.path = pathlib.Path(executable).resolve(strict=True)
        self.sha256 = sha256
        self.verify()

    def verify(self):
        if not self.path.is_file() or self.path.stat().st_size > 32*1024*1024:
            raise ValueError('runner bounds')
        with self.path.open('rb') as f:
            if hashlib.file_digest(f, 'sha256').hexdigest() != self.sha256:
                raise ValueError('runner hash mismatch')

    def arithmetic(self, a, op, b):
        if type(a) is not int or type(b) is not int or not 0 <= a < 2**64 or not 0 <= b < 2**64:
            raise ValueError('unsigned 64-bit operands required')
        if op not in ('add', 'mul', 'xor'):
            raise ValueError('unsupported operation')
        self.verify()
        with tempfile.TemporaryDirectory() as td:
            source = pathlib.Path(td)/'calculation.flow'
            source.write_text(f'{op} {b}\n', encoding='ascii')
            result = subprocess.run([str(self.path), 'verify', str(source), str(a), '0'], capture_output=True, text=True, timeout=5, check=True)
        want = (a+b if op=='add' else a*b if op=='mul' else a^b) % 2**64
        if result.stdout.strip() != str(want):
            raise RuntimeError('independent native verification failed')
        return {'answer': want, 'engine': 'skelllang_native_verified', 'assumption': 'unsigned modulo 2^64'}

if __name__=='__main__':
    import argparse
    import json
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('executable',type=pathlib.Path);p.add_argument('sha256')
    p.add_argument('a',type=int);p.add_argument('op',choices=['add','mul','xor']);p.add_argument('b',type=int)
    args=p.parse_args()
    print(json.dumps(NativeBridge(args.executable,args.sha256).arithmetic(args.a,args.op,args.b)))
