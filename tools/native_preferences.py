"""Explicit hash-pinned local preference training backend. Never accepts executable data."""
import hashlib
import math
import pathlib
import subprocess


class NativePreferences:
    def __init__(self,path,digest):
        self.path=pathlib.Path(path).resolve(strict=True);self.digest=digest
    def __call__(self,baseline,training,penalty):
        if self.path.stat().st_size>32*1024*1024:raise ValueError('runner size')
        with self.path.open('rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest()!=self.digest:raise ValueError('runner hash')
        d=len(baseline)
        if not 1<=d<=32 or not 16<=len(training)<=1024:raise ValueError('training bounds')
        rows=[f'{d} {len(training)} {penalty}',' '.join(map(str,baseline))]
        rows+=[' '.join(map(str,[*x,y])) for x,y in training]
        result=subprocess.run([str(self.path)],input='\n'.join(rows)+'\n',capture_output=True,text=True,check=True,timeout=10)
        w=[float(x) for x in result.stdout.split()]
        if len(w)!=d or any(not math.isfinite(x) or abs(x)>8 for x in w):raise ValueError('native output')
        return w
