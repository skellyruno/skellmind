"""Consent-gated, bounded image and PCM-WAV import. Descriptors, not semantic embeddings."""
import hashlib,io,pathlib,wave,math
import numpy as np
from PIL import Image
import studio
LIMIT=16*1024*1024

def describe(path):
    with pathlib.Path(path).open('rb') as f:raw=f.read(LIMIT+1)
    if not raw or len(raw)>LIMIT:raise ValueError('media size')
    sha=hashlib.sha256(raw).hexdigest()
    if raw[:4]==b'RIFF' and raw[8:12]==b'WAVE':
        with wave.open(io.BytesIO(raw),'rb') as w:
            n,sr,channels=w.getnframes(),w.getframerate(),w.getnchannels()
            if w.getsampwidth()!=2 or channels not in (1,2) or not 8000<=sr<=96000 or not 1<=n<=sr*30:raise ValueError('supported WAV: 16-bit PCM, 1–2 channels, up to 30 s')
            data=w.readframes(n)
            if len(data)!=n*channels*2:raise ValueError('truncated WAV')
        y=np.frombuffer(data,dtype='<i2').astype(np.float64).reshape(-1,channels).mean(1)/32768
        y=y[:min(len(y),sr*10)];window=np.hanning(len(y));power=np.abs(np.fft.rfft(y*window))**2;freq=np.fft.rfftfreq(len(y),1/sr)
        edges=[0,125,250,500,1000,2000,4000,8000,16000,48001]
        vals=[float(power[(freq>=a)&(freq<b)].sum()) for a,b in zip(edges,edges[1:])];total=sum(vals)
        if total<=1e-12:raise ValueError('silent audio has no spectral descriptor')
        return 'audio','spectral-band-power-v1',[math.sqrt(v/total) for v in vals],sha
    with Image.open(io.BytesIO(raw)) as im:
        if im.format not in ('JPEG','PNG','BMP') or im.width*im.height>12_000_000:raise ValueError('image bounds or format')
        pixels=np.asarray(im.convert('RGB').resize((64,64)),dtype=np.uint8)
    values=[]
    for c in range(3):values.extend(np.sqrt(np.bincount((pixels[:,:,c]//16).ravel(),minlength=16)/4096).tolist())
    return 'image','rgb-histogram-v1',values,sha

def attach(p,path,key,group,*,consent=False):
    if consent is not True:raise ValueError('explicit import consent required')
    modality,space,values,sha=describe(path)
    studio.attach(p,key,group,modality,space,values,'sha256:'+sha,consent=True)
    return {'modality':modality,'space':space,'sha256':sha,'stored_raw_media':False}
