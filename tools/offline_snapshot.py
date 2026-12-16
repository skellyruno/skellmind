"""Integrity-sealed local SmolLM2 snapshot. Explicit import only; no network or remote code."""
import argparse,hashlib,json,pathlib,shutil,tempfile,os
MODEL='HuggingFaceTB/SmolLM2-135M'
REVISION='4e53f736cbb20a9a0f56b4c4bf378d9f306ff915'
ALLOWED={'config.json','generation_config.json','tokenizer.json','tokenizer_config.json','special_tokens_map.json','vocab.json','merges.txt','model.safetensors','README.md','LICENSE'}
REQUIRED={'config.json','tokenizer.json','tokenizer_config.json','model.safetensors'}

def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def entries(root):
    files={p.name:p for p in root.iterdir() if p.name!='snapshot-manifest.json'}
    if not REQUIRED<=files.keys() or not files.keys()<=ALLOWED:raise ValueError('snapshot file set')
    result={}
    for name,p in sorted(files.items()):
        if not p.is_file() or p.is_symlink():raise ValueError('snapshot must contain ordinary files')
        n=p.stat().st_size
        if not 0<n<=(800*1024*1024 if name=='model.safetensors' else 16*1024*1024):raise ValueError('snapshot file bounds')
        result[name]={'bytes':n,'sha256':sha(p)}
    return result

def seal(source,dest):
    source,dest=pathlib.Path(source),pathlib.Path(dest)
    if dest.exists():raise ValueError('destination exists')
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        root=pathlib.Path(tmp)/'snapshot';root.mkdir()
        # Hugging Face cache snapshots can contain symlinks. Copy only named files,
        # never execute them; operator explicitly chooses the trusted source.
        for name in sorted(ALLOWED):
            p=source/name
            if p.is_file():
                if p.stat().st_size>(800*1024*1024 if name=='model.safetensors' else 16*1024*1024):raise ValueError('file too large')
                shutil.copyfile(p,root/name)
        manifest={'model':MODEL,'revision':REVISION,'files':entries(root),'provenance':'operator-supplied pinned snapshot; digest is integrity, not publisher authentication'}
        (root/'snapshot-manifest.json').write_text(json.dumps(manifest,sort_keys=True,indent=2)+'\n',encoding='utf-8');os.rename(root,dest)
    return verify(dest)

def verify(root):
    root=pathlib.Path(root).resolve(strict=True);p=root/'snapshot-manifest.json'
    if not p.is_file() or p.is_symlink() or p.stat().st_size>32768:raise ValueError('manifest bounds')
    manifest=json.loads(p.read_text(encoding='utf-8'))
    if not isinstance(manifest,dict) or set(manifest)!={'model','revision','files','provenance'} or manifest['model']!=MODEL or manifest['revision']!=REVISION or entries(root)!=manifest['files']:raise ValueError('snapshot integrity or identity')
    return str(root)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='cmd',required=True);a=sub.add_parser('seal');a.add_argument('source',type=pathlib.Path);a.add_argument('dest',type=pathlib.Path);a=sub.add_parser('verify');a.add_argument('root',type=pathlib.Path);a=p.parse_args();print(seal(a.source,a.dest) if a.cmd=='seal' else verify(a.root))
