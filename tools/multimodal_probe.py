"""Independent public-media smoke probes, not a general multimodal benchmark."""
import argparse
import hashlib
import json
import pathlib
import torch
from personal import PersonalMemory
from media_analysis import describe

CLIP=('openai/clip-vit-base-patch32','d2bce4bc6684fb94eb627c995ba3164d618ef0f7')
WHISPER=('openai/whisper-tiny.en','87c7102498dcde7456f24cfd30239ca606ed9063')
AST=('MIT/ast-finetuned-audioset-10-10-0.4593','f826b80d28226b62986cc218e5cec390b1096902')


def run(out):
    import librosa
    from PIL import Image
    from skimage import data
    from transformers import CLIPModel, CLIPProcessor, AutoProcessor, AutoModelForSpeechSeq2Seq, AutoFeatureExtractor, AutoModelForAudioClassification
    torch.set_num_threads(2);out.mkdir(parents=True,exist_ok=True)
    report={'models':{'clip':CLIP,'whisper':WHISPER,'ast':AST},'promoted':False}
    def save():(out/'multimodal.json').write_text(json.dumps(report,indent=2))
    names=['a photograph of a cat','a photograph of an astronaut','a photograph of coffee in a cup','a photograph of a rocket']
    pictures=[Image.fromarray(fn()) for fn in (data.chelsea,data.astronaut,data.coffee,data.rocket)]
    processor=CLIPProcessor.from_pretrained(CLIP[0],revision=CLIP[1],trust_remote_code=False)
    model=CLIPModel.from_pretrained(CLIP[0],revision=CLIP[1],use_safetensors=True).eval()
    with torch.no_grad():scores=model(**processor(text=names,images=pictures,return_tensors='pt',padding=True)).logits_per_image
    pred=scores.argmax(1).tolist();report['image_text']={'labels':names,'predictions':pred,'correct':sum(i==p for i,p in enumerate(pred)),'cases':len(names),'source':'scikit-image sample images; not verified out of pretraining data'}
    # Retrieve real image embeddings with text embeddings in CLIP's aligned space.
    with torch.no_grad():
        image_vec=model.get_image_features(**processor(images=pictures,return_tensors='pt'))
        text_vec=model.get_text_features(**processor(text=names,return_tensors='pt',padding=True))
    memory=PersonalMemory(':memory:')
    try:
        for i,v in enumerate(image_vec.tolist()):
            memory.attach(str(i),str(i),'image','clip:'+CLIP[1],v,'scikit-image public sample',consent=True)
        found=[memory.search('clip:'+CLIP[1],v,minimum=.1,margin=.01) for v in text_vec.tolist()]
        report['cross_modal_memory']={'predictions':[r['group'] if r else None for r in found],'correct':sum(r is not None and r['group']==str(i) for i,r in enumerate(found)),'cases':len(names),'note':'four closed-set public pairs; fixed exploratory thresholds'}
    finally:memory.close()
    save();del model,processor
    speech=librosa.example('libri1');music=librosa.example('trumpet')
    def audio(path):
        y,sr=librosa.load(path,sr=16000,mono=True,duration=10.);return y,hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()
    y,sha=audio(speech);proc=AutoProcessor.from_pretrained(WHISPER[0],revision=WHISPER[1],trust_remote_code=False)
    model=AutoModelForSpeechSeq2Seq.from_pretrained(WHISPER[0],revision=WHISPER[1],trust_remote_code=False,use_safetensors=True).eval()
    with torch.no_grad():ids=model.generate(proc(y,sampling_rate=16000,return_tensors='pt').input_features,max_new_tokens=96)
    transcript=proc.batch_decode(ids,skip_special_tokens=True)[0].strip();report['speech']={'source':'librosa libri1, LibriSpeech Garth Comira','sha256':sha,'transcript':transcript,'wer':None,'note':'no aligned reference transcript; inference smoke only'};save();del model,proc
    proc=AutoFeatureExtractor.from_pretrained(AST[0],revision=AST[1],trust_remote_code=False)
    model=AutoModelForAudioClassification.from_pretrained(AST[0],revision=AST[1],trust_remote_code=False,use_safetensors=True).eval()
    rows=[]
    for path,key,wants in [(speech,'libri1',('speech','narration','monologue')),(music,'trumpet',('trumpet','music','musical instrument','brass instrument'))]:
        y,sha=audio(path)
        with torch.no_grad():scores=model(**proc(y,sampling_rate=16000,return_tensors='pt')).logits[0].sigmoid();indices=scores.topk(5).indices.tolist()
        labels=[model.config.id2label[i] for i in indices];rows.append({'source':key,'sha256':sha,'top5':labels,'scores':[float(scores[i]) for i in indices],'match':any(any(w in l.casefold() for w in wants) for l in labels),'descriptors':describe(y,16000)})
    report['audio_tags']=rows;report['attribution']='librosa example recordings: libri1 book narration Garth Comira; Trumpet loop by Mihai Sorohan (CC-BY-4.0); https://librosa.org/doc/main/recordings.html';save();print(json.dumps(report,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=pathlib.Path,default=pathlib.Path('research-evidence'));run(p.parse_args().out)
