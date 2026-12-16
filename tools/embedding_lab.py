"""Learned text embeddings from a synthetic concept corpus, with native ranking export."""
import json
import pathlib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD

CONCEPTS = [
    ('ocean sea marine tide wave', 'ocean current', 'marine tide'),
    ('forest woodland trees timber canopy', 'forest canopy', 'woodland timber'),
    ('music melody rhythm harmony song', 'music harmony', 'melody rhythm'),
    ('computer software processor code program', 'computer processor', 'software program'),
    ('planet orbit star astronomy space', 'planet orbit', 'astronomy star'),
    ('garden flowers soil plants seeds', 'garden plants', 'flowers seeds'),
    ('mountain summit peak alpine ridge', 'mountain peak', 'alpine ridge'),
    ('medicine clinic doctor patient treatment', 'medicine patient', 'clinic treatment'),
    ('transport train railway tracks locomotive', 'transport tracks', 'railway locomotive'),
    ('painting artwork canvas brush pigment', 'painting canvas', 'artwork pigment'),
]
# No full test queries or documents fitted in vectorizer.


def run(out):
    train=[]
    for vocab, _, _ in CONCEPTS:
        words=vocab.split()
        for i in range(len(words)):
            train.append(' '.join(words[j] for j in range(len(words)) if j!=i))
    vectorizer=TfidfVectorizer(norm='l2',dtype=np.float64)
    tr=vectorizer.fit_transform(train)
    model=TruncatedSVD(n_components=10,random_state=5211).fit(tr)
    docs=[row[1] for row in CONCEPTS];queries=[row[2] for row in CONCEPTS]
    def encode(texts):
        z=model.transform(vectorizer.transform(texts));n=np.linalg.norm(z,axis=1,keepdims=True)
        return np.divide(z,n,out=np.zeros_like(z),where=n>1e-12)
    d,q=encode(docs),encode(queries);scores=q@d.T
    lexical=vectorizer.transform(queries)@vectorizer.transform(docs).T
    def correct(matrix):
        return sum(int(row.argmax()==i and row[i]>0 and (row==row[i]).sum()==1) for i,row in enumerate(matrix))
    result={'dataset':'synthetic co-occurrence concepts; no general language claim','training_documents':len(train),'test_queries':len(queries),'dimensions':10,'lexical_correct':correct(lexical.toarray()),'embedding_correct':correct(scores),'promoted':False}
    out.mkdir(parents=True,exist_ok=True)
    (out/'embedding.json').write_text(json.dumps(result,indent=2))
    # Portable text fixture for independent C++ double-vector ranking.
    with (out/'embedding_vectors.txt').open('w') as f:
        f.write(f'{len(d)} {d.shape[1]} {len(q)}\n')
        for row in np.vstack((d,q)):f.write(' '.join(format(float(v),'.17g') for v in row)+'\n')
        f.write(' '.join(map(str,scores.argmax(1)))+'\n')
    print(json.dumps(result,indent=2))
    assert result['embedding_correct']==len(queries)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--out',type=pathlib.Path,default=pathlib.Path('embedding-evidence'));run(p.parse_args().out)
