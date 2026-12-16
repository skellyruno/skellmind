"""Export a learned sparse TF-IDF/SVD text encoder and independent parity fixtures."""
import pathlib
import random
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from embedding_lab import CONCEPTS


def run(out):
    train=[]
    for vocab,_,_ in CONCEPTS:
        words=vocab.split()
        for i in range(len(words)):train.append(' '.join(words[:i]+words[i+1:]))
    v=TfidfVectorizer(token_pattern=r'[a-z0-9]{2,64}',lowercase=True,norm='l2',dtype=np.float64)
    m=TruncatedSVD(n_components=10,random_state=5211).fit(v.fit_transform(train))
    words=v.get_feature_names_out();rng=random.Random(5305)
    queries=[q for _,d,t in CONCEPTS for q in (d,t)]+['unknown','!!!','OCEAN, ocean SEA']
    queries+=[' '.join(rng.choices(list(words)+['unknown'],k=rng.randint(1,16))) for _ in range(1024)]
    vectors=m.transform(v.transform(queries));norm=np.linalg.norm(vectors,axis=1,keepdims=True)
    vectors=np.divide(vectors,norm,out=np.zeros_like(vectors),where=norm>1e-12)
    out.mkdir(parents=True,exist_ok=True)
    with (out/'encoder.txt').open('w') as f:
        f.write(f'{len(words)} {m.components_.shape[0]} {len(queries)}\n')
        for i,word in enumerate(words):f.write(word+' '+' '.join(format(float(z),'.17g') for z in [v.idf_[i],*m.components_[:,i]])+'\n')
        for q,row in zip(queries,vectors):f.write(q+'\n'+' '.join(format(float(z),'.17g') for z in row)+'\n')
    print(f'Exported {len(words)} learned word vectors, {len(queries)} independent Python encoder references')

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--out',type=pathlib.Path,default=pathlib.Path('research-evidence'));run(p.parse_args().out)
