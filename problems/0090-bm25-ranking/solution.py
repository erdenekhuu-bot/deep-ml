import numpy as np
from collections import Counter

def calculate_bm25_scores(corpus, query, k1=1.5, b=0.75):
    # Your code here
    # scores=[]
    # if not corpus or not query:
    #     raise ValueError("corpus and query are empty")
    # for c in corpus:
    #     for j in query:
    #         df=sum(1 for doc in corpus if j in doc)
    #         idf=np.log((len(corpus)+1)/(df+1))
    #         tf=c.count(j)/len(c)
    #         result=idf*((tf*k1+1)/(tf+k1*(1-b+b*len(c)/np.mean([len(doc) for doc in corpus]))))
    #         scores.append(round(result.item(),3))
    # return scores
    if not corpus or not query:
        raise ValueError("corpus and query are empty")
    N=len(corpus)
    avgdl=np.mean([len(doc) for doc in corpus])
    scores=np.zeros(N)
    for t in query:
        df=sum(1 for doc in corpus if t in doc)
        idf=np.log((N+1)/(df+1))
        for i,doc in enumerate(corpus):
            tf=doc.count(t)
            denom=tf+k1*(1-b+b*len(doc)/avgdl)
            scores[i]+=idf*(tf*(k1+1))/denom
    return np.round(scores,3)