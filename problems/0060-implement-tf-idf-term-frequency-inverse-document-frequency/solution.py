import numpy as np

def compute_tf_idf(corpus, query):
    """
    Compute TF-IDF scores for a query against a corpus of documents.
    
    :param corpus: List of documents, where each document is a list of words
    :param query: List of words in the query
    :return: List of lists containing TF-IDF scores for the query words in each document
    """
    result = []
    for c in corpus:
        scores = []
        for j in query:
            df = sum(1 for doc in corpus if j in doc)
            idf = np.log((len(corpus)+1)/(df+1))+1
            tf = c.count(j)/len(c)
            tfidf = tf*idf
            scores.append(round(tfidf, 5))
        result.append(scores)

    return result
