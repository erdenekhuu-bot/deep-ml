from collections import Counter

def unigram_probability(corpus: str, word: str) -> float:
    words=corpus.split()
    v=set(words)
    count_w=words.count(word)
    total_count=sum(words.count(w) for w in v)
    return round(count_w/total_count,4)