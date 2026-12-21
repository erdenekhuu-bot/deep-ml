from collections import Counter
import numpy as np

def byte_pair_encoding(corpus: dict, num_merges: int) -> list:
    """
    Train a BPE tokenizer on the given corpus.
    
    Args:
        corpus: Dictionary mapping space-separated token sequences to their frequencies.
                Example: {"l o w </w>": 5, "n e w </w>": 6}
        num_merges: Number of merge operations to perform.
    
    Returns:
        List of tuples, where each tuple contains the two tokens that were merged.
        Example: [('l', 'o'), ('lo', 'w')]
    """
    # adj_pair=Counter()
    # for i,j in corpus.items():
    #     token=i.split()
    #     for w in zip(token,token[1:]):
    #         adj_pair[w]+=j
    # best_pair = max(adj_pair)
    # return best_pair
    merges = []

    for _ in range(num_merges):

        # 1. Count adjacent pairs
        adj_pair = Counter()

        for word, freq in corpus.items():
            tokens = word.split()

            for pair in zip(tokens, tokens[1:]):
                adj_pair[pair] += freq

        # Stop if no pairs remain
        if not adj_pair:
            break

        # 2. Find the most frequent pair
        best_pair = max(adj_pair, key=adj_pair.get)

        # 3. Merge the pair everywhere
        new_corpus = {}

        for word, freq in corpus.items():
            tokens = word.split()
            new_tokens = []

            i = 0

            while i < len(tokens):

                if (
                    i < len(tokens) - 1
                    and (tokens[i], tokens[i + 1]) == best_pair
                ):
                    new_tokens.append(tokens[i] + tokens[i + 1])
                    i += 2

                else:
                    new_tokens.append(tokens[i])
                    i += 1

            merged_word = " ".join(new_tokens)

            new_corpus[merged_word] = (
                new_corpus.get(merged_word, 0) + freq
            )

        # Update corpus
        corpus = new_corpus

        # 4. Record merge
        merges.append(best_pair)

    return merges
