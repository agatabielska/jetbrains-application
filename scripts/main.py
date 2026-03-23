from __future__ import annotations

import random
from src.word2vec.model import Word2Vec
from src.word2vec.vocabulary import Vocabulary
from src.word2vec.data import fetch_text8, tiny_corpus, generate_skipgram_pairs

import numpy as np


def main() -> None:
    random.seed(42)
    np.random.seed(42)


    # text loading
    # below if false, then used tiny hardcoded corpus
    # if true, then downloaded text8 corpus (first 100M chars of Wikipedia)
    USE_TEXT8 = False
    if USE_TEXT8:
        raw = fetch_text8()
    else:
        raw = tiny_corpus()

    # basic "tokenization": split on whitespace and lowercased
    tokens = raw.lower().split()
    tokens = tokens[:1000000]  # use only first 100k tokens for faster training
    print(f"Total tokens: {len(tokens):,}")

    vocab = Vocabulary(tokens, min_count=3 if not USE_TEXT8 else 5,
                       subsample_t=1e-3)
    indices = vocab.encode(tokens)
    print(f"Tokens after subsampling: {len(indices):,}")

    print("Generating skip-gram pairs …")
    pairs = generate_skipgram_pairs(indices, window=5)
    print(f"Training pairs: {len(pairs):,}")

    model = Word2Vec(
        vocab_size=vocab.size,
        embed_dim=100,
        n_negatives=5,
        lr=0.025,
    )

    model.train(pairs, vocab, epochs=5, log_every=50_000)


    # some testing
    print("\n=== Nearest neighbours ===")
    probe_words = ["king", "woman", "france", "love", "dog", "sun"]
    for word in probe_words:
        if word not in vocab.w2i:
            continue
        neighbours = model.most_similar(word, vocab, top_n=7)
        nbr_str = ", ".join(f"{w}({s:.3f})" for w, s in neighbours)
        print(f"  {word:12s} → {nbr_str}")

    print("\n=== Analogy: king − man + woman = ? ===")
    for trio in [("king", "man", "woman"), ("france", "paris", "berlin")]:
        if all(w in vocab.w2i for w in trio):
            res = model.analogy(*trio, vocab=vocab, top_n=5)
            print(f"  {trio[0]} − {trio[1]} + {trio[2]}:")
            for w, s in res:
                print(f"    {w} ({s:.3f})")

    model.save("word2vec.pkl", vocab)


if __name__ == "__main__":
    main()