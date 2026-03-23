import urllib.request
from typing import List, Tuple
import random
import os


def fetch_text8(path: str = "text8.txt") -> str:
    # download the text8 corpus, first 100M chars of Wikipedia
    url = "http://mattmahoney.net/dc/text8.zip"
    zip_path = "text8.zip"
    if not os.path.exists(path):
        print(f"Downloading text8 from {url} …")
        urllib.request.urlretrieve(url, zip_path)
        import zipfile
        with zipfile.ZipFile(zip_path) as zf:
            with zf.open("text8") as f:
                text = f.read().decode("utf-8")
        with open(path, "w") as f:
            f.write(text)
        os.remove(zip_path)
        print("Done.")
    else:
        with open(path) as f:
            text = f.read()
    return text


def tiny_corpus() -> str:
    sentences = [
        "the king loves the queen", "the queen loves the king",
        "the man loves the woman", "the woman loves the man",
        "the king is a man", "the queen is a woman",
        "paris is to france as berlin is to germany",
        "the dog barked at the cat", "the cat ran from the dog",
        "a rose is a flower", "a daisy is a flower",
        "the sun rises in the east", "the sun sets in the west",
        "the moon orbits the earth", "the earth orbits the sun",
        "fish swim in the sea", "birds fly in the sky",
        "the boy plays football", "the girl plays tennis",
        "i love machine learning", "natural language processing is great",
        "neural networks learn representations of words",
        "word embeddings capture semantic meaning",
        "king minus man plus woman equals queen"
    ]
    
    full_list = sentences * 5
    
    random.shuffle(full_list)
    
    return " ".join(full_list)

def generate_skipgram_pairs(
    indices: List[int],
    window: int = 5,
) -> List[Tuple[int, int]]:
    # generate skip-gram pairs (centre, context) from the list of token indices
    pairs: List[Tuple[int, int]] = []
    n = len(indices)
    for i, centre in enumerate(indices):

        # initialize the window
        w = random.randint(1, window)

        # make sure to stay within bounds of the list, and skip the centre word itself
        lo = max(0, i - w)
        hi = min(n - 1, i + w)
        for j in range(lo, hi + 1):
            if j != i:
                pairs.append((centre, indices[j]))
    return pairs
