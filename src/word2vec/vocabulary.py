from collections import Counter
from typing import List, Tuple
import numpy as np


class Vocabulary:
    """
    Builds word to index mappings and the noise distribution for negative
    sampling.

    Subsampling (Mikolov 2013, §2.3)
    ---------------------------------
    Frequent words are down-sampled with probability:

        P_discard(w) = 1 − sqrt(t / freq(w))

    where t is a threshold (here 1e-3).
    This speeds up training and improves quality of rare-word embeddings
    because frequent words (e.g. "the") carry little information per
    occurrence.
    """

    def __init__(
        self,
        tokens: List[str],
        min_count: int = 5,
        subsample_t: float = 1e-3,
    ) -> None:
        counts = Counter(tokens)
        counts = {w: c for w, c in counts.items() if c >= min_count}

        self.w2i: dict[str, int] = {}
        self.i2w: list[str] = []
        self.freq: np.ndarray  # raw counts

        for w, _ in sorted(counts.items(), key=lambda x: -x[1]):
            self.w2i[w] = len(self.i2w)
            self.i2w.append(w)

        freq_arr = np.array([counts[w] for w in self.i2w], dtype=np.float64)
        self.freq = freq_arr
        self.total = freq_arr.sum()

        # subsampling probabilities: prob of *keeping* a token
        # make sure to be between 0 and 1, and that very frequent words have low keep_prob
        # this is also like that because it is probability of keeping, so 1 - discard_probability
        frac = freq_arr / self.total
        self.keep_prob = np.minimum(
            1.0, np.sqrt(subsample_t / frac)
        )

        # noise distribution P_n(w) ∝ freq(w)^(3/4)
        # taken from Mikolov 2013, §3.2.  The exponent 3/4 was found to work well in practice, as 
        # it prevents the most frequent words from completely dominating the negative samples
        noise = freq_arr ** 0.75
        self.noise_probs = noise / noise.sum()

        self.size = len(self.i2w)
        print(
            f"Vocabulary: {self.size:,} words "
            f"(min_count={min_count}, total tokens={int(self.total):,})"
        )

    def encode(self, tokens: List[str]) -> List[int]:
        # convert tokens to indices, dropping out of vocabulary and subsampled words

        # initialize random generator for subsampling, rng.random() gives float in [0, 1)
        rng = np.random.default_rng()
        indices = []
        for t in tokens:
            if t not in self.w2i:
                continue
            idx = self.w2i[t]
            if rng.random() < self.keep_prob[idx]:
                indices.append(idx)
        return indices

    def negative_sample(
        self, k: int, exclude: Tuple[int, ...] = ()
    ) -> np.ndarray:
        # draw k negative samples from the noise distribution
        samples = np.random.choice(self.size, size=k * 2, p=self.noise_probs)
        samples = samples[~np.isin(samples, exclude)]
        return samples[:k]
