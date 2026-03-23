from typing import List, Tuple
from src.word2vec.vocabulary import Vocabulary
from utils.math_utils import _sigmoid
import numpy as np
import time
import random
import pickle


class Word2Vec:
    """
    Skip-gram with Negative Sampling.

    Parameters
    ----------
    vocab_size : V   — number of words in vocabulary
    embed_dim  : D   — dimensionality of word vectors
    n_negatives: K   — negative samples per positive pair
    lr         : η   — initial learning rate

    Weight matrices
    ---------------
    W_in  : (V, D)  — input  / centre-word embeddings
    W_out : (V, D)  — output / context-word embeddings

    Initialisation: W_in ~ Uniform(−0.5/D, 0.5/D), W_out = 0.
    """

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 100,
        n_negatives: int = 5,
        lr: float = 0.025,
    ) -> None:
        self.V = vocab_size
        self.D = embed_dim
        self.K = n_negatives
        self.lr = lr
        self.lr0 = lr

        scale = 0.5 / embed_dim
        self.W_in  = np.random.uniform(-scale, scale, (vocab_size, embed_dim))
        self.W_out = np.zeros((vocab_size, embed_dim), dtype=np.float64)

    def train_pair(
        self,
        centre: int,
        context: int,
        negatives: np.ndarray,
    ) -> float:

        v_c = self.W_in[centre]                    # (D,)  centre embedding
        u_o = self.W_out[context]                  # (D,)  context embedding
        U_neg = self.W_out[negatives]              # (K, D) negative embeddings

        # ---- Forward pass ------------------------------------------------
        # Positive score and its sigmoid
        s_o = np.dot(u_o, v_c)                     # scalar
        sig_o = _sigmoid(s_o)                      # σ(u_o · v_c)

        # Negative scores and their sigmoids
        s_neg = U_neg @ v_c                        # (K,)
        sig_neg = _sigmoid(s_neg)                  # σ(u_k · v_c) for each k

        # Loss  J = −log σ(s_o) − Σ_k log σ(−s_k)
        loss = -np.log(sig_o + 1e-10) - np.sum(np.log(1.0 - sig_neg + 1e-10))

        # Gradient computation - formulas from Mikolov 2013
        # ∂J/∂v_c = (σ(s_o) − 1) u_o  +  Σ_k σ(s_k) u_k
        err_o   = sig_o - 1.0                      # scalar
        err_neg = sig_neg                          # (K,)

        grad_v_c = err_o * u_o + err_neg @ U_neg   # (D,)

        # ∂J/∂u_o = (σ(s_o) − 1) v_c
        grad_u_o = err_o * v_c                     # (D,)

        # ∂J/∂u_k = σ(s_k) v_c  for each k
        grad_U_neg = np.outer(err_neg, v_c)        # (K, D)

        # ---- parameters update --------------------------------------------------
        self.W_in[centre]   -= self.lr * grad_v_c
        self.W_out[context] -= self.lr * grad_u_o
        self.W_out[negatives] -= self.lr * grad_U_neg

        return float(loss)

    def train(
        self,
        pairs: List[Tuple[int, int]],
        vocab: Vocabulary,
        epochs: int = 3,
        log_every: int = 100_000,
    ) -> List[float]:
        """
        Iterate over (centre, context) pairs for `epochs` epochs.

        Learning rate decays linearly to lr0 / 100 over all updates.
        """
        total_pairs = len(pairs) * epochs
        update_count = 0
        loss_history: List[float] = []
        running_loss = 0.0
        t0 = time.time()

        for epoch in range(1, epochs + 1):
            random.shuffle(pairs)

            for centre, context in pairs:
                # Linearly decay learning rate
                self.lr = self.lr0 * max(
                    0.0001,
                    1.0 - update_count / total_pairs
                )

                negatives = vocab.negative_sample(
                    self.K, exclude=(centre, context)
                )
                if len(negatives) < self.K:
                    continue  # skip if vocab too small

                loss = self.train_pair(centre, context, negatives)
                running_loss += loss
                update_count += 1

                if update_count % log_every == 0:
                    avg = running_loss / log_every
                    elapsed = time.time() - t0
                    pct = 100 * update_count / total_pairs
                    print(
                        f"  epoch={epoch}  {pct:5.1f}%  "
                        f"loss={avg:.4f}  lr={self.lr:.5f}  "
                        f"t={elapsed:.0f}s"
                    )
                    loss_history.append(avg)
                    running_loss = 0.0

        print(f"Training complete. {update_count:,} updates in {time.time()-t0:.1f}s")
        return loss_history


    def get_vector(self, word: str, vocab: Vocabulary) -> np.ndarray:
        idx = vocab.w2i[word]
        return self.W_in[idx]

    def most_similar(
        self,
        word: str,
        vocab: Vocabulary,
        top_n: int = 10,
    ) -> List[Tuple[str, float]]:
        """Cosine-similarity nearest neighbours."""
        v = self.get_vector(word, vocab)
        v_norm = v / (np.linalg.norm(v) + 1e-10)

        norms = np.linalg.norm(self.W_in, axis=1, keepdims=True) + 1e-10
        sims = self.W_in @ v_norm / norms[:, 0]  # (V,)

        top = np.argsort(-sims)[1 : top_n + 1]
        return [(vocab.i2w[i], float(sims[i])) for i in top]

    def analogy(
        self,
        pos1: str,
        neg1: str,
        pos2: str,
        vocab: Vocabulary,
        top_n: int = 5,
    ) -> List[Tuple[str, float]]:
        """
        Solve: pos1 - neg1 + pos2 = ?
        Classic example: king - man + woman ~ queen
        """
        def _v(w: str) -> np.ndarray:
            v = self.get_vector(w, vocab)
            return v / (np.linalg.norm(v) + 1e-10)

        query = _v(pos1) - _v(neg1) + _v(pos2)
        query /= np.linalg.norm(query) + 1e-10

        norms = np.linalg.norm(self.W_in, axis=1, keepdims=True) + 1e-10
        sims = self.W_in @ query / norms[:, 0]

        exclude = {vocab.w2i.get(w) for w in (pos1, neg1, pos2)}
        results = []
        for i in np.argsort(-sims):
            if i not in exclude:
                results.append((vocab.i2w[i], float(sims[i])))
            if len(results) == top_n:
                break
        return results

    def save(self, path: str, vocab: Vocabulary) -> None:
        with open(path, "wb") as f:
            pickle.dump({"W_in": self.W_in, "W_out": self.W_out,
                         "vocab": vocab}, f)
        print(f"Saved → {path}")

    @classmethod
    def load(cls, path: str) -> Tuple["Word2Vec", Vocabulary]:
        with open(path, "rb") as f:
            d = pickle.load(f)
        vocab = d["vocab"]
        model = cls(vocab.size)
        model.W_in  = d["W_in"]
        model.W_out = d["W_out"]
        return model, vocab