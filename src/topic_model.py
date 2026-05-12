"""BERTopic wrapper for discovering feature request topics from reviews."""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional


class TopicModeler:
    """
    Wraps BERTopic with sensible defaults for short app-review text.

    Uses:
      - Sentence-BERT embeddings (all-MiniLM-L6-v2, fast + accurate)
      - UMAP for dimensionality reduction
      - HDBSCAN for density-based clustering (handles noise well)
      - c-TF-IDF for topic keyword extraction
    """

    def __init__(
        self,
        embedding_model: str = "all-MiniLM-L6-v2",
        min_topic_size: int = 30,
        nr_topics: str | int = "auto",
        n_gram_range: tuple[int, int] = (1, 2),
        seed: int = 42,
    ):
        self.embedding_model = embedding_model
        self.min_topic_size = min_topic_size
        self.nr_topics = nr_topics
        self.n_gram_range = n_gram_range
        self.seed = seed
        self._model = None
        self._embeddings: Optional[np.ndarray] = None

    def _build_model(self):
        try:
            from bertopic import BERTopic
            from sentence_transformers import SentenceTransformer
            from umap import UMAP
            from hdbscan import HDBSCAN
            from sklearn.feature_extraction.text import CountVectorizer
        except ImportError as e:
            raise ImportError(f"Missing dependency: {e}. Run: pip install -r requirements.txt")

        umap_model = UMAP(
            n_neighbors=15,
            n_components=5,
            min_dist=0.0,
            metric="cosine",
            random_state=self.seed,
        )
        hdbscan_model = HDBSCAN(
            min_cluster_size=self.min_topic_size,
            metric="euclidean",
            cluster_selection_method="eom",
            prediction_data=True,
        )
        vectorizer = CountVectorizer(
            ngram_range=self.n_gram_range,
            stop_words="english",
            min_df=5,
        )
        sentence_model = SentenceTransformer(self.embedding_model)

        self._model = BERTopic(
            embedding_model=sentence_model,
            umap_model=umap_model,
            hdbscan_model=hdbscan_model,
            vectorizer_model=vectorizer,
            nr_topics=self.nr_topics,
            calculate_probabilities=True,
            verbose=True,
        )
        return self._model

    def fit(self, texts: list[str]) -> "TopicModeler":
        """Fit BERTopic on a list of review texts."""
        model = self._build_model()
        self._topics, self._probs = model.fit_transform(texts)
        self._texts = texts
        return self

    def get_topic_df(self) -> pd.DataFrame:
        """Return a DataFrame of topics with their top keywords and sizes."""
        if self._model is None:
            raise RuntimeError("Call fit() first.")

        info = self._model.get_topic_info()
        info = info[info["Topic"] != -1].copy()  # drop outlier cluster

        rows = []
        for _, row in info.iterrows():
            topic_id = row["Topic"]
            keywords = self._model.get_topic(topic_id)
            rows.append(
                {
                    "topic_id": topic_id,
                    "topic_size": row["Count"],
                    "top_keywords": ", ".join([kw for kw, _ in keywords[:8]]),
                    "keyword_scores": [score for _, score in keywords[:8]],
                }
            )
        return pd.DataFrame(rows).sort_values("topic_size", ascending=False)

    def assign_topics(self, df: pd.DataFrame, text_col: str = "clean_text") -> pd.DataFrame:
        """Assign topic IDs and probabilities back to the reviews DataFrame."""
        if self._model is None:
            raise RuntimeError("Call fit() first.")
        out = df.copy()
        out["topic_id"] = self._topics
        out["topic_prob"] = (
            self._probs.max(axis=1) if self._probs.ndim > 1 else self._probs
        )
        return out

    def coherence_score(self, texts: list[str]) -> float:
        """
        Compute C_v topic coherence using gensim.
        Higher is better; >0.55 is generally considered good.
        """
        try:
            from gensim.models.coherencemodel import CoherenceModel
            from gensim.corpora import Dictionary
        except ImportError:
            raise ImportError("Run: pip install gensim")

        tokenized = [t.split() for t in texts]
        dictionary = Dictionary(tokenized)
        topic_words = [
            [kw for kw, _ in self._model.get_topic(tid)[:10]]
            for tid in self._model.get_topics()
            if tid != -1
        ]
        cm = CoherenceModel(
            topics=topic_words,
            texts=tokenized,
            dictionary=dictionary,
            coherence="c_v",
        )
        return round(cm.get_coherence(), 4)

    def save(self, path: str):
        if self._model is None:
            raise RuntimeError("Nothing to save — call fit() first.")
        self._model.save(path)
        print(f"Model saved → {path}")

    @classmethod
    def load(cls, path: str) -> "TopicModeler":
        from bertopic import BERTopic
        instance = cls()
        instance._model = BERTopic.load(path)
        return instance
