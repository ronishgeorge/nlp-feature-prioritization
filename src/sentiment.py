"""Dual-layer sentiment analysis: VADER (fast) + transformer (accurate)."""

import numpy as np
import pandas as pd
from tqdm import tqdm


class SentimentAnalyzer:
    """
    Two-tier sentiment pipeline:

    Tier 1 — VADER: rule-based, runs on entire corpus instantly.
              Best for short, informal text with punctuation cues.

    Tier 2 — DistilBERT (optional): fine-tuned transformer for higher accuracy.
              Use on a sample or when Tier 1 confidence is low.
    """

    # Threshold below which we flag a review as low-confidence VADER
    VADER_AMBIGUITY_THRESHOLD = 0.2

    def __init__(self, use_transformer: bool = False, batch_size: int = 64):
        self.use_transformer = use_transformer
        self.batch_size = batch_size
        self._vader = None
        self._pipe = None

    def _load_vader(self):
        if self._vader is None:
            try:
                from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
            except ImportError:
                raise ImportError("Run: pip install vaderSentiment")
            self._vader = SentimentIntensityAnalyzer()
        return self._vader

    def _load_transformer(self):
        if self._pipe is None:
            try:
                from transformers import pipeline
            except ImportError:
                raise ImportError("Run: pip install transformers torch")
            self._pipe = pipeline(
                "sentiment-analysis",
                model="distilbert-base-uncased-finetuned-sst-2-english",
                truncation=True,
                max_length=512,
            )
        return self._pipe

    def analyze(self, df: pd.DataFrame, text_col: str = "clean_text") -> pd.DataFrame:
        """
        Run full sentiment pipeline on a reviews DataFrame.

        Adds columns:
          vader_compound   — [-1, 1] score
          vader_label      — POSITIVE / NEGATIVE / NEUTRAL
          vader_ambiguous  — True if |compound| < threshold
          sentiment_score  — final score (transformer if enabled, else VADER)
          sentiment_label  — final label
          pain_score       — [0, 1] normalized user pain intensity
        """
        out = df.copy()
        out = self._run_vader(out, text_col)

        if self.use_transformer:
            out = self._run_transformer(out, text_col)
            out["sentiment_score"] = out["transformer_score"]
            out["sentiment_label"] = out["transformer_label"]
        else:
            out["sentiment_score"] = out["vader_compound"]
            out["sentiment_label"] = out["vader_label"]

        out["pain_score"] = self._compute_pain(out)
        return out

    def _run_vader(self, df: pd.DataFrame, text_col: str) -> pd.DataFrame:
        analyzer = self._load_vader()
        scores = df[text_col].apply(lambda t: analyzer.polarity_scores(str(t)))
        df["vader_compound"] = scores.apply(lambda s: s["compound"])
        df["vader_pos"] = scores.apply(lambda s: s["pos"])
        df["vader_neg"] = scores.apply(lambda s: s["neg"])
        df["vader_neu"] = scores.apply(lambda s: s["neu"])
        df["vader_label"] = df["vader_compound"].apply(self._vader_label)
        df["vader_ambiguous"] = df["vader_compound"].abs() < self.VADER_AMBIGUITY_THRESHOLD
        return df

    def _run_transformer(self, df: pd.DataFrame, text_col: str) -> pd.DataFrame:
        pipe = self._load_transformer()
        texts = df[text_col].tolist()
        results = []

        for i in tqdm(range(0, len(texts), self.batch_size), desc="Transformer sentiment"):
            batch = texts[i : i + self.batch_size]
            preds = pipe(batch)
            results.extend(preds)

        df["transformer_label"] = [r["label"] for r in results]
        raw_score = [r["score"] for r in results]
        # Convert to [-1, 1]: POSITIVE→+score, NEGATIVE→-score
        df["transformer_score"] = [
            s if label == "POSITIVE" else -s
            for s, label in zip(raw_score, df["transformer_label"])
        ]
        return df

    @staticmethod
    def _vader_label(compound: float) -> str:
        if compound >= 0.05:
            return "POSITIVE"
        if compound <= -0.05:
            return "NEGATIVE"
        return "NEUTRAL"

    @staticmethod
    def _compute_pain(df: pd.DataFrame) -> pd.Series:
        """
        Pain = intensity of negative sentiment, normalized to [0, 1].

        Uses compound score (or star rating if available) as signal.
        Low star rating + high negative sentiment = high pain.
        """
        # Start from VADER negative pole: map [-1, 0] → [1, 0]
        pain = (-df["vader_compound"]).clip(lower=0)

        # Amplify with star rating if present (1-star = more pain)
        if "score" in df.columns:
            rating_norm = (5 - df["score"].fillna(3)).clip(0, 4) / 4
            pain = 0.6 * pain + 0.4 * rating_norm

        return pain.clip(0, 1).round(4)

    def topic_sentiment_summary(
        self, df: pd.DataFrame, topic_col: str = "topic_id"
    ) -> pd.DataFrame:
        """Aggregate sentiment and pain scores by topic."""
        return (
            df[df[topic_col] != -1]
            .groupby(topic_col)
            .agg(
                review_count=("vader_compound", "count"),
                mean_sentiment=("sentiment_score", "mean"),
                mean_pain=("pain_score", "mean"),
                pct_negative=(
                    "sentiment_label",
                    lambda x: (x == "NEGATIVE").mean(),
                ),
            )
            .round(4)
            .reset_index()
        )
