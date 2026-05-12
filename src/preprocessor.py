"""Text cleaning and preprocessing pipeline for app reviews."""

import re
import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_HTML_RE = re.compile(r"<[^>]+>")
_EMOJI_RE = re.compile(
    "["
    "\U0001F600-\U0001F64F"
    "\U0001F300-\U0001F5FF"
    "\U0001F680-\U0001F6FF"
    "\U0001F1E0-\U0001F1FF"
    "\U00002702-\U000027B0"
    "\U000024C2-\U0001F251"
    "]+",
    flags=re.UNICODE,
)
_WHITESPACE_RE = re.compile(r"\s+")
_REPEAT_RE = re.compile(r"(.)\1{3,}")


class TextPreprocessor(BaseEstimator, TransformerMixin):
    """
    Clean and normalize raw app review text.

    Steps applied in order:
      1. Drop nulls / very short reviews
      2. Remove HTML tags
      3. Strip URLs
      4. Remove emojis (preserve text meaning)
      5. Lowercase
      6. Collapse repeated characters (e.g. "soooo" → "soo")
      7. Collapse whitespace
      8. Length filter
    """

    def __init__(
        self,
        min_chars: int = 20,
        max_chars: int = 2000,
        remove_duplicates: bool = True,
    ):
        self.min_chars = min_chars
        self.max_chars = max_chars
        self.remove_duplicates = remove_duplicates

    def fit(self, X, y=None):
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Clean a reviews DataFrame in-place.

        Expects a 'content' column; adds 'clean_text'.
        Returns only rows that pass all filters.
        """
        out = df.copy()
        out = out.dropna(subset=["content"])
        out["clean_text"] = out["content"].astype(str).apply(self._clean)
        out = out[out["clean_text"].str.len().between(self.min_chars, self.max_chars)]

        if self.remove_duplicates:
            out = out.drop_duplicates(subset=["clean_text"])

        out = out.reset_index(drop=True)
        print(
            f"Preprocessed: {len(df):,} → {len(out):,} reviews "
            f"({len(df) - len(out):,} removed)"
        )
        return out

    @staticmethod
    def _clean(text: str) -> str:
        text = _HTML_RE.sub(" ", text)
        text = _URL_RE.sub(" ", text)
        text = _EMOJI_RE.sub(" ", text)
        text = text.lower()
        text = _REPEAT_RE.sub(r"\1\1", text)
        text = _WHITESPACE_RE.sub(" ", text).strip()
        return text

    def get_stats(self, df: pd.DataFrame) -> dict:
        """Return descriptive stats on review length distribution."""
        lengths = df["clean_text"].str.len()
        return {
            "count": len(df),
            "mean_chars": round(lengths.mean(), 1),
            "median_chars": lengths.median(),
            "p25": lengths.quantile(0.25),
            "p75": lengths.quantile(0.75),
            "p95": lengths.quantile(0.95),
        }

    def add_time_features(self, df: pd.DataFrame, date_col: str = "at") -> pd.DataFrame:
        """Append recency-based features used by the prioritizer."""
        out = df.copy()
        if date_col not in out.columns:
            return out

        out[date_col] = pd.to_datetime(out[date_col], errors="coerce")
        now = pd.Timestamp.now(tz="UTC")

        # Normalize to UTC if needed
        if out[date_col].dt.tz is None:
            out[date_col] = out[date_col].dt.tz_localize("UTC")

        out["days_ago"] = (now - out[date_col]).dt.days.clip(lower=0)
        out["recency_weight"] = np.exp(-out["days_ago"] / 180)  # 6-month half-life
        return out
