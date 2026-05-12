"""Unit tests for the FeaturePrioritizer scoring engine."""

import pytest
import numpy as np
import pandas as pd
from src.prioritizer import FeaturePrioritizer


@pytest.fixture
def sample_data():
    """Minimal DataFrames that exercise the full prioritizer path."""
    df = pd.DataFrame({
        "review_id": [f"r{i}" for i in range(100)],
        "clean_text": [f"review text {i}" for i in range(100)],
        "topic_id": ([0] * 40) + ([1] * 35) + ([2] * 15) + ([-1] * 10),
        "vader_compound": np.random.uniform(-1, 1, 100),
        "pain_score": np.random.uniform(0, 1, 100),
        "sentiment_label": np.random.choice(["POSITIVE", "NEGATIVE", "NEUTRAL"], 100),
        "score": np.random.choice([1, 2, 3, 4, 5], 100),
        "recency_weight": np.random.uniform(0.1, 1.0, 100),
    })

    topic_df = pd.DataFrame({
        "topic_id": [0, 1, 2],
        "topic_size": [40, 35, 15],
        "top_keywords": ["offline, download, play", "ui, navigation, menu", "ads, ad, annoying"],
        "keyword_scores": [[0.9, 0.8, 0.7]] * 3,
    })

    sentiment_summary = pd.DataFrame({
        "topic_id": [0, 1, 2],
        "review_count": [40, 35, 15],
        "mean_sentiment": [-0.5, -0.2, -0.8],
        "mean_pain": [0.7, 0.4, 0.85],
        "pct_negative": [0.7, 0.4, 0.9],
    })

    return df, topic_df, sentiment_summary


class TestFeaturePrioritizer:

    def test_weights_must_sum_to_one(self):
        with pytest.raises(ValueError, match="Weights must sum to 1.0"):
            FeaturePrioritizer(volume_weight=0.5, pain_weight=0.5, urgency_weight=0.5)

    def test_score_returns_dataframe(self, sample_data):
        df, topic_df, sentiment_summary = sample_data
        p = FeaturePrioritizer()
        result = p.score(df, topic_df, sentiment_summary)
        assert isinstance(result, pd.DataFrame)

    def test_score_has_required_columns(self, sample_data):
        df, topic_df, sentiment_summary = sample_data
        p = FeaturePrioritizer()
        result = p.score(df, topic_df, sentiment_summary)
        for col in ["priority_score", "priority_index", "tier", "volume_score", "pain_score"]:
            assert col in result.columns, f"Missing column: {col}"

    def test_priority_index_bounded(self, sample_data):
        df, topic_df, sentiment_summary = sample_data
        p = FeaturePrioritizer()
        result = p.score(df, topic_df, sentiment_summary)
        assert result["priority_index"].between(0, 100).all()

    def test_sorted_descending(self, sample_data):
        df, topic_df, sentiment_summary = sample_data
        p = FeaturePrioritizer()
        result = p.score(df, topic_df, sentiment_summary)
        assert result["priority_score"].is_monotonic_decreasing

    def test_tier_labels_valid(self, sample_data):
        df, topic_df, sentiment_summary = sample_data
        p = FeaturePrioritizer()
        result = p.score(df, topic_df, sentiment_summary)
        valid_tiers = {"Critical", "High Priority", "Should Have", "Monitor"}
        actual = set(result["tier"].dropna().astype(str).unique())
        assert actual.issubset(valid_tiers)

    def test_backlog_top_n(self, sample_data):
        df, topic_df, sentiment_summary = sample_data
        p = FeaturePrioritizer()
        result = p.score(df, topic_df, sentiment_summary)
        backlog = p.backlog(result, top_n=2)
        assert len(backlog) == 2

    def test_high_pain_topic_ranked_first(self, sample_data):
        """Topic 2 has highest pain (0.85) and pct_negative (0.9) — should rank #1."""
        df, topic_df, sentiment_summary = sample_data
        # Force only pain to differentiate (equal volume, zero urgency)
        df["recency_weight"] = 1.0
        p = FeaturePrioritizer(volume_weight=0.0, pain_weight=1.0, urgency_weight=0.0)
        result = p.score(df, topic_df, sentiment_summary)
        top_topic = result.iloc[0]["topic_id"]
        assert top_topic == 2, f"Expected topic 2 (highest pain) at rank 1, got {top_topic}"

    def test_sensitivity_analysis_returns_all_topics(self, sample_data):
        df, topic_df, sentiment_summary = sample_data
        p = FeaturePrioritizer()
        sensitivity = p.sensitivity_analysis(df, topic_df, sentiment_summary)
        assert len(sensitivity) == len(topic_df)
        assert "rank_mean" in sensitivity.columns
        assert "rank_std" in sensitivity.columns

    def test_benchmark_without_score_column(self, sample_data):
        df, topic_df, sentiment_summary = sample_data
        df_no_rating = df.drop(columns=["score"])
        p = FeaturePrioritizer()
        result = p.score(df_no_rating, topic_df, sentiment_summary)
        benchmark = p.benchmark_against_ratings(result, df_no_rating)
        assert "error" in benchmark


class TestTextPreprocessor:

    def test_removes_short_reviews(self):
        from src.preprocessor import TextPreprocessor
        df = pd.DataFrame({"content": ["hi", "a" * 100], "review_id": [1, 2]})
        proc = TextPreprocessor(min_chars=20)
        result = proc.transform(df)
        assert len(result) == 1

    def test_removes_duplicates(self):
        from src.preprocessor import TextPreprocessor
        text = "this is a review that is long enough to pass the filter"
        df = pd.DataFrame({"content": [text, text, text], "review_id": [1, 2, 3]})
        proc = TextPreprocessor(min_chars=10, remove_duplicates=True)
        result = proc.transform(df)
        assert len(result) == 1

    def test_lowercases_text(self):
        from src.preprocessor import TextPreprocessor
        df = pd.DataFrame({"content": ["THIS IS A TEST REVIEW THAT IS LONG ENOUGH"], "review_id": [1]})
        proc = TextPreprocessor(min_chars=10)
        result = proc.transform(df)
        assert result["clean_text"].iloc[0] == result["clean_text"].iloc[0].lower()


class TestSentimentAnalyzer:

    def test_vader_labels_correct_polarity(self):
        from src.sentiment import SentimentAnalyzer
        analyzer = SentimentAnalyzer(use_transformer=False)
        df = pd.DataFrame({
            "clean_text": [
                "i absolutely love this app it is amazing and wonderful",
                "this app is terrible broken garbage i hate it so much",
                "app",
            ],
            "score": [5, 1, 3],
            "topic_id": [0, 0, 0],
        })
        result = analyzer.analyze(df)
        assert result.iloc[0]["sentiment_label"] == "POSITIVE"
        assert result.iloc[1]["sentiment_label"] == "NEGATIVE"

    def test_pain_score_bounded(self):
        from src.sentiment import SentimentAnalyzer
        analyzer = SentimentAnalyzer(use_transformer=False)
        df = pd.DataFrame({
            "clean_text": ["this is a long enough review for testing sentiment analysis pipeline"] * 5,
            "score": [1, 2, 3, 4, 5],
            "topic_id": [0] * 5,
        })
        result = analyzer.analyze(df)
        assert result["pain_score"].between(0, 1).all()
