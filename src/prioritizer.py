"""
Feature Prioritization Engine.

Scores topics using a weighted formula analogous to RICE/ICE frameworks
used in product management, but grounded in NLP-derived signals:

    Priority = Volume × Pain × Urgency × (1 - Satisfaction)

Where:
    Volume    = share of reviews mentioning this topic
    Pain      = mean negative sentiment intensity for the topic
    Urgency   = recency-weighted volume (recent complaints score higher)
    Satisfaction = share of POSITIVE reviews (high sat dampens priority)
"""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


class FeaturePrioritizer:
    """
    Transforms topic + sentiment data into a ranked feature backlog.

    Mirrors the logic PMs use in RICE scoring but derives all signals
    automatically from user-generated text.
    """

    def __init__(
        self,
        volume_weight: float = 0.35,
        pain_weight: float = 0.40,
        urgency_weight: float = 0.25,
    ):
        if not np.isclose(volume_weight + pain_weight + urgency_weight, 1.0):
            raise ValueError("Weights must sum to 1.0")
        self.volume_weight = volume_weight
        self.pain_weight = pain_weight
        self.urgency_weight = urgency_weight

    def score(
        self,
        df: pd.DataFrame,
        topic_df: pd.DataFrame,
        sentiment_summary: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Compute priority scores for all topics.

        Args:
            df: Full reviews DataFrame with topic_id, recency_weight, sentiment columns
            topic_df: Output of TopicModeler.get_topic_df()
            sentiment_summary: Output of SentimentAnalyzer.topic_sentiment_summary()

        Returns:
            DataFrame sorted by priority_score descending, with all signal columns.
        """
        merged = topic_df.merge(sentiment_summary, on="topic_id", how="left")

        total_reviews = len(df[df["topic_id"] != -1])
        merged["volume_score"] = merged["topic_size"] / total_reviews

        merged["pain_score"] = merged["mean_pain"].fillna(0)

        # Urgency: mean recency_weight for reviews in each topic
        if "recency_weight" in df.columns:
            urgency = (
                df[df["topic_id"] != -1]
                .groupby("topic_id")["recency_weight"]
                .mean()
                .rename("urgency_score")
                .reset_index()
            )
            merged = merged.merge(urgency, on="topic_id", how="left")
        else:
            merged["urgency_score"] = 1.0

        merged["satisfaction"] = 1 - merged["pct_negative"].fillna(0)

        # Core priority formula
        merged["priority_score"] = (
            (
                self.volume_weight * merged["volume_score"]
                + self.pain_weight * merged["pain_score"]
                + self.urgency_weight * merged["urgency_score"]
            )
            * (1 - merged["satisfaction"])
            * 100
        ).round(3)

        # Normalize to 0–100 scale for interpretability
        max_score = merged["priority_score"].max()
        if max_score > 0:
            merged["priority_index"] = (
                (merged["priority_score"] / max_score) * 100
            ).round(1)
        else:
            merged["priority_index"] = 0.0

        # Human-readable tier labels (MoSCoW-inspired)
        merged["tier"] = pd.cut(
            merged["priority_index"],
            bins=[-1, 25, 50, 75, 101],
            labels=["Monitor", "Should Have", "High Priority", "Critical"],
        )

        return merged.sort_values("priority_score", ascending=False).reset_index(drop=True)

    def backlog(self, scored_df: pd.DataFrame, top_n: int = 15) -> pd.DataFrame:
        """Return a clean, PM-readable feature backlog table."""
        cols = [
            "topic_id",
            "top_keywords",
            "topic_size",
            "priority_index",
            "tier",
            "volume_score",
            "pain_score",
            "urgency_score",
            "pct_negative",
            "mean_sentiment",
        ]
        available = [c for c in cols if c in scored_df.columns]
        return scored_df[available].head(top_n)

    def benchmark_against_ratings(
        self, scored_df: pd.DataFrame, df: pd.DataFrame
    ) -> dict:
        """
        Validate priority scores by checking Spearman correlation with
        mean star rating (lower rating = higher expected priority).

        A strong negative correlation confirms the scoring is sensible.
        """
        if "score" not in df.columns:
            return {"error": "No star rating column in reviews DataFrame."}

        rating_by_topic = (
            df[df["topic_id"] != -1]
            .groupby("topic_id")["score"]
            .mean()
            .rename("mean_rating")
            .reset_index()
        )
        merged = scored_df.merge(rating_by_topic, on="topic_id", how="inner")
        if len(merged) < 5:
            return {"error": "Not enough topics for correlation."}

        corr, pval = spearmanr(merged["priority_score"], -merged["mean_rating"])
        return {
            "spearman_r": round(corr, 4),
            "p_value": round(pval, 4),
            "n_topics": len(merged),
            "interpretation": (
                "Strong alignment with ratings" if corr > 0.5 else
                "Moderate alignment" if corr > 0.3 else
                "Weak alignment — consider tuning weights"
            ),
        }

    def sensitivity_analysis(
        self,
        df: pd.DataFrame,
        topic_df: pd.DataFrame,
        sentiment_summary: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Run priority scoring across a grid of weight combinations.
        Returns rank stability — topics that rank high regardless of weights
        are the most robust recommendations.
        """
        configs = [
            (0.33, 0.34, 0.33),
            (0.50, 0.30, 0.20),
            (0.20, 0.60, 0.20),
            (0.20, 0.30, 0.50),
            (0.40, 0.40, 0.20),
        ]

        rank_frames = []
        for v, p, u in configs:
            priori = FeaturePrioritizer(v, p, u)
            scored = priori.score(df, topic_df, sentiment_summary)
            scored["rank"] = range(1, len(scored) + 1)
            rank_frames.append(
                scored[["topic_id", "top_keywords", "rank"]].rename(
                    columns={"rank": f"rank_{v}_{p}_{u}"}
                )
            )

        result = rank_frames[0][["topic_id", "top_keywords"]]
        for frame in rank_frames:
            result = result.merge(frame.drop(columns=["top_keywords"]), on="topic_id")

        rank_cols = [c for c in result.columns if c.startswith("rank_")]
        result["rank_mean"] = result[rank_cols].mean(axis=1).round(1)
        result["rank_std"] = result[rank_cols].std(axis=1).round(2)

        return result.sort_values("rank_mean")
