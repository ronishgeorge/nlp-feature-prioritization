"""Visualization utilities for the VoiceIQ prioritization pipeline."""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

FIGURES_DIR = Path("reports/figures")
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

PALETTE = {
    "Critical": "#d62728",
    "High Priority": "#ff7f0e",
    "Should Have": "#1f77b4",
    "Monitor": "#aec7e8",
}


class Visualizer:

    @staticmethod
    def priority_matrix(scored_df: pd.DataFrame, save: bool = True):
        """
        Bubble chart: Volume (x) vs Pain (y), bubble size = priority_index.
        Color-coded by tier. This is the flagship PM deliverable.
        """
        df = scored_df[scored_df["topic_id"] != -1].copy()
        tier_colors = df["tier"].map(PALETTE).fillna("#aec7e8")

        fig, ax = plt.subplots(figsize=(12, 8))
        scatter = ax.scatter(
            df["volume_score"] * 100,
            df["pain_score"] * 100,
            s=df["priority_index"] * 8 + 20,
            c=tier_colors,
            alpha=0.75,
            edgecolors="white",
            linewidths=0.8,
        )

        for _, row in df.iterrows():
            label = row["top_keywords"].split(",")[0].strip()
            ax.annotate(
                label,
                xy=(row["volume_score"] * 100, row["pain_score"] * 100),
                xytext=(5, 5),
                textcoords="offset points",
                fontsize=7.5,
                alpha=0.85,
            )

        ax.set_xlabel("Volume Score (% of reviews mentioning topic)", fontsize=11)
        ax.set_ylabel("Pain Score (normalized negative sentiment)", fontsize=11)
        ax.set_title("Feature Priority Matrix\n(bubble size = Priority Index)", fontsize=13, fontweight="bold")

        patches = [mpatches.Patch(color=v, label=k) for k, v in PALETTE.items()]
        ax.legend(handles=patches, title="Tier", loc="upper left", fontsize=9)
        ax.grid(True, linestyle="--", alpha=0.4)

        plt.tight_layout()
        if save:
            path = FIGURES_DIR / "priority_matrix.png"
            fig.savefig(path, dpi=150)
            print(f"Saved → {path}")
        return fig

    @staticmethod
    def backlog_bar(scored_df: pd.DataFrame, top_n: int = 15, save: bool = True):
        """Horizontal bar chart of top N features by priority index."""
        df = scored_df.head(top_n).copy()
        df["label"] = df["top_keywords"].str.split(",").str[0].str.strip()
        df = df.sort_values("priority_index")
        colors = df["tier"].map(PALETTE).fillna("#aec7e8")

        fig, ax = plt.subplots(figsize=(10, 6))
        bars = ax.barh(df["label"], df["priority_index"], color=colors, edgecolor="white")

        for bar, val in zip(bars, df["priority_index"]):
            ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
                    f"{val:.1f}", va="center", fontsize=8)

        ax.set_xlabel("Priority Index (0–100)", fontsize=11)
        ax.set_title(f"Top {top_n} Feature Requests by Priority", fontsize=13, fontweight="bold")

        patches = [mpatches.Patch(color=v, label=k) for k, v in PALETTE.items()]
        ax.legend(handles=patches, title="Tier", loc="lower right", fontsize=9)
        ax.set_xlim(0, df["priority_index"].max() * 1.12)

        plt.tight_layout()
        if save:
            path = FIGURES_DIR / "backlog_bar.png"
            fig.savefig(path, dpi=150)
            print(f"Saved → {path}")
        return fig

    @staticmethod
    def sentiment_distribution(df: pd.DataFrame, save: bool = True):
        """KDE + histogram of VADER compound scores across all reviews."""
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))

        sns.histplot(
            df["vader_compound"], bins=50, kde=True, ax=axes[0],
            color="#1f77b4", edgecolor="white", linewidth=0.4,
        )
        axes[0].axvline(0, color="red", linestyle="--", alpha=0.6, label="Neutral")
        axes[0].set_title("Sentiment Score Distribution (VADER)")
        axes[0].set_xlabel("Compound Score")
        axes[0].legend()

        label_counts = df["sentiment_label"].value_counts()
        colors_pie = ["#2ca02c", "#d62728", "#ff7f0e"]
        axes[1].pie(
            label_counts.values,
            labels=label_counts.index,
            autopct="%1.1f%%",
            colors=colors_pie[:len(label_counts)],
            startangle=90,
        )
        axes[1].set_title("Review Sentiment Breakdown")

        plt.suptitle("Sentiment Overview", fontsize=13, fontweight="bold")
        plt.tight_layout()
        if save:
            path = FIGURES_DIR / "sentiment_distribution.png"
            fig.savefig(path, dpi=150)
            print(f"Saved → {path}")
        return fig

    @staticmethod
    def topic_heatmap(
        df: pd.DataFrame, scored_df: pd.DataFrame, top_n: int = 15, save: bool = True
    ):
        """
        Heatmap: topics (rows) × sentiment signals (cols).
        Reveals which topics are noisy vs. clear pain points.
        """
        top_ids = scored_df.head(top_n)["topic_id"].tolist()
        labels = dict(zip(scored_df["topic_id"], scored_df["top_keywords"].str.split(",").str[0].str.strip()))

        sub = df[df["topic_id"].isin(top_ids)].copy()
        topic_stats = (
            sub.groupby("topic_id")
            .agg(
                pain=("pain_score", "mean"),
                sentiment=("vader_compound", "mean"),
                pct_neg=("vader_label", lambda x: (x == "NEGATIVE").mean()),
                recency=("recency_weight", "mean") if "recency_weight" in sub.columns else ("vader_compound", lambda x: 0),
            )
            .reindex(top_ids)
        )
        topic_stats.index = [labels.get(i, str(i)) for i in topic_stats.index]

        fig, ax = plt.subplots(figsize=(9, 7))
        sns.heatmap(
            topic_stats,
            annot=True, fmt=".2f", cmap="RdYlGn_r",
            linewidths=0.5, ax=ax, cbar_kws={"shrink": 0.8},
        )
        ax.set_title(f"Topic Signal Heatmap (Top {top_n})", fontsize=13, fontweight="bold")
        plt.tight_layout()
        if save:
            path = FIGURES_DIR / "topic_heatmap.png"
            fig.savefig(path, dpi=150)
            print(f"Saved → {path}")
        return fig

    @staticmethod
    def sensitivity_plot(sensitivity_df: pd.DataFrame, top_n: int = 10, save: bool = True):
        """Show rank stability across different weight configurations."""
        df = sensitivity_df.head(top_n).copy()
        rank_cols = [c for c in df.columns if c.startswith("rank_")]
        df["label"] = df["top_keywords"].str.split(",").str[0].str.strip()

        fig, ax = plt.subplots(figsize=(10, 5))
        for _, row in df.iterrows():
            ax.plot(range(len(rank_cols)), row[rank_cols].values, marker="o", alpha=0.7)
            ax.text(len(rank_cols) - 0.8, row[rank_cols].iloc[-1], row["label"], fontsize=8)

        ax.set_xticks(range(len(rank_cols)))
        ax.set_xticklabels(
            [c.replace("rank_", "V/P/U=") for c in rank_cols], rotation=30, fontsize=8
        )
        ax.set_ylabel("Rank (lower = higher priority)")
        ax.set_title("Rank Stability Across Weight Configurations", fontsize=13, fontweight="bold")
        ax.invert_yaxis()
        ax.grid(True, linestyle="--", alpha=0.3)
        plt.tight_layout()
        if save:
            path = FIGURES_DIR / "sensitivity_plot.png"
            fig.savefig(path, dpi=150)
            print(f"Saved → {path}")
        return fig
