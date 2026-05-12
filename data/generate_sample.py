"""
Generate a realistic synthetic sample dataset of app reviews.

Run this once to create data/sample/spotify_reviews_sample.csv
which is committed to git so the notebooks work without real scraping.

Usage:
    python data/generate_sample.py
"""

import random
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime, timedelta

random.seed(42)
np.random.seed(42)

# --- Review templates by feature area ---
TEMPLATES = {
    "offline_playback": {
        "negative": [
            "The offline mode is completely broken. Songs keep disappearing from my downloads.",
            "Downloaded playlists won't play offline. This is a premium feature and it doesn't even work.",
            "Offline downloads delete themselves randomly. I've reinstalled 3 times.",
            "Why does offline mode always say 'not available' even when I'm on a plane?",
            "Can't listen offline anymore since the last update. Useless for commuting.",
        ],
        "positive": [
            "Offline download works great, I use it every day on my commute.",
            "Love that I can download entire playlists for my flights.",
        ],
        "neutral": ["Offline feature is ok but could be better."],
    },
    "ui_navigation": {
        "negative": [
            "The new UI is terrible. I can't find my liked songs anymore.",
            "Why did they move everything around? The app was perfect before.",
            "Impossible to navigate. Where is the queue button? This redesign is awful.",
            "The home screen is cluttered with podcasts I never asked for.",
            "Can't find the crossfade setting anymore. Everything is buried in menus.",
        ],
        "positive": [
            "The new design is clean and intuitive. Love the dark mode.",
            "Navigation feels smooth after I got used to the new layout.",
        ],
        "neutral": ["The UI is fine but takes some getting used to."],
    },
    "audio_quality": {
        "negative": [
            "Audio quality dropped noticeably after the last update.",
            "The sound is tinny compared to Apple Music at the same bitrate.",
            "Lossless audio promised but the difference is barely noticeable.",
            "Songs skip and buffer even on WiFi. Streaming quality is terrible.",
        ],
        "positive": [
            "The high quality streaming sounds incredible on my headphones.",
            "Audio quality is the best I've heard from any streaming app.",
            "Love the equalizer settings. Makes a huge difference.",
        ],
        "neutral": ["Sound quality is decent, nothing special."],
    },
    "recommendations": {
        "negative": [
            "Discover Weekly has been recommending the same songs for months. No variety.",
            "The algorithm keeps pushing the same 10 artists. I want to discover new music.",
            "My Wrapped says I listen to artists I've never heard of. The data is wrong.",
            "Recommendations are terrible. It thinks I like ads apparently.",
        ],
        "positive": [
            "Discover Weekly is genuinely the best music discovery feature I've used.",
            "The AI recommendations introduced me to so many great artists.",
            "Daily Mix playlists are always exactly what I want to hear.",
        ],
        "neutral": ["Recommendations are hit or miss for me personally."],
    },
    "social_sharing": {
        "negative": [
            "Can't share songs to Instagram Stories anymore. This feature broke.",
            "Why remove the friend activity feed? That was the best social feature.",
            "Collaborative playlists keep kicking my friends out randomly.",
            "The share to WhatsApp function doesn't work on the latest update.",
        ],
        "positive": [
            "Love sharing playlists with friends. The collab feature is great.",
            "The blend feature with friends is so fun and works perfectly.",
        ],
        "neutral": ["Sharing works fine for basic stuff."],
    },
    "pricing": {
        "negative": [
            "Another price increase with no new features. Considering cancelling.",
            "Family plan is getting too expensive. Looking at alternatives.",
            "Raised the price again? At this point Apple Music is a better deal.",
            "The student discount disappearing was the last straw. Cancelled.",
        ],
        "positive": [
            "The student discount makes it very affordable. Worth every penny.",
            "Considering the catalog size, the price is fair.",
        ],
        "neutral": ["Price is ok I guess, comparable to other services."],
    },
    "ads": {
        "negative": [
            "The free tier has too many ads. An ad every 2 songs is ridiculous.",
            "Ads are louder than the music. This is harassment.",
            "The podcast ads are unskippable and go on forever.",
            "Three ads in a row? I'd rather just stop using the app.",
        ],
        "positive": [],
        "neutral": ["Ads are annoying but expected for a free service."],
    },
    "battery_performance": {
        "negative": [
            "App drains my battery in 2 hours. Something is wrong with this update.",
            "Spotify uses 30% of my battery even when I'm not using it. Unacceptable.",
            "The background drain is insane on iOS 17. Please fix this.",
        ],
        "positive": [
            "Battery usage seems fine on my phone. No complaints.",
        ],
        "neutral": ["Battery drain is average for a streaming app."],
    },
}

STAR_WEIGHTS = {
    "negative": [0.05, 0.10, 0.15, 0.30, 0.40],  # skewed to 1-2 stars
    "positive": [0.40, 0.30, 0.15, 0.10, 0.05],  # skewed to 5 stars
    "neutral": [0.10, 0.15, 0.35, 0.25, 0.15],
}


def generate_reviews(n: int = 5000) -> pd.DataFrame:
    topics = list(TEMPLATES.keys())
    records = []
    now = datetime.utcnow()

    for i in range(n):
        topic = random.choice(topics)
        sentiment_type = random.choices(
            ["negative", "positive", "neutral"],
            weights=[0.55, 0.30, 0.15],
        )[0]

        candidates = TEMPLATES[topic][sentiment_type]
        if not candidates:
            sentiment_type = "neutral"
            candidates = TEMPLATES[topic]["neutral"]

        content = random.choice(candidates)

        # Add mild variation
        suffixes = ["", " Please fix this.", " Overall still using it.", " Update: still broken.", ""]
        content = content + random.choice(suffixes)

        star_weights = STAR_WEIGHTS[sentiment_type]
        score = random.choices([1, 2, 3, 4, 5], weights=star_weights)[0]

        days_ago = int(np.random.exponential(scale=90))
        created_at = now - timedelta(days=days_ago)

        records.append(
            {
                "review_id": f"synth_{i:05d}",
                "content": content,
                "score": score,
                "thumbs_up": max(0, int(np.random.exponential(scale=5))),
                "at": created_at.strftime("%Y-%m-%d %H:%M:%S"),
                "app_name": "Spotify",
                "true_topic": topic,  # ground truth for evaluation
            }
        )

    df = pd.DataFrame(records)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    return df


if __name__ == "__main__":
    out_dir = Path(__file__).parent / "sample"
    out_dir.mkdir(exist_ok=True)
    df = generate_reviews(n=5000)
    out_path = out_dir / "spotify_reviews_sample.csv"
    df.to_csv(out_path, index=False)
    print(f"Generated {len(df):,} synthetic reviews → {out_path}")
    print(df["true_topic"].value_counts())
