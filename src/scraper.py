"""Collect app reviews from Google Play and Reddit."""

import time
import pandas as pd
from pathlib import Path
from tqdm import tqdm


class ReviewScraper:
    """Scrape reviews from Google Play Store and optionally Reddit."""

    def __init__(self, output_dir: str = "data/raw"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def scrape_google_play(
        self,
        app_id: str,
        app_name: str,
        n_reviews: int = 10_000,
        lang: str = "en",
        country: str = "us",
    ) -> pd.DataFrame:
        """
        Scrape reviews for a Google Play app.

        Args:
            app_id: Package name, e.g. 'com.spotify.music'
            app_name: Human-readable label for output file
            n_reviews: Target number of reviews to collect
            lang: ISO language code
            country: ISO country code

        Returns:
            DataFrame with columns: review_id, content, score, thumbs_up,
                                    review_created_version, at, app_name
        """
        try:
            from google_play_scraper import reviews, Sort
        except ImportError:
            raise ImportError("Run: pip install google-play-scraper")

        all_reviews = []
        continuation_token = None
        batch_size = min(200, n_reviews)

        with tqdm(total=n_reviews, desc=f"Scraping {app_name}") as pbar:
            while len(all_reviews) < n_reviews:
                batch, continuation_token = reviews(
                    app_id,
                    lang=lang,
                    country=country,
                    sort=Sort.NEWEST,
                    count=batch_size,
                    continuation_token=continuation_token,
                )
                if not batch:
                    break
                all_reviews.extend(batch)
                pbar.update(len(batch))
                if continuation_token is None:
                    break
                time.sleep(0.5)

        df = pd.DataFrame(all_reviews[:n_reviews])
        df["app_name"] = app_name

        out_path = self.output_dir / f"{app_name.lower().replace(' ', '_')}_reviews.csv"
        df.to_csv(out_path, index=False)
        print(f"Saved {len(df):,} reviews → {out_path}")
        return df

    def scrape_reddit(
        self,
        subreddits: list[str],
        query: str,
        app_name: str,
        limit: int = 500,
        client_id: str | None = None,
        client_secret: str | None = None,
        user_agent: str = "VoiceIQ/1.0",
    ) -> pd.DataFrame:
        """
        Scrape Reddit posts/comments mentioning a product.

        Requires REDDIT_CLIENT_ID and REDDIT_CLIENT_SECRET env vars,
        or pass them directly.
        """
        import os
        try:
            import praw
        except ImportError:
            raise ImportError("Run: pip install praw")

        client_id = client_id or os.getenv("REDDIT_CLIENT_ID")
        client_secret = client_secret or os.getenv("REDDIT_CLIENT_SECRET")

        if not client_id or not client_secret:
            raise ValueError(
                "Set REDDIT_CLIENT_ID and REDDIT_CLIENT_SECRET in your .env file."
            )

        reddit = praw.Reddit(
            client_id=client_id,
            client_secret=client_secret,
            user_agent=user_agent,
        )

        records = []
        for sub_name in subreddits:
            sub = reddit.subreddit(sub_name)
            for post in tqdm(sub.search(query, limit=limit), desc=f"r/{sub_name}"):
                records.append(
                    {
                        "review_id": post.id,
                        "content": post.selftext or post.title,
                        "score": None,
                        "thumbs_up": post.score,
                        "at": pd.Timestamp.fromtimestamp(post.created_utc),
                        "app_name": app_name,
                        "source": "reddit",
                    }
                )
                post.comments.replace_more(limit=0)
                for comment in post.comments.list()[:10]:
                    records.append(
                        {
                            "review_id": comment.id,
                            "content": comment.body,
                            "score": None,
                            "thumbs_up": comment.score,
                            "at": pd.Timestamp.fromtimestamp(comment.created_utc),
                            "app_name": app_name,
                            "source": "reddit",
                        }
                    )

        df = pd.DataFrame(records)
        out_path = self.output_dir / f"{app_name.lower().replace(' ', '_')}_reddit.csv"
        df.to_csv(out_path, index=False)
        print(f"Saved {len(df):,} Reddit records → {out_path}")
        return df

    @staticmethod
    def load_csv(path: str) -> pd.DataFrame:
        """Load a previously saved reviews CSV."""
        return pd.read_csv(path, parse_dates=["at"])
