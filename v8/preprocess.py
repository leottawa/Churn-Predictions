"""
Feature engineering pipeline for churn prediction.

Usage:
    from preprocess import UserChurnPreprocessor
    grid = UserChurnPreprocessor(train_path="../data/train.parquet", window_days=10).run()
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import pandas as pd


@dataclass
class UserChurnPreprocessor:
    train_path: str
    window_days: int = 10
    long_window_days: int = 30

    def run(self) -> pd.DataFrame:
        print("Loading and preprocessing training data...")
        train = self._load_train()
        print("Building user-day grid and features...")
        user_span = self._build_user_span(train)
        print("building user-day grid...")
        grid = self._build_user_day_grid(user_span)

        print("adding churn date, target, membership...")

        grid = self._add_churn_date(train, grid)

        print("adding target...")
        grid = self._add_target(grid)

        print("adding membership...")
        grid = self._add_membership(train, grid)

        print("adding engagement features...")
        grid = self._add_engagement_features(train, grid)
        print("adding session features...")
        grid = self._add_session_features(train, grid)
        print("adding temporal features...")
        grid = self._add_temporal_features(grid)

        print("adding event rollups...")

        grid = self._add_event_rollups(
            train,
            grid,
            daily_cols={
                "submitted_downgrade": "Submit Downgrade",
                "downgrade": "Downgrade",
                "submitted_upgrade": "Submit Upgrade",
                "upgrade": "Upgrade",
            },
        )
        grid = self._add_playlist_friend_totals(train, grid)
        grid = self._add_tenure(train, grid)

        return grid

    # ---- helpers ----
    def _load_train(self) -> pd.DataFrame:
        if self.train_path.endswith(".parquet"):
            df = pd.read_parquet(self.train_path, engine="pyarrow")
        else:
            df = pd.read_csv(self.train_path)
        df["userId"] = df["userId"].astype(str)
        df["ts_dt"] = pd.to_datetime(df["ts"], unit="ms", errors="coerce")
        df["day"] = df["ts_dt"].dt.normalize()
        df["registration_dt"] = pd.to_datetime(df["registration"], unit="ms", errors="coerce")
        return df

    def _build_user_span(self, train: pd.DataFrame) -> pd.DataFrame:
        span = (
            train.groupby("userId", as_index=False)
            .agg(
                min_date=("ts_dt", "min"),
                max_date=("ts_dt", "max"),
                days_in_data=("day", "nunique"),
            )
        )
        span["days_calendar"] = (
            (span["max_date"].dt.normalize() - span["min_date"].dt.normalize()).dt.days
            + 1
        )
        return span

    def _build_user_day_grid(self, user_span: pd.DataFrame) -> pd.DataFrame:
        # Calendar expansion from min_date to max_date inclusive.
        grid = (
            user_span.assign(
                day_range=lambda df: df.apply(
                    lambda r: pd.date_range(
                        r.min_date.normalize(), r.max_date.normalize(), freq="D"
                    ),
                    axis=1,
                )
            )
            .explode("day_range")
            .rename(columns={"day_range": "day"})
            [["userId", "day"]]
            .reset_index(drop=True)
        )
        return grid

    def _add_churn_date(self, train: pd.DataFrame, grid: pd.DataFrame) -> pd.DataFrame:
        churn_map = (
            train.loc[train["page"] == "Cancellation Confirmation"]
            .groupby("userId")["ts_dt"]
            .min()
        )
        grid = grid.assign(churn_date=grid["userId"].map(churn_map))
        return grid

    def _add_target(self, grid: pd.DataFrame) -> pd.DataFrame:
        horizon = self.window_days
        grid = grid.assign(
            target=lambda df: (
                (df["churn_date"] - df["day"]).dt.days.between(0, horizon)
            ).astype(int)
        )
        return grid

    def _add_membership(self, train: pd.DataFrame, grid: pd.DataFrame) -> pd.DataFrame:
        status_daily = (
            train.sort_values("ts_dt")
            .groupby(["userId", "day"], as_index=False)
            .agg(latest_level=("level", "last"))
        )
        status_daily["membership"] = (
            status_daily["latest_level"].str.lower().eq("paid").astype(int)
        )
        grid = (
            grid.merge(status_daily[["userId", "day", "membership"]], on=["userId", "day"], how="left")
            .sort_values(["userId", "day"])
        )
        # Carry forward last known membership; default to 0 if no history yet.
        grid["membership"] = (
            grid.groupby("userId")["membership"].ffill().fillna(0).astype(int)
        )
        return grid

    def _add_engagement_features(
        self, train: pd.DataFrame, grid: pd.DataFrame
    ) -> pd.DataFrame:
        # Base daily aggregates.
        daily = (
            train.groupby(["userId", "day"])
            .agg(
                events_day=("ts_dt", "count"),
                plays_day=("page", lambda s: (s == "NextSong").sum()),
                thumbs_up_day=("page", lambda s: (s == "Thumbs Up").sum()),
                thumbs_down_day=("page", lambda s: (s == "Thumbs Down").sum()),
                roll_advert_day=("page", lambda s: (s == "Roll Advert").sum()),
                help_hits_day=("page", lambda s: (s == "Help").sum()),
                error_hits_day=("page", lambda s: (s == "Error").sum()),
                logout_day=("page", lambda s: (s == "Logout").sum()),
                sessions_day=("sessionId", "nunique"),
                play_time_day=("length", "sum"),
                search_day=("page", lambda s: (s == "Search").sum()),
            )
            .reset_index()
        )

        # Unique content counts (songs/artists) based on plays.
        songs_daily = (
            train.loc[train["page"] == "NextSong"]
            .groupby(["userId", "day"])
            .agg(
                unique_songs_day=("song", "nunique"),
                unique_artists_day=("artist", "nunique"),
            )
            .reset_index()
        )
        daily = daily.merge(songs_daily, on=["userId", "day"], how="left")

        fill_zero = {
            "events_day": 0,
            "plays_day": 0,
            "thumbs_up_day": 0,
            "thumbs_down_day": 0,
            "roll_advert_day": 0,
            "help_hits_day": 0,
            "error_hits_day": 0,
            "logout_day": 0,
            "sessions_day": 0,
            "play_time_day": 0.0,
            "unique_songs_day": 0,
            "unique_artists_day": 0,
            "search_day": 0,
        }

        grid = (
            grid.merge(daily, on=["userId", "day"], how="left")
            .fillna(fill_zero)
            .sort_values(["userId", "day"])
        )

        short_window = f"{self.window_days}D"
        long_window = f"{self.long_window_days}D"
        roll_cols = [
            "plays_day",
            "thumbs_up_day",
            "thumbs_down_day",
            "roll_advert_day",
            "help_hits_day",
            "error_hits_day",
            "logout_day",
            "sessions_day",
            "play_time_day",
            "unique_songs_day",
            "unique_artists_day",
            "events_day",
            "search_day",
        ]

        def _roll(g: pd.DataFrame, window: str) -> pd.DataFrame:
            rolled = g.set_index("day")[roll_cols].rolling(window).sum()
            rolled.index = g.index
            return rolled

        rolled_short = (
            grid.groupby("userId", group_keys=False)
            .apply(lambda g: _roll(g, short_window))
            .fillna(0)
        )
        for col in roll_cols:
            grid[f"{col}_window"] = rolled_short[col].values

        rolled_long = (
            grid.groupby("userId", group_keys=False)
            .apply(lambda g: _roll(g, long_window))
            .fillna(0)
        )
        for col in roll_cols:
            grid[f"{col}_window_long"] = rolled_long[col].values

        # Ratios.
        grid["ad_play_ratio"] = grid["roll_advert_day_window"] / (
            grid["plays_day_window"] + 1e-6
        )
        thumb_denom = grid["thumbs_up_day_window"] + grid["thumbs_down_day_window"] + 1e-6
        grid["thumbs_up_rate"] = grid["thumbs_up_day_window"] / thumb_denom
        grid["plays_per_session"] = grid["plays_day_window"] / (
            grid["sessions_day_window"] + 1e-6
        )
        grid["ad_play_ratio_long"] = grid["roll_advert_day_window_long"] / (
            grid["plays_day_window_long"] + 1e-6
        )
        thumb_denom_long = (
            grid["thumbs_up_day_window_long"] + grid["thumbs_down_day_window_long"] + 1e-6
        )
        grid["thumbs_up_rate_long"] = grid["thumbs_up_day_window_long"] / thumb_denom_long
        grid["plays_per_session_long"] = grid["plays_day_window_long"] / (
            grid["sessions_day_window_long"] + 1e-6
        )

        # Recency metrics.
        def _days_since(col: str) -> pd.Series:
            diff = (
                grid.groupby("userId", group_keys=False)
                .apply(lambda g: (g["day"] - g["day"].where(g[col] > 0).ffill()).dt.days)
                .reset_index(level=0, drop=True)
            )
            return diff

        grid["days_since_event"] = _days_since("events_day").fillna(10**6).astype(int)
        grid["days_since_play"] = _days_since("plays_day").fillna(10**6).astype(int)

        def _active_streak(g: pd.DataFrame) -> pd.Series:
            active = (g["events_day"] > 0).astype(int)
            streak = active.groupby((active != active.shift()).cumsum()).cumsum() * active
            streak.index = g.index
            return streak

        grid["active_streak"] = (
            grid.groupby("userId", group_keys=False).apply(_active_streak)
        ).fillna(0).astype(int)

        return grid

    def _add_session_features(
        self, train: pd.DataFrame, grid: pd.DataFrame
    ) -> pd.DataFrame:
        # session lengths per day
        session_lengths = (
            train.groupby(["userId", "day", "sessionId"])
            .agg(session_len=("itemInSession", lambda s: s.max() + 1))
            .reset_index()
            .groupby(["userId", "day"])
            .agg(
                mean_session_len_day=("session_len", "mean"),
                max_session_len_day=("session_len", "max"),
            )
            .reset_index()
        )
        grid = (
            grid.merge(session_lengths, on=["userId", "day"], how="left")
            .fillna({"mean_session_len_day": 0.0, "max_session_len_day": 0.0})
            .sort_values(["userId", "day"])
        )

        short_window = f"{self.window_days}D"
        long_window = f"{self.long_window_days}D"

        def _roll(g: pd.DataFrame, cols: list, window: str) -> pd.DataFrame:
            rolled = g.set_index("day")[cols].rolling(window).mean()
            rolled.index = g.index
            return rolled

        cols = ["mean_session_len_day", "max_session_len_day"]
        rolled_short = (
            grid.groupby("userId", group_keys=False)
            .apply(lambda g: _roll(g, cols, short_window))
            .fillna(0)
        )
        rolled_long = (
            grid.groupby("userId", group_keys=False)
            .apply(lambda g: _roll(g, cols, long_window))
            .fillna(0)
        )

        grid["avg_session_len_window"] = rolled_short["mean_session_len_day"].values
        grid["max_session_len_window"] = rolled_short["max_session_len_day"].values
        grid["avg_session_len_window_long"] = rolled_long["mean_session_len_day"].values
        grid["max_session_len_window_long"] = rolled_long["max_session_len_day"].values

        return grid

    def _add_temporal_features(self, grid: pd.DataFrame) -> pd.DataFrame:
        grid["day_of_week"] = grid["day"].dt.dayofweek
        grid["is_weekend"] = grid["day_of_week"].isin([5, 6]).astype(int)
        grid["day_of_month"] = grid["day"].dt.day
        return grid

    def _add_event_rollups(
        self,
        train: pd.DataFrame,
        grid: pd.DataFrame,
        daily_cols: dict,
    ) -> pd.DataFrame:
        # Daily counts for specified pages.
        agg_map = {
            new_col: ( "page", lambda s, page=page: (s == page).sum())
            for new_col, page in daily_cols.items()
        }
        daily = (
            train.groupby(["userId", "day"])
            .agg(**agg_map)
            .reset_index()
        )

        grid = (
            grid.drop(columns=list(daily_cols.keys()), errors="ignore")
            .merge(daily, on=["userId", "day"], how="left")
            .fillna({col: 0 for col in daily_cols})
            .sort_values(["userId", "day"])
        )

        short_window = f"{self.window_days}D"
        long_window = f"{self.long_window_days}D"
        roll_cols: List[str] = list(daily_cols.keys())

        def _roll(g: pd.DataFrame, window: str) -> pd.DataFrame:
            rolled = g.set_index("day")[roll_cols].rolling(window).sum()
            rolled.index = g.index
            return rolled

        rolled_short = (
            grid.groupby("userId", group_keys=False)
            .apply(lambda g: _roll(g, short_window))
            .fillna(0)
            .astype(int)
        )
        for col in roll_cols:
            grid[f"{col}_window"] = rolled_short[col].values

        rolled_long = (
            grid.groupby("userId", group_keys=False)
            .apply(lambda g: _roll(g, long_window))
            .fillna(0)
            .astype(int)
        )
        for col in roll_cols:
            grid[f"{col}_window_long"] = rolled_long[col].values
        return grid

    def _add_playlist_friend_totals(
        self, train: pd.DataFrame, grid: pd.DataFrame
    ) -> pd.DataFrame:
        daily_cols = ["add_to_playlist", "add_friend"]
        daily = (
            train.groupby(["userId", "day"])
            .agg(
                add_to_playlist_day=("page", lambda s: (s == "Add to Playlist").sum()),
                add_friend_day=("page", lambda s: (s == "Add Friend").sum()),
            )
            .reset_index()
        )
        grid = (
            grid.drop(columns=daily_cols, errors="ignore")
            .merge(daily, on=["userId", "day"], how="left")
            .fillna({"add_to_playlist_day": 0, "add_friend_day": 0})
            .sort_values(["userId", "day"])
        )

        short_window = f"{self.window_days}D"
        long_window = f"{self.long_window_days}D"

        def _roll(g: pd.DataFrame, window: str) -> pd.DataFrame:
            rolled = g.set_index("day")[["add_to_playlist_day", "add_friend_day"]].rolling(window).sum()
            rolled.index = g.index
            return rolled

        rolled_short = (
            grid.groupby("userId", group_keys=False)
            .apply(lambda g: _roll(g, short_window))
            .fillna(0)
            .astype(int)
        )
        for col in daily_cols:
            grid[f"{col}_window"] = rolled_short[f"{col}_day"].values

        rolled_long = (
            grid.groupby("userId", group_keys=False)
            .apply(lambda g: _roll(g, long_window))
            .fillna(0)
            .astype(int)
        )
        for col in daily_cols:
            grid[f"{col}_window_long"] = rolled_long[f"{col}_day"].values

        grid["add_to_playlist_total"] = (
            grid.groupby("userId")["add_to_playlist_day"].cumsum()
        )
        grid["add_friend_total"] = grid.groupby("userId")["add_friend_day"].cumsum()
        return grid

    def _add_inactivity_features(
        self, train: pd.DataFrame, grid: pd.DataFrame
    ) -> pd.DataFrame:
        activity_daily = (
            train.groupby(["userId", "day"]).size().reset_index(name="events")
        )
        grid = (
            grid.merge(activity_daily, on=["userId", "day"], how="left")
            .fillna({"events": 0})
            .assign(active=lambda df: (df["events"] > 0).astype(int))
            .assign(inactive=lambda df: 1 - df["active"])
            .sort_values(["userId", "day"])
        )

        short_window = f"{self.window_days}D"
        long_window = f"{self.long_window_days}D"

        def _add_inactive_windows(g: pd.DataFrame) -> pd.DataFrame:
            s = g.set_index("day")["inactive"]
            g = g.copy()
            g["inactive_days_window"] = s.rolling(short_window).sum().to_numpy()
            g["inactive_days_window_long"] = s.rolling(long_window).sum().to_numpy()
            # consecutive inactive run lengths
            runs = s.reset_index(drop=True)
            runs = runs.groupby((runs != runs.shift()).cumsum()).cumsum()
            runs = runs * s.reset_index(drop=True)
            g["inactive_run"] = runs.values
            g["max_inactive_gap_window"] = (
                g.set_index("day")["inactive_run"].rolling(short_window).max().to_numpy()
            )
            g["max_inactive_gap_window_long"] = (
                g.set_index("day")["inactive_run"].rolling(long_window).max().to_numpy()
            )
            return g

        grid = (
            grid.groupby("userId", group_keys=False)
            .apply(_add_inactive_windows)
            .fillna(
                {
                    "inactive_days_window": 0,
                    "inactive_days_window_long": 0,
                    "max_inactive_gap_window": 0,
                    "max_inactive_gap_window_long": 0,
                }
            )
        )

        grid = grid.drop(columns=["events", "active", "inactive", "inactive_run"])
        return grid

    def _add_tenure(self, train: pd.DataFrame, grid: pd.DataFrame) -> pd.DataFrame:
        reg_map = train.groupby("userId")["registration_dt"].min()
        grid["tenure_days"] = (
            (grid["day"] - grid["userId"].map(reg_map)).dt.days
        )
        grid["tenure_days"] = grid["tenure_days"].fillna(grid["tenure_days"].median())
        return grid
