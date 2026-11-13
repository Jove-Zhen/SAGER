"""Processed TSV loading and per-user interaction splits."""
from collections import defaultdict
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd


def _require_columns(frame, columns, path):
    missing = set(columns) - set(frame.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")


def _numeric_ids(frame, columns, path):
    for column in columns:
        values = pd.to_numeric(frame[column], errors="raise")
        if values.isna().any() or not np.isfinite(values).all():
            raise ValueError(f"{path}: {column} must contain finite integers")
        if (values < 0).any() or (values % 1 != 0).any():
            raise ValueError(f"{path}: {column} must contain nonnegative integers")
        frame[column] = values.astype(np.int64)


class ProcessedDataset:
    """Chronological interaction splits with separately loaded metadata and instructions."""

    def __init__(self, data_path, seed=42):
        self.data_path = Path(data_path).expanduser().resolve()
        self.dataset_name = self.data_path.stem
        if self.data_path.suffix != ".inter":
            raise ValueError("ProcessedDataset requires an explicit .inter file")
        if not self.data_path.is_file():
            raise FileNotFoundError(self.data_path)
        self.seed = int(seed)
        self.df = pd.read_csv(self.data_path, sep="\t")
        _require_columns(self.df, ["user_id", "item_id", "timestamp"], self.data_path)
        if self.df.empty:
            raise ValueError(f"{self.data_path}: no interactions")
        _numeric_ids(self.df, ["user_id", "item_id"], self.data_path)
        timestamps = pd.to_numeric(self.df["timestamp"], errors="raise")
        if timestamps.isna().any() or not np.isfinite(timestamps).all():
            raise ValueError(f"{self.data_path}: timestamps must be finite numbers")
        self.df["timestamp"] = timestamps
        self.n_users = int(self.df["user_id"].max()) + 1
        self.n_items = int(self.df["item_id"].max()) + 1
        self.n_interactions = len(self.df)
        # Keep user order stable.
        self.user_items = {}
        for user_id in self.df["user_id"].unique():
            frame = self.df[self.df["user_id"] == user_id].sort_values("timestamp")
            self.user_items[int(user_id)] = [int(i) for i in frame["item_id"]]
        self.train_data, self.valid_data, self.test_data = {}, {}, {}
        for user_id, items in self.user_items.items():
            if len(items) >= 3:
                self.train_data[user_id] = items[:-2]
                self.valid_data[user_id] = items[-2]
                self.test_data[user_id] = items[-1]
        self.instructions = None
        self.reviews = None
        self.item_metadata = None
        self.ranked_lists = None

    def get_train_interactions(self):
        return [(user, item) for user, items in self.train_data.items() for item in items]

    def get_user_train_items(self, user_id):
        return self.train_data.get(user_id, [])

    def get_user_history(self, user_id, split="test"):
        if split not in {"train", "valid", "test"}:
            raise ValueError(f"Unknown interaction split: {split}")
        items = self.train_data.get(user_id, []).copy()
        if split in {"valid", "test"} and user_id in self.valid_data:
            items.append(self.valid_data[user_id])
        if split == "test" and user_id in self.test_data:
            items.append(self.test_data[user_id])
        return items

    def _sidecar(self, suffix):
        path = self.data_path.with_suffix(suffix)
        if not path.is_file():
            raise FileNotFoundError(path)
        return path

    def load_instructions(self):
        path = self._sidecar(".instruction")
        frame = pd.read_csv(path, sep="\t")
        _require_columns(frame, ["user_id", "instruction"], path)
        _numeric_ids(frame, ["user_id"], path)
        self.instructions = {
            int(row["user_id"]): {
                "instruction": str(row["instruction"]) if pd.notna(row["instruction"]) else "",
                "persona": str(row["persona"]) if "persona" in row and pd.notna(row["persona"]) else "",
            }
            for _, row in frame.iterrows()
        }
        return self.instructions

    def load_item_metadata(self):
        path = self._sidecar(".meta")
        metadata = {}
        for frame in pd.read_csv(path, sep="\t", chunksize=10000):
            _require_columns(frame, ["item_id", "title"], path)
            _numeric_ids(frame, ["item_id"], path)
            for _, row in frame.iterrows():
                # Duplicate item IDs use the last row.
                metadata[int(row["item_id"])] = {
                    "asin": str(row["asin"]) if "asin" in row else "",
                    "title": str(row["title"]) if "title" in row else "",
                    "description": str(row["description"]) if "description" in row else "",
                }
        self.item_metadata = metadata
        return metadata

    def load_reviews(self):
        """Load training-only comments, excluding held-out item pairs without timestamps."""
        path = self._sidecar(".text")
        frame = pd.read_csv(path, sep="\t")
        _require_columns(frame, ["user_id", "item_id", "review_text"], path)
        _numeric_ids(frame, ["user_id", "item_id"], path)
        allowed = {
            user: set(items) - {self.valid_data[user], self.test_data[user]}
            for user, items in self.train_data.items()
        }
        reviews = defaultdict(dict)
        for _, row in frame.iterrows():
            user, item = int(row["user_id"]), int(row["item_id"])
            if item in allowed.get(user, set()):
                reviews[user][item] = str(row["review_text"]) if pd.notna(row["review_text"]) else ""
        self.reviews = reviews
        return reviews

    def __repr__(self):
        return (f"ProcessedDataset(users={self.n_users}, items={self.n_items}, "
                f"interactions={self.n_interactions})")


def create_dataset(config: Mapping, *, base_dir=None):
    """Load explicitly named interaction, metadata, and instruction files."""
    section = config.get("dataset", config)
    if not isinstance(section, Mapping):
        raise ValueError("dataset configuration must be a mapping")
    if section.get("data_format", "processed") != "processed":
        raise ValueError("SAGER requires data_format: processed; convert raw data explicitly first")
    if not section.get("data_dir"):
        raise ValueError("dataset.data_dir must explicitly name the processed directory")
    name = section.get("name")
    if not isinstance(name, str) or not name or Path(name).name != name or name in {".", ".."}:
        raise ValueError("dataset.name must be a filename prefix, such as instructrec-yelp")
    directory = Path(section["data_dir"]).expanduser()
    if not directory.is_absolute() and base_dir is not None:
        directory = Path(base_dir) / directory
    directory = directory.resolve()
    paths = [directory / f"{name}{suffix}" for suffix in [".inter", ".meta", ".instruction"]]
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
    dataset = ProcessedDataset(paths[0], seed=section.get("seed", config.get("seed", 42)))
    if not dataset.train_data:
        raise ValueError(f"{paths[0]}: no users have at least three interactions")
    dataset.load_instructions()
    dataset.load_item_metadata()
    missing_users = set(dataset.train_data) - set(dataset.instructions)
    if missing_users:
        raise ValueError(f"Missing instructions for {len(missing_users)} eligible users")
    missing_items = set(range(dataset.n_items)) - set(dataset.item_metadata)
    if missing_items:
        raise ValueError(f"Missing metadata for {len(missing_items)} candidate-pool item IDs")
    return dataset
