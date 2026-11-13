"""Convert trusted InstructRec data to processed TSV files."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .processed import _numeric_ids, _require_columns

DOMAINS = ("books", "goodreads", "movietv", "yelp")


def _sequence(value, label):
    if not isinstance(value, (list, tuple, np.ndarray, pd.Series)):
        raise ValueError(f"{label} must be a sequence")
    if isinstance(value, np.ndarray) and value.ndim != 1:
        raise ValueError(f"{label} must be one-dimensional")
    return list(value)


def _text(value):
    if value is None or (np.isscalar(value) and pd.isna(value)):
        return ""
    return str(value)


def convert_frames(records, mapping, output_dir, domain, *, include_history_reviews=False):
    """Preserve source user/item IDs and export chronological sequence positions."""
    if domain not in DOMAINS:
        raise ValueError(f"domain must be one of {DOMAINS}")
    _require_columns(records, ["asin"], "InstructRec records")
    if records.empty:
        raise ValueError("InstructRec records are empty")
    metadata = mapping.copy()
    if "index" in metadata and "item_id" not in metadata:
        metadata = metadata.rename(columns={"index": "item_id"})
    _require_columns(metadata, ["item_id", "title"], "catalogue mapping")
    _numeric_ids(metadata, ["item_id"], "catalogue mapping")
    for column in ["asin", "description"]:
        if column not in metadata:
            metadata[column] = ""

    interactions, instructions, user_map, reviews = [], [], [], []
    for user_id, (source_index, row) in enumerate(records.iterrows()):
        items = _sequence(row["asin"], f"row {user_id} asin")
        if not items:
            raise ValueError(f"row {user_id}: empty interaction sequence")
        for position, item_id in enumerate(items, 1):
            interactions.append({"user_id": user_id, "item_id": item_id,
                                 "rating": 5.0, "timestamp": position})
        instructions.append({"user_id": user_id,
                             "instruction": _text(row.get("instruction")),
                             "persona": _text(row.get("persona"))})
        user_map.append({"user_id": user_id,
                         "original_user_id": _text(row.get("reviewerID", str(user_id))),
                         "source_row": user_id, "source_index": str(source_index)})
        if include_history_reviews:
            raw_reviews = row.get("reviewText")
            texts = [] if raw_reviews is None or np.isscalar(raw_reviews) else _sequence(raw_reviews, f"row {user_id} reviewText")
            for item_id, review in zip(items[:-2], texts[:max(len(items) - 2, 0)]):
                if review is not None and not (np.isscalar(review) and pd.isna(review)):
                    reviews.append({"user_id": user_id, "item_id": item_id,
                                    "review_text": str(review)})
    inter = pd.DataFrame(interactions, columns=["user_id", "item_id", "rating", "timestamp"])
    _numeric_ids(inter, ["user_id", "item_id"], "interaction sequences")
    if not any(len(_sequence(v, "asin")) >= 3 for v in records["asin"]):
        raise ValueError("No source users have at least three interactions")
    missing = set(range(int(inter["item_id"].max()) + 1)) - set(metadata["item_id"])
    if missing:
        raise ValueError(f"Catalogue mapping lacks {len(missing)} candidate-pool item IDs")
    prefix = f"instructrec-{domain}"
    tables = {
        f"{prefix}.inter": inter,
        f"{prefix}.meta": metadata,
        f"{prefix}.instruction": pd.DataFrame(instructions),
        f"{prefix}.user_mapping.tsv": pd.DataFrame(user_map),
    }
    if include_history_reviews:
        review_frame = pd.DataFrame(reviews, columns=["user_id", "item_id", "review_text"])
        _numeric_ids(review_frame, ["user_id", "item_id"], "history reviews")
        tables[f"{prefix}.text"] = review_frame
    directory = Path(output_dir).expanduser().resolve()
    if directory.exists() and (not directory.is_dir() or any(directory.iterdir())):
        raise FileExistsError(f"Output directory must be new or empty: {directory}")
    directory.mkdir(parents=True, exist_ok=True)
    lock = directory / ".conversion.lock"
    with lock.open("x", encoding="utf-8"):
        try:
            if any(path != lock for path in directory.iterdir()):
                raise FileExistsError(f"Output directory must be empty: {directory}")
            for name, frame in tables.items():
                frame.to_csv(directory / name, sep="\t", index=False)
            report = {
                "domain": domain, "dataset": prefix, "users": len(records),
                "eligible_users": int((inter.groupby("user_id").size() >= 3).sum()),
                "interactions": len(inter), "candidate_pool_size": int(inter["item_id"].max()) + 1,
                "review_policy": "train positions only (1..T-2)" if include_history_reviews else "reviews not exported",
                "history_reviews": len(reviews),
                "user_id_policy": "original source row position; no filtering or renumbering",
                "item_id_policy": "upstream numeric ID unchanged",
                "metadata_provenance": "provided catalogue mapping; not independently verified by conversion",
                "files": {name: hashlib.sha256((directory / name).read_bytes()).hexdigest() for name in tables},
            }
            (directory / "preprocessing_manifest.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
            return report
        finally:
            lock.unlink()



def convert_instructrec(
    input_path,
    mapping_path,
    output_dir,
    domain,
    *,
    include_history_reviews=False,
):
    """Read an explicitly requested trusted pickle and its catalogue CSV."""
    input_path, mapping_path = Path(input_path), Path(mapping_path)
    if not input_path.is_file():
        raise FileNotFoundError(input_path)
    if not mapping_path.is_file():
        raise FileNotFoundError(mapping_path)
    records = pd.read_pickle(input_path)
    if not isinstance(records, pd.DataFrame):
        raise ValueError("InstructRec pickle must contain a pandas DataFrame")
    return convert_frames(records, pd.read_csv(mapping_path), output_dir, domain,
                          include_history_reviews=include_history_reviews)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description='Convert trusted InstructRec raw data to processed TSV files.',
    )
    parser.add_argument("--input", required=True, help="Trusted row-per-user InstructRec .pkl")
    parser.add_argument("--mapping", required=True, help="Catalogue CSV with item_id/index and title")
    parser.add_argument("--output-dir", "--output", dest="output_dir", required=True,
                        help="Explicit new or empty output directory")
    parser.add_argument("--domain", choices=DOMAINS, required=True)
    parser.add_argument("--include-history-reviews", action="store_true",
                        help="Export .text containing only train positions 1..T-2")
    args = parser.parse_args(argv)
    report = convert_instructrec(args.input, args.mapping, args.output_dir, args.domain,
                                include_history_reviews=args.include_history_reviews)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
