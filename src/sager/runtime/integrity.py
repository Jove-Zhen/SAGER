"""Seal prepared inputs and reject changes before model construction."""

from collections.abc import Mapping
import hashlib
import json
from pathlib import Path

import numpy as np

_DATASET_FIELDS = (
    "data_path", "dataset_name", "seed", "n_users", "n_items", "n_interactions",
    "train_data", "valid_data", "test_data", "user_items", "instructions",
    "item_metadata", "reviews", "ranked_lists",
)


def _file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def content_sha256(value, *, preserve_mapping_order=False):
    """Hash a typed serialization without copying the loaded dataset."""
    digest = hashlib.sha256()

    def emit(value):
        if isinstance(value, np.generic):
            value = value.item()
        if isinstance(value, Mapping):
            digest.update(b"mapping[")
            keys = value if preserve_mapping_order else sorted(
                value, key=lambda key: (type(key).__name__, repr(key)))
            for key in keys:
                emit(key)
                emit(value[key])
            digest.update(b"]")
        elif isinstance(value, (list, tuple)):
            digest.update(b"list[" if isinstance(value, list) else b"tuple[")
            for item in value:
                emit(item)
            digest.update(b"]")
        elif isinstance(value, np.ndarray):
            digest.update(b"array[")
            emit(str(value.dtype))
            emit(value.shape)
            for item in value.flat:
                emit(item)
            digest.update(b"]")
        else:
            if isinstance(value, Path):
                tag, value = "path", str(value)
            elif value is None or isinstance(value, (str, bool, int, float)):
                tag = type(value).__name__
            else:
                raise ValueError("Unsupported value in prepared input fingerprint")
            encoded = json.dumps(value, ensure_ascii=False, allow_nan=False,
                                 separators=(",", ":")).encode("utf-8")
            digest.update(f"{tag}:{len(encoded)}:".encode("ascii"))
            digest.update(encoded)

    emit(value)
    return digest.hexdigest()


def dataset_sha256(dataset):
    fields = {name: getattr(dataset, name, None) for name in _DATASET_FIELDS}
    frame = getattr(dataset, "df", None)
    fields["frame_schema"] = None if frame is None else {
        "columns": list(frame.columns), "dtypes": [str(dtype) for dtype in frame.dtypes],
        "shape": frame.shape,
    }
    return content_sha256(fields, preserve_mapping_order=True)


def record_integrity(root, config, dataset, source_hashes):
    root = Path(root)
    files = [root / "config.resolved.json", root / "manifest.json"]
    files.extend(sorted((root / "inputs").glob("*.json")))
    record = {
        "version": 1,
        "config_sha256": content_sha256(config),
        "dataset_sha256": dataset_sha256(dataset),
        "prepared_files_sha256": {str(path.relative_to(root)): _file_sha256(path) for path in files},
        "source_files_sha256": source_hashes,
    }
    with (root / "integrity.json").open("x", encoding="utf-8") as stream:
        json.dump(record, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def validate_integrity(root, config, dataset):
    root = Path(root)
    try:
        record = json.loads((root / "integrity.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError("Missing or invalid prepared integrity record; create a fresh run") from exc
    if record.get("version") != 1:
        raise ValueError("Unsupported prepared integrity record; create a fresh run")
    if content_sha256(config) != record["config_sha256"]:
        raise ValueError("Prepared configuration changed; create a fresh run")
    for name, expected in record["prepared_files_sha256"].items():
        path = root / name
        if not path.is_file() or _file_sha256(path) != expected:
            raise ValueError(f"Prepared file changed or disappeared: {name}; create a fresh run")
    for name, expected in record["source_files_sha256"].items():
        path = Path(name)
        if not path.is_file() or _file_sha256(path) != expected:
            raise ValueError(f"Source input changed or disappeared: {name}; create a fresh run")
    if dataset_sha256(dataset) != record["dataset_sha256"]:
        raise ValueError("Prepared dataset changed; create a fresh run")
