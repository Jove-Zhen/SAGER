"""Processed recommendation data; importing this package does not load PyTorch."""
from .processed import ProcessedDataset, create_dataset

__all__ = ["ProcessedDataset", "create_dataset"]
