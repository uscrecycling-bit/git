"""Simmons Stock Database (SSD): shared, read-only data access."""

from .data_access import DatasetSpec, list_datasets, read_dataset

__all__ = ["DatasetSpec", "list_datasets", "read_dataset"]

