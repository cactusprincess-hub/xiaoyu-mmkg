from __future__ import annotations

from typing import Dict, Type

from .base_dataset import UniGraph
from .mmag_dataset import MMAG_DATASET_REGISTRY
from .mmgraph_dataset import MMGRAPH_DATASET_REGISTRY
from .mmkg_dataset import MMKG_DATASET_REGISTRY


DATASET_REGISTRY: Dict[str, Type[UniGraph]] = {}
DATASET_REGISTRY.update(MMKG_DATASET_REGISTRY)
DATASET_REGISTRY.update(MMGRAPH_DATASET_REGISTRY)
DATASET_REGISTRY.update(MMAG_DATASET_REGISTRY)

DEFAULT_ROOT_BY_DATASET: Dict[str, str] = {
    "MKG-W": "/root/autodl-tmp/datasets/xiaoyu_mmkg/raw",
    "MKG-Y": "/root/autodl-tmp/datasets/xiaoyu_mmkg/raw",
    "DB15K": "/root/autodl-tmp/datasets/xiaoyu_mmkg/raw",
    "books-lp": "/root/autodl-tmp/datasets/xiaoyu_mmkg/MM-GRAPH",
    "cloth-copurchase": "/root/autodl-tmp/datasets/xiaoyu_mmkg/MM-GRAPH",
    "sports-copurchase": "/root/autodl-tmp/datasets/xiaoyu_mmkg/MM-GRAPH",
    "books-nc": "/root/autodl-tmp/datasets/xiaoyu_mmkg/MM-GRAPH",
    "ele-fashion": "/root/autodl-tmp/datasets/xiaoyu_mmkg/MM-GRAPH",
    "mm-codex-s": "/root/autodl-tmp/datasets/xiaoyu_mmkg/MM-GRAPH",
    "mm-codex-m": "/root/autodl-tmp/datasets/xiaoyu_mmkg/MM-GRAPH",
    "Movies": "/root/autodl-tmp/MMAG",
    "Grocery": "/root/autodl-tmp/MMAG",
    "Toys": "/root/autodl-tmp/MMAG",
    "RedditS": "/root/autodl-tmp/MMAG",
}


def build_dataset(dataset_name: str, device: str, root_dir: str | None = None, **kwargs) -> UniGraph:
    dataset_cls = DATASET_REGISTRY.get(dataset_name)
    if dataset_cls is None:
        supported = ", ".join(sorted(DATASET_REGISTRY))
        raise ValueError(f"Unsupported dataset: {dataset_name}. Expected one of: {supported}")
    resolved_root = root_dir or DEFAULT_ROOT_BY_DATASET.get(dataset_name)
    if resolved_root is None:
        raise ValueError(f"No default root directory is registered for {dataset_name}. Please pass --root-dir explicitly.")
    return dataset_cls(root_dir=resolved_root, dataset_name=dataset_name, device=device, **kwargs)


def list_supported_datasets() -> list[str]:
    return sorted(DATASET_REGISTRY)
