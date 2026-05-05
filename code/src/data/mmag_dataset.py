from __future__ import annotations

import csv
import json
import tarfile
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Type

from PIL import Image, UnidentifiedImageError
import torch

from .base_dataset import EntityRecord, UniGraph


class UniMMAG(UniGraph):
    image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    text_columns: Tuple[str, ...] = ("text", "description", "title")

    def __init__(self, root_dir: str, dataset_name: str, device: str, **kwargs) -> None:
        self._text_lookup: Optional[Dict[str, List[str]]] = None
        self._csv_text_lookup: Optional[Dict[str, List[str]]] = None
        self._image_index: Optional[Dict[str, Path]] = None
        self._graph_metadata: Dict[str, object] = {}
        super().__init__(root_dir=root_dir, dataset_name=dataset_name, device=device, **kwargs)

    def read_graph(self) -> Tuple[torch.Tensor, List[EntityRecord]]:
        load_graphs = self._load_dgl_graphs()
        graph_path = self.data_dir / f"{self.dataset_name}Graph.pt"
        graph = load_graphs(str(graph_path))[0][0]

        edge_index = torch.stack([graph.edges()[0], graph.edges()[1]]).to(torch.long).cpu()
        num_nodes = int(graph.num_nodes())
        entities = [EntityRecord(graph_id=str(node_id), text_id=str(node_id), image_id=str(node_id)) for node_id in range(num_nodes)]

        metadata: Dict[str, object] = {"task_type": "node_classification"}
        if "label" in graph.ndata:
            metadata["labels"] = graph.ndata["label"].detach().cpu().to(torch.long)

        if {"train_mask", "val_mask", "test_mask"}.issubset(set(graph.ndata.keys())):
            metadata["train_mask"] = graph.ndata["train_mask"].detach().cpu().to(torch.bool)
            metadata["val_mask"] = graph.ndata["val_mask"].detach().cpu().to(torch.bool)
            metadata["test_mask"] = graph.ndata["test_mask"].detach().cpu().to(torch.bool)
        else:
            split_path = self.data_dir / "splits" / "node_split.pt"
            if split_path.exists():
                split_data = torch.load(split_path, map_location="cpu", weights_only=False)
                metadata["train_mask"] = self._coerce_mask(
                    split_data["train_mask"] if "train_mask" in split_data else split_data.get("train_idx"),
                    num_nodes,
                )
                metadata["val_mask"] = self._coerce_mask(
                    split_data["val_mask"] if "val_mask" in split_data else split_data.get("val_idx"),
                    num_nodes,
                )
                metadata["test_mask"] = self._coerce_mask(
                    split_data["test_mask"] if "test_mask" in split_data else split_data.get("test_idx"),
                    num_nodes,
                )
            else:
                train_mask, val_mask, test_mask = self._build_random_split(num_nodes)
                metadata["train_mask"] = train_mask
                metadata["val_mask"] = val_mask
                metadata["test_mask"] = test_mask

        self._graph_metadata = metadata
        return edge_index, entities

    def read_raw_texts(self, entities: Sequence[EntityRecord]) -> List[List[str]]:
        text_lookup = self.load_text_lookup()
        fallback_lookup = self.load_csv_text_lookup()
        raw_texts: List[List[str]] = []
        for entity in entities:
            values = text_lookup.get(entity.text_id or "", [])
            if not values:
                values = fallback_lookup.get(entity.text_id or "", [])
            raw_texts.append(values)
        return raw_texts

    def read_raw_images(self, entities: Sequence[EntityRecord]) -> List[List[Image.Image]]:
        image_index = self.load_image_index()
        raw_images: List[List[Image.Image]] = []
        for entity in entities:
            image_path = image_index.get(entity.image_id or "")
            if image_path is None:
                raw_images.append([])
                continue
            try:
                with Image.open(image_path) as image:
                    raw_images.append([image.convert("RGB")])
            except (OSError, UnidentifiedImageError):
                raw_images.append([])
        return raw_images

    def load_text_lookup(self) -> Dict[str, List[str]]:
        if self._text_lookup is not None:
            return self._text_lookup

        lookup: Dict[str, List[str]] = {}
        jsonl_path = self.data_dir / f"{self.dataset_name}-raw-text.jsonl"
        if jsonl_path.exists():
            with jsonl_path.open("r", encoding="utf-8", errors="ignore") as handle:
                for line in handle:
                    line = line.strip()
                    if not line:
                        continue
                    payload = json.loads(line)
                    key = str(payload.get("asin", ""))
                    raw_text = payload.get("raw_text", [])
                    if isinstance(raw_text, str):
                        values = [raw_text] if raw_text.strip() else []
                    else:
                        values = [str(item).strip() for item in raw_text if str(item).strip()]
                    lookup[key] = values[: self.max_text_views]
        self._text_lookup = lookup
        return lookup

    def load_csv_text_lookup(self) -> Dict[str, List[str]]:
        if self._csv_text_lookup is not None:
            return self._csv_text_lookup

        lookup: Dict[str, List[str]] = {}
        csv_path = self.data_dir / f"{self.dataset_name}.csv"
        if csv_path.exists():
            with csv_path.open("r", encoding="utf-8", errors="ignore", newline="") as handle:
                reader = csv.DictReader(handle)
                for row in reader:
                    node_id = str(row.get("id", "")).strip()
                    if not node_id:
                        continue
                    values = []
                    for column in self.text_columns:
                        value = str(row.get(column, "")).strip()
                        if value:
                            values.append(value)
                    lookup[node_id] = values[: self.max_text_views]
        self._csv_text_lookup = lookup
        return lookup

    def load_image_index(self) -> Dict[str, Path]:
        if self._image_index is not None:
            return self._image_index

        root = self.data_dir / f"{self.dataset_name}Images_extracted"
        if not root.exists():
            tar_path = self.data_dir / f"{self.dataset_name}Images.tar"
            if tar_path.exists():
                root.mkdir(parents=True, exist_ok=True)
                with tarfile.open(tar_path, "r") as archive:
                    archive.extractall(root)

        index: Dict[str, Path] = {}
        if root.exists():
            for image_path in root.rglob("*"):
                if image_path.is_file() and image_path.suffix.lower() in self.image_extensions:
                    index.setdefault(image_path.stem, image_path)
        self._image_index = index
        return index

    @staticmethod
    def _coerce_mask(mask_or_index: object, num_nodes: int) -> torch.Tensor:
        if isinstance(mask_or_index, torch.Tensor):
            tensor = mask_or_index.detach().cpu()
        else:
            tensor = torch.as_tensor(mask_or_index)
        if tensor.dtype == torch.bool and tensor.numel() == num_nodes:
            return tensor.to(torch.bool)
        mask = torch.zeros(num_nodes, dtype=torch.bool)
        if tensor.numel() > 0:
            mask[tensor.to(torch.long)] = True
        return mask

    @staticmethod
    def _build_random_split(num_nodes: int, train_ratio: float = 0.6, val_ratio: float = 0.2) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        generator = torch.Generator().manual_seed(42)
        indices = torch.randperm(num_nodes, generator=generator)
        train_end = int(num_nodes * train_ratio)
        val_end = train_end + int(num_nodes * val_ratio)
        train_mask = torch.zeros(num_nodes, dtype=torch.bool)
        val_mask = torch.zeros(num_nodes, dtype=torch.bool)
        test_mask = torch.zeros(num_nodes, dtype=torch.bool)
        train_mask[indices[:train_end]] = True
        val_mask[indices[train_end:val_end]] = True
        test_mask[indices[val_end:]] = True
        return train_mask, val_mask, test_mask

    @staticmethod
    def _load_dgl_graphs():
        try:
            from dgl.data.utils import load_graphs
        except ImportError as exc:
            raise RuntimeError("dgl is required to read MMAG graph files.") from exc
        return load_graphs


class UniMovies(UniMMAG):
    text_columns = ("text", "description", "title")


class UniGrocery(UniMMAG):
    text_columns = ("text", "description", "title")


class UniToys(UniMMAG):
    text_columns = ("text", "description", "title")


class UniRedditS(UniMMAG):
    text_columns = ("caption", "subreddit")


MMAG_DATASET_REGISTRY: Dict[str, Type[UniMMAG]] = {
    "Movies": UniMovies,
    "Grocery": UniGrocery,
    "Toys": UniToys,
    "RedditS": UniRedditS,
}
