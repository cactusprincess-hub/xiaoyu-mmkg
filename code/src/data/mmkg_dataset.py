from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Type
from urllib.parse import unquote

from PIL import Image, UnidentifiedImageError
import torch

from .base_dataset import EntityRecord, UniGraph


class UniMMKG(UniGraph):
    triple_splits = ("train.txt", "valid.txt", "test.txt")
    image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    description_filename: Optional[str] = None
    mapping_filename: Optional[str] = None
    image_subdir: Optional[str] = None
    literal_cleanup_pattern = re.compile(r'^"(.*)"(?:@[A-Za-z-]+)?\s*\.\s*$')

    def __init__(self, root_dir: str, dataset_name: str, device: str, **kwargs) -> None:
        self._alignment_map: Optional[Dict[str, str]] = None
        self._text_lookup: Optional[Dict[str, str]] = None
        super().__init__(root_dir=root_dir, dataset_name=dataset_name, device=device, **kwargs)

    def read_graph(self) -> Tuple[torch.Tensor, List[EntityRecord]]:
        triples_dir = self.data_dir / "triples"
        node_set = set()
        edge_list = []

        for split in self.triple_splits:
            file_path = triples_dir / split
            if not file_path.exists():
                continue
            with file_path.open("r", encoding="utf-8", errors="ignore") as handle:
                for line in handle:
                    parts = line.rstrip("\n").split("\t")
                    if len(parts) < 3:
                        continue
                    head, _, tail = parts[:3]
                    node_set.update((head, tail))
                    edge_list.append((head, tail))

        node_ids = sorted(node_set)
        node_index = {node_id: idx for idx, node_id in enumerate(node_ids)}
        if edge_list:
            edge_index = torch.tensor(
                [[node_index[head], node_index[tail]] for head, tail in edge_list],
                dtype=torch.long,
            ).t().contiguous()
        else:
            edge_index = torch.empty((2, 0), dtype=torch.long)

        entities = [self.build_entity_record(node_id) for node_id in node_ids]
        return edge_index, entities

    def read_raw_texts(self, entities: Sequence[EntityRecord]) -> List[List[str]]:
        text_lookup = self.load_text_lookup()
        raw_texts: List[List[str]] = []
        for entity in entities:
            if not entity.text_id:
                raw_texts.append([])
                continue
            text_value = text_lookup.get(entity.text_id, "")
            raw_texts.append([text_value] if text_value else [])
        return raw_texts

    def read_raw_images(self, entities: Sequence[EntityRecord]) -> List[List[Image.Image]]:
        image_root = self.get_image_root()
        if image_root is None or not image_root.exists():
            return [[] for _ in entities]
        return [self.load_image_views(image_root, entity.image_id) for entity in entities]

    def build_entity_record(self, graph_id: str) -> EntityRecord:
        raise NotImplementedError

    def load_alignment_map(self) -> Dict[str, str]:
        if self._alignment_map is None:
            self._alignment_map = self.build_alignment_map()
        return self._alignment_map

    def build_alignment_map(self) -> Dict[str, str]:
        return {}

    def load_text_lookup(self) -> Dict[str, str]:
        if self._text_lookup is not None:
            return self._text_lookup

        text_lookup: Dict[str, str] = {}
        text_path = self.get_text_path()
        if text_path is None or not text_path.exists():
            self._text_lookup = text_lookup
            return text_lookup

        with text_path.open("r", encoding="utf-8", errors="ignore") as handle:
            for line in handle:
                parts = line.rstrip("\n").split("\t", 1)
                if len(parts) != 2:
                    continue
                entity_id, literal = parts
                text_lookup[entity_id] = self.clean_literal(literal)

        self._text_lookup = text_lookup
        return text_lookup

    def get_text_path(self) -> Optional[Path]:
        if not self.description_filename:
            return None
        return self.data_dir / self.description_filename

    def get_image_root(self) -> Optional[Path]:
        if not self.image_subdir:
            return None
        return self.data_dir / "images" / self.image_subdir

    @classmethod
    def clean_literal(cls, literal: str) -> str:
        value = literal.strip()
        match = cls.literal_cleanup_pattern.match(value)
        if match:
            value = match.group(1)
        return value.replace('\\"', '"').strip()

    @staticmethod
    def resource_name(uri: Optional[str]) -> Optional[str]:
        if not uri:
            return None
        return uri.rsplit("/", 1)[-1]

    def image_folder_candidates(self, image_id: Optional[str]) -> List[str]:
        if not image_id:
            return []
        candidates = [image_id]
        decoded = unquote(image_id)
        if decoded != image_id:
            candidates.append(decoded)
        return candidates

    def load_image_views(self, image_root: Path, image_id: Optional[str]) -> List[Image.Image]:
        image_views: List[Image.Image] = []
        for folder_name in self.image_folder_candidates(image_id):
            folder_path = image_root / folder_name
            if not folder_path.is_dir():
                continue
            image_files = sorted(
                path for path in folder_path.iterdir()
                if path.is_file() and path.suffix.lower() in self.image_extensions
            )
            for image_path in image_files:
                try:
                    with Image.open(image_path) as image:
                        image_views.append(image.convert("RGB"))
                        if len(image_views) >= getattr(self, "max_image_views", 1):
                            return image_views
                except (OSError, UnidentifiedImageError):
                    continue
        return image_views

    def read_tab_file(self, relative_path: Optional[str]) -> List[Tuple[str, str]]:
        if not relative_path:
            return []
        path = self.data_dir / relative_path
        if not path.exists():
            return []
        rows: List[Tuple[str, str]] = []
        with path.open("r", encoding="utf-8", errors="ignore") as handle:
            for line in handle:
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 2:
                    continue
                rows.append((parts[0], parts[-1]))
        return rows


class UniMKGW(UniMMKG):
    description_filename = "text/MKG-W_ent2descreption.txt"
    mapping_filename = "mappings/ent_links"
    image_subdir = "DW_open"

    def build_alignment_map(self) -> Dict[str, str]:
        return {graph_id: text_id for text_id, graph_id in self.read_tab_file(self.mapping_filename)}

    def build_entity_record(self, graph_id: str) -> EntityRecord:
        text_id = self.load_alignment_map().get(graph_id)
        image_id = self.resource_name(text_id)
        return EntityRecord(graph_id=graph_id, text_id=text_id, image_id=image_id)


class UniMKGY(UniMMKG):
    description_filename = "text/MKG-Y_ent2descreption.txt"
    mapping_filename = "mappings/ent_links"
    image_subdir = "DY_open"

    def build_alignment_map(self) -> Dict[str, str]:
        return {graph_id: text_id for text_id, graph_id in self.read_tab_file(self.mapping_filename)}

    def build_entity_record(self, graph_id: str) -> EntityRecord:
        text_id = self.load_alignment_map().get(graph_id)
        return EntityRecord(graph_id=graph_id, text_id=text_id, image_id=graph_id)


class UniDB15K(UniMMKG):
    description_filename = "text/DB15K_description.txt"
    mapping_filename = "mappings/DB15K_SameAsLink.txt"
    image_subdir = None

    def build_entity_record(self, graph_id: str) -> EntityRecord:
        return EntityRecord(graph_id=graph_id, text_id=graph_id, image_id=self.resource_name(graph_id))


MMKG_DATASET_REGISTRY: Dict[str, Type[UniMMKG]] = {
    "MKG-W": UniMKGW,
    "MKG-Y": UniMKGY,
    "DB15K": UniDB15K,
}


def build_mmkg_dataset(root_dir: str, dataset_name: str, device: str, **kwargs) -> UniMMKG:
    dataset_cls = MMKG_DATASET_REGISTRY.get(dataset_name)
    if dataset_cls is None:
        supported = ", ".join(sorted(MMKG_DATASET_REGISTRY))
        raise ValueError(f"Unsupported MMKG dataset: {dataset_name}. Expected one of: {supported}")
    return dataset_cls(root_dir=root_dir, dataset_name=dataset_name, device=device, **kwargs)
