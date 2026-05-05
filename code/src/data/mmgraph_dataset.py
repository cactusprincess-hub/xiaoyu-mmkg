from __future__ import annotations

import json
import pickle
import tarfile
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Type

from PIL import Image, UnidentifiedImageError
import torch

from .base_dataset import EntityRecord, UniGraph


class UniMMGraph(UniGraph):
    image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    def __init__(self, root_dir: str, dataset_name: str, device: str, **kwargs) -> None:
        self.raw_data_dir = Path(root_dir) / "raw-data"
        self._text_lookup: Optional[Dict[str, List[str]]] = None
        self._image_index: Optional[Dict[str, Path]] = None
        self._graph_metadata: Dict[str, object] = {}
        super().__init__(root_dir=root_dir, dataset_name=dataset_name, device=device, **kwargs)

    def read_raw_texts(self, entities: Sequence[EntityRecord]) -> List[List[str]]:
        text_lookup = self.load_text_lookup()
        raw_texts: List[List[str]] = []
        for entity in entities:
            raw_texts.append(text_lookup.get(entity.text_id or "", []))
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
        self._text_lookup = self.build_text_lookup()
        return self._text_lookup

    def build_text_lookup(self) -> Dict[str, List[str]]:
        return {}

    def load_image_index(self) -> Dict[str, Path]:
        if self._image_index is not None:
            return self._image_index

        search_roots = self.get_image_search_roots()
        index: Dict[str, Path] = {}
        for root in search_roots:
            if not root.exists():
                continue
            for image_path in root.rglob("*"):
                if image_path.is_file() and image_path.suffix.lower() in self.image_extensions:
                    index.setdefault(image_path.stem, image_path)
        self._image_index = index
        return index

    def get_image_search_roots(self) -> List[Path]:
        return []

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
    def _load_jsonl_text_lookup(path: Path, max_views: int) -> Dict[str, List[str]]:
        lookup: Dict[str, List[str]] = {}
        if not path.exists():
            return lookup
        with path.open("r", encoding="utf-8", errors="ignore") as handle:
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
                lookup[key] = values[:max_views]
        return lookup

    @staticmethod
    def _ensure_tar_extracted(tar_path: Path, extract_root: Path) -> Path:
        if not extract_root.exists() and tar_path.exists():
            extract_root.mkdir(parents=True, exist_ok=True)
            with tarfile.open(tar_path, "r") as archive:
                archive.extractall(extract_root)
        return extract_root


class UniMMGraphLP(UniMMGraph):
    raw_text_stem: str = ""
    image_tar_name: str = ""

    def read_graph(self) -> Tuple[torch.Tensor, List[EntityRecord]]:
        edge_split = torch.load(self.data_dir / "lp-edge-split.pt", map_location="cpu", weights_only=False)
        node_lookup = self._load_node_lookup()
        num_nodes = len(node_lookup)
        edge_index = torch.stack(
            [edge_split["train"]["source_node"], edge_split["train"]["target_node"]]
        ).to(torch.long).cpu()
        entities = [
            EntityRecord(graph_id=str(node_id), text_id=node_lookup[str(node_id)], image_id=node_lookup[str(node_id)])
            for node_id in range(num_nodes)
        ]
        self._graph_metadata = {"task_type": "link_prediction", "edge_split": edge_split}
        return edge_index, entities

    def build_text_lookup(self) -> Dict[str, List[str]]:
        return self._load_jsonl_text_lookup(self.raw_data_dir / f"{self.raw_text_stem}-raw-text.jsonl", self.max_text_views)

    def get_image_search_roots(self) -> List[Path]:
        extract_root = self._ensure_tar_extracted(
            self.raw_data_dir / self.image_tar_name,
            self.raw_data_dir / f"{self.raw_text_stem}_images_extracted",
        )
        return [extract_root]

    def _load_node_lookup(self) -> Dict[str, str]:
        node_map = torch.load(self.data_dir / "node_mapping.pt", map_location="cpu", weights_only=False)
        if not isinstance(node_map, dict):
            raise TypeError(f"Unsupported node_mapping.pt type for {self.dataset_name}: {type(node_map)!r}")
        if node_map and all(isinstance(key, int) for key in node_map):
            pairs = sorted((int(key), str(value)) for key, value in node_map.items())
            return {str(node_id): asin for node_id, asin in pairs}
        return {str(node_id): str(asin) for asin, node_id in node_map.items()}


class UniBooksLP(UniMMGraphLP):
    raw_text_stem = "books-lp"
    image_tar_name = "books-lp-images.tar"


class UniClothCopurchase(UniMMGraphLP):
    raw_text_stem = "cloth"
    image_tar_name = "cloth-images.tar"


class UniSportsCopurchase(UniMMGraphLP):
    raw_text_stem = "sports"
    image_tar_name = "sports-images.tar"


class UniMMGraphNC(UniMMGraph):
    raw_text_stem: str = ""
    image_tar_name: str = ""

    def read_graph(self) -> Tuple[torch.Tensor, List[EntityRecord]]:
        edges = torch.load(self.data_dir / "nc_edges-nodeid.pt", map_location="cpu", weights_only=False)
        labels = torch.load(self.data_dir / "labels-w-missing.pt", map_location="cpu", weights_only=False)
        split = torch.load(self.data_dir / "split.pt", map_location="cpu", weights_only=False)
        node_lookup = self._load_node_lookup()
        num_nodes = len(node_lookup)
        edge_index = torch.as_tensor(edges, dtype=torch.long).t().contiguous()
        train_mask = self._coerce_mask(split["train_idx"] if "train_idx" in split else split.get("train_mask"), num_nodes)
        val_mask = self._coerce_mask(split["val_idx"] if "val_idx" in split else split.get("val_mask"), num_nodes)
        test_mask = self._coerce_mask(split["test_idx"] if "test_idx" in split else split.get("test_mask"), num_nodes)
        entities = [
            EntityRecord(graph_id=str(node_id), text_id=node_lookup[str(node_id)], image_id=node_lookup[str(node_id)])
            for node_id in range(num_nodes)
        ]
        self._graph_metadata = {
            "task_type": "node_classification",
            "labels": torch.as_tensor(labels, dtype=torch.long).cpu(),
            "train_mask": train_mask,
            "val_mask": val_mask,
            "test_mask": test_mask,
        }
        return edge_index, entities

    def build_text_lookup(self) -> Dict[str, List[str]]:
        return self._load_jsonl_text_lookup(self.raw_data_dir / f"{self.raw_text_stem}-raw-text.jsonl", self.max_text_views)

    def get_image_search_roots(self) -> List[Path]:
        extract_root = self._ensure_tar_extracted(
            self.raw_data_dir / self.image_tar_name,
            self.raw_data_dir / f"{self.raw_text_stem}_images_extracted",
        )
        return [extract_root]

    def _load_node_lookup(self) -> Dict[str, str]:
        node_map = torch.load(self.data_dir / "node_mapping.pt", map_location="cpu", weights_only=False)
        if not isinstance(node_map, dict):
            raise TypeError(f"Unsupported node_mapping.pt type for {self.dataset_name}: {type(node_map)!r}")
        if node_map and all(isinstance(key, int) for key in node_map):
            pairs = sorted((int(key), str(value)) for key, value in node_map.items())
            return {str(node_id): asin for node_id, asin in pairs}
        return {str(node_id): str(asin) for asin, node_id in node_map.items()}


class UniBooksNC(UniMMGraphNC):
    raw_text_stem = "books-nc"
    image_tar_name = "books-nc-images.tar"


class UniEleFashion(UniMMGraphNC):
    raw_text_stem = "ele-fashion"
    image_tar_name = "ele-fashion-images.tar"


class UniMMGraphKG(UniMMGraph):
    def read_graph(self) -> Tuple[torch.Tensor, List[EntityRecord]]:
        codex_dir = self.data_dir / self.dataset_name.replace("mm-", "")
        ent_to_id: Dict[str, int] = {}
        rel_to_id: Dict[str, int] = {}

        with (codex_dir / "ent_id").open("r", encoding="utf-8", errors="ignore") as handle:
            for line in handle:
                parts = line.strip().split("\t")
                if len(parts) == 2:
                    ent_to_id[parts[0]] = int(parts[1])
        with (codex_dir / "rel_id").open("r", encoding="utf-8", errors="ignore") as handle:
            for line in handle:
                parts = line.strip().split("\t")
                if len(parts) == 2:
                    rel_to_id[parts[0]] = int(parts[1])

        id_to_ent = {value: key for key, value in ent_to_id.items()}
        triples = {
            "train": self._load_pickle(codex_dir / "train.pickle"),
            "valid": self._load_pickle(codex_dir / "valid.pickle"),
            "test": self._load_pickle(codex_dir / "test.pickle"),
            "valid_negatives": self._load_pickle(codex_dir / "valid_negatives.pickle"),
            "test_negatives": self._load_pickle(codex_dir / "test_negatives.pickle"),
        }

        edge_index = torch.tensor(
            [[int(head), int(tail)] for head, _, tail in triples["train"]],
            dtype=torch.long,
        ).t().contiguous()
        entities = [
            EntityRecord(graph_id=entity_id, text_id=entity_id, image_id=entity_id)
            for _, entity_id in sorted(id_to_ent.items())
        ]
        self._graph_metadata = {
            "task_type": "knowledge_graph",
            "num_relations": len(rel_to_id),
            "valid_triples": self._triples_to_tensor_dict(triples["valid"]),
            "test_triples": self._triples_to_tensor_dict(triples["test"]),
            "valid_negative_triples": self._triples_to_tensor_dict(triples["valid_negatives"]),
            "test_negative_triples": self._triples_to_tensor_dict(triples["test_negatives"]),
        }
        return edge_index, entities

    def build_text_lookup(self) -> Dict[str, List[str]]:
        text_dirs = [
            self.raw_data_dir / "entity_test" / "extracts",
            self.raw_data_dir / "entity_text" / "extracts",
            self.raw_data_dir / "entity_texts",
        ]
        lookup: Dict[str, List[str]] = {}
        for text_dir in text_dirs:
            if not text_dir.exists():
                continue
            for text_path in text_dir.glob("*.txt"):
                try:
                    text = text_path.read_text(encoding="utf-8", errors="ignore").strip()
                except OSError:
                    continue
                if text:
                    lookup[text_path.stem] = [text]
        return lookup

    def get_image_search_roots(self) -> List[Path]:
        extract_root = self._ensure_tar_extracted(
            self.raw_data_dir / "codex-images.tar",
            self.raw_data_dir / "codex_images_extracted",
        )
        return [extract_root]

    @staticmethod
    def _load_pickle(path: Path):
        with path.open("rb") as handle:
            return pickle.load(handle)

    @staticmethod
    def _triples_to_tensor_dict(triples: Sequence[Tuple[int, int, int]]) -> Dict[str, torch.Tensor]:
        heads = torch.tensor([int(head) for head, _, _ in triples], dtype=torch.long)
        relations = torch.tensor([int(relation) for _, relation, _ in triples], dtype=torch.long)
        tails = torch.tensor([int(tail) for _, _, tail in triples], dtype=torch.long)
        return {"head": heads, "relation": relations, "tail": tails}


class UniMMCodexS(UniMMGraphKG):
    pass


class UniMMCodexM(UniMMGraphKG):
    pass


MMGRAPH_DATASET_REGISTRY: Dict[str, Type[UniMMGraph]] = {
    "books-lp": UniBooksLP,
    "cloth-copurchase": UniClothCopurchase,
    "sports-copurchase": UniSportsCopurchase,
    "books-nc": UniBooksNC,
    "ele-fashion": UniEleFashion,
    "mm-codex-s": UniMMCodexS,
    "mm-codex-m": UniMMCodexM,
}
