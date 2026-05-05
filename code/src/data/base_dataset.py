from __future__ import annotations

import os
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, List, Optional, Sequence, Tuple

import torch
from PIL import Image

try:
    from tqdm.auto import tqdm
except ImportError:
    def tqdm(iterable=None, **kwargs):
        return iterable if iterable is not None else None


def _default_model_path(env_var: str, fallback: str, local_candidates: Sequence[str]) -> str:
    override = os.getenv(env_var)
    if override:
        return override
    for candidate in local_candidates:
        if Path(candidate).exists():
            return candidate
    return fallback


@dataclass(frozen=True)
class EntityRecord:
    graph_id: str
    text_id: Optional[str] = None
    image_id: Optional[str] = None


@dataclass
class GraphFeatureData:
    edge_index: torch.Tensor
    x_text_tokens: torch.Tensor
    x_image_patches: torch.Tensor
    text_mask: torch.Tensor
    image_mask: torch.Tensor
    text_token_counts: torch.Tensor
    text_truncated_mask: torch.Tensor
    num_nodes: int
    node_ids: List[str]
    text_ids: List[str]
    image_ids: List[str]
    metadata: dict[str, Any] = field(default_factory=dict)
    schema_version: int = 2


class UniGraph(ABC):
    processed_filename = "geometric_data_fine_grained.pt"
    default_text_model = _default_model_path(
        "UNIGRAPH_TEXT_MODEL",
        "bert-base-uncased",
        (
            "/root/autodl-tmp/hf_cache/bert-base-uncased",
            "/root/autodl-tmp/dyz/huggingface/bert-base-uncased",
        ),
    )
    default_image_model = _default_model_path(
        "UNIGRAPH_IMAGE_MODEL",
        "google/vit-base-patch16-224",
        ("/root/autodl-tmp/hf_cache/vit-base-patch16-224",),
    )
    default_text_hidden_size = 768
    default_image_hidden_size = 768
    default_image_patch_count = 197
    schema_version = 2

    def __init__(
        self,
        root_dir: str,
        dataset_name: str,
        device: str,
        max_text_len: int = 128,
        text_batch_size: int = 64,
        image_batch_size: int = 16,
        max_text_views: int = 1,
        max_image_views: int = 1,
        text_model_name: Optional[str] = None,
        image_model_name: Optional[str] = None,
    ) -> None:
        self.root_dir = Path(root_dir)
        self.dataset_name = dataset_name
        self.data_dir = self.root_dir / dataset_name
        self.device = self._resolve_device(device)
        self.max_text_len = max_text_len
        self.text_batch_size = text_batch_size
        self.image_batch_size = image_batch_size
        self.max_text_views = max_text_views
        self.max_image_views = max_image_views
        self.text_model_name = text_model_name or self.default_text_model
        self.image_model_name = image_model_name or self.default_image_model
        self.processed_dir = self.data_dir / "processed"
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        self.processed_path = self.processed_dir / self.processed_filename
        self.data = self.load_or_process()

    @staticmethod
    def _resolve_device(device: str) -> str:
        if str(device).startswith("cuda") and not torch.cuda.is_available():
            return "cpu"
        return str(device)

    def load_or_process(self) -> GraphFeatureData:
        if self.processed_path.exists():
            print(f"Loading processed data from {self.processed_path}")
            loaded = self._load_processed_data()
            if self._is_processed_data_compatible(loaded):
                return loaded
            print(f"Processed cache for {self.dataset_name} uses an older schema; upgrading to 4D tensors.")
            upgraded = self.upgrade_processed_data(loaded)
            if upgraded is not None:
                torch.save(upgraded, self.processed_path)
                return upgraded
            print(f"Upgrade path unavailable for {self.dataset_name}; re-running process().")

        print(f"No processed cache found for {self.dataset_name}; running process()")
        self.process()
        return self._load_processed_data()

    def _load_processed_data(self) -> GraphFeatureData:
        return torch.load(self.processed_path, map_location="cpu", weights_only=False)

    def process(self) -> None:
        edge_index, entities = self.read_graph()
        raw_texts = self.read_raw_texts(entities)
        raw_images = self.read_raw_images(entities)

        if len(raw_texts) != len(entities):
            raise ValueError("Text records and graph entities are misaligned.")
        if len(raw_images) != len(entities):
            raise ValueError("Image records and graph entities are misaligned.")

        print(f"Processing {self.dataset_name} with {len(entities)} nodes on {self.device}")
        text_tokens, text_mask, text_token_counts, text_truncated_mask = self.encode_texts(raw_texts)
        image_patches, image_mask = self.encode_images(raw_images)

        data = GraphFeatureData(
            edge_index=edge_index,
            x_text_tokens=text_tokens,
            x_image_patches=image_patches,
            text_mask=text_mask,
            image_mask=image_mask,
            text_token_counts=text_token_counts,
            text_truncated_mask=text_truncated_mask,
            num_nodes=len(entities),
            node_ids=[entity.graph_id for entity in entities],
            text_ids=[entity.text_id or "" for entity in entities],
            image_ids=[entity.image_id or "" for entity in entities],
            metadata=self.build_metadata(),
        )
        torch.save(data, self.processed_path)
        print(f"Saved processed features to {self.processed_path}")

    @abstractmethod
    def read_graph(self) -> Tuple[torch.Tensor, List[EntityRecord]]:
        pass

    @abstractmethod
    def read_raw_texts(self, entities: Sequence[EntityRecord]) -> List[Any]:
        pass

    @abstractmethod
    def read_raw_images(self, entities: Sequence[EntityRecord]) -> List[Any]:
        pass

    def build_metadata(self) -> dict[str, Any]:
        return dict(getattr(self, "_graph_metadata", {}))

    def encode_texts(self, raw_texts: Sequence[Any]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        text_views = self._normalize_text_views(raw_texts)
        total = len(text_views)
        text_mask = torch.zeros((total, self.max_text_views), dtype=torch.bool)
        text_token_counts = torch.zeros((total, self.max_text_views), dtype=torch.long)
        text_truncated_mask = torch.zeros((total, self.max_text_views), dtype=torch.bool)
        if total == 0:
            return (
                torch.empty((0, self.max_text_views, self.max_text_len, self.default_text_hidden_size), dtype=torch.float32),
                text_mask,
                text_token_counts,
                text_truncated_mask,
            )
        valid_pairs = [
            (entity_index, view_index, text)
            for entity_index, views in enumerate(text_views)
            for view_index, text in enumerate(views[: self.max_text_views])
            if text and text.strip()
        ]
        if not valid_pairs:
            return (
                torch.zeros((total, self.max_text_views, self.max_text_len, self.default_text_hidden_size), dtype=torch.float32),
                text_mask,
                text_token_counts,
                text_truncated_mask,
            )

        AutoTokenizer, AutoModel = self._load_text_stack()
        pretrained_kwargs = self._pretrained_kwargs(self.text_model_name)
        tokenizer = AutoTokenizer.from_pretrained(self.text_model_name, **pretrained_kwargs)
        model = AutoModel.from_pretrained(self.text_model_name, **pretrained_kwargs).to(self.device).eval()
        hidden_size = int(getattr(model.config, "hidden_size", self.default_text_hidden_size))
        text_tokens = torch.zeros((total, self.max_text_views, self.max_text_len, hidden_size), dtype=torch.float32)

        self._collect_text_token_stats(valid_pairs, tokenizer, text_token_counts, text_truncated_mask)
        for entity_index, view_index, _ in valid_pairs:
            text_mask[entity_index, view_index] = True

        valid_texts = [text for _, _, text in valid_pairs]
        for start in tqdm(
            range(0, len(valid_pairs), self.text_batch_size),
            desc=f"[{self.dataset_name}] Text -> Tokens",
        ):
            batch_pairs = valid_pairs[start:start + self.text_batch_size]
            batch_texts = valid_texts[start:start + len(batch_pairs)]
            inputs = tokenizer(
                batch_texts,
                return_tensors="pt",
                padding="max_length",
                truncation=True,
                max_length=self.max_text_len,
            ).to(self.device)
            with torch.no_grad():
                token_embeddings = model(**inputs).last_hidden_state.detach().cpu()
            for row_index, (entity_index, view_index, _) in enumerate(batch_pairs):
                text_tokens[entity_index, view_index] = token_embeddings[row_index]

        return text_tokens, text_mask, text_token_counts, text_truncated_mask

    def encode_images(self, raw_images: Sequence[Any]) -> Tuple[torch.Tensor, torch.Tensor]:
        image_views = self._normalize_image_views(raw_images)
        total = len(image_views)
        image_mask = torch.zeros((total, self.max_image_views), dtype=torch.bool)
        if total == 0:
            return (
                torch.empty((0, self.max_image_views, self.default_image_patch_count, self.default_image_hidden_size), dtype=torch.float32),
                image_mask,
            )
        valid_pairs = [
            (entity_index, view_index, image)
            for entity_index, views in enumerate(image_views)
            for view_index, image in enumerate(views[: self.max_image_views])
            if image is not None
        ]
        if not valid_pairs:
            return (
                torch.zeros((total, self.max_image_views, self.default_image_patch_count, self.default_image_hidden_size), dtype=torch.float32),
                image_mask,
            )

        AutoImageProcessor, ViTModel = self._load_image_stack()
        pretrained_kwargs = self._pretrained_kwargs(self.image_model_name)
        processor = AutoImageProcessor.from_pretrained(self.image_model_name, **pretrained_kwargs)
        model = ViTModel.from_pretrained(self.image_model_name, **pretrained_kwargs).to(self.device).eval()
        hidden_size = int(getattr(model.config, "hidden_size", self.default_image_hidden_size))
        image_size = int(getattr(model.config, "image_size", 224))
        patch_size = int(getattr(model.config, "patch_size", 16))
        patch_count = (image_size // patch_size) ** 2 + 1
        image_patches = torch.zeros((total, self.max_image_views, patch_count, hidden_size), dtype=torch.float32)

        for entity_index, view_index, _ in valid_pairs:
            image_mask[entity_index, view_index] = True

        valid_images = [image for _, _, image in valid_pairs]
        for start in tqdm(
            range(0, len(valid_pairs), self.image_batch_size),
            desc=f"[{self.dataset_name}] Image -> Patches",
        ):
            batch_pairs = valid_pairs[start:start + self.image_batch_size]
            batch_images = valid_images[start:start + len(batch_pairs)]
            inputs = processor(images=batch_images, return_tensors="pt").to(self.device)
            with torch.no_grad():
                patch_embeddings = model(**inputs).last_hidden_state.detach().cpu()
            for row_index, (entity_index, view_index, _) in enumerate(batch_pairs):
                image_patches[entity_index, view_index] = patch_embeddings[row_index]

        return image_patches, image_mask

    def _normalize_text_views(self, raw_texts: Sequence[Any]) -> List[List[str]]:
        normalized: List[List[str]] = []
        for item in raw_texts:
            if isinstance(item, str):
                normalized.append([item] if item.strip() else [])
                continue
            views = []
            for view in item or []:
                if isinstance(view, str) and view.strip():
                    views.append(view)
            normalized.append(views[: self.max_text_views])
        return normalized

    def _normalize_image_views(self, raw_images: Sequence[Any]) -> List[List[Image.Image]]:
        normalized: List[List[Image.Image]] = []
        for item in raw_images:
            if isinstance(item, Image.Image):
                normalized.append([item])
                continue
            views = [view for view in (item or []) if isinstance(view, Image.Image)]
            normalized.append(views[: self.max_image_views])
        return normalized

    def _collect_text_token_stats(
        self,
        valid_pairs: Sequence[Tuple[int, int, str]],
        tokenizer: Any,
        token_counts: torch.Tensor,
        truncated_mask: torch.Tensor,
    ) -> None:
        for start in range(0, len(valid_pairs), self.text_batch_size):
            batch_pairs = valid_pairs[start:start + self.text_batch_size]
            for entity_index, view_index, text in batch_pairs:
                count = len(tokenizer.tokenize(text)) + tokenizer.num_special_tokens_to_add(pair=False)
                token_counts[entity_index, view_index] = count
                truncated_mask[entity_index, view_index] = count > self.max_text_len

    def _is_processed_data_compatible(self, data: Any) -> bool:
        required_attrs = [
            "x_text_tokens",
            "x_image_patches",
            "text_mask",
            "image_mask",
            "text_token_counts",
            "text_truncated_mask",
        ]
        if any(not hasattr(data, attr) for attr in required_attrs):
            return False
        expected_patch_count = self.default_image_patch_count
        return (
            data.x_text_tokens.ndim == 4
            and data.x_image_patches.ndim == 4
            and data.text_mask.ndim == 2
            and data.image_mask.ndim == 2
            and data.text_token_counts.ndim == 2
            and data.text_truncated_mask.ndim == 2
            and getattr(data, "schema_version", None) == self.schema_version
            and data.x_text_tokens.shape[1] == self.max_text_views
            and data.x_image_patches.shape[1] == self.max_image_views
            and data.x_text_tokens.shape[2] == self.max_text_len
            and data.text_mask.shape[1] == self.max_text_views
            and data.image_mask.shape[1] == self.max_image_views
            and data.text_token_counts.shape[1] == self.max_text_views
            and data.text_truncated_mask.shape[1] == self.max_text_views
            and data.x_image_patches.shape[2] == expected_patch_count
        )

    def upgrade_processed_data(self, data: Any) -> Optional[GraphFeatureData]:
        if not all(hasattr(data, attr) for attr in ["x_text_tokens", "x_image_patches", "text_mask", "image_mask", "edge_index"]):
            return None
        if self.max_text_views != 1 or self.max_image_views != 1:
            return None
        if data.x_text_tokens.ndim == 3 and data.x_text_tokens.shape[1] != self.max_text_len:
            return None

        edge_index, entities = self.read_graph()
        raw_texts = self.read_raw_texts(entities)
        text_views = self._normalize_text_views(raw_texts)
        text_token_counts, text_truncated_mask = self.compute_text_token_stats(text_views)

        x_text_tokens = data.x_text_tokens.unsqueeze(1) if data.x_text_tokens.ndim == 3 else data.x_text_tokens
        x_image_patches = data.x_image_patches.unsqueeze(1) if data.x_image_patches.ndim == 3 else data.x_image_patches
        text_mask = data.text_mask.unsqueeze(1) if data.text_mask.ndim == 1 else data.text_mask
        image_mask = data.image_mask.unsqueeze(1) if data.image_mask.ndim == 1 else data.image_mask

        return GraphFeatureData(
            edge_index=edge_index,
            x_text_tokens=x_text_tokens,
            x_image_patches=x_image_patches,
            text_mask=text_mask.to(dtype=torch.bool),
            image_mask=image_mask.to(dtype=torch.bool),
            text_token_counts=text_token_counts,
            text_truncated_mask=text_truncated_mask,
            num_nodes=len(entities),
            node_ids=getattr(data, "node_ids", [entity.graph_id for entity in entities]),
            text_ids=getattr(data, "text_ids", [entity.text_id or "" for entity in entities]),
            image_ids=getattr(data, "image_ids", [entity.image_id or "" for entity in entities]),
            metadata=getattr(data, "metadata", {}),
        )

    def compute_text_token_stats(self, raw_texts: Sequence[Any]) -> Tuple[torch.Tensor, torch.Tensor]:
        text_views = self._normalize_text_views(raw_texts)
        token_counts = torch.zeros((len(text_views), self.max_text_views), dtype=torch.long)
        truncated_mask = torch.zeros((len(text_views), self.max_text_views), dtype=torch.bool)
        valid_pairs = [
            (entity_index, view_index, text)
            for entity_index, views in enumerate(text_views)
            for view_index, text in enumerate(views[: self.max_text_views])
            if text and text.strip()
        ]
        if not valid_pairs:
            return token_counts, truncated_mask

        AutoTokenizer, _ = self._load_text_stack()
        tokenizer = AutoTokenizer.from_pretrained(self.text_model_name, **self._pretrained_kwargs(self.text_model_name))
        self._collect_text_token_stats(valid_pairs, tokenizer, token_counts, truncated_mask)
        return token_counts, truncated_mask

    @staticmethod
    def _load_text_stack():
        try:
            from transformers import AutoModel, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "transformers is required for text token extraction. Install it on the server or reuse an existing processed cache."
            ) from exc
        return AutoTokenizer, AutoModel

    @staticmethod
    def _load_image_stack():
        try:
            from transformers import AutoImageProcessor, ViTModel
        except ImportError:
            try:
                from transformers import ViTImageProcessor as AutoImageProcessor
                from transformers import ViTModel
            except ImportError as exc:
                raise RuntimeError(
                    "transformers is required for image patch extraction. Install it on the server or reuse an existing processed cache."
                ) from exc
        return AutoImageProcessor, ViTModel

    @staticmethod
    def _pretrained_kwargs(model_name: str) -> dict:
        local_only = Path(model_name).exists() or os.getenv("TRANSFORMERS_OFFLINE", "").lower() in {"1", "true", "yes"}
        return {"local_files_only": local_only}


UniMultimodalGraph = UniGraph
