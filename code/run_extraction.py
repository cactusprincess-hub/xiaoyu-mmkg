import argparse
import sys
from pathlib import Path

import torch

sys.path.append(str(Path(__file__).resolve().parent))

from src.data.dataset_registry import build_dataset, list_supported_datasets


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run fine-grained multimodal graph feature extraction.")
    parser.add_argument("--root-dir", default=None)
    parser.add_argument("--dataset", default="MKG-W")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-text-len", type=int, default=128)
    parser.add_argument("--text-batch-size", type=int, default=64)
    parser.add_argument("--image-batch-size", type=int, default=16)
    parser.add_argument("--max-text-views", type=int, default=1)
    parser.add_argument("--max-image-views", type=int, default=1)
    parser.add_argument("--list-datasets", action="store_true")
    args = parser.parse_args()

    if args.list_datasets:
        print("\n".join(list_supported_datasets()))
        raise SystemExit(0)

    print(f"Starting extraction for {args.dataset} on {args.device}...")
    dataset = build_dataset(
        dataset_name=args.dataset,
        device=args.device,
        root_dir=args.root_dir,
        max_text_len=args.max_text_len,
        text_batch_size=args.text_batch_size,
        image_batch_size=args.image_batch_size,
        max_text_views=args.max_text_views,
        max_image_views=args.max_image_views,
    )
    data = dataset.data

    print("=" * 60)
    print(f"Dataset Class : {dataset.__class__.__name__}")
    print(f"Processed File: {dataset.processed_path}")
    print(f"Graph Nodes   : {data.num_nodes}")
    print(f"Edge Index    : {tuple(data.edge_index.shape)}")
    print(f"Text Tokens   : {tuple(data.x_text_tokens.shape)}")
    print(f"Image Patches : {tuple(data.x_image_patches.shape)}")
    print(f"Text Mask     : {int(data.text_mask.sum().item())} valid text views")
    print(f"Image Mask    : {int(data.image_mask.sum().item())} valid image views")
    print(f"Text Truncate : {int(data.text_truncated_mask.sum().item())} text views exceeded {args.max_text_len} tokens")
    if getattr(data, "metadata", None):
        print(f"Metadata Keys : {sorted(data.metadata.keys())}")
    print("=" * 60)
