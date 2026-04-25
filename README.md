# Xiaoyu MMKG

Fine-grained multimodal graph extraction pipeline for MMKG datasets with token-level text features and patch-level vision features.

## Repository Scope

This repository tracks:

- extraction code from `/root/autodl-tmp/xiaoyuz`
- lightweight dataset inventory, audit scripts, and notes from `/root/autodl-tmp/datasets/xiaoyu_mmkg`
- engineering documents and workflow notes

This repository does **not** track:

- raw images
- unpacked raw datasets
- large processed feature tensors such as `*.pt`
- temporary Codex state, logs, or cache files

## Structure

- `code/`
  Remote extraction code and dataset classes.
- `dataset/`
  Lightweight inventory, audit scripts, and dataset notes.
- `docs/`
  Engineering notes and repository workflow docs.
- `scripts/`
  Small git helpers for branch-first development and draft PR publishing.

## Current Pipeline

The code currently uses a three-level dataset design:

- `UniGraph`
- `UniMMKG`
- dataset-specific adapters: `UniMKGW`, `UniMKGY`, `UniDB15K`

Current feature protocol:

- text: `[N, K, 128, 768]`
- vision: `[N, K, 197, 768]`
- masks: `[N, K]`

The current default is `K = 1`, but the code path is already prepared for future multi-view expansion.

## Remote Source Paths

Reference source locations on the server:

- code: `/root/autodl-tmp/xiaoyuz`
- datasets: `/root/autodl-tmp/datasets/xiaoyu_mmkg`

## Publication Policy

Only code, metadata, and documentation should be committed here.
Do not commit raw dataset folders, extracted image folders, or generated feature tensors.

## Git Workflow Helpers

After GitHub authentication is complete, use:

- `bash scripts/start_branch.sh four-dim-schema`
- `bash scripts/push_pr.sh`

The first command creates or switches to `codex/<topic>`.
The second pushes the current branch and opens a draft PR against `main`.
