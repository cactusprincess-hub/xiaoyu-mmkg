# Repository Workflow

## Branching Rule

Every non-trivial round of work should start from a branch instead of going straight to `main`.

Recommended branch format:

- `codex/<topic>`

Examples:

- `codex/four-dim-schema`
- `codex/mkgy-validation`
- `codex/view-aggregator`

## Recommended Flow

1. Sync local `main`.
2. Create a new branch for the current task.
3. Make changes.
4. Run the relevant validation.
5. Commit only the intended files.
6. Push the branch.
7. Open a draft PR.
8. Merge only after validation is clean.

## Commit Scope

Keep code, docs, and metadata commits clean and intentional.
Do not mix unrelated experiments into one branch.

## Data Policy

This repository is documentation-first for datasets.
Do not push:

- raw image folders
- unpacked dataset trees
- processed tensors
- local caches

If a future workflow needs versioned large artifacts, use a dedicated storage strategy such as Git LFS or DVC instead of normal Git history.
