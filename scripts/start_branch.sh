#!/usr/bin/env bash

set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "usage: bash scripts/start_branch.sh <topic>"
  exit 1
fi

topic="$1"
branch="codex/${topic}"

git fetch origin main >/dev/null 2>&1 || true

if git show-ref --verify --quiet "refs/heads/${branch}"; then
  git checkout "${branch}"
else
  git checkout -b "${branch}"
fi

echo "current branch: ${branch}"
