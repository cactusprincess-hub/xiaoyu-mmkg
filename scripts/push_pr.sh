#!/usr/bin/env bash

set -euo pipefail

branch="$(git rev-parse --abbrev-ref HEAD)"

if [[ "${branch}" == "main" ]]; then
  echo "refusing to open a PR from main; create a codex/<topic> branch first"
  exit 1
fi

git push -u origin "${branch}"
gh pr create --draft --base main --head "${branch}"
