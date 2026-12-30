#!/usr/bin/env bash
# Runs the checks to pass before opening a pull request (see CONTRIBUTING.md).
# Usage: ./run-before-merge.sh [backend] [frontend] [hooks]   (all of them by default)
set -euo pipefail

cd "$(dirname "$0")"

backend() (
  cd backend
  if [ -z "${VIRTUAL_ENV:-}" ]; then
    if [ ! -f venv/bin/activate ]; then
      echo "No virtual environment is active and backend/venv doesn't exist. Create it as described in CONTRIBUTING.md." >&2
      exit 1
    fi
    # shellcheck disable=SC1091
    source venv/bin/activate
  fi

  echo "==> backend: Ruff lint"
  ruff check

  echo "==> backend: Ruff format"
  ruff format --check

  echo "==> backend: Pyright"
  pyright

  echo "==> backend: Pytest"
  python -m pytest tests
)

frontend() (
  cd frontend

  echo "==> frontend: installing packages"
  npm ci

  echo "==> frontend: ESLint"
  npm run lint

  echo "==> frontend: build"
  npm run build
)

hooks() (
  echo "==> commit-msg hook tests"
  python3 -m unittest discover -s .githooks
)

if [ "$#" -eq 0 ]; then
  set -- backend frontend hooks
fi

for project in "$@"; do
  case "$project" in
    backend | frontend | hooks) ;;
    *)
      echo "Usage: $0 [backend] [frontend] [hooks]" >&2
      exit 2
      ;;
  esac
done

# Enable the repository's hooks (see CONTRIBUTING.md) so contributors don't
# need a separate setup step for them.
if [ "$(git config --get core.hooksPath || true)" != ".githooks" ]; then
  git config core.hooksPath .githooks
  echo "Enabled the repository's git hooks (core.hooksPath=.githooks)."
fi

for project in "$@"; do
  "$project"
done

echo "All checks passed."
