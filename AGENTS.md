# Agent Instructions

The Tabiya Matching Engine: a FastAPI service that ranks jobs and occupations for a user, with a small web client and its infrastructure. The human contributor guide is [CONTRIBUTING.md](CONTRIBUTING.md).

| Directory | What it is | Tooling |
| --- | --- | --- |
| `backend/app/` | The service: `matching/` (`POST /match`), `jobs/` (`GET /jobs`, `GET /jobs/stats`), `ranking/`, `occupations/`, `location/`, `languages/`, `clients/` (Gemini, cross-encoder), `observability/` (Langfuse) | Python 3.11, FastAPI, `requirements.txt` |
| `backend/tests/` | Tests, one directory per layer (see its [README](backend/tests/README.md)) | Pytest |
| `backend/tools/`, `backend/scripts/`, `scripts/` | Offline tools for benchmarking, diagnostics, and maintenance. New files in `backend/scripts/` are gitignored, unless you add an exception to `.gitignore` | Python 3.11 |
| `backend/resources/` | Skill taxonomy, occupations, and preference data the service loads at startup | |
| `data/` | Sample users and jobs for the offline tools, and the scripts that prepare them | Python 3.11 |
| `frontend/` | Small web client for the matching API | React, Vite, npm |
| `iac/` | Google Cloud infrastructure (Cloud Run, API Gateway) | Pulumi (Python), Poetry |
| `.githooks/` | Secret scanning (`pre-commit`), and the Conventional Commits validator (`commit-msg`) with its regression tests | gitleaks, Python 3.9+ (stdlib only) |

## Checks

Run `./run-before-merge.sh`, or run these directly.

In `backend/`, with a Python 3.11 virtual environment active and `requirements-dev.txt` installed:

```bash
ruff check            # fix with: ruff check --fix
ruff format --check   # fix with: ruff format
pyright
python -m pytest tests
```

In `frontend/`, after `npm ci`:

```bash
npm run lint
npm run build
```

In the root directory:

```bash
python3 -m unittest discover -s .githooks
```

CI (`.github/workflows/main.yml`) runs Ruff, Pyright, the hook tests, and the secret scan on every push. It doesn't run Pytest or the frontend's checks, so run those yourself before you call a change done.

## Tests

- Add or update tests for code you change, in the directory of `backend/tests/` that fits its layer.
- Tests need no server, database, or API key. Keep it that way: mock Gemini, the cross-encoder, and MongoDB.

## Boundaries

- Never commit secrets, `.env` files, `*-env.yaml` files, or real user or job seeker data.
- Never log user profiles, request or response bodies, text sent to Gemini, embedding vectors, or secrets, at any level (see [What must not be logged](README.md#what-must-not-be-logged)).
- `Any` is banned in the types of function parameters and return values (Ruff's `ANN401`). Suppress an unavoidable use inline with `# noqa: ANN401` and a short reason.
- `torch` is pinned in both `backend/requirements.txt` and `backend/Dockerfile`. Change both together.
- Never run `pulumi up` or `backend/build-and-deploy.sh` unless asked.
- Keep each pull request to one task, targeting `main`.
- If the `commit-msg` or `pre-commit` hook rejects a commit, fix the cause instead of using `git commit --no-verify`.

## Commit messages and pull request titles

Commit subjects and PR titles both follow [Conventional Commits](https://www.conventionalcommits.org/): `<type>(<optional scope>): <description>`. PRs are squash-merged, so the PR title becomes the commit message on `main`. The `.githooks/commit-msg` hook checks commits, and `.github/workflows/pr-title.yml` runs the same script on PR titles. To check a title before opening a PR, run `python3 .githooks/commit-msg --title="<title>"`.

- Types: `feat`, `fix`, `docs`, `refactor`, `perf`, `test`, `build`, `ci`, `chore`, `style`, `revert`
- Scope: optional and lowercase, e.g. `matching`, `ranking`, `jobs`, `backend`, `frontend`, `iac`, `deps`
- Description: imperative, starts with a lowercase letter or digit, no trailing period. Aim for ≤72 characters in total (hard limit 100).
- Reference the Jira key at the end of the subject or title, e.g. `fix(jobs): return matches for every province (CORE-847)`, or `Closes #123` in the PR description.
- Breaking change: add `!` before `:` and explain the migration under `BREAKING CHANGE:` in the commit body and PR description.
