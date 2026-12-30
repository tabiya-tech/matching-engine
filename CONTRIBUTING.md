# Contributing to the Tabiya Matching Engine

Thank you for your interest in contributing to the **Tabiya Matching Engine**! Whether you're reporting a bug, improving documentation, writing tests, or contributing code, your help is always welcome.

By participating in this project, you agree to abide by our [Code of Conduct](CODE_OF_CONDUCT.md).

## Ways to Contribute

You don't need to write code to make a meaningful contribution:

- **Report bugs:** Let us know when something isn't working as expected.
- **Suggest improvements:** Share ideas for new features, API improvements, or better scoring.
- **Improve documentation:** Fix typos, clarify setup steps, or expand guides.
- **Add a language:** Help the engine match in more languages (see [Adding a language](README.md#adding-a-language)).
- **Write tests or code:** Fix issues, improve test coverage, or build new features.

## Reporting Bugs & Suggesting Ideas

**Found a security vulnerability?** Please don't open a public issue. Report it privately as described in our [Security Policy](SECURITY.md).

Before opening a new issue, please do a quick search of [existing GitHub issues](https://github.com/tabiya-tech/matching-engine/issues) to see if it has already been raised.

- **For bugs:** Include what you did, what you expected to happen, what actually happened, and any relevant logs or request/response payloads. Leave out real user data.
- **For feature ideas:** Describe the problem you're trying to solve and how the idea would help jobseekers, integrators, or developers.

If you're planning a large change, opening an issue first is a great way to align on the approach before spending time writing code.

## Making a Code Contribution

1. **Fork and branch**
   Fork the repository, clone your fork locally, and create a new branch from `main`:

   ```bash
   git checkout -b my-short-branch-name
   ```

2. **Set up your local environment**
   - **Commit message hook:** every commit message must follow our [commit message convention](#commit-messages-and-pull-request-titles). The repository's `commit-msg` hook checks each commit and rejects messages that don't follow it. It needs only Python 3.9+, and you don't have to install anything:
     - `./run-before-merge.sh` (step 4) turns it on the first time you run it. To have your commits checked from the start, turn it on yourself now:

       ```bash
       git config core.hooksPath .githooks
       ```

     This setting replaces `.git/hooks`, so any hooks you keep there stop running.
   - **Secret scanning hook:** the same setting turns on the repository's `pre-commit` hook, which scans the staged changes with [gitleaks](https://github.com/gitleaks/gitleaks) and rejects a commit that contains a secret, e.g. an API key or a cloud credential. It needs gitleaks 8.25.0 or later, e.g. `brew install gitleaks` (see [installing](https://github.com/gitleaks/gitleaks#installing)). Without gitleaks you can't commit while the hooks are on.
     - A false positive is silenced in [.gitleaks.toml](.gitleaks.toml), or by adding its fingerprint to [.gitleaksignore](.gitleaksignore).
     - Never bypass the hook with `--no-verify` to commit a real secret: a secret that was committed must be rotated, even if the commit is removed later.
     - To scan the whole history, run `gitleaks git` at the repository root.
   - **Backend:** Python 3.11, the version CI and the Dockerfile use:

     ```bash
     cd backend
     python3.11 -m venv venv
     source venv/bin/activate
     pip install -r requirements-dev.txt
     ```

     To run the service, see [Quick Start](README.md#quick-start) and [backend/app/SETTINGS.md](backend/app/SETTINGS.md).
   - **Frontend:** Node.js and npm. Run `npm ci` in `frontend/`.

3. **Make your changes**
   Keep pull requests focused on one change at a time so they are easier to review.

4. **Run the checks**
   Before opening a pull request, run the pre-merge script from the repository root in a bash-compatible terminal (Linux, macOS, or Cygwin; Windows cmd and PowerShell are not supported):

   ```bash
   ./run-before-merge.sh
   ```

   This turns on the repository's hooks from step 2 if they aren't on yet, and runs the checks of the backend (Ruff lint and format, Pyright, and Pytest), the frontend (ESLint and build), and the `commit-msg` hook. It uses `backend/venv` unless another virtual environment is active. To run only some of them, name them: `./run-before-merge.sh backend`, `frontend` or `hooks`.

   CI runs the backend's Ruff and Pyright checks, the hook tests, and the secret scan on every push. It doesn't run Pytest or the frontend's checks yet, so please run those yourself.

5. **Open a Pull Request**
   Push your branch to your fork and open a pull request targeting `main`. Briefly explain what changed and why, and reference any related GitHub issue (for example, `Closes #123`) or Jira ticket (for example, `CORE-123`).

## Code Style & Testing

- **Backend formatting & linting:** checked with [Ruff](https://docs.astral.sh/ruff/) ([backend/pyproject.toml](backend/pyproject.toml)). In `backend/`, run `ruff check --fix` and `ruff format` to auto-fix.
- **Type checking:** checked with [Pyright](https://github.com/microsoft/pyright). `Any` is banned in the types of function parameters and return values. Suppress an unavoidable use inline with `# noqa: ANN401` and a short reason.
- **Tests:** run with [Pytest](https://docs.pytest.org/) from `backend/`. They need no server, database or API key. See [backend/tests/README.md](backend/tests/README.md) for what each directory covers.
- **Logging:** never log user profiles, request or response bodies, or secrets, see [What must not be logged](README.md#what-must-not-be-logged).
- **Frontend:** checked with [ESLint](https://eslint.org/). Run `npm run lint` in `frontend/`.

You can also run each check individually:

```bash
# in backend/, with the virtual environment active
ruff check
ruff format --check
pyright
python -m pytest tests

# in frontend/
npm run lint
npm run build

# in the root directory
python3 -m unittest discover -s .githooks
```


## Commit Messages and Pull Request Titles

Both your **commit messages** and your **pull request title** must follow [Conventional Commits v1.0.0](https://www.conventionalcommits.org/en/v1.0.0/):

```text
<type>(<optional scope>): <description>
```

- **Commit messages:** the first line (the subject) of every commit follows this format. If the change needs more explanation, add a body after a blank line. The [`commit-msg` hook](#making-a-code-contribution) checks this as you commit. It accepts messages that git writes for you, such as merge commits, `Revert "…"` and `fixup!`.
- **Pull request titles:** we use **Squash and merge** on `main`, so **your pull request title becomes the commit message on `main`**. The **Validate PR title** check enforces the format on every pull request. You don't need to squash your commits yourself.

For breaking changes, add `!` before the colon (e.g., `feat(api)!: change the POST /match response format`) and explain the migration under `BREAKING CHANGE:` in the commit body and the PR description.

### Allowed Types

| Type | When to use | Example |
| --- | --- | --- |
| `feat` | A new user-facing or API feature | `feat(matching): add a province location tier` |
| `fix` | A bug fix | `fix(jobs): return an empty page past the last cursor` |
| `docs` | Documentation-only changes | `docs: clarify the scoring model in README` |
| `refactor` | Code restructuring without behavior changes | `refactor(ranking): split the ranking stages` |
| `perf` | Performance improvements | `perf(ranking): cache the occupation embeddings` |
| `test` | Adding or updating tests | `test(matching): cover users without skills` |
| `build` | Build system, packaging, or dependency updates | `build(deps): bump fastapi` |
| `ci` | CI/CD workflow changes | `ci: run the commit-msg hook tests` |
| `chore` | Maintenance tasks outside app code and tests | `chore: update .env.example` |
| `style` | Formatting or whitespace-only changes | `style(backend): format files with Ruff` |
| `revert` | Reverting a previous commit | `revert: feat(matching): add a province location tier` |

### Quick Rules

- **Scope** (optional): lowercase only (e.g., `matching`, `ranking`, `jobs`, `occupations`, `languages`, `location`, `backend`, `frontend`, `iac`, `docker`, `deps`, `ci`, `docs`).
- **Description:** start with a lowercase letter (or digit), use imperative mood (`add`, `fix`, not `added`/`fixes`), and do not end with a period (`.`).
- **Length:** aim for 72 characters or fewer (100 characters max).
- **Jira ticket (optional):** if your change corresponds to a Jira ticket, you can include the key in parentheses at the end of the commit subject or PR title (for example, `fix(jobs): return matches for every province (CORE-847)`).

If the **Validate PR title** check fails, simply click **Edit** next to your PR title on GitHub and save. The check re-runs automatically with no need to force-push.

To check a title before opening your PR, run the same validator the check uses ([.githooks/commit-msg](.githooks/commit-msg)):

```bash
python3 .githooks/commit-msg --title="feat(matching): add a province location tier"
```

## License

By contributing to the Tabiya Matching Engine, you agree that your contributions will be licensed under the project's [MIT License](LICENSE).
