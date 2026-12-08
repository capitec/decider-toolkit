---
icon: lucide/git-branch
---

# Git Workflow

Work moves through three kinds of branch, always in the same direction:

```mermaid
flowchart LR
    F["feature/&lt;name&gt;"] -- "PR · 1 admin approval" --> D["dev"]
    D -- "PR · 2 admin approvals" --> M["main"]
    D -. "every merge" .-> P["PyPI pre-release<br/>0.1.2.devN"]
    M -. "tag v0.2.0" .-> R["Release<br/>PyPI · Docker · docs"]
```

| Branch | What it holds | Who writes to it |
| --- | --- | --- |
| `feature/<name>` | One change in progress. | You, directly. |
| `dev` | The next release, integrated and tested. | Merged pull requests from `feature/*` only. |
| `main` | What has been, or is about to be, released. | Merged pull requests from `dev` only. |

Never branch from `main`, and never open a pull request from a feature branch straight to `main`.

## 1. Start a feature

Branch from an up-to-date `dev`:

```bash
git switch dev
git pull
git switch -c feature/short-description
```

Commit and push as often as you like; the branch is yours.

```bash
git push -u origin feature/short-description
```

## 2. Merge the feature into `dev`

Open a pull request with **base `dev`** and **compare `feature/short-description`**.

- It needs **one approval from an admin**, a code owner in `.github/CODEOWNERS` (today `@chrisva1994` and `@sjnarmstrong`). You can't approve your own pull request.
- The **PR Checks** workflow runs the test suite on it.
- Bring the branch up to date with `dev` first and resolve any conflicts on your branch, not on `dev`.
- Run `uv run pytest` locally; the same suite runs again before anything is published.

Delete the feature branch once it is merged.

## 3. Every merge to `dev` publishes a pre-release

Each push to `dev`, which in practice is each merged pull request, runs the **Publish dev** workflow (`.github/workflows/publish-dev.yml`):

1. It runs the test suite.
2. It works out the next development version. The base is the version after the last release tag, so after `v0.1.1` the builds are `0.1.2.dev0`, `0.1.2.dev1`, and so on, numbered from what PyPI already has.
3. It builds the wheel and publishes it to PyPI as a **pre-release**.

It runs in the `pypi-dev` environment, which has no reviewers, so a merge publishes without anyone approving it.

`pip` ignores pre-releases unless asked, so users on released versions never get one by accident. To try the latest `dev`:

```bash
pip install --pre decikit              # newest version, pre-releases included
pip install "decikit==0.1.2.dev3"      # one specific dev build
uv add --prerelease allow decikit      # the same with uv
```

## 4. Promote `dev` to `main`

When `dev` holds what should be the next release, open a pull request with **base `main`** and **compare `dev`**.

- It needs **two approvals from admins** before it can merge.
- The **PR Checks** workflow (`.github/workflows/pr.yml`) runs the full test suite, and **Branch guard** fails any pull request into `main` that doesn't come from `dev`.
- Merge with a merge commit, so `main` and `dev` keep the same history.

Merging into `main` does not release anything by itself. A release only happens when a tag is pushed.

## 5. Release with a tag

A release is cut by pushing a **version tag**, a git tag that names one commit on `main` as version `X.Y.Z`:

```bash
git switch main
git pull
git tag v0.2.0
git push origin v0.2.0
```

The tag must:

- **start with `v` and then the version**, `v<major>.<minor>.<patch>`, for example `v0.2.0` or `v1.0.0`. The package version is read from this tag (hatch-vcs), not from `pyproject.toml`; a tag that doesn't match `v[0-9]*` is ignored.
- **point at the merged commit on `main`**, so the release is exactly what was approved.
- **be higher than the last release.** See the latest with `git tag --sort=-v:refname | head -1`. Bump the patch for fixes, the minor for new features, the major for breaking changes.

Only release managers can create `v*` tags; the `Protect-tags` ruleset blocks everyone else, and nobody can move or delete one once it exists. Pushing the tag runs the **Release** workflow (`.github/workflows/release.yml`), which waits for approval on the `release` environment and then:

1. runs the tests and publishes `decikit` `0.2.0` to PyPI;
2. builds and pushes the Docker images, tagged with the version and `latest`;
3. builds this documentation site for the version and deploys it to GitHub Pages;
4. creates the GitHub Release `v0.2.0` with generated notes, the wheel and the docs bundle.

## Dependency updates

Dependabot opens its weekly version updates against `dev` (`.github/dependabot.yml`), so they follow the same path as a feature. Security updates are the exception: GitHub always opens them against `main`. Apply those on `dev` instead (`uv lock --upgrade-package <name>==<version>`), then close the Dependabot pull request.
