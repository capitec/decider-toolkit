---
icon: lucide/git-branch
---

# Git Workflow

```mermaid
flowchart LR
    F["feature/&lt;name&gt;"] -- "PR" --> D["dev"]
    D -- "PR" --> M["main"]
    D -. "every merge" .-> P["PyPI pre-release"]
    M -. "tag v0.2.0" .-> R["Release"]
```

| Step | How | Rule | Result |
| --- | --- | --- | --- |
| Feature | Branch `feature/<name>` from `dev`. | Push freely. | — |
| Into `dev` | PR into `dev`, squash merge. | 1 code-owner approval, tests pass. | Publishes `0.1.2.devN` to PyPI as a pre-release. |
| Into `main` | PR from `dev` into `main`, merge commit. | 1 code-owner approval, tests pass, source must be `dev`. | Nothing is released yet. |
| Release | Push a `v<version>` tag on `main`. | Release managers only, approved in the `release` environment. | PyPI release, Docker images, versioned docs, GitHub Release. |

Code owners are listed in `.github/CODEOWNERS` (`@chrisva1994`, `@sjnarmstrong`). You can't approve your own pull request, and nobody pushes to `dev` or `main` directly.

```bash
# feature
git switch dev && git pull
git switch -c feature/short-description
git push -u origin feature/short-description   # then open a PR into dev

# release, after dev is merged into main
git switch main && git pull
git tag v0.2.0                                 # higher than the last: git tag --sort=-v:refname | head -1
git push origin v0.2.0
```

The version comes from the tag (`v<major>.<minor>.<patch>`), not from `pyproject.toml`. Dev builds count up from the last tag, so after `v0.1.1` they are `0.1.2.dev0`, `0.1.2.dev1`, and so on. Install one with `pip install --pre decikit`.

Dependabot version updates open against `dev`. GitHub's security updates open against `main`; apply them on a feature branch with `uv lock --upgrade-package <name>==<version>` and close the Dependabot PR.
