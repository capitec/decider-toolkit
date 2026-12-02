from pathlib import Path


def project_root(start) -> Path | None:
    """The nearest ancestor of `start` (a file or a directory) holding a `configs/` directory, as `decikit serve` finds one."""
    path = Path(start).resolve()
    directory = path if path.is_dir() else path.parent
    for candidate in [directory, *directory.parents]:
        if (candidate / "configs").is_dir():
            return candidate
    return None
