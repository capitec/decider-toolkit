from pathlib import Path


def project_root(start) -> Path | None:
    """The nearest ancestor of `start` (a file or a directory) holding a `configs/` directory, as `decikit serve` finds one."""
    path = Path(start).resolve()
    directory = path if path.is_dir() else path.parent
    for candidate in [directory, *directory.parents]:
        if (candidate / "configs").is_dir():
            return candidate
    return None


def src_paths(project) -> list[str]:
    """`project/src` as a one-item list when the project keeps its package there, else `[]`."""
    src = Path(project) / "src"
    return [str(src)] if src.is_dir() else []
