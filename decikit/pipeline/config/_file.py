from __future__ import annotations

import json
import os
import shutil
import typing as t
from pathlib import Path
from uuid import uuid4

from ._store import ConfigStore
from ._versions import _CANONICAL, Version, VersionedConfig


def _raise(error: OSError) -> t.NoReturn:
    raise error


class JsonFileStore(ConfigStore):
    """A config store in a directory: `{basepath}/{version}/{key}.json`.

    A dotted key is a subdirectory, so `"credit.params"` is
    `{basepath}/1.2.0/credit/params.json`.

    Examples
    --------
    ```python
    store = JsonFileStore(basepath="configs")
    store.create_version({"params": {"cut": 0.7}})   # configs/0.0.0/params.json
    ```
    """

    type: t.Literal["file:json"] = "file:json"
    basepath: str = "configs"

    def versions(self) -> list[Version]:
        root = Path(self.basepath)
        if not root.is_dir():
            return []
        return sorted(Version.parse(e.name) for e in root.iterdir() if _CANONICAL.fullmatch(e.name) and e.is_dir())

    def read(self, version: str | Version) -> VersionedConfig:
        version = Version.parse(version)
        root = Path(self.basepath, str(version))
        if not root.is_dir():
            raise FileNotFoundError(f"config version {version} not found in {self.basepath!r}")
        # Not rglob: it skips a directory it cannot list, so its documents would go missing without an error.
        paths = [folder / name for folder, dirs, files in root.walk(on_error=_raise) for name in dirs + files]
        config = {
            ".".join(path.relative_to(root).with_suffix("").parts): json.loads(path.read_bytes())
            for path in sorted(paths) if path.match("*.json")
        }
        return VersionedConfig(version, config)

    def _write(self, versioned: VersionedConfig) -> None:
        final = Path(self.basepath, str(versioned.version))
        if final.exists():
            raise FileExistsError(f"config version {versioned.version} already exists in {self.basepath!r}")
        os.makedirs(self.basepath, exist_ok=True)
        # Written aside and renamed into place, so a failed write never shows up as a version.
        # Not mkdtemp: its directory is private to this user, and the version keeps that mode.
        staging = Path(self.basepath, f".{uuid4().hex}")
        staging.mkdir()
        try:
            for key, value in versioned.config.items():
                parts = key.split(".")
                if any(part in ("", ".", "..") or "/" in part or "\\" in part or "\x00" in part for part in parts):
                    raise ValueError(f"config key {key!r} is not a safe path: a dotted key must be plain names")
                path = staging.joinpath(*parts).with_suffix(".json")
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(value, indent=2))
            os.rename(staging, final)
        except BaseException:
            shutil.rmtree(staging, ignore_errors=True)
            raise
