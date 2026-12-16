"""Multi-font Arabic registry with deterministic discovery and SHA-256 provenance."""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass
from pathlib import Path

MANIFEST_PATH = Path(__file__).with_name("manifest.json")
ASSETS_FONTS_DIR = Path(__file__).resolve().parents[4] / "assets" / "fonts"

_SYSTEM_FONT_DIRS: tuple[Path, ...] = (
    ASSETS_FONTS_DIR,
    Path("/usr/share/fonts"),
    Path("/usr/local/share/fonts"),
    Path.home() / ".local/share/fonts",
)


@dataclass(frozen=True)
class ResolvedFont:
    family: str
    license: str
    path: Path
    sha256: str


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def discover_arabic_fonts(extra_dirs: tuple[Path, ...] = ()) -> list[ResolvedFont]:
    """Discover installed Arabic fonts matching manifest.json."""
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    search_dirs = [*extra_dirs, *(d for d in _SYSTEM_FONT_DIRS if d.exists())]
    resolved: list[ResolvedFont] = []
    for entry in manifest["fonts"]:
        for fname in entry["filenames"]:
            found = None
            for root in search_dirs:
                matches = list(root.rglob(fname))
                if matches:
                    found = matches[0]
                    break
            if found is not None:
                resolved.append(
                    ResolvedFont(
                        family=entry["family"],
                        license=entry["license"],
                        path=found,
                        sha256=_file_sha256(found),
                    )
                )
                break
    return resolved


def select_arabic_font(seed: int, extra_dirs: tuple[Path, ...] = ()) -> ResolvedFont | None:
    """Deterministically select an installed Arabic font for the given seed."""
    fonts = discover_arabic_fonts(extra_dirs=extra_dirs)
    if not fonts:
        return None
    rng = random.Random(seed)
    return rng.choice(fonts)
