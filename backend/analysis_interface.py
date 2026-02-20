from __future__ import annotations

import base64
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Iterable


class OutputMode(str, Enum):
  BASE64 = "base64"
  BINARY = "binary"


@dataclass(frozen=True)
class AnalysisArtifacts:
  analysis: str
  png_paths: list[Path]


def snapshot_png_files(root: Path) -> dict[Path, float]:
  if not root.exists():
    return {}
  return {path.resolve(): path.stat().st_mtime for path in root.rglob("*.png")}


def collect_updated_png_files(root: Path, before: dict[Path, float]) -> list[Path]:
  if not root.exists():
    return []

  updated: list[Path] = []
  for path in root.rglob("*.png"):
    resolved = path.resolve()
    mtime = resolved.stat().st_mtime
    previous = before.get(resolved)
    if previous is None or mtime > previous:
      updated.append(resolved)

  if updated:
    return sorted(updated, key=lambda p: p.stat().st_mtime)

  # Fallback: if files were overwritten too quickly and mtime did not change,
  # return the most recent PNG so callers still get a result.
  existing = sorted((p.resolve() for p in root.rglob("*.png")), key=lambda p: p.stat().st_mtime, reverse=True)
  return existing[:1]


def pngs_as_base64(paths: Iterable[Path]) -> list[dict[str, str]]:
  encoded: list[dict[str, str]] = []
  for path in paths:
    encoded.append(
      {
        "filename": path.name,
        "data": base64.b64encode(path.read_bytes()).decode("ascii"),
      }
    )
  return encoded


def first_png_as_binary(paths: list[Path]) -> tuple[bytes, str]:
  if not paths:
    raise ValueError("No PNG results available.")
  first = paths[0]
  return first.read_bytes(), first.name
