"""Explicit, conservative source inventory. An incomplete walk never proves deletion."""
from __future__ import annotations

import copy
import fnmatch
import hashlib
import ntpath
import os
from dataclasses import dataclass, field
from pathlib import Path


class SourceIdentityError(ValueError):
    """Ambiguous identities invalidate the whole scan before any upserts."""


def _require_same_file(first: Path | str, second: Path | str, kind: str) -> None:
    try:
        same = os.path.samefile(first, second)
    except OSError as exc:
        raise SourceIdentityError(f"Cannot verify canonical {kind} identity: {first}, {second}: {exc}") from exc
    if not same:
        # Do not let the ordinary partial-scan handler publish either candidate.
        raise SourceIdentityError(f"Canonical {kind} collision: {first}, {second}")


def canonical(path: Path | str) -> str:
    value = str(path)
    if os.name == "nt":
        if value.startswith("\\\\?\\UNC\\"):
            value = "\\\\" + value[8:]
        elif value.startswith("\\\\?\\"):
            value = value[4:]
        return ntpath.normcase(ntpath.normpath(value)).replace("\\", "/")
    return os.path.normpath(value)


def lexical(path: Path) -> str:
    return canonical(os.path.abspath(path))


def identity(prefix: str, value: str) -> str:
    return hashlib.sha256((prefix + value).encode("utf-8")).hexdigest()


def in_scope(key: str, root: str, exclusions: list[str]) -> bool:
    # Canonical keys use slashes even on Windows; compare whole components.
    parts, base = key.split("/"), root.rstrip("/").split("/")
    if parts[:len(base)] != base or len(parts) <= len(base):
        return False
    return not any(excluded(p, exclusions) for p in parts[len(base):])


def excluded(name: str, patterns: list[str]) -> bool:
    if os.name == "nt":
        name, patterns = name.lower(), [p.lower() for p in patterns]
    return any(fnmatch.fnmatchcase(name, pattern) for pattern in patterns)


@dataclass
class Observation:
    path: Path
    owners: set[str] = field(default_factory=set)


@dataclass
class Scan:
    sources: dict
    files: dict[str, Observation] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)

    @property
    def complete(self) -> bool:
        return not self.errors


def scan_sources(roots: list[Path], extensions: set[str], exclusions: list[str],
                 previous: dict | None = None) -> Scan:
    if not roots:
        raise ValueError("Empty sources cannot clear an index")
    saved = copy.deepcopy(previous or {})
    for source in saved.values():
        source.update(active=False, complete=False)
    result = Scan(saved)
    walked: set[str] = set()
    for configured in roots:
        alias = lexical(configured)
        source_id = None
        try:
            root = configured.resolve(strict=True)
            if not root.is_dir():
                raise NotADirectoryError(str(root))
            root_key = canonical(root)
            source_id = identity("source:v1:", root_key)
            source = saved.setdefault(source_id, {"canonical": root_key, "aliases": []})
            if source_id in walked:
                # Detect possible Windows case-sensitive collisions, not aliases.
                _require_same_file(root, source["display"], "root")
            source.update(display=str(root), active=True)
            if alias not in source["aliases"]:
                source["aliases"].append(alias)
            if source_id in walked:
                continue
            walked.add(source_id)
            before = len(result.errors)

            def walk(folder: Path) -> None:
                try:
                    with os.scandir(folder) as entries:
                        for entry in entries:
                            if excluded(entry.name, exclusions):
                                continue
                            try:
                                path = Path(entry.path)
                                if entry.is_symlink() or path.is_junction():
                                    raise OSError(f"Nested link skipped; configure as a root: {path}")
                                entry.stat(follow_symlinks=False)
                                if entry.is_dir(follow_symlinks=False):
                                    walk(path)
                                elif entry.is_file(follow_symlinks=False) and path.suffix.lower() in extensions:
                                    resolved = path.resolve(strict=True)
                                    key = canonical(resolved)
                                    old = result.files.get(key)
                                    if old is not None:
                                        _require_same_file(old.path, resolved, "file")
                                    result.files.setdefault(key, Observation(resolved)).owners.add(source_id)
                            except OSError as exc:
                                result.errors.append(f"{entry.path}: {exc}")
                except OSError as exc:
                    result.errors.append(f"{folder}: {exc}")

            walk(root)
            source["complete"] = len(result.errors) == before
        except OSError as exc:
            # Keep the canonical root from a previous successful observation.
            for sid, source in saved.items():
                if alias in source.get("aliases", []) or sid == source_id:
                    source.update(active=True, complete=False)
            result.errors.append(f"Source {configured}: {exc}")
    return result
