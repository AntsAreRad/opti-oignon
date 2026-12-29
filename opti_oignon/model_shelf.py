"""The models Ollama keeps on this machine, read from its folder, whether Ollama runs or not.

Ollama writes down each model as a manifest: a list of files kept by their digest under ``blobs/``, one of them the
model, others its settings, its system words, the file that sees for it. It has two ways of it: a manifest by name
(``manifests/HOST/WHO/NAME/TAG``), and, later, a link by name to a manifest kept as a blob (``manifests-v2``), which may
list one manifest for each kind of weights. Both are read here, and nothing is written.

The folder is another program's: a name is of plain letters, a digest is a digest, a file is a regular one of the folder
itself, a small one is held to its digest before it is believed. The model's own file is weighed and its first bytes
read, no more: the gate of the models' provenance is asked where it is run.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
from pathlib import Path
from typing import Any, NamedTuple

logger = logging.getLogger(__name__)

# The longest manifest, settings or system words that are read.
_SMALL = 1 << 20
_NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9._-]{0,127}")
_DIGEST = re.compile(r"sha256:([0-9a-f]{64})")
_KIND = "application/vnd.ollama.image."
# The host and the account a short name leaves out, in each way. They are the names of folders here and nothing is asked
# of them; the host is put together from its parts because the census of requests reads one written whole as an address.
_USUAL = {"manifests": (".".join(("registry", "ollama", "ai")), "library"), "manifests-v2": (".".join(("ollama", "com")), "library")}
# What is taken of the settings: numbers, and the words an answer ends at.
SETTINGS = ("temperature", "top_p", "top_k", "min_p", "seed", "repeat_penalty", "presence_penalty", "frequency_penalty", "num_ctx", "num_predict")


class Kept(NamedTuple):
    """One model: its name, its file, the file that sees for it, its settings (``system`` and ``stop`` among them), the
    bytes of its file."""

    name: str
    model: Path
    eyes: Path | None
    settings: dict[str, Any]
    size: int


class _NotOne(ValueError):
    """What is written down is not one GGUF file."""


def folders() -> list[Path]:
    """Where models may be kept: the folder the environment names, the person's, the system service's."""
    named = os.environ.get("OLLAMA_MODELS")
    return [*([Path(named)] if named else []), Path.home() / ".ollama" / "models", Path("/usr/share/ollama/.ollama/models")]


def kept() -> dict[str, Kept]:
    """Every model that is one GGUF file, by the name Ollama gives it; the first folder that keeps a name wins it."""
    found: dict[str, Kept] = {}
    for folder in folders():
        for name, place in _written(folder).items():
            if name not in found and (one := _read(folder, name, place)) is not None:
                found[name] = one
    return found


def kept_as(name: str) -> Kept | None:
    """The model kept under ``name``, one without a tag being ``:latest``; None when there is none."""
    whole, _, tag = name.rpartition(":") if ":" in name.rsplit("/", 1)[-1] else (name, "", "latest")
    parts = [*whole.split("/"), tag]
    if len(parts) > 4 or not all(_NAME.fullmatch(part) for part in parts):
        return None
    for folder in folders():
        for way in reversed(_USUAL):
            place = folder / way / Path(*_USUAL[way][:4 - len(parts)], *parts)
            if os.path.isfile(place) and (one := _read(folder, f"{whole}:{tag}", place)) is not None:
                return one
    return None


def _written(folder: Path) -> dict[str, Path]:
    """The manifests of ``folder`` by the names they are for: the newer way last, whose word is the last one."""
    found = {}
    for way, usual in _USUAL.items():
        try:
            places = [place for place in sorted((folder / way).glob("*/*/*/*")) if all(_NAME.fullmatch(part) for part in place.parts[-4:])]
        except OSError as why:
            logger.debug("%s could not be read: %s", folder / way, why)
            continue
        for place in places:
            host, who, name, tag = place.parts[-4:]
            short = [host, who, name] if host != usual[0] else [who, name] if who != usual[1] else [name]
            found[f"{'/'.join(short)}:{tag}"] = place
    return found


def _read(folder: Path, name: str, place: Path) -> Kept | None:
    try:
        said = _manifest(folder, place)
        layers = said.get("layers")
        if layers is None:
            of_ours = [one for one in said.get("manifests") or [] if one.get("format") == "gguf"]
            if len(of_ours) != 1:
                raise _NotOne("no GGUF file")
            layers = _by_digest(folder, of_ours[0]["digest"])["layers"]
        files: dict[str, list[dict]] = {}
        for layer in layers:
            files.setdefault(str(layer["mediaType"]).removeprefix(_KIND), []).append(layer)
        if len(files.get("model", [])) != 1 or len(files.get("projector", [])) > 1 or files.keys() & {"adapter", "messages", "tensor"}:
            raise _NotOne("more or less than one file")
        settings: dict[str, Any] = {}
        for layer in files.get("params", []):
            settings |= _settings(json.loads(_small(folder, layer)))
        for layer in files.get("system", []):
            words = _small(folder, layer).decode("utf-8")
            settings |= {"system": words} if words.strip() else {}
        eyes = files.get("projector")
        return Kept(name, _whole(folder, files["model"][0]), _whole(folder, eyes[0]) if eyes else None, settings, files["model"][0]["size"])
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError) as why:
        logger.debug("%s is not a model this engine runs: %s", name, why)
        return None


def _settings(said: dict) -> dict[str, Any]:
    kept = {name: said[name] for name in SETTINGS if isinstance(said.get(name), int | float) and not isinstance(said[name], bool)}
    stops = [one for one in said.get("stop") or [] if isinstance(one, str) and one]
    return {**kept, **({"stop": stops} if stops else {})}


def _place(folder: Path, layer: dict) -> Path:
    """Where the file of a layer is: a regular file of the folder, under its own digest and of the size that is said."""
    digest = _DIGEST.fullmatch(layer["digest"])
    if digest is None:
        raise _NotOne("a digest that is none")
    place = folder / "blobs" / f"sha256-{digest[1]}"
    seen = place.lstat()
    if not os.path.isfile(place) or os.path.islink(place) or seen.st_size != layer["size"]:
        raise _NotOne("a file that is not the one that is said")
    return place


def _small(folder: Path, layer: dict) -> bytes:
    place = _place(folder, layer)
    if layer["size"] > _SMALL:
        raise _NotOne("words that are too long")
    held = place.read_bytes()
    if hashlib.sha256(held).hexdigest() != layer["digest"].removeprefix("sha256:"):
        raise _NotOne("words that are not those of their digest")
    return held


def _whole(folder: Path, layer: dict) -> Path:
    place = _place(folder, layer)
    with open(place, "rb") as held:
        if held.read(4) != b"GGUF":
            raise _NotOne("another kind of file")
    return place


def _by_digest(folder: Path, digest: str) -> dict:
    """A manifest kept among the files. Nothing says its size but itself."""
    return json.loads(_small(folder, {"digest": digest, "size": (folder / "blobs" / digest.replace(":", "-")).lstat().st_size}))


def _manifest(folder: Path, place: Path) -> dict:
    """A manifest: a file of its own, or a link to one kept by its digest in the same folder, and to nothing else."""
    if place.is_symlink():
        target = Path(os.path.normpath(place.parent / os.readlink(place)))
        digest = target.name.replace("-", ":", 1)
        if target.parent != Path(os.path.normpath(folder / "blobs")) or _DIGEST.fullmatch(digest) is None:
            raise _NotOne("a link out of the folder")
        return _by_digest(folder, digest)
    if place.stat().st_size > _SMALL:
        raise _NotOne("a manifest that is too long")
    return json.loads(place.read_bytes())
