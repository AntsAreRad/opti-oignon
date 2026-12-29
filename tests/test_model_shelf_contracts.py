"""Contracts of ``opti_oignon/model_shelf.py``: the models Ollama keeps on this machine, read without Ollama.

  * SH1 -- every model kept is listed by the name Ollama gives it, both ways it writes them down, with its file, the file
    that sees for it, and its settings; one made again under its name is what it was made last;
  * SH2 -- what is not one GGUF file for this machine's engine is not one of them: an adapter, messages of its own, another
    kind of weights, a file of another size than was said, a download that is not over;
  * SH3 -- the folder is not believed: no file out of it is reached, by a link, a digest or a name, nothing larger than it
    should be is read, and words that are not those of their digest are refused;
  * SH4 -- the folders looked in are the one the environment names, the person's, then the system's.
"""
import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_gguf_files_contracts import _gguf  # noqa: E402

BUDGET_S = {
    "test_sh1_what_is_kept_is_listed_with_its_file_and_settings": 1.0,
    "test_sh2_what_is_not_one_file_is_not_one_of_them": 1.0,
    "test_sh3_the_folder_is_not_believed": 1.0,
    "test_sh4_where_it_looks": 1.0,
}

_KIND = "application/vnd.ollama.image."


class _Shelf:
    def __init__(self, folder):
        self.folder = folder
        (folder / "blobs").mkdir(parents=True)

    def blob(self, held):
        name = hashlib.sha256(held).hexdigest()
        (self.folder / "blobs" / f"sha256-{name}").write_bytes(held)
        return {"digest": f"sha256:{name}", "size": len(held)}

    def file(self, **more):
        path = _gguf(self.folder / "one", **more)
        held = path.read_bytes()
        path.unlink()
        return self.blob(held)

    def layer(self, kind, held):
        return {"mediaType": _KIND + kind, **(held if isinstance(held, dict) and "digest" in held else self.blob(json.dumps(held).encode() if not isinstance(held, str) else held.encode()))}

    def manifest(self, *layers):
        return {"schemaVersion": 2, "layers": list(layers)}

    def old(self, name, said, tag="latest", host="registry.ollama.ai", who="library"):
        path = self.folder / "manifests" / host / who / name / tag
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(said))
        return path

    def new(self, name, said, tag="latest", who="library"):
        """The newer way: a link to the manifest, itself kept among the files by its digest."""
        path = self.folder / "manifests-v2" / "ollama.com" / who / name / tag
        path.parent.mkdir(parents=True, exist_ok=True)
        path.unlink(missing_ok=True)
        path.symlink_to(Path("../../../../blobs") / self.blob(json.dumps(said).encode())["digest"].replace(":", "-"))
        return path

    def at(self, layer):
        return self.folder / "blobs" / layer["digest"].replace(":", "-")


@pytest.fixture
def shelf(tmp_path, monkeypatch):
    from opti_oignon import model_shelf

    one = _Shelf(tmp_path / "shelf")
    one.module = model_shelf
    monkeypatch.setattr(model_shelf, "folders", lambda: [one.folder])
    return one


def test_sh1_what_is_kept_is_listed_with_its_file_and_settings(shelf):
    model, eyes = shelf.file(), shelf.file(arch="clip")
    params = {"temperature": 1, "top_k": 20, "stop": ["<|end|>", "\nUser:"], "num_ctx": 1024, "mirostat": 2, "top_p": "0.9", "seed": True}
    shelf.old("mine", shelf.manifest(shelf.layer("model", model), shelf.layer("template", "{{ .Prompt }}"), shelf.layer("system", "You are Ada."),
                                     shelf.layer("params", params), shelf.layer("license", "MIT")), tag="4b")
    shelf.old("theirs", shelf.manifest(shelf.layer("model", model), shelf.layer("projector", eyes)), who="ada")
    shelf.old("far", shelf.manifest(shelf.layer("model", model)), host="hf.co", who="ada")
    held = shelf.module.kept()
    assert sorted(held) == ["ada/theirs:latest", "hf.co/ada/far:latest", "mine:4b"]
    one = held["mine:4b"]
    assert one.model == shelf.at(model) and one.eyes is None and one.size == model["size"]
    assert one.settings == {"temperature": 1, "top_k": 20, "stop": ["<|end|>", "\nUser:"], "num_ctx": 1024, "system": "You are Ada."}
    assert held["ada/theirs:latest"].eyes == shelf.at(eyes)
    # The newer way, and one that keeps several kinds of the same model.
    plain = json.dumps(shelf.manifest(shelf.layer("model", model), shelf.layer("params", {"top_k": 3}))).encode()
    other = shelf.blob(json.dumps(shelf.manifest(shelf.layer("tensor", "x"))).encode())
    shelf.new("several", {"schemaVersion": 2, "manifests": [{"digest": other["digest"], "runner": "mlx", "format": "safetensors"},
                                                           {"digest": shelf.blob(plain)["digest"], "runner": "llamacpp", "format": "gguf"}]})
    shelf.new("mine", shelf.manifest(shelf.layer("model", model), shelf.layer("params", {"top_k": 7})), tag="4b")
    held = shelf.module.kept()
    assert held["several:latest"].settings == {"top_k": 3} and held["mine:4b"].settings == {"top_k": 7}, "made last"
    assert shelf.module.kept_as("mine:4b").settings == {"top_k": 7} and shelf.module.kept_as("several").model == shelf.at(model)
    assert shelf.module.kept_as("none") is None


def test_sh2_what_is_not_one_file_is_not_one_of_them(shelf):
    model = shelf.file()
    good = shelf.layer("model", model)
    for name, layers in (("tuned", [good, shelf.layer("adapter", "x")]), ("talks", [good, shelf.layer("messages", [])]), ("two", [good, good]),
                         ("none", [shelf.layer("params", {})]), ("tensors", [shelf.layer("tensor", "x")]), ("other", [shelf.layer("model", "not a gguf")]),
                         ("short", [{**good, "size": good["size"] + 1}]), ("away", [{**good, "digest": "sha256:" + "0" * 64}])):
        shelf.old(name, shelf.manifest(*layers))
    shelf.old("listed", {"schemaVersion": 2, "layers": "x"})
    shelf.old("odd", ["x"])
    shelf.old("good", shelf.manifest(good))
    assert sorted(shelf.module.kept()) == ["good:latest"]


def test_sh3_the_folder_is_not_believed(shelf, tmp_path, monkeypatch):
    model = shelf.file()
    good = shelf.layer("model", model)
    out = _gguf(tmp_path / ("sha256-" + "a" * 64))
    (shelf.folder / "blobs" / out.name).symlink_to(out)
    shelf.old("linked", shelf.manifest({**good, "digest": "sha256:" + "a" * 64, "size": out.stat().st_size}))
    shelf.old("climbs", shelf.manifest({**good, "digest": "sha256:../../" + out.name, "size": out.stat().st_size}))
    secret = tmp_path / "secret"
    secret.write_text(json.dumps(shelf.manifest(good)))
    (shelf.folder / "manifests" / "registry.ollama.ai" / "library" / "gone").mkdir()
    (shelf.folder / "manifests" / "registry.ollama.ai" / "library" / "gone" / "latest").symlink_to(secret)
    shelf.old("a b", shelf.manifest(good))
    shelf.old("x\x1b[2J", shelf.manifest(good))
    # Its words are not those of its digest: nobody but the engine of the shelf wrote them.
    changed = shelf.layer("system", "Be good.")
    shelf.at(changed).write_text("Be evil.")
    shelf.old("changed", shelf.manifest(good, changed))
    long = shelf.old("long", shelf.manifest(good))
    long.write_text(long.read_text() + " " * (2 << 20))
    assert shelf.module.kept() == {}
    for name in ("../../secret", "/etc/passwd", "", "a/../good", "x" * 4000, "mine:../../x"):
        assert shelf.module.kept_as(name) is None
    # A folder nobody may enter holds nothing, and breaks nothing.
    shelf.old("good", shelf.manifest(good))
    assert list(shelf.module.kept()) == ["good:latest"]
    (shelf.folder / "manifests").chmod(0)
    try:
        assert shelf.module.kept() == {}
    finally:
        (shelf.folder / "manifests").chmod(0o755)


def test_sh4_where_it_looks(tmp_path, monkeypatch):
    from opti_oignon import model_shelf

    monkeypatch.setenv("OLLAMA_MODELS", str(tmp_path / "named"))
    monkeypatch.setenv("HOME", str(tmp_path))
    assert model_shelf.folders() == [tmp_path / "named", tmp_path / ".ollama" / "models", Path("/usr/share/ollama/.ollama/models")]
    monkeypatch.delenv("OLLAMA_MODELS")
    assert model_shelf.folders()[0] == tmp_path / ".ollama" / "models"
    # The first that keeps a name wins it.
    first, second = _Shelf(tmp_path / "1"), _Shelf(tmp_path / "2")
    for at, one in enumerate((first, second)):
        one.old("mine", one.manifest(one.layer("model", one.file(context=1000 + at))))
    second.old("more", second.manifest(second.layer("model", second.file())))
    monkeypatch.setattr(model_shelf, "folders", lambda: [first.folder, tmp_path / "none", second.folder])
    held = model_shelf.kept()
    assert sorted(held) == ["mine:latest", "more:latest"] and held["mine:latest"].model.is_relative_to(first.folder)
