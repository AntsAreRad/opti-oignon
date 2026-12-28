#!/usr/bin/env python3
"""Contracts for a machine's own switches: ``opti_oignon/config/local.yaml``, never committed.

The onion memory and the run journal are off as shipped, and their
switches live in tracked files (``config/onion.yaml``,
``config/run_journal.yaml``). A machine turns them on in ``local.yaml``
beside them, which git ignores, so a switch set for one machine changes no
tracked file:

  * LS1 -- THE ONION'S SWITCH: the shipped switch gives way to
    ``onion: {enabled: <bool>}`` in ``local.yaml``, both ways; anything but
    a YAML boolean, a file that does not parse and a top level that is no
    mapping leave the shipped switch, the reason said once; a path given to
    the loader is read as it stands.
  * LS2 -- THE RUN JOURNAL'S SWITCH: the same for ``run_journal:
    {enabled: <bool>}``, read at each call so a change shows at the next,
    and never over a shipped file that cannot be read, which stays off.
  * LS3 -- NEVER COMMITTED: git ignores ``opti_oignon/config/local.yaml``.
  * LS7 -- NOR ANY KEY: git ignores every key and certificate the store
    inventory lists, in both data folders, and none of the files shipped
    there.
  * LS4 -- THE READING'S SWITCH: the shipped switch of the ``statements``
    section gives way to ``onion: {statements: {enabled: <bool>}}``, both
    ways; anything but a YAML boolean, a section that is no mapping and a
    file that does not parse leave it, a key the section does not take is
    said once; set alone, it is neither the onion's switch nor said as
    missing one.
  * LS5 -- THE ONION'S FILE: ``onion: {persistence: {path: <file>}}``
    names the onion's file, stripped, under the data directory, over the
    shipped path, both ways; a path that is anchored, begins with ``~`` or
    climbs out by ``..`` -- blanks around it or not --, one that names no
    file or that UTF-8 cannot carry, and a section that is no mapping leave
    the shipped path, each said once, and so does a file that does not
    decode; whether the file is encrypted stays the shipped file's alone;
    set alone, it is not the onion's switch, and no missing one is said.
  * LS6 -- A FILE THAT DOES NOT DECODE: the run journal's reader of
    ``local.yaml`` says it cannot be read, once, and its shipped switch
    stands, as the onion's reader of the same file does.

The onion's modules and the journal are loaded through the shared isolation
window, their shipped files copied into a temporary directory, where each
case writes its own ``local.yaml``.
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _isolation import REPO, isolate, source  # noqa: E402

BUDGET_S = {
    "test_ls1_the_onions_switch_gives_way_to_the_machines_own": 5.0,
    "test_ls2_the_run_journals_switch_gives_way_to_the_machines_own_and_never_over_an_unreadable_file": 5.0,
    "test_ls3_git_ignores_the_machines_own_switches": 2.0,
    "test_ls7_git_ignores_every_key_the_install_makes": 5.0,
    "test_ls4_the_readings_switch_gives_way_to_the_machines_own": 5.0,
    "test_ls5_the_onions_file_is_the_machines_to_name_under_the_data_directory": 5.0,
    "test_ls6_a_local_file_that_does_not_decode_cannot_be_read_by_the_run_journals_reader_either": 5.0,
}

_MODULES = ("probes", "core_store", "receipts", "composer", "peels", "librarian")
_LIBRARIAN = "opti_oignon.memory.librarian"
_COMPOSER = "opti_oignon.memory.composer"
_PEELS = "opti_oignon.memory.peels"
_WRAPPER = "opti_oignon.agent.untrusted_context"
_RJ = "opti_oignon.run_journal"
_SHIPPED_ONION = REPO / "opti_oignon" / "config" / "onion.yaml"
_SHIPPED_JOURNAL = REPO / "opti_oignon" / "config" / "run_journal.yaml"


def _onion_window(tmp_path):
    """The onion's modules from source, their ``onion.yaml`` a copy of the shipped one in ``tmp_path``."""
    targets = {f"opti_oignon.memory.{name}": source("memory", f"{name}.py") for name in _MODULES}
    targets[_WRAPPER] = source("agent", "untrusted_context.py")
    loaded, restore = isolate(
        targets=targets,
        blocked=("opti_oignon.inference_backend", "opti_oignon.db_utils", "opti_oignon.native"),
        packages=("opti_oignon.memory", "opti_oignon.agent"),
    )
    onion = tmp_path / "onion.yaml"
    onion.write_text(_SHIPPED_ONION.read_text(encoding="utf-8"), encoding="utf-8")
    for name in (_COMPOSER, _PEELS, _LIBRARIAN):
        loaded[name]._CONFIG = onion
    loaded[_LIBRARIAN].reset_librarian()
    return loaded[_LIBRARIAN], onion, restore


def _local(tmp_path, text):
    path = tmp_path / "local.yaml"
    if text is None:
        path.unlink(missing_ok=True)
    else:
        path.write_text(text, encoding="utf-8")
    return path


def test_ls1_the_onions_switch_gives_way_to_the_machines_own(tmp_path, caplog):
    """LS1: ``onion: {enabled: <bool>}`` in local.yaml wins over the shipped switch, both ways; nothing else does."""
    librarian, onion, restore = _onion_window(tmp_path)
    try:
        shipped = onion.read_text(encoding="utf-8")
        assert "\nenabled: false\n" in shipped, "the onion is shipped off"
        seen = {}
        for case, text in (
            ("no local file", None),
            ("on locally", "onion:\n  enabled: true\n"),
            ("a string, not a boolean", "onion:\n  enabled: 'true'\n"),
            ("a one, not a boolean", "onion:\n  enabled: 1\n"),
            ("no mapping at the top", "- onion\n"),
            ("does not parse", "onion: [\n"),
            ("another section only", "run_journal:\n  enabled: true\n"),
        ):
            _local(tmp_path, text)
            seen[case] = (librarian.load_config().enabled, librarian.onion_enabled())
        assert seen == {
            "no local file": (False, False),
            "on locally": (True, True),
            "a string, not a boolean": (False, False),
            "a one, not a boolean": (False, False),
            "no mapping at the top": (False, False),
            "does not parse": (False, False),
            "another section only": (False, False),
        }, ("only a boolean onion.enabled in local.yaml turns the onion on", seen)
        caplog.clear()
        librarian._LOCAL_SAID.clear()
        with caplog.at_level(logging.WARNING):
            _local(tmp_path, "onion:\n  enabled: 'yes'\n")
            librarian.load_config()
            librarian.load_config()
        said = [r.getMessage() for r in caplog.records if "local.yaml" in r.getMessage()]
        assert len(said) == 1 and "onion" in said[0], ("a switch that is no boolean is said once", said)
        onion.write_text(shipped.replace("\nenabled: false\n", "\nenabled: true\n", 1), encoding="utf-8")
        _local(tmp_path, "onion:\n  enabled: false\n")
        assert (librarian.load_config().enabled, librarian.onion_enabled()) == (False, False), (
            "the machine's own switch turns a shipped switch off too")
        _local(tmp_path, None)
        assert librarian.onion_enabled() is True, "with no local file the shipped switch stands"
        onion.write_text(shipped, encoding="utf-8")
        _local(tmp_path, "onion:\n  enabled: true\n")
        assert librarian.load_config(onion).enabled is False, "a path given to the loader is read as it stands"
    finally:
        restore()


def test_ls2_the_run_journals_switch_gives_way_to_the_machines_own_and_never_over_an_unreadable_file(tmp_path):
    """LS2: ``run_journal: {enabled: <bool>}`` wins, read at each call; an unreadable shipped file stays off."""
    loaded, restore = isolate(targets={_RJ: source("run_journal.py")})
    try:
        rj = loaded[_RJ]
        shipped = tmp_path / "run_journal.yaml"
        shipped.write_text(_SHIPPED_JOURNAL.read_text(encoding="utf-8"), encoding="utf-8")
        rj.CONFIG_FILE = shipped
        assert rj.settings()["enabled"] is False, "the run journal is shipped off"
        seen = {}
        for case, text in (
            ("no local file", None),
            ("on locally", "run_journal:\n  enabled: true\n"),
            ("a string, not a boolean", "run_journal:\n  enabled: 'true'\n"),
            ("does not parse", "run_journal: [\n"),
            ("another section only", "onion:\n  enabled: true\n"),
        ):
            _local(tmp_path, text)
            got = rj.settings()
            seen[case] = (got["enabled"], got["state"], rj.enabled())
        assert seen == {
            "no local file": (False, "off", False),
            "on locally": (True, "on", True),
            "a string, not a boolean": (False, "off", False),
            "does not parse": (False, "off", False),
            "another section only": (False, "off", False),
        }, ("only a boolean run_journal.enabled in local.yaml turns the journal on, at the next call", seen)
        _local(tmp_path, "run_journal:\n  enabled: true\n")
        shipped.write_text("enabled: [\n", encoding="utf-8")
        got = rj.settings()
        assert (got["enabled"], got["state"]) == (False, "unreadable"), (
            "a shipped file that cannot be read stays off whatever the local switch says", got)
        shipped.write_text(_SHIPPED_JOURNAL.read_text(encoding="utf-8"), encoding="utf-8")
        assert rj.settings(shipped)["enabled"] is False, "a path given to the reader is read as it stands"
    finally:
        restore()


def test_ls3_git_ignores_the_machines_own_switches():
    """LS3: ``opti_oignon/config/local.yaml`` is a line of the repository's .gitignore."""
    lines = (REPO / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert "opti_oignon/config/local.yaml" in lines, "a machine's own switches are never committed"


def test_ls7_git_ignores_every_key_the_install_makes():
    """LS7: a key or a certificate written in a data folder is never offered for a commit; a shipped file still is."""
    import subprocess

    from opti_oignon import store_inventory

    kept = next(entry for entry in store_inventory.STORES if ".pqc_keypair" in entry.names)
    assert kept.holds == store_inventory.SECRETS
    names = {name for name in kept.names if name not in ("*", "metadata.json", "tls", "clients", ".crl.lock")}
    assert {".veilid_signing_key", "ca.key", "server.key"} <= names
    names |= {".keyfile", ".keyfile.old", "..keyfile.tmp-1", "tls/server.key", "tls/clients/one.key"}
    asked = [f"{folder}/{name}" for folder in ("data", "opti_oignon/data") for name in sorted(names)]
    shipped = ["opti_oignon/data/custom.yaml", "opti_oignon/data/system_presets.yaml", "data/.gitkeep"]

    def ignored(paths):
        return subprocess.run(["git", "check-ignore", "--no-index", *paths], cwd=REPO, capture_output=True,
                              text=True).stdout.splitlines()

    assert ignored(asked) == asked, sorted(set(asked) - set(ignored(asked)))
    assert ignored(shipped) == []


def test_ls4_the_readings_switch_gives_way_to_the_machines_own(tmp_path, caplog):
    """LS4: ``onion: {statements: {enabled: <bool>}}`` in local.yaml wins over the shipped switch of the reading,
    both ways; nothing else does; set alone, it is not the onion's switch, and no missing one is said."""
    librarian, onion, restore = _onion_window(tmp_path)
    try:
        shipped = onion.read_text(encoding="utf-8")
        assert "statements:\n  enabled: false\n" in shipped, "the reading is shipped off"
        seen = {}
        for case, text in (
            ("no local file", None),
            ("on locally", "onion:\n  statements:\n    enabled: true\n"),
            ("off locally", "onion:\n  statements:\n    enabled: false\n"),
            ("a string, not a boolean", "onion:\n  statements:\n    enabled: 'true'\n"),
            ("no mapping", "onion:\n  statements: [enabled]\n"),
            ("the onion's switch only", "onion:\n  enabled: true\n"),
            ("does not parse", "onion: [\n"),
        ):
            _local(tmp_path, text)
            seen[case] = librarian._statements_section().enabled
        assert seen == {
            "no local file": False, "on locally": True, "off locally": False, "a string, not a boolean": False,
            "no mapping": False, "the onion's switch only": False, "does not parse": False,
        }, ("only a boolean onion.statements.enabled in local.yaml switches the reading", seen)
        onion.write_text(shipped.replace("statements:\n  enabled: false\n", "statements:\n  enabled: true\n", 1),
                         encoding="utf-8")
        _local(tmp_path, "onion:\n  statements:\n    enabled: false\n")
        assert librarian._statements_section().enabled is False, "the machine's own switch turns it off too"
        _local(tmp_path, None)
        assert librarian._statements_section().enabled is True, "with no local file the shipped switch stands"
        onion.write_text(shipped, encoding="utf-8")
        caplog.clear()
        librarian._LOCAL_SAID.clear()
        with caplog.at_level(logging.WARNING):
            _local(tmp_path, "onion:\n  statements:\n    enabled: true\n    leave_out: true\n")
            for _ in range(2):
                assert librarian._statements_section().enabled is True
                assert librarian.load_config().enabled is False, "the reading's switch is not the onion's"
        said = [r.getMessage() for r in caplog.records if "local.yaml" in r.getMessage()]
        assert len(said) == 1 and "onion.statements" in said[0] and "leave_out" in said[0], (
            "a key the section does not take said once, no missing onion switch said", said)
    finally:
        restore()


def test_ls5_the_onions_file_is_the_machines_to_name_under_the_data_directory(tmp_path, caplog):
    """LS5: ``onion: {persistence: {path: <file>}}`` in local.yaml names the onion's file, stripped, under the data
    directory, over the shipped path, both ways; a path that is anchored, begins with ~ or climbs out by .. -- blanks
    around it or not --, one that names no file or that UTF-8 cannot carry, and a section that is no mapping leave
    the shipped path, each said once, and so does a file that does not decode; whether the file is encrypted is
    onion.yaml's alone; set alone, it is not the onion's switch, and no missing one is said."""
    import types

    data = tmp_path / "data"
    config_mod = types.ModuleType("opti_oignon.config")
    config_mod.DATA_DIR = data
    targets = {f"opti_oignon.memory.{name}": source("memory", f"{name}.py") for name in _MODULES}
    targets[_WRAPPER] = source("agent", "untrusted_context.py")
    loaded, restore = isolate(
        targets=targets,
        blocked=("opti_oignon.inference_backend", "opti_oignon.db_utils", "opti_oignon.native"),
        packages=("opti_oignon.memory", "opti_oignon.agent"),
        seeded={"opti_oignon.config": config_mod},
    )
    try:
        onion = tmp_path / "onion.yaml"
        onion.write_text(_SHIPPED_ONION.read_text(encoding="utf-8"), encoding="utf-8")
        for name in (_COMPOSER, _PEELS, _LIBRARIAN):
            loaded[name]._CONFIG = onion
        librarian = loaded[_LIBRARIAN]
        librarian.reset_librarian()
        shipped = onion.read_text(encoding="utf-8")
        assert 'persistence:\n  path: ""\n  require_encryption: true\n' in shipped, "shipped unnamed, encrypted"
        seen = {}
        for case, text in (
            ("no local file", None),
            ("named", "onion:\n  persistence:\n    path: onion.db\n"),
            ("in a folder, blanks around", "onion:\n  persistence:\n    path: '  memory/onion.db '\n"),
            ("encryption loosened", "onion:\n  persistence:\n    path: onion.db\n    require_encryption: false\n"),
            ("absolute", "onion:\n  persistence:\n    path: /tmp/onion.db\n"),
            ("absolute, blanks around", "onion:\n  persistence:\n    path: '  /tmp/onion.db'\n"),
            ("a home", "onion:\n  persistence:\n    path: ~/onion.db\n"),
            ("another's home", "onion:\n  persistence:\n    path: ~root/onion.db\n"),
            ("climbs out", "onion:\n  persistence:\n    path: memory/../../onion.db\n"),
            ("climbs out, blanks around", "onion:\n  persistence:\n    path: ' ../onion.db'\n"),
            ("a surrogate", 'onion:\n  persistence:\n    path: "onion\\ud800.db"\n'),
            ("no name", "onion:\n  persistence:\n    path: 7\n"),
            ("blank", "onion:\n  persistence:\n    path: '  '\n"),
            ("no file, the folder itself", "onion:\n  persistence:\n    path: .\n"),
            ("a NUL", 'onion:\n  persistence:\n    path: "onion\\0.db"\n'),
            ("no mapping", "onion:\n  persistence: onion.db\n"),
            ("the onion's switch only", "onion:\n  enabled: true\n"),
            ("does not parse", "onion: [\n"),
        ):
            _local(tmp_path, text)
            config = librarian.load_config()
            seen[case] = (config.persist_path, config.require_encryption)
        assert seen == {
            "no local file": ("", True), "named": ("onion.db", True),
            "in a folder, blanks around": ("memory/onion.db", True), "encryption loosened": ("onion.db", True),
            "absolute": ("", True), "absolute, blanks around": ("", True), "a home": ("", True),
            "another's home": ("", True), "climbs out": ("", True), "climbs out, blanks around": ("", True),
            "a surrogate": ("", True), "no name": ("", True),
            "blank": ("", True), "no file, the folder itself": ("", True), "a NUL": ("", True),
            "no mapping": ("", True), "the onion's switch only": ("", True), "does not parse": ("", True),
        }, ("only a file under the data directory is named, and never the encryption", seen)
        _local(tmp_path, "onion:\n  persistence:\n    path: onion.db\n")
        assert librarian._persistence_path(librarian.load_config()) == data / "onion.db", "under the data directory"
        assert librarian.load_config(onion).persist_path == "", "a path given to the loader is read as it stands"
        onion.write_text(shipped.replace('persistence:\n  path: ""\n', 'persistence:\n  path: "shipped.db"\n', 1),
                         encoding="utf-8")
        assert librarian.load_config().persist_path == "onion.db", "the machine's file over the shipped one"
        _local(tmp_path, "onion:\n  persistence:\n    path: ../onion.db\n")
        assert librarian.load_config().persist_path == "shipped.db", "a file outside leaves the shipped one"
        _local(tmp_path, "onion:\n  persistence:\n    path: '  '\n")
        assert librarian.load_config().persist_path == "shipped.db", "a blank path names none"
        _local(tmp_path, None)
        assert librarian.load_config().persist_path == "shipped.db", "with no local file the shipped path stands"
        onion.write_text(shipped.replace("  require_encryption: true\n", "  require_encryption: false\n", 1),
                         encoding="utf-8")
        _local(tmp_path, "onion:\n  persistence:\n    path: onion.db\n    require_encryption: true\n")
        assert librarian.load_config().require_encryption is False, "the encryption is the shipped file's, both ways"
        onion.write_text(shipped, encoding="utf-8")
        caplog.clear()
        librarian._LOCAL_SAID.clear()
        with caplog.at_level(logging.WARNING):
            for text in ("onion:\n  persistence:\n    path: onion.db\n    require_encryption: false\n    keep: 3\n",
                         "onion:\n  persistence:\n    path: /tmp/onion.db\n",
                         "onion:\n  persistence:\n    path: 7\n",
                         "onion:\n  persistence: onion.db\n"):
                _local(tmp_path, text)
                for _ in range(2):
                    assert librarian.load_config().enabled is False, "the file's section is not the onion's switch"
            (tmp_path / "local.yaml").write_bytes(b"onion:\n  persistence:\n    path: caf\xe9.db\n")
            for _ in range(2):
                assert librarian.load_config().persist_path == "", "a file that does not decode names none"
        said = sorted(r.getMessage() for r in caplog.records if "local.yaml" in r.getMessage())
        assert said == sorted([
            "local.yaml holds onion.persistence.require_encryption, which only onion.yaml sets: the shipped "
            "require_encryption stands",
            "local.yaml holds keys onion.persistence does not take (keep): they set nothing",
            "local.yaml names a file outside the data directory for onion.persistence.path: the shipped persistence "
            "path stands",
            "local.yaml holds no file name for onion.persistence.path: the shipped persistence path stands",
            "local.yaml holds no mapping for onion.persistence: the shipped persistence path stands",
            "local.yaml cannot be read (UnicodeDecodeError): what the shipped file says stands",
        ]), ("each reason said once, and no missing onion switch", said)
    finally:
        restore()


def test_ls6_a_local_file_that_does_not_decode_cannot_be_read_by_the_run_journals_reader_either(tmp_path, caplog):
    """LS6: a local.yaml that does not decode as UTF-8 cannot be read: the run journal's switch stands as shipped,
    said once, and nothing raises -- as the onion's reader of the same file says it (LS5)."""
    loaded, restore = isolate(targets={_RJ: source("run_journal.py")})
    try:
        rj = loaded[_RJ]
        shipped = tmp_path / "run_journal.yaml"
        shipped.write_text(_SHIPPED_JOURNAL.read_text(encoding="utf-8"), encoding="utf-8")
        rj.CONFIG_FILE = shipped
        (tmp_path / "local.yaml").write_bytes(b"run_journal:\n  enabled: true\n# caf\xe9\n")
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            for _ in range(2):
                got = rj.settings()
                assert (got["enabled"], got["state"], rj.enabled()) == (False, "off", False), got
        said = [r.getMessage() for r in caplog.records if "local.yaml" in r.getMessage()]
        assert said == ["local.yaml cannot be read (UnicodeDecodeError): the shipped switch of run_journal stands"], said
    finally:
        restore()
