#!/usr/bin/env python3
"""Encrypted workspaces on the disk: one gocryptfs folder each, open while it is worked in, closed to put it away.

A vault is a folder ``v-<random>`` under the vaults' own:

- ``files/``: what gocryptfs keeps, the names and the contents encrypted (AES-256-GCM);
- ``key``: the random password of ``files/``, sealed under the application's key;
- ``about``: the workspace's name, chat, dates and size, sealed;
- ``baseline``: the hashes of the files that were copied in, which the review of its changes compares with, sealed;
- ``handover``: what the last agent run there left when it stopped before its end (``agent.handover``), sealed;
- ``lock``: held by the process that has it open, so that no other opens, clears or deletes it.

Opening mounts ``files/`` on a folder of its own; closing unmounts it and copies nothing. What a program writes in
an open vault reaches the disk encrypted, a large project costs no memory, and a crash loses no file. Closing
deletes nothing, but a vault that is seen mounted and empty.

What is guarded. Each sealed file has its own key, derived from the application's (HMAC-SHA256) over the vault's id
and the file's purpose: one cannot stand for another, nor for another vault's. The password goes to gocryptfs through
a pipe, never on a command line or in an environment. Nothing is written before the mount is seen to be gocryptfs's,
and no command nor copy starts once it is gone; the folder under it is shut too. A watcher unmounts the vault when this process dies, however it dies.
Deleting a vault overwrites its sealed password before its files are removed.

What is not. While a vault is open its files are readable by the user's other programs, as any file of theirs. The
number of files and their sizes show through the encryption, and an older copy of a whole vault put back in its place
is not noticed. A key file without a passphrase lies on the same disk as the vaults it opens: only a passphrase
protects them from who holds the disk.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
import secrets
import shutil
import stat
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    import fcntl
except ImportError:  # not POSIX: no vault here
    fcntl = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

FEATURE_AVAILABLE = True

_PREFIX = "v-"
_MOUNT_PREFIX = "vault-"
_DOMAIN = b"oo-sandbox-vault-v1:"
# The programs are taken from the system's own folders, whatever PATH says.
_PROGRAM_PATH = "/usr/bin:/bin:/usr/local/bin"
_FUSE_TYPE = "fuse.gocryptfs"
_SIZE_FRESH_SECONDS = 20.0


class VaultRefused(RuntimeError):
    """The vault is not opened, closed or deleted; the message says why."""


@dataclass
class _Open:
    lock: int
    mount: Path
    watcher: subprocess.Popen | None = None


def application_key() -> bytes | None:
    """The application's key, the one its databases and attachments are encrypted under; None when it has none, or
    when it cannot be read."""
    try:
        from opti_oignon.encryption import get_encryption_key

        held = get_encryption_key()
        if held is None:
            return None
        return held.as_bytes() if hasattr(held, "as_bytes") else bytes(held)
    except Exception as exc:
        logger.warning("vaults: the encryption key could not be read: %s", type(exc).__name__)
        return None


def _unescaped(field: str) -> str:
    """A path as /proc/self/mountinfo writes it, its octal escapes read."""
    for code, char in (("\\040", " "), ("\\011", "\t"), ("\\012", "\n"), ("\\134", "\\")):
        field = field.replace(code, char)
    return field


def _vault_env() -> dict[str, str]:
    """The environment of the vaults' programs: the system's folders, nothing of this process's."""
    return {"PATH": _PROGRAM_PATH, "LANG": "C"}


def _mounts() -> list[tuple[str, str, str]]:
    """What is mounted now: (folder, type, source)."""
    found = []
    with open("/proc/self/mountinfo", encoding="utf-8", errors="surrogateescape") as fh:
        for line in fh:
            left, _, right = line.partition(" - ")
            head, tail = left.split(), right.split()
            if len(head) > 4 and len(tail) > 1:
                found.append((_unescaped(head[4]), tail[0], _unescaped(tail[1])))
    return found


def _tree_bytes(folder: str) -> int:
    """What a folder takes on the disk, every entry counted, no link followed."""
    total, stack = 0, [folder]
    while stack:
        try:
            with os.scandir(stack.pop()) as entries:
                for entry in entries:
                    try:
                        total += entry.stat(follow_symlinks=False).st_blocks * 512
                        if entry.is_dir(follow_symlinks=False):
                            stack.append(entry.path)
                    except OSError:
                        continue
        except OSError:
            continue
    return total


class VaultStore:
    """The vaults under one folder, and those this process has open."""

    def __init__(
        self,
        root: str | os.PathLike,
        mount_base: str | os.PathLike,
        *,
        remove_tree: Callable[[str], bool],
        key: Callable[[], bytes | None] | None = None,
        limit_bytes: int = 20 * 1024**3,
        free_floor_bytes: int = 5 * 1024**3,
    ) -> None:
        self.root = Path(os.path.expanduser(root))
        self.mount_base = Path(mount_base)
        self.limit_bytes = limit_bytes
        self.free_floor_bytes = free_floor_bytes
        self._remove_tree = remove_tree
        self._key = key or (lambda: application_key())
        self._lock = threading.RLock()
        self._open: dict[str, _Open] = {}
        self._sizes: dict[str, tuple[float, int]] = {}
        self._gocryptfs = shutil.which("gocryptfs", path=_PROGRAM_PATH)
        self._fusermount = shutil.which("fusermount3", path=_PROGRAM_PATH) or shutil.which(
            "fusermount", path=_PROGRAM_PATH)

    # -- whether there can be one ---------------------------------------------

    def refusal(self) -> str | None:
        """Why no vault can be made or opened here now, or None."""
        if fcntl is None or not os.path.exists("/proc/self/mountinfo"):
            return "Encrypted workspaces need Linux"
        if self._gocryptfs is None:
            return "gocryptfs is not installed"
        if self._fusermount is None or not os.path.exists("/dev/fuse"):
            return "This system cannot mount an encrypted folder (FUSE is missing)"
        if self._key() is None:
            return "The application has no encryption key, or cannot read it"
        return None

    def free_bytes(self) -> int:
        """The disk's free space, where the vaults are or will be."""
        probe = self.root
        while not probe.exists():
            probe = probe.parent
        return shutil.disk_usage(probe).free

    def room(self, *, fresh: bool = False) -> int:
        """The bytes that may still be written: the vaults' own limit, and the disk's free space above the floor."""
        return max(0, min(self.limit_bytes - self.used_bytes(fresh=fresh), self.free_bytes() - self.free_floor_bytes))

    def used_bytes(self, *, fresh: bool = False) -> int:
        return sum(self._size(one, fresh=fresh) for one in self._ids())

    def _size(self, vault_id: str, *, fresh: bool = False) -> int:
        with self._lock:
            held = self._sizes.get(vault_id)
            is_open = vault_id in self._open
        if held is not None and not fresh and (not is_open or time.time() - held[0] < _SIZE_FRESH_SECONDS):
            return held[1]
        found = _tree_bytes(str(self._folder(vault_id)))
        with self._lock:
            self._sizes[vault_id] = (time.time(), found)
        return found

    # -- sealed files ----------------------------------------------------------

    def _folder(self, vault_id: str) -> Path:
        tail = vault_id[len(_PREFIX):]
        if not vault_id.startswith(_PREFIX) or not tail or not all(c in "0123456789abcdef" for c in tail):
            raise VaultRefused("No such workspace")
        return self.root / vault_id

    def _ids(self) -> list[str]:
        try:
            with os.scandir(self.root) as entries:
                return sorted(e.name for e in entries
                              if e.name.startswith(_PREFIX) and e.is_dir(follow_symlinks=False))
        except OSError:
            return []

    def _subkey(self, vault_id: str, purpose: str) -> bytes:
        master = self._key()
        if master is None:
            raise VaultRefused("The application has no encryption key, or cannot read it")
        return hmac.new(master, _DOMAIN + f"{purpose}:{vault_id}".encode("ascii"), hashlib.sha256).digest()

    def _seal(self, vault_id: str, purpose: str, value: Any) -> None:
        from opti_oignon.encryption import encrypt_bytes

        folder = self._folder(vault_id)
        sealed = encrypt_bytes(self._subkey(vault_id, purpose), json.dumps(value).encode("utf-8"))
        draft = folder / f".{purpose}.{secrets.token_hex(4)}"
        fd = os.open(draft, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(sealed)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(draft, folder / purpose)
        except BaseException:
            draft.unlink(missing_ok=True)
            raise

    def _unseal(self, vault_id: str, purpose: str) -> Any:
        from opti_oignon.encryption import decrypt_bytes

        try:
            fd = os.open(self._folder(vault_id) / purpose, os.O_RDONLY | os.O_NOFOLLOW)
            with os.fdopen(fd, "rb") as fh:
                sealed = fh.read()
        except OSError as exc:
            raise VaultRefused("This workspace's own files are missing") from exc
        try:
            return json.loads(decrypt_bytes(self._subkey(vault_id, purpose), sealed))
        except ValueError as exc:
            raise VaultRefused("This workspace was sealed with another key, or was changed since") from exc

    # -- the lock and the mount ------------------------------------------------

    def _take(self, vault_id: str) -> int:
        folder = self._folder(vault_id)
        try:
            fd = os.open(folder / "lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
        except OSError as exc:
            raise VaultRefused("No such workspace") from exc
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            os.close(fd)
            raise VaultRefused("This workspace is open in another window of the application") from exc
        return fd

    def _run(self, argv: list[str], secret: str | None = None) -> int:
        """A program of the vaults, with no core dump, a clean environment, and the secret through a pipe."""
        try:
            return subprocess.run(
                ["/bin/sh", "-c", 'ulimit -c 0; exec "$@"', "sh", *argv],
                input=(secret or "").encode("ascii"), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                env=_vault_env(), cwd="/", start_new_session=True, timeout=30, check=False,
            ).returncode
        except (OSError, subprocess.TimeoutExpired) as exc:
            logger.warning("vaults: %s did not answer: %s", os.path.basename(argv[0]), type(exc).__name__)
            return -1

    def _mounted_at(self, vault_id: str) -> list[str]:
        source = str(self._folder(vault_id) / "files")
        return [where for where, kind, what in _mounts() if kind == _FUSE_TYPE and what == source]

    def _unmount(self, vault_id: str, *, lazy: bool) -> bool:
        """Whether nothing of the vault is mounted any more. A lazy one lets go of a mount still in use."""
        for _attempt in range(10):
            where = self._mounted_at(vault_id)
            if not where:
                return True
            for one in where:
                self._run([str(self._fusermount), "-u", *(["-z"] if lazy else []), "--", one])
            if self._mounted_at(vault_id):
                time.sleep(0.1)
        return not self._mounted_at(vault_id)

    def _watch(self, mount: Path) -> subprocess.Popen:
        """Unmounts ``mount`` when this process ends without having closed it: its pipe then ends."""
        return subprocess.Popen(
            ["/bin/sh", "-c", 'read -r _; exec "$1" -u -z -- "$2"', "sh", str(self._fusermount), str(mount)],
            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            env=_vault_env(), cwd="/", start_new_session=True,
        )

    @staticmethod
    def _unwatch(watcher: subprocess.Popen | None) -> None:
        if watcher is not None:
            watcher.kill()
            watcher.wait()
            if watcher.stdin is not None:
                watcher.stdin.close()

    def _mount(self, vault_id: str, lock: int) -> Path:
        password = self._unseal(vault_id, "key")
        if not self._unmount(vault_id, lazy=True):
            raise VaultRefused("An earlier opening of this workspace could not be ended")
        os.makedirs(self.mount_base, mode=0o700, exist_ok=True)
        files = self._folder(vault_id) / "files"
        # The workspace's own mode is this folder's: what runs in it may have shut it.
        if not stat.S_ISDIR(os.lstat(files).st_mode):
            raise VaultRefused("This workspace's own files are missing")
        os.chmod(files, 0o700)
        # A name of its own at each opening: nothing left of an earlier one, folder or watcher, can touch it.
        mount = self.mount_base / f"{_MOUNT_PREFIX}{secrets.token_hex(12)}"
        os.mkdir(mount, 0o700)
        watcher = None
        under = os.open(mount, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
        try:
            code = self._run(
                [str(self._gocryptfs), "-q", "-nosyslog", "--", str(files), str(mount)],
                password)
            if code != 0 or str(mount) not in self._mounted_at(vault_id):
                raise VaultRefused(f"The encrypted folder could not be opened (gocryptfs answered {code})")
            # The folder under the mount takes no file, should the mount go from over it.
            os.fchmod(under, 0o500)
            watcher = self._watch(mount)
        except BaseException:
            self._unmount(vault_id, lazy=True)
            self._unwatch(watcher)
            try:
                os.rmdir(mount)
            except OSError:
                logger.warning("vaults: the folder of a workspace that did not open stays")
            raise
        finally:
            os.close(under)
        self._open[vault_id] = _Open(lock=lock, mount=mount, watcher=watcher)
        return mount

    # -- one vault's life ------------------------------------------------------

    def create(self, about: dict[str, Any]) -> tuple[str, str]:
        """A new vault, open: its id and the folder to work in."""
        why = self.refusal()
        if why:
            raise VaultRefused(why)
        with self._lock:
            os.makedirs(self.root, mode=0o700, exist_ok=True)
            held = os.lstat(self.root)
            if not stat.S_ISDIR(held.st_mode) or held.st_uid != os.getuid():
                raise VaultRefused(f"{self.root} is not a folder of this user")
            if stat.S_IMODE(held.st_mode) & 0o077:
                os.chmod(self.root, 0o700)
            if self.room() <= 0:
                raise VaultRefused("Too little room is left on the disk for an encrypted workspace"
                                   if self.free_bytes() <= self.free_floor_bytes else
                                   "The encrypted workspaces take all the room they may: delete a saved one first")
            vault_id = _PREFIX + secrets.token_hex(16)
            folder = self._folder(vault_id)
            os.mkdir(folder, 0o700)
            lock = self._take(vault_id)
            try:
                os.mkdir(folder / "files", 0o700)
                password = secrets.token_hex(32)
                # The password is 256 random bits: gocryptfs's own stretching of it adds nothing.
                if self._run([str(self._gocryptfs), "-init", "-q", "-scryptn", "10", "--",
                              str(folder / "files")], password) != 0:
                    raise VaultRefused("gocryptfs could not make the encrypted folder")
                self._seal(vault_id, "key", password)
                self._seal(vault_id, "about", {**about, "open": True})
                mount = self._mount(vault_id, lock)
            except BaseException:
                self._remove_tree(str(folder))
                os.close(lock)
                raise
            return vault_id, str(mount)

    def open(self, vault_id: str) -> str:
        """The folder to work in. Refused when another process has it open, or with another key."""
        why = self.refusal()
        if why:
            raise VaultRefused(why)
        with self._lock:
            if vault_id in self._open:
                return str(self._open[vault_id].mount)
            lock = self._take(vault_id)
            try:
                about = self._unseal(vault_id, "about")
                mount = self._mount(vault_id, lock)
                self._seal(vault_id, "about", {**about, "open": True})
            except BaseException:
                if vault_id in self._open:
                    self._let_go(vault_id, lazy=True)
                else:
                    os.close(lock)
                raise
            return str(mount)

    def _let_go(self, vault_id: str, *, lazy: bool) -> None:
        held = self._open[vault_id]
        if not self._unmount(vault_id, lazy=False) and not (lazy and self._unmount(vault_id, lazy=True)):
            raise VaultRefused("A program still has a file of this workspace open")
        self._unwatch(held.watcher)
        try:
            os.rmdir(held.mount)
        except OSError as exc:
            logger.warning("vaults: the folder of a closed workspace stays: %s", exc)
        del self._open[vault_id]
        self._sizes.pop(vault_id, None)
        os.close(held.lock)

    def close(self, vault_id: str, about: dict[str, Any] | None = None, *, lazy: bool = False) -> None:
        """Unmount it, and keep what it is. ``lazy`` closes it under a program that still reads it."""
        with self._lock:
            if vault_id not in self._open:
                return
            if about is not None:
                try:
                    self._seal(vault_id, "about", {**self._unseal(vault_id, "about"), **about, "open": False})
                except (OSError, VaultRefused) as exc:
                    # Its files are encrypted already: closing matters more than its card.
                    logger.warning("vaults: what a workspace is could not be written: %s", exc)
            self._let_go(vault_id, lazy=lazy)

    def delete(self, vault_id: str) -> bool:
        """Remove a vault for good, its password first. False when its files could not all be removed: no key
        opens them any more, and the next start removes them."""
        with self._lock:
            folder = self._folder(vault_id)
            if vault_id in self._open:
                self._let_go(vault_id, lazy=True)
            lock = self._take(vault_id)
            try:
                if not self._unmount(vault_id, lazy=True):
                    raise VaultRefused("This workspace could not be closed")
                self._shred(folder / "key")
                self._sizes.pop(vault_id, None)
                return bool(self._remove_tree(str(folder)))
            finally:
                os.close(lock)

    @staticmethod
    def _shred(path: Path) -> None:
        try:
            fd = os.open(path, os.O_WRONLY | os.O_NOFOLLOW)
        except FileNotFoundError:
            return
        with os.fdopen(fd, "wb") as fh:
            fh.write(secrets.token_bytes(max(1, os.fstat(fh.fileno()).st_size)))
            fh.flush()
            os.fsync(fh.fileno())
        os.unlink(path)

    # -- what they are ---------------------------------------------------------

    def is_mounted(self, vault_id: str) -> bool:
        """Whether this process has it open and its files are where it opened them. The mount of a gocryptfs that
        died is listed still, and answers nothing."""
        with self._lock:
            held = self._open.get(vault_id)
        if held is None or str(held.mount) not in self._mounted_at(vault_id):
            return False
        try:
            os.stat(held.mount)
        except OSError:
            return False
        return True

    def is_empty(self, vault_id: str) -> bool:
        """Whether it is seen mounted, before and after, and holding nothing, on its encrypted side too: a mount that
        is gone shows a bare folder, and one whose names no longer decrypt shows none of its files."""
        with self._lock:
            held = self._open.get(vault_id)
            if held is None or not self.is_mounted(vault_id):
                return False
            try:
                with os.scandir(held.mount) as entries:
                    bare = next(entries, None) is None
                sealed = set(os.listdir(self._folder(vault_id) / "files"))
            except OSError:
                return False
            return bare and sealed <= {"gocryptfs.conf", "gocryptfs.diriv"} and self.is_mounted(vault_id)

    def is_open(self, vault_id: str) -> bool:
        with self._lock:
            return vault_id in self._open

    def about(self, vault_id: str) -> dict[str, Any]:
        return self._unseal(vault_id, "about")

    def keep_baseline(self, vault_id: str, baseline: dict[str, Any]) -> None:
        self._seal(vault_id, "baseline", baseline)

    def baseline(self, vault_id: str) -> dict[str, Any] | None:
        if not (self._folder(vault_id) / "baseline").exists():
            return None
        return self._unseal(vault_id, "baseline")

    def keep_handover(self, vault_id: str, left: dict[str, Any] | None) -> None:
        """Keep what a run left in this workspace; None removes it."""
        if left is None:
            (self._folder(vault_id) / "handover").unlink(missing_ok=True)
        else:
            self._seal(vault_id, "handover", left)

    def left_by(self, vault_id: str, conversation_id: str | None) -> bool:
        """Whether what lies there was left by a run of this conversation (any, when None). What cannot be read can
        serve nobody, and counts as such."""
        try:
            left = self.handover(vault_id)
        except (OSError, RuntimeError):
            logger.warning("vaults: what an agent run left in %s cannot be read: it is removed", vault_id)
            return True
        return left is not None and conversation_id in (None, left.get("conversation_id"))

    def handover(self, vault_id: str) -> dict[str, Any] | None:
        if not (self._folder(vault_id) / "handover").exists():
            return None
        return self._unseal(vault_id, "handover")

    def saved(self) -> list[dict[str, Any]]:
        """The vaults this process does not have open, the last closed first. One that cannot be read says so."""
        found = []
        for one in self._ids():
            if self.is_open(one) or not (self._folder(one) / "key").exists():
                continue  # one without its password is deleted: only its removal is left
            try:
                found.append({**self.about(one), "vault_id": one, "size": self._size(one), "readable": True})
            except VaultRefused as exc:
                found.append({"vault_id": one, "size": self._size(one), "readable": False, "why": str(exc)})
        return sorted(found, key=lambda v: -float(v.get("last_activity") or 0))

    def forget_chat(self, conversation_id: str | None) -> int:
        """Delete the saved workspaces a deleted chat made (every chat's when None), and forget the chat in the
        others, which stay their owner's; how many were touched. Raises when one cannot be."""
        touched = 0
        for one in self.saved():
            if not one["readable"]:
                logger.warning("vaults: a workspace that cannot be read may be a deleted chat's: %s", one["vault_id"])
                continue
            chat, held = one.get("conversation_id"), one["vault_id"]
            # One it gave to another conversation is that one's now.
            made = one.get("by_chat") and (conversation_id is None or conversation_id == one.get("session_id")
                                           and chat in (None, "", conversation_id))
            words = not made and self.left_by(held, conversation_id)
            if words:
                self.keep_handover(held, None)
            if made:
                self.delete(held)
            elif chat and conversation_id in (None, chat):
                self._seal(one["vault_id"], "about", {**self.about(one["vault_id"]), "conversation_id": None})
            elif not words:
                continue
            touched += 1
        return touched

    def tidy(self) -> int:
        """At a start: end what a stopped process left mounted, and remove what no key opens. Returns how many
        folders were removed. A vault another process has open is left alone."""
        if fcntl is None or self._fusermount is None:
            return 0
        removed = 0
        with self._lock:
            for one in self._ids():
                if one in self._open:
                    continue
                try:
                    lock = self._take(one)
                except VaultRefused:
                    continue
                try:
                    closed = self._unmount(one, lazy=True)
                    if closed and not (self._folder(one) / "key").exists():
                        removed += bool(self._remove_tree(str(self._folder(one))))
                finally:
                    os.close(lock)
            self._sweep_mount_folders()
        return removed

    def _sweep_mount_folders(self) -> None:
        """Remove the empty folders dead processes had their vaults mounted on; one just made is another's."""
        try:
            with os.scandir(self.mount_base) as entries:
                old = [e.path for e in entries if e.name.startswith(_MOUNT_PREFIX)
                       and time.time() - e.stat(follow_symlinks=False).st_mtime > 3600]
        except OSError:
            return
        for path in old:
            if not os.path.ismount(path):
                try:
                    os.rmdir(path)
                except OSError:
                    continue


def _removed(path: str) -> bool:
    def again(function: Callable[..., Any], name: str, _error: Any) -> None:
        try:
            os.chmod(os.path.dirname(name), 0o700)
            function(name)
        except OSError:
            pass

    shutil.rmtree(path, onexc=again)
    return not os.path.lexists(path)


def _configured() -> VaultStore | None:
    """The vaults the settings name, for a process that runs no sandbox."""
    import yaml

    try:
        with open(Path(__file__).parent / "config" / "sandbox.yaml", encoding="utf-8") as fh:
            settings = yaml.safe_load(fh) or {}
    except FileNotFoundError:
        return None
    root = settings.get("vault_dir")
    if not root or fcntl is None:
        return None
    return VaultStore(root, settings.get("workspace_base") or "/tmp/opti-oignon-sandboxes", remove_tree=_removed)


def forget_conversation(conversation_id: str | None) -> int:
    """The saved and the open workspaces a deleted conversation made are deleted (every conversation's when None).
    Raises when one cannot be: the deletion is then refused."""
    module = sys.modules.get("opti_oignon.sandbox_manager")
    manager = getattr(module, "sandbox_manager", None)
    if manager is not None:
        return manager.forget_kept(conversation_id)
    store = _configured()
    return store.forget_chat(conversation_id) if store is not None else 0


def unforget_conversation(conversation_id: str) -> None:
    """The conversation may keep a workspace again: its deletion was refused, and it stays."""
    module = sys.modules.get("opti_oignon.sandbox_manager")
    manager = getattr(module, "sandbox_manager", None)
    if manager is not None:
        manager.unforget_kept(conversation_id)
