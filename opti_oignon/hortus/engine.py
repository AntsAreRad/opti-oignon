"""The way to the garden's engine: ``ask(op, **said)`` answers a dict, or raises ``NoGarden`` by name.

There is one engine, in Rust, inside the native core. Where the core is not built, or is older than the garden, there is no
garden, and the caller says so; no slower twin stands in for it.
"""

import threading

checkpoint_before_apply = True

_state = {"checked": False, "call": None}
_lock = threading.Lock()


class NoGarden(Exception):
    """The garden's engine cannot answer: ``code`` is ``not_built`` or the refusal's own."""

    def __init__(self, code, detail=""):
        super().__init__(f"{code}: {detail}" if detail else code)
        self.code = code
        self.detail = detail


def _call():
    if not _state["checked"]:
        with _lock:
            if not _state["checked"]:
                try:
                    from opti_oignon import native

                    _state["call"] = getattr(native.load(), "hortus_call", None)
                finally:
                    _state["checked"] = True
    return _state["call"]


def built():
    """Whether the native core of this machine carries the garden's engine."""
    return _call() is not None


def ask(op, **said):
    """Ask the engine one thing."""
    from ..allium import wire

    answer = _call()
    if answer is None:
        raise NoGarden("not_built")
    told = wire.parse(bytes(answer(wire.emit({"op": op, **said}))))
    if "refused" in told:
        raise NoGarden(told["refused"], told.get("detail", ""))
    return told


def reset():
    """Forget the core that was found, for the contracts that swap it."""
    with _lock:
        _state["checked"] = False
        _state["call"] = None
