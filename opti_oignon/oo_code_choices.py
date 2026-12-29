"""How ``oo code`` starts, as chosen in the app: the one place that says which choices there are and what each may be.

The page writes them, the command reads them; what the command line says wins over them. A value that is not one of
those a choice may take is left out wherever it is read: a settings file is a file, and anyone's hand can be in it."""

# New-module safety rule: any change this module drives through the system
# must checkpoint first. Hardcoded, never overridable.
checkpoint_before_apply = True

SETTING = "oo_code"
THINKING = ("off", "low", "medium", "high")
COLOURS = ("nord", "terminal")
MAX_WORDS = 400
_FALLBACK = {"model": "", "think": "", "check": "", "verify": False, "colours": "nord"}


def _line(value) -> bool:
    """One line of printable characters: it is shown in a terminal, and handed to a program as one word."""
    return isinstance(value, str) and len(value) <= MAX_WORDS and value.isprintable()


_ALLOWED = {
    "model": _line,
    "check": _line,
    "think": lambda value: value == "" or value in THINKING,
    "verify": lambda value: isinstance(value, bool),
    "colours": lambda value: value in COLOURS,
}


def wrong(value) -> list[str]:
    """The names in ``value`` that are no choice, or hold what theirs cannot be."""
    if not isinstance(value, dict):
        return ["choices"]
    return sorted(str(name) for name, held in value.items() if name not in _ALLOWED or not _ALLOWED[name](held))


def read(value) -> dict:
    """Every choice, each as ``value`` holds it when it may, else as it is when nothing was chosen."""
    held = value if isinstance(value, dict) else {}
    return {name: held[name] if name in held and _ALLOWED[name](held[name]) else fallback
            for name, fallback in _FALLBACK.items()}
