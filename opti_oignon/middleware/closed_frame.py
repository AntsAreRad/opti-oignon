#!/usr/bin/env python3
"""
The closed frame: how something a model wrote is shown as a page of its own.

An artifact is a stranger's page: the model that wrote it may have followed a
text it read. It is shown on an origin of its own (``sandbox`` without
``allow-same-origin``: no cookie, no storage, nothing of the app), with no
network, no form, no frame inside and no script; its scripts run only when the
reader lets them. The policy goes by the address, so whatever a route answers
there is closed, a refusal included; the app's own policies leave those
addresses alone.
"""

import re

_SHOWN = re.compile(r"/api/artifacts/[^/]+/show")

_POLICY = (
    "default-src 'none'; style-src 'unsafe-inline'; img-src data: blob:; media-src data: blob:; font-src data:; "
    "connect-src 'none'; frame-src 'none'; object-src 'none'; form-action 'none'; base-uri 'none'; "
    "webrtc 'block'; frame-ancestors 'self'"
)
_NO_SCRIPT = f"sandbox; {_POLICY}; script-src 'none'"
# Its own lines only: nothing fetched, no text turned into code, no worker.
_SCRIPT = f"sandbox allow-scripts; {_POLICY}; script-src 'unsafe-inline'; worker-src 'none'"


def closes(path: str) -> bool:
    """Whether what ``path`` answers is shown in the closed frame."""
    return _SHOWN.fullmatch(path) is not None


def headers(scripts: bool = False) -> dict[str, str]:
    """The headers of a page shown in the closed frame; ``scripts`` when the reader let them run."""
    return {
        "Content-Security-Policy": _SCRIPT if scripts else _NO_SCRIPT,
        "X-Frame-Options": "SAMEORIGIN",
        "X-Content-Type-Options": "nosniff",
        "X-DNS-Prefetch-Control": "off",
        "Referrer-Policy": "no-referrer",
        "Permissions-Policy": "camera=(), microphone=(), geolocation=(), clipboard-read=(), display-capture=()",
        "Cache-Control": "no-store",
    }


def lets_scripts(query) -> bool:
    """Whether the address asks for the page's scripts: ``scripts=1``, and nothing else."""
    return query.get("scripts") == "1"
