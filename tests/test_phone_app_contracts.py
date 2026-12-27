#!/usr/bin/env python3
"""Contracts for the phone app (``android/phone``): a window on the interface the computer serves.

  * PA1 -- the app allows plain http to the phone's own loopback alone, backs
    nothing up, and asks the network and the microphone, nothing else.
  * PA2 -- the page never gets a bridge into the phone, reads no file of it,
    and a certificate that does not check is never waved through.
  * PA3 -- the address rules hold, run on a plain JVM (skipped, said, with no
    JDK here).
  * PA4 -- the build takes its key from outside the tree, and no key lies in it.

Local-only (the public distribution ships no tests).
"""

import shutil
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

APP = Path(__file__).resolve().parent.parent / "android" / "phone"
A = "{http://schemas.android.com/apk/res/android}"
SOURCE = APP / "src" / "org" / "optioignon" / "phone"
BUDGET_S = {
    "test_pa1_the_app_asks_little": 2.0,
    "test_pa2_the_page_gets_no_way_into_the_phone": 2.0,
    "test_pa3_the_address_rules_hold": 20.0,
    "test_pa4_the_key_stays_outside_the_tree": 2.0,
}


def test_pa1_the_app_asks_little():
    root = ET.parse(APP / "AndroidManifest.xml").getroot()
    asked = {entry.get(A + "name").rsplit(".", 1)[1] for entry in root.iter("uses-permission")}
    assert asked == {"INTERNET", "RECORD_AUDIO"}, asked
    app = root.find("application")
    assert app.get(A + "allowBackup") == "false" and app.get(A + "usesCleartextTraffic") is None
    rules = ET.parse(APP / "res" / "xml" / "network.xml").getroot()
    assert rules.find("base-config").get("cleartextTrafficPermitted") == "false"
    plain = [domain.text for config in rules.findall("domain-config") for domain in config.findall("domain")]
    assert plain == ["localhost", "127.0.0.1"], plain


def test_pa2_the_page_gets_no_way_into_the_phone():
    text = (SOURCE / "MainActivity.java").read_text(encoding="utf-8")
    for barred in ("addJavascriptInterface", "onReceivedSslError", "setAllowUniversalAccessFromFileURLs",
                   "MIXED_CONTENT_ALWAYS_ALLOW", "MIXED_CONTENT_COMPATIBILITY_MODE"):
        assert barred not in text, barred
    for held in ("setAllowFileAccess(false)", "setAllowContentAccess(false)", "MIXED_CONTENT_NEVER_ALLOW",
                 "request.deny()"):
        assert held in text, held


def test_pa3_the_address_rules_hold(tmp_path):
    if not shutil.which("javac") or not shutil.which("java"):
        pytest.skip("no JDK here")
    subprocess.run(["javac", "-d", str(tmp_path), str(SOURCE / "Address.java"),
                    str(APP / "test" / "org" / "optioignon" / "phone" / "AddressCheck.java")], check=True, timeout=60)
    ran = subprocess.run(["java", "-cp", str(tmp_path), "org.optioignon.phone.AddressCheck"], capture_output=True,
                         text=True, timeout=60)
    assert ran.returncode == 0 and ran.stdout.strip() == "wrong: 0", ran.stdout + ran.stderr


def test_pa4_the_key_stays_outside_the_tree():
    script = (APP / "build.sh").read_text(encoding="utf-8")
    assert "${OO_PHONE_KEY:?}" in script and 'file:$OO_PHONE_KEY_PASS' in script
    held = [path.name for path in APP.rglob("*") if path.suffix in (".jks", ".keystore", ".p12", ".apk")]
    assert not held, held
