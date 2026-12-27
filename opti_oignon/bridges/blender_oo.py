"""Opti-Oignon in an open Blender: an agent asks, the person at Blender answers, Blender acts.

One file, installed as an add-on (Edit > Preferences > Add-ons > Install from
Disk). It opens nothing until "Share with the agent" is pressed in the
sidebar (N), and then only a socket file of this user, never a port.

  * A request is one of a closed list of actions, or a script. An action is
    shown in words; a script is opened whole in Blender's text editor, since
    it can do anything the person can.
  * Nothing runs before "Allow" is pressed, and it is a yes to the request
    that was shown: not to one that took its place, nor to a script the text
    editor does not show as it is. "Allow every simple action" covers
    the closed list for this sharing, never a script and never a deletion.
  * A step to undo is laid before each one, and one the agent stopped waiting
    for does not run.
"""

import contextlib
import importlib.util
import io
import json
import math
import os
import socket
import stat
import struct
import tempfile
import threading
import traceback

import bpy

bl_info = {
    "name": "Opti-Oignon", "author": "Opti-Oignon", "version": (0, 1, 0), "blender": (4, 2, 0),
    "location": "3D View > Sidebar > Opti-Oignon", "category": "3D View",
    "description": "Let the agent ask for actions in this Blender, each one answered here",
}

SHAPES = {
    "cube": lambda size, at: bpy.ops.mesh.primitive_cube_add(size=size, location=at),
    "plane": lambda size, at: bpy.ops.mesh.primitive_plane_add(size=size, location=at),
    "sphere": lambda size, at: bpy.ops.mesh.primitive_uv_sphere_add(radius=size / 2, location=at),
    "cylinder": lambda size, at: bpy.ops.mesh.primitive_cylinder_add(radius=size / 2, depth=size, location=at),
    "cone": lambda size, at: bpy.ops.mesh.primitive_cone_add(radius1=size / 2, depth=size, location=at),
    "torus": lambda size, at: bpy.ops.mesh.primitive_torus_add(major_radius=size / 2, minor_radius=size / 8,
                                                               location=at),
}
SCRIPT = "agent_request.py"
_LONGEST = 256 * 1024
_KEPT = 16 * 1024


class Refused(Exception):
    """A request that is not run, with why."""


def _name(asked: dict, key: str = "name") -> str:
    name = asked.get(key)
    if not isinstance(name, str) or not name.strip() or len(name) > 60 or not name.isprintable():
        raise Refused(f"{key} wants a short name")
    return name


def _object(asked: dict):
    found = bpy.data.objects.get(_name(asked))
    if found is None:
        raise Refused(f"no object is named {asked['name']}")
    return found


def _numbers(asked: dict, key: str, count: int, default=None) -> tuple:
    given = asked.get(key, default)
    if not isinstance(given, (list, tuple)) or len(given) != count or not all(
            isinstance(one, (int, float)) and not isinstance(one, bool) and math.isfinite(one) and abs(one) <= 1e6
            for one in given):
        raise Refused(f"{key} wants {count} numbers")
    return tuple(float(one) for one in given)


def _scene(asked: dict) -> str:
    rows = [f"{one.name} ({one.type.lower()}) at {tuple(round(v, 3) for v in one.location)}, "
            f"size {tuple(round(v, 3) for v in one.dimensions)}" for one in list(bpy.context.scene.objects)[:200]]
    return "\n".join(rows) or "the scene is empty"


def _add(asked: dict) -> str:
    shape, size = asked.get("shape"), _numbers({"size": [asked.get("size", 2)]}, "size", 1)[0]
    if shape not in SHAPES or size <= 0:
        raise Refused(f"shape is one of {', '.join(SHAPES)}, size above 0")
    SHAPES[shape](size, _numbers(asked, "location", 3, (0, 0, 0)))
    made = bpy.context.object
    if asked.get("name") is not None:
        made.name = _name(asked)
    return f"added {made.name}"


def _set(attribute: str, turned: bool = False):
    def act(asked: dict) -> str:
        held, values = _object(asked), _numbers(asked, "to", 3)
        setattr(held, attribute, tuple(math.radians(v) for v in values) if turned else values)
        return f"{held.name}: {attribute} is {values}"
    return act


def _colour(asked: dict) -> str:
    held, values = _object(asked), _numbers(asked, "to", 3)
    if held.type != "MESH" or not all(0 <= v <= 1 for v in values):
        raise Refused("a colour is three numbers from 0 to 1, on a mesh")
    made = bpy.data.materials.new(f"{held.name} colour")
    made.diffuse_color = (*values, 1.0)
    made.use_nodes = True
    for node in made.node_tree.nodes:
        if node.type == "BSDF_PRINCIPLED":
            node.inputs["Base Color"].default_value = (*values, 1.0)
    held.data.materials.clear()
    held.data.materials.append(made)
    return f"{held.name} is coloured"


def _delete(asked: dict) -> str:
    held = _object(asked)
    bpy.data.objects.remove(held, do_unlink=True)
    return f"deleted {asked['name']}"


ACTIONS = {"scene": _scene, "add": _add, "move": _set("location"), "rotate": _set("rotation_euler", turned=True),
           "scale": _set("scale"), "colour": _colour, "delete": _delete}
# What each may say, so that all of it is shown.
KEYS = {"scene": set(), "add": {"shape", "size", "location", "name"}, "move": {"name", "to"}, "rotate": {"name", "to"},
        "scale": {"name", "to"}, "colour": {"name", "to"}, "delete": {"name"}, "script": {"code"}}
_SHOWN = 400
# The ones "Allow every simple action" never covers.
ALWAYS_ASKED = frozenset({"script", "delete"})


def _script(asked: dict) -> str:
    said = io.StringIO()
    try:
        with tempfile.TemporaryDirectory() as aside:
            script = os.path.join(aside, SCRIPT)
            with open(script, "w", encoding="utf-8") as out:
                out.write(asked["code"])
            with contextlib.redirect_stdout(said), contextlib.redirect_stderr(said):
                # Read and allowed. Not Blender's own way to run a text: there, a script that exits closes Blender.
                held = importlib.util.spec_from_file_location("__main__", script)
                held.loader.exec_module(importlib.util.module_from_spec(held))
    except BaseException as why:  # noqa: BLE001 - SystemExit too: a script does not close the person's Blender
        said.write("".join(traceback.format_exception_only(type(why), why)))
        raise Refused(f"the script failed:\n{said.getvalue()[-_KEPT:]}") from None
    return said.getvalue()[-_KEPT:] or "the script ran and printed nothing"


def examined(asked) -> str:
    """The request in one line, or ``Refused`` when it is none of the known ones."""
    if not isinstance(asked, dict):
        raise Refused("a request is an object")
    action = asked.get("action")
    if not isinstance(action, str):
        raise Refused("action is a word")
    odd = sorted(str(key)[:40] for key in set(asked) - KEYS.get(action, set()) - {"action"}) if action in KEYS else []
    if odd:
        raise Refused(f"{action} takes {', '.join(sorted(KEYS[action])) or 'nothing more'}, not {', '.join(odd)}")
    if action == "script":
        code = asked.get("code")
        if not isinstance(code, str) or not code.strip():
            raise Refused("a script wants its code")
        hidden = [c for c in code if not (c.isprintable() or c in "\n\t")]
        if hidden:
            raise Refused(f"the script holds a character that does not show ({ascii(hidden[0])})")
        return f"run a script of {len(code.splitlines())} lines, open in the text editor"
    if action not in ACTIONS:
        raise Refused(f"action is one of {', '.join(ACTIONS)}, script")
    shown = {key: value for key, value in asked.items() if key != "action"}
    line = f"{action} {ascii(json.dumps(shown))[1:-1]}"
    if len(line) > _SHOWN:
        raise Refused("the request is too long to be shown whole")
    return line


def act(asked: dict) -> dict:
    """Run a request that was allowed, a step to undo laid before it."""
    with contextlib.suppress(RuntimeError):
        bpy.ops.ed.undo_push(message="before the agent")
    try:
        said = _script(asked) if asked["action"] == "script" else ACTIONS[asked["action"]](asked)
    except Refused as why:
        return {"ran": asked["action"] == "script", "failed": True, "why": str(why)}
    except Exception as why:  # noqa: BLE001 - said to the agent, never raised into Blender
        return {"ran": True, "failed": True, "why": f"{type(why).__name__}: {why}"}
    return {"ran": True, "output": said}


def door_folder() -> str:
    run = os.environ.get("XDG_RUNTIME_DIR")
    if not run:
        raise Refused("this session has no private folder")
    return os.path.join(run, "oo")


class Sharing:
    """The open door: requests wait here for the person, one at a time."""

    def __init__(self, folder: str) -> None:
        os.makedirs(folder, mode=0o700, exist_ok=True)
        held = os.lstat(folder)
        if not stat.S_ISDIR(held.st_mode) or held.st_uid != os.getuid() or held.st_mode & 0o077:
            raise Refused(f"{folder} is not this user's alone")
        self.path = os.path.join(folder, "blender.sock")
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as other:
            if other.connect_ex(self.path) == 0:
                raise Refused("another Blender is already shared")
        with contextlib.suppress(FileNotFoundError):
            os.unlink(self.path)
        self.door = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.door.bind(self.path)
        self.door.listen(1)
        self.simple = False
        self.asked, self.line, self._from = None, "", None
        # Each request's own number: an answer names the one it is to.
        self.number = 0
        self._lock = threading.Lock()
        self._closed = False
        threading.Thread(target=self._listen, daemon=True).start()

    def _listen(self) -> None:
        while not self._closed:
            try:
                caller, _ = self.door.accept()
            except OSError:
                return
            try:
                caller.settimeout(2)
                uid = struct.unpack("3i", caller.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))[1]
                held = b""
                while not held.endswith(b"\n") and len(held) <= _LONGEST:
                    piece = caller.recv(65536)
                    if not piece:
                        break
                    held += piece
                if uid != os.getuid() or not held.endswith(b"\n"):
                    raise Refused("not a request")
                asked = json.loads(held)
                line = examined(asked)
                with self._lock:
                    if self.asked is not None:
                        raise Refused("another request is waiting")
                    self.number += 1
                    self.asked, self.line, self._from = asked, line, caller
            except (OSError, ValueError, RecursionError, Refused) as why:
                self._answer(caller, {"ran": False, "why": str(why)})

    @staticmethod
    def _answer(caller, said: dict) -> None:
        with contextlib.suppress(OSError):
            caller.sendall(json.dumps(said).encode() + b"\n")
        caller.close()

    def _gone(self) -> bool:
        try:
            # Never waited on: with a time limit set, a silent caller would read as one that left.
            self._from.setblocking(False)
            return self._from.recv(1, socket.MSG_PEEK) == b""
        except BlockingIOError:
            return False
        except OSError:
            return True
        finally:
            self._from.settimeout(2)

    def settle(self, allowed: bool, number: int | None = None) -> None:
        """The answer to the request that waits, or to the one of that ``number`` alone; Blender's own thread only."""
        with self._lock:
            if self.asked is None or number not in (None, self.number):
                return
            if self._gone():
                said = {"ran": False, "why": "the run had stopped"}
            else:
                said = act(self.asked) if allowed else {"ran": False, "why": "the user did not allow it"}
            self._answer(self._from, said)
            self.asked, self.line, self._from = None, "", None

    def look(self) -> bool:
        """Settle what needs no question; whether something waits for one."""
        asked = self.asked
        if asked is None:
            return False
        if self._gone():
            self.settle(False)
        elif self.simple and asked["action"] not in ALWAYS_ASKED:
            self.settle(True)
        return self.asked is not None

    def close(self) -> None:
        self._closed = True
        self.settle(False)
        with contextlib.suppress(OSError):
            self.door.shutdown(socket.SHUT_RDWR)
        self.door.close()
        with contextlib.suppress(FileNotFoundError):
            os.unlink(self.path)


_sharing: Sharing | None = None


def _open_script() -> bool:
    """The script that waits, laid in the text editor; whether it was there already, as it is."""
    waiting = _sharing.asked
    if waiting is None or waiting["action"] != "script":
        return True
    text = bpy.data.texts.get(SCRIPT) or bpy.data.texts.new(SCRIPT)
    if text.as_string().rstrip("\n") == waiting["code"].rstrip("\n"):
        return True
    text.from_string(waiting["code"])
    return False


def _tick():
    if _sharing is None:
        return None
    if _sharing.look():
        _open_script()
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type == "VIEW_3D":
                area.tag_redraw()
    return 0.3


class OO_OT_share(bpy.types.Operator):
    bl_idname = "oo.share"
    bl_label = "Share with the agent"
    bl_description = "Let the agent ask for actions in this Blender; each one waits for your answer here"

    def execute(self, context):
        global _sharing
        if _sharing is not None:
            _sharing.close()
            _sharing = None
            return {"FINISHED"}
        try:
            _sharing = Sharing(door_folder())
        except (Refused, OSError) as why:
            self.report({"ERROR"}, str(why))
            return {"CANCELLED"}
        # Persistent: opening another file would otherwise end it, and the door would stay open with no one reading.
        bpy.app.timers.register(_tick, first_interval=0.3, persistent=True)
        return {"FINISHED"}


class OO_OT_answer(bpy.types.Operator):
    bl_idname = "oo.answer"
    bl_label = "Answer the agent"
    bl_description = "Allow or refuse what the agent asks for"
    allowed: bpy.props.BoolProperty()
    number: bpy.props.IntProperty()

    def execute(self, context):
        if _sharing is None:
            return {"FINISHED"}
        if self.allowed and self.number == _sharing.number and not _open_script():
            self.report({"WARNING"}, f"Read it first: Text Editor > {SCRIPT}")
            return {"CANCELLED"}
        _sharing.settle(self.allowed, self.number)
        return {"FINISHED"}


class OO_OT_simple(bpy.types.Operator):
    bl_idname = "oo.simple"
    bl_label = "Allow every simple action"
    bl_description = "Until the sharing stops; a script or a deletion is always asked about"

    def execute(self, context):
        if _sharing is not None:
            _sharing.simple = not _sharing.simple
        return {"FINISHED"}


class OO_PT_panel(bpy.types.Panel):
    bl_idname = "OO_PT_panel"
    bl_label = "Opti-Oignon"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Opti-Oignon"

    def draw(self, context):
        column = self.layout.column()
        if _sharing is None:
            column.operator("oo.share", icon="LINKED")
            return
        column.operator("oo.share", text="Stop sharing", icon="UNLINKED")
        column.operator("oo.simple", depress=_sharing.simple)
        if _sharing.asked is None:
            column.label(text="Nothing is asked.")
            return
        column.label(text="The agent asks to:")
        line = _sharing.line
        for start in range(0, len(line), 40):
            column.label(text=line[start:start + 40])
        if _sharing.asked["action"] == "script":
            column.label(text=f"Read it: Text Editor > {SCRIPT}", icon="ERROR")
        row = column.row()
        for word, allowed in (("Allow", True), ("Refuse", False)):
            button = row.operator("oo.answer", text=word)
            button.allowed, button.number = allowed, _sharing.number


_CLASSES = (OO_OT_share, OO_OT_answer, OO_OT_simple, OO_PT_panel)


def register() -> None:
    for one in _CLASSES:
        bpy.utils.register_class(one)


def unregister() -> None:
    global _sharing
    if _sharing is not None:
        _sharing.close()
        _sharing = None
    for one in reversed(_CLASSES):
        bpy.utils.unregister_class(one)
