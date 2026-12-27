"""
Code formatter plugin for Opti-Oignon.

Formats code blocks in LLM responses. Supports Python (AST-based
validation + indentation normalization) and JSON (pretty-printing).
"""

import ast
import io
import json
import re
import tokenize
from typing import Any

__plugin_name__: str = "code-formatter"
__plugin_version__: str = "1.1.0"

# Configuration defaults
_PYTHON_INDENT = 4
_JSON_INDENT = 2
_MAX_CODE_LENGTH = 50000

# Regex to match fenced code blocks in markdown
_CODE_BLOCK_RE = re.compile(
    r"```(\w*)\n(.*?)```",
    re.DOTALL,
)


class FormatError(Exception):
    """Raised when code formatting fails."""


def _indented(code: str, indent: int) -> str:
    """``code`` with ``indent`` spaces a level. A line inside a string keeps every character; one inside brackets moves
    with the statement it belongs to."""
    lines = code.split("\n")
    moved = list(lines)
    level, statement, inside, shift = 0, True, set(), 0
    remarks: list[int] = []

    def move(row: int) -> None:
        words = lines[row - 1].lstrip()
        width = len(lines[row - 1][: len(lines[row - 1]) - len(words)].expandtabs(indent))
        moved[row - 1] = " " * max(0, width + shift) + words

    for token in tokenize.generate_tokens(io.StringIO(code + "\n").readline):
        if token.type == tokenize.INDENT:
            level += 1
        elif token.type == tokenize.DEDENT:
            level -= 1
        elif token.type == tokenize.NEWLINE:
            statement = True
        elif token.type == tokenize.COMMENT:
            if not lines[token.start[0] - 1][:token.start[1]].strip():
                remarks.append(token.start[0])
        elif token.type not in (tokenize.NL, tokenize.ENDMARKER):
            row, column = token.start
            if statement:
                statement, shift = False, level * indent - len(lines[row - 1][:column].expandtabs(indent))
                moved[row - 1] = " " * (level * indent) + lines[row - 1][column:]
                # A remark on lines of its own goes with the statement after it.
                for remark in remarks:
                    move(remark)
                remarks = []
            elif row not in inside and not lines[row - 1][:column].strip():
                move(row)
            # The later lines of a string are its own words.
            inside.update(range(row + 1, token.end[0] + 1))
    return "\n".join(moved)


def format_python(code: str, indent: int = _PYTHON_INDENT) -> str:
    """Lay Python code out with ``indent`` spaces a level.

    The code comes back unchanged when it does not parse, or when the result
    would not be the same program.
    """
    code = code.rstrip()
    if len(code) > _MAX_CODE_LENGTH:
        return code
    try:
        result = _indented(code, indent)
        same = ast.dump(ast.parse(result)) == ast.dump(ast.parse(code))
    except (SyntaxError, ValueError, tokenize.TokenError, RecursionError):
        return code
    return result if same else code


def _once(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    held = dict(pairs)
    if len(held) != len(pairs):
        raise ValueError("a key is written twice")
    return held


def _as_written(number: str) -> float:
    if repr(float(number)) != number:
        raise ValueError("a number would not be written the same")
    return float(number)


def _no_constant(name: str) -> None:
    raise ValueError(f"{name} is not JSON")


def format_json(code: str, indent: int = _JSON_INDENT) -> str:
    """Lay JSON out; it comes back unchanged when a key or a number would not be the same."""
    if len(code) > _MAX_CODE_LENGTH or code[:1].isspace():
        return code
    try:
        held = json.loads(code, object_pairs_hook=_once, parse_float=_as_written, parse_constant=_no_constant)
        return json.dumps(held, indent=indent, ensure_ascii=False)
    except (ValueError, RecursionError):
        return code


def format_code_block(language: str, code: str) -> str:
    """Format a code block based on its language tag."""
    lang = language.lower().strip()

    if lang in ("python", "py", "python3"):
        return format_python(code)
    elif lang == "json":
        return format_json(code)
    else:
        # No formatting for unknown languages
        return code


def format_response_blocks(text: str) -> tuple[str, int]:
    """Find and format all code blocks in a response text.

    Returns (formatted_text, count_of_blocks_formatted).
    """
    count = 0

    def _replace(match: re.Match) -> str:
        nonlocal count
        lang = match.group(1) or ""
        code = match.group(2)
        # A closing fence set in from the margin belongs to a list: its block keeps its place.
        inside = not code.endswith("\n")
        formatted = code if inside or not lang else format_code_block(lang, code)
        if formatted.rstrip() == code.rstrip():
            return match.group(0)
        count += 1
        # The closing fence stands on a line of its own.
        return f"```{lang}\n{formatted.rstrip()}\n```"

    result = _CODE_BLOCK_RE.sub(_replace, text)
    return result, count


# =========================================================================
# Hook implementations
# =========================================================================

def hook_post_inference(ctx: Any) -> dict[str, Any] | None:
    """Format code blocks in LLM response text."""
    response = ctx.data.get("response", "")
    if not response or "```" not in response:
        return None

    formatted, count = format_response_blocks(response)
    if count > 0:
        return {
            "response": formatted,
            "code_blocks_formatted": count,
        }
    return None


def hook_tool_call(ctx: Any) -> dict[str, Any] | None:
    """Handle direct format requests via tool_call.

    Expects ctx.data:
        tool_name: "format_code" or "code_formatter"
        code: str
        language: str (optional, default "python")
    """
    tool_name = ctx.data.get("tool_name", "")
    if tool_name not in ("format_code", "code_formatter"):
        return None

    code = ctx.data.get("code", "")
    language = ctx.data.get("language", "python")

    if not code:
        return {"result": None, "error": "No code provided"}

    formatted = format_code_block(language, code)
    return {
        "result": formatted,
        "language": language,
        "changed": formatted != code,
        "error": None,
    }


HOOKS = {
    "post_inference": hook_post_inference,
    "tool_call": hook_tool_call,
}


def init() -> None:
    """Plugin initialization."""
    pass


def shutdown() -> None:
    """Plugin shutdown."""
    pass
