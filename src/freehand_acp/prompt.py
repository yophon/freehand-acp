"""An ACP prompt (text, links to files, embedded files, images) as the one message Freehand gets.

`freehand -p` takes text. Mentions become `@path`, embedded file contents are appended in <file> blocks, and images
are written to files whose paths the message names: Freehand's model views an image by adding it to its own
transcript, so nothing is attached on its behalf.
"""
from __future__ import annotations

import base64
import binascii
import itertools
from pathlib import Path
from typing import Any

from freehand_acp.paths import to_local_path

_EXT = {"image/png": ".png", "image/jpeg": ".jpg", "image/jpg": ".jpg", "image/gif": ".gif", "image/webp": ".webp",
        "image/bmp": ".bmp", "image/svg+xml": ".svg"}


def _get(block: Any, name: str, default: Any = None) -> Any:
    if isinstance(block, dict):
        return block.get(name, default)
    return getattr(block, name, default)


def _fence(text: str) -> str:
    longest = max((len(list(g)) for k, g in itertools.groupby(text) if k == "`"), default=0)
    return "`" * max(3, longest + 1)


def _attr(value: str) -> str:
    """A path that stays inside the path attribute of a <file> block."""
    return value.replace("&", "&amp;").replace('"', "&quot;").replace("<", "&lt;").replace(">", "&gt;")


def _save(attach_dir: Path, data: bytes, suffix: str) -> Path:
    attach_dir.mkdir(parents=True, exist_ok=True)
    n = sum(1 for _ in attach_dir.iterdir()) + 1
    path = attach_dir / f"attachment-{n}{suffix}"
    path.write_bytes(data)
    return path


def build_prompt(blocks: list[Any], attach_dir: Path) -> str:
    """The message for Freehand. Text and mentions keep their order; files and images follow the text."""
    inline: list[tuple[bool, str]] = []
    attached: list[str] = []
    for block in blocks:
        kind = _get(block, "type")
        if kind == "text":
            inline.append((False, str(_get(block, "text", ""))))
        elif kind == "resource_link":
            inline.append((True, "@" + to_local_path(str(_get(block, "uri", "")))))
        elif kind == "resource":
            resource = _get(block, "resource")
            uri = str(_get(resource, "uri", "") or "")
            path = to_local_path(uri) if uri else "(unnamed)"
            text = _get(resource, "text")
            if text is not None:
                fence = _fence(str(text))
                attached.append(f'<file path="{_attr(path)}">\n{fence}\n{text}\n{fence}\n</file>')
            else:
                blob = _get(resource, "blob")
                try:
                    saved = _save(attach_dir, base64.b64decode(blob or "", validate=True), Path(path).suffix)
                    attached.append(f"[File attached by the person: {path}, saved as {saved}]")
                except (binascii.Error, ValueError, OSError):
                    attached.append(f"[A file the person attached could not be read: {path}]")
        elif kind == "image":
            mime = str(_get(block, "mime_type", "") or _get(block, "mimeType", "") or "")
            try:
                saved = _save(attach_dir, base64.b64decode(_get(block, "data", "") or "", validate=True),
                              _EXT.get(mime.lower(), ".png"))
                attached.append(f"[Image attached by the person: {saved}]")
            except (binascii.Error, ValueError, OSError):
                attached.append("[An image the person attached could not be read]")
        elif kind == "audio":
            attached.append("[The person attached audio, which this adapter does not pass on]")
    text = _join(inline)
    if attached:
        text = (text + "\n\n" if text else "") + "\n\n".join(attached)
    return text.strip()


def _join(parts: list[tuple[bool, str]]) -> str:
    """Concatenate text and mentions (is_mention, text), with a space where a mention would touch other text."""
    out, after_mention = "", False
    for is_mention, part in parts:
        if out and part and (is_mention or after_mention) and not out[-1].isspace() and not part[0].isspace():
            out += " "
        out += part
        after_mention = is_mention
    return out
