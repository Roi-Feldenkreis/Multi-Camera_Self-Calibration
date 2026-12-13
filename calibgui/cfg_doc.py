"""
Line-preserving .cfg (INI) document.

configparser drops comments and reorders nothing but rewrites everything; here
the file is kept as its original lines and only the value of an edited key is
replaced. Unknown keys, comments and blank lines survive a form edit untouched.

Rules mirror configparser defaults (what CalibrationSystem uses):
  * section headers  [Name]            (case-sensitive)
  * key/value        Key: value   or   Key = value   (keys case-insensitive)
  * comment lines start with # or ;    (no inline comments)
"""
from __future__ import annotations

import re

_SECTION = re.compile(r"^\s*\[([^\]]+)\]\s*$")
_KEYVAL = re.compile(r"^(\s*)([^=:#;\s][^=:]*?)(\s*[=:]\s*)(.*)$")

# separator used for NEW keys, per section (matches the project's existing files)
_NEW_SEP = {"Files": ": ", "Images": ": ", "Calibration": ": "}


class CfgDoc:
    def __init__(self, text: str = ""):
        self.lines: list[str] = text.splitlines()

    # ------------------------------------------------------------------ io
    @classmethod
    def from_file(cls, path: str) -> "CfgDoc":
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            return cls(f.read())

    def to_text(self) -> str:
        return "\n".join(self.lines).rstrip("\n") + "\n"

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write(self.to_text())

    # ------------------------------------------------------------ structure
    def _section_span(self, section: str):
        """(header_index, end_index_exclusive) or None."""
        start = None
        for i, ln in enumerate(self.lines):
            m = _SECTION.match(ln)
            if m:
                if start is not None:
                    return start, i
                if m.group(1).strip() == section:
                    start = i
        return (start, len(self.lines)) if start is not None else None

    def sections(self) -> list[str]:
        return [m.group(1).strip() for m in map(_SECTION.match, self.lines) if m]

    def has_section(self, section: str) -> bool:
        return self._section_span(section) is not None

    def add_section(self, section: str) -> None:
        if self.has_section(section):
            return
        if self.lines and self.lines[-1].strip():
            self.lines.append("")
        self.lines.append(f"[{section}]")

    def remove_section(self, section: str) -> None:
        span = self._section_span(section)
        if span:
            del self.lines[span[0]:span[1]]

    def _find(self, section: str, key: str):
        span = self._section_span(section)
        if not span:
            return None
        k = key.strip().lower()
        for i in range(span[0] + 1, span[1]):
            ln = self.lines[i]
            if ln.lstrip().startswith(("#", ";")):
                continue
            m = _KEYVAL.match(ln)
            if m and m.group(2).strip().lower() == k:
                return i, m
        return None

    # ------------------------------------------------------------- key access
    def keys(self, section: str) -> list[str]:
        span = self._section_span(section)
        out = []
        if span:
            for i in range(span[0] + 1, span[1]):
                ln = self.lines[i]
                if ln.lstrip().startswith(("#", ";")):
                    continue
                m = _KEYVAL.match(ln)
                if m:
                    out.append(m.group(2).strip())
        return out

    def get(self, section: str, key: str, default=None):
        hit = self._find(section, key)
        return hit[1].group(4).strip() if hit else default

    def set(self, section: str, key: str, value) -> None:
        value = str(value)
        hit = self._find(section, key)
        if hit:
            i, m = hit
            self.lines[i] = f"{m.group(1)}{m.group(2)}{m.group(3)}{value}"
            return
        self.add_section(section)
        start, end = self._section_span(section)
        ins = end
        while ins > start + 1 and not self.lines[ins - 1].strip():
            ins -= 1                      # insert before trailing blank lines
        self.lines.insert(ins, f"{key}{_NEW_SEP.get(section, ' = ')}{value}")

    def remove(self, section: str, key: str) -> None:
        hit = self._find(section, key)
        if hit:
            del self.lines[hit[0]]
