#!/usr/bin/env python3
# Copyright (c) 2026 Costas Kirgoussios
#
# This software is licensed under the PolyForm Noncommercial License 1.0.0.
# You may obtain a copy of the License at:
# https://polyformproject.org/licenses/noncommercial/1.0.0/

"""Static integrity checks (1-5) for the GitHub Pages site under site/.

Usage:
    python3 .github/site-checks/check_site.py --site site

Checks:
    1: No root-relative references (/path) in HTML or CSS.
    2: Every local reference and #fragment anchor resolves inside site/.
    3: No third-party loads (only local assets; navigation <a href> may be external).
    4: Raster files under site/assets/ are <= 300 KB.
    5: #install copy buttons pair 1:1 with <code data-cmd>, have unique aria-label
       starting with "Copy", and one #copy-status[role="status"] sits outside any <li>.
"""

from __future__ import annotations

import argparse
import html
import posixpath
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

Problem = tuple[int, str]

VOID_TAGS = frozenset("area base br col embed hr img input link meta source track wbr".split())
RASTER_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".webp", ".avif", ".gif"})
MAX_RASTER_BYTES = 300 * 1024
MAX_NESTING = 512

CSS_URL = re.compile(r"""url\(\s*(['"]?)(.*?)\1\s*\)""", re.IGNORECASE)
CSS_IMPORT = re.compile(r"""@import\s+(['"])(.*?)\1""", re.IGNORECASE)
SCHEME = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.\-]*:")


def fold(text: str) -> str:
    """Normalize internal whitespace to single spaces."""
    return " ".join(text.split())


@dataclass
class Capture:
    """Text captured inside a <code data-cmd> element."""

    li: int | None
    parts: list[str] = field(default_factory=list)

    @property
    def text(self) -> str:
        return fold("".join(self.parts))


@dataclass
class Frame:
    """One open HTML element in the parser stack."""

    tag: str
    in_install: bool
    li: int | None
    capture: Capture | None = None


@dataclass
class ResourceRef:
    """A URL reference found in an HTML attribute or CSS rule."""

    ref: str
    is_load: bool
    source: str


class SiteParser(HTMLParser):
    """Parse one HTML file to collect IDs, refs, and #install copy-button state."""

    def __init__(self, rel_path: str) -> None:
        super().__init__(convert_charrefs=True)
        self.rel_path = rel_path
        self.ids: set[str] = set()
        self.refs: list[ResourceRef] = []
        self.stack: list[Frame] = []
        self.li_seq = 0
        self.install_cmds: list[tuple[int | None, str]] = []
        self.install_buttons: list[tuple[int | None, str, str | None]] = []
        self.outside_buttons: int = 0
        self.copy_statuses: list[tuple[bool, str | None]] = []

    def _in_install(self) -> bool:
        return any(f.in_install for f in self.stack)

    def _current_li(self) -> int | None:
        for frame in reversed(self.stack):
            if frame.li is not None:
                return frame.li
        return None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if len(self.stack) >= MAX_NESTING:
            raise ValueError(f"{self.rel_path}: nesting exceeds {MAX_NESTING} elements")

        attr_map: dict[str, str | None] = {}
        for k, v in attrs:
            lk = k.lower()
            if lk not in attr_map:
                attr_map[lk] = v

        elem_id = attr_map.get("id")
        if elem_id:
            self.ids.add(elem_id)

        in_install = self._in_install() or elem_id == "install"
        li_id = self._current_li()
        if tag == "li":
            self.li_seq += 1
            li_id = self.li_seq

        self._collect_refs(tag, attr_map)

        capture: Capture | None = None
        if tag == "code" and "data-cmd" in attr_map and in_install:
            capture = Capture(li=li_id)

        if tag == "button" and "data-copy" in attr_map:
            if in_install:
                self.install_buttons.append((li_id, attr_map.get("data-copy") or "", attr_map.get("aria-label")))
            else:
                self.outside_buttons += 1

        if elem_id == "copy-status":
            self.copy_statuses.append((self._current_li() is not None, attr_map.get("role")))

        if tag not in VOID_TAGS:
            self.stack.append(Frame(tag=tag, in_install=in_install, li=li_id, capture=capture))

    def _collect_refs(self, tag: str, attrs: dict[str, str | None]) -> None:
        if tag == "base" and "href" in attrs:
            href = attrs["href"] or ""
            self.refs.append(ResourceRef(ref=href, is_load=True, source=f"{self.rel_path}: <base href={href!r}>"))

        if tag == "a" and attrs.get("href") is not None:
            href = attrs["href"] or ""
            self.refs.append(ResourceRef(ref=href, is_load=False, source=f"{self.rel_path}: <a href={href!r}>"))

        if tag == "link" and attrs.get("href") is not None:
            rel_tokens = {tok.lower() for tok in (attrs.get("rel") or "").split()}
            href = attrs["href"] or ""
            is_load = "canonical" not in rel_tokens
            self.refs.append(ResourceRef(ref=href, is_load=is_load, source=f"{self.rel_path}: <link href={href!r}>"))

        for attr_name in ("src", "poster", "data"):
            val = attrs.get(attr_name)
            if val is not None:
                self.refs.append(
                    ResourceRef(ref=val, is_load=True, source=f"{self.rel_path}: <{tag} {attr_name}={val!r}>")
                )

        for srcset_attr in ("srcset", "imagesrcset"):
            val = attrs.get(srcset_attr)
            if val:
                for part in val.split(","):
                    candidate = part.strip().split()
                    if candidate:
                        self.refs.append(
                            ResourceRef(
                                ref=candidate[0],
                                is_load=True,
                                source=f"{self.rel_path}: <{tag} {srcset_attr}={candidate[0]!r}>",
                            )
                        )

        style = attrs.get("style")
        if style:
            for m in CSS_URL.finditer(style):
                url_val = m.group(2).strip()
                if url_val:
                    self.refs.append(
                        ResourceRef(ref=url_val, is_load=True, source=f"{self.rel_path}: inline style url({url_val!r})")
                    )

    def handle_data(self, data: str) -> None:
        for frame in reversed(self.stack):
            if frame.capture is not None:
                frame.capture.parts.append(data)
                break

    def handle_endtag(self, tag: str) -> None:
        for idx in range(len(self.stack) - 1, -1, -1):
            if self.stack[idx].tag == tag:
                popped = self.stack[idx:]
                del self.stack[idx:]
                for frame in popped:
                    if frame.capture is not None:
                        self.install_cmds.append((frame.capture.li, frame.capture.text))
                break


def collect_css_refs(css_text: str, rel_path: str) -> list[ResourceRef]:
    """Collect url(...) and @import references from a CSS file."""
    refs: list[ResourceRef] = []
    for m in CSS_URL.finditer(css_text):
        url_val = m.group(2).strip()
        if url_val:
            refs.append(ResourceRef(ref=url_val, is_load=True, source=f"{rel_path}: url({url_val!r})"))
    for m in CSS_IMPORT.finditer(css_text):
        imp_val = m.group(2).strip()
        if imp_val:
            refs.append(ResourceRef(ref=imp_val, is_load=True, source=f"{rel_path}: @import {imp_val!r}"))
    return refs


def resolve_local(site_root: Path, base_rel: Path, raw_ref: str) -> tuple[Path | None, str]:
    """Resolve a local reference relative to base_rel inside site_root."""
    parsed = urlsplit(raw_ref)
    path_part = unquote(parsed.path)
    frag = unquote(parsed.fragment)
    if not path_part:
        target = site_root / base_rel
        return target, frag
    joined = posixpath.normpath(posixpath.join(base_rel.parent.as_posix(), path_part))
    if joined == ".." or joined.startswith("../"):
        return None, frag
    target = site_root / joined
    if target.is_dir():
        target = target / "index.html"
    return target, frag


def check_refs(
    site_root: Path,
    rel_file: Path,
    refs: list[ResourceRef],
    html_ids: dict[Path, set[str]],
    problems: list[Problem],
) -> None:
    """Validate Checks 1, 2, and 3 across collected ResourceRef objects."""
    for item in refs:
        ref = item.ref.strip()
        if not ref or ref.startswith(("data:", "mailto:", "tel:")):
            continue
        if ref.startswith("//"):
            problems.append((3 if item.is_load else 1, f"{item.source}: protocol-relative URL is disallowed"))
            continue
        if ref.startswith("/"):
            problems.append((1, f"{item.source}: root-relative reference is disallowed"))
            continue
        if SCHEME.match(ref):
            if item.is_load:
                problems.append((3, f"{item.source}: third-party load is disallowed"))
            continue

        target, frag = resolve_local(site_root, rel_file, ref)
        if target is None or not target.exists():
            problems.append((2, f"{item.source}: target does not exist inside site/"))
            continue
        if frag and target in html_ids and frag not in html_ids[target]:
            problems.append((2, f"{item.source}: anchor #{frag} not found in {target.relative_to(site_root)}"))


def check_install(parser: SiteParser, rel_path: str, problems: list[Problem]) -> None:
    """Validate Check 5 (#install commands, copy buttons, and live status region)."""
    if parser.outside_buttons:
        problems.append((5, f"{rel_path}: found {parser.outside_buttons} <button data-copy> outside #install"))

    if len(parser.copy_statuses) != 1:
        problems.append((5, f"{rel_path}: expected 1 #copy-status, found {len(parser.copy_statuses)}"))
    else:
        in_li, role = parser.copy_statuses[0]
        if in_li:
            problems.append((5, f"{rel_path}: #copy-status must sit outside any <li>"))
        if role != "status":
            problems.append((5, f"{rel_path}: #copy-status must have role='status'"))

    cmds_by_li: dict[int, list[str]] = {}
    for li_id, cmd_text in parser.install_cmds:
        if li_id is None:
            problems.append((5, f"{rel_path}: <code data-cmd> must sit inside an <li>"))
        else:
            cmds_by_li.setdefault(li_id, []).append(cmd_text)

    btns_by_li: dict[int, list[tuple[str, str | None]]] = {}
    aria_labels: list[str] = []
    for li_id, copy_val, aria_label in parser.install_buttons:
        if li_id is None:
            problems.append((5, f"{rel_path}: <button data-copy> must sit inside an <li>"))
        else:
            btns_by_li.setdefault(li_id, []).append((copy_val, aria_label))
        if not aria_label or not aria_label.startswith("Copy"):
            problems.append((5, f"{rel_path}: <button data-copy> aria-label must start with 'Copy'"))
        else:
            aria_labels.append(aria_label)

    for label, count in Counter(aria_labels).items():
        if count > 1:
            problems.append((5, f"{rel_path}: duplicate copy button aria-label {label!r}"))

    for li_id in sorted(set(cmds_by_li) | set(btns_by_li)):
        cmds = cmds_by_li.get(li_id, [])
        btns = btns_by_li.get(li_id, [])
        if len(cmds) != 1 or len(btns) != 1:
            problems.append((5, f"{rel_path}: <li> #{li_id} must pair 1 <code data-cmd> with 1 <button data-copy>"))
            continue
        if html.unescape(cmds[0]) != html.unescape(btns[0][0]):
            problems.append(
                (
                    5,
                    f"{rel_path}: <li> #{li_id} data-copy does not match <code data-cmd> ({cmds[0]!r} vs {btns[0][0]!r})",
                )
            )


def run_checks(site_root: Path) -> list[Problem]:
    """Run all checks on site_root and return sorted problems."""
    if not site_root.is_dir():
        raise FileNotFoundError(f"site directory does not exist: {site_root}")

    html_files = sorted(site_root.rglob("*.html"))
    css_files = sorted(site_root.rglob("*.css"))
    if not html_files:
        raise FileNotFoundError(f"no HTML files found under {site_root}")

    problems: list[Problem] = []
    parsers: dict[Path, SiteParser] = {}
    html_ids: dict[Path, set[str]] = {}

    for html_path in html_files:
        rel_path = html_path.relative_to(site_root).as_posix()
        parser = SiteParser(rel_path)
        parser.feed(html_path.read_text(encoding="utf-8"))
        parser.close()
        parsers[html_path] = parser
        html_ids[html_path] = parser.ids

    for html_path, parser in parsers.items():
        check_refs(site_root, html_path.relative_to(site_root), parser.refs, html_ids, problems)
        if "install" in parser.ids:
            check_install(parser, parser.rel_path, problems)
        else:
            problems.append((5, f"{parser.rel_path}: missing #install section"))

    for css_path in css_files:
        rel_css = css_path.relative_to(site_root)
        css_refs = collect_css_refs(css_path.read_text(encoding="utf-8"), rel_css.as_posix())
        check_refs(site_root, rel_css, css_refs, html_ids, problems)

    assets_dir = site_root / "assets"
    if assets_dir.is_dir():
        for asset in sorted(assets_dir.rglob("*")):
            if asset.is_file() and asset.suffix.lower() in RASTER_SUFFIXES:
                size = asset.stat().st_size
                if size > MAX_RASTER_BYTES:
                    rel_asset = asset.relative_to(site_root).as_posix()
                    problems.append((4, f"{rel_asset}: {size} bytes exceeds {MAX_RASTER_BYTES} byte limit"))

    return sorted(problems)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Verify static GitHub Pages site integrity.")
    ap.add_argument("--site", type=Path, default=Path("site"), help="Path to site directory")
    args = ap.parse_args(argv)

    try:
        problems = run_checks(args.site)
    except (OSError, ValueError) as exc:
        print(f"CANNOT_ANSWER: {exc}", file=sys.stderr)
        return 2

    for check_num, detail in problems:
        print(f"CHECK{check_num}: {detail}")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
