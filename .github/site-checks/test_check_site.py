# Copyright (c) 2026 Costas Kirgoussios
#
# This software is licensed under the PolyForm Noncommercial License 1.0.0.
# You may obtain a copy of the License at:
# https://polyformproject.org/licenses/noncommercial/1.0.0/

"""Unit tests for .github/site-checks/check_site.py."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_site

CLEAN_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Test</title>
<link rel="canonical" href="https://ckir.github.io/neuralese/">
<link rel="stylesheet" href="./style.css">
</head>
<body>
<a href="#install">Install</a>
<a href="https://github.com/ckir/neuralese">Repo</a>
<section id="install">
  <ul class="commands">
    <li><code data-cmd>uv sync</code> <button type="button" data-copy="uv sync" aria-label="Copy command: sync">Copy</button></li>
  </ul>
  <p id="copy-status" role="status"></p>
</section>
</body>
</html>
"""


def write_tree(root: Path, html_text: str = CLEAN_HTML, css_text: str = "body { color: #fff; }\n") -> None:
    (root / "assets").mkdir(parents=True, exist_ok=True)
    (root / "index.html").write_text(html_text, encoding="utf-8")
    (root / "style.css").write_text(css_text, encoding="utf-8")


class SiteChecksTests(unittest.TestCase):
    def test_clean_site_passes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_tree(root)
            self.assertEqual(check_site.run_checks(root), [])

    def test_root_relative_ref_flagged_as_check1(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_tree(root, CLEAN_HTML.replace("./style.css", "/style.css"))
            problems = check_site.run_checks(root)
            self.assertEqual([c for c, _ in problems], [1])

    def test_missing_local_target_and_anchor_flagged_as_check2(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            broken = CLEAN_HTML.replace("#install", "#missing-anchor", 1)
            write_tree(root, broken.replace("./style.css", "./missing.css"))
            problems = check_site.run_checks(root)
            self.assertEqual([c for c, _ in problems], [2, 2])

    def test_third_party_load_flagged_as_check3(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            external = CLEAN_HTML.replace("./style.css", "https://cdn.example.invalid/style.css")
            write_tree(root, external)
            problems = check_site.run_checks(root)
            self.assertEqual([c for c, _ in problems], [3])

    def test_oversized_raster_flagged_as_check4(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_tree(root)
            (root / "assets" / "huge.png").write_bytes(b"x" * (check_site.MAX_RASTER_BYTES + 1))
            problems = check_site.run_checks(root)
            self.assertEqual([c for c, _ in problems], [4])

    def test_mismatched_copy_button_flagged_as_check5(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bad = CLEAN_HTML.replace('data-copy="uv sync"', 'data-copy="uv run pytest"')
            write_tree(root, bad)
            problems = check_site.run_checks(root)
            self.assertEqual([c for c, _ in problems], [5])


if __name__ == "__main__":
    unittest.main()
