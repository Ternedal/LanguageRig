"""The comparison report takes its colours from Kaliv's roles (ModelRig DDR-002, B2 step 1).

The page is small and built from fixed strings, so the contract is the whole
page: for one fixed report the rendered document must be exactly EXPECTED.
A colour written any other way, in the stylesheet or in the markup, changes
the page and turns the test red. Nothing here reads CSS.
"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from languagerig.evaluate import KALIV_ROLES, render_comparison

# Kaliv's dark theme in ModelRig's assets/design/kaliv-ui-guide/kaliv-ui-tokens.json
# (color.dark.canvas, .surface, .border, .text), under the generated names.
ROLES = {
    "--kaliv-canvas": "#0B0A09",
    "--kaliv-surface": "#171411",
    "--kaliv-border": "#2A2521",
    "--kaliv-text": "#F3EFE6",
}

# Model names, the prompt and both answers carry markup and colours. All of it
# has to come out as text.
REPORT = {
    "baseline": "base:<1>",
    "candidate": "cand:2",
    "results": [{
        "id": "sag-1",
        "prompt": 'Sig "hej" & farv det #ff00ff',
        "models": {
            "base:<1>": {"response": "<style>body{background:#ff00ff}</style>", "seconds": 1.5},
            "cand:2": {"response": '<p style="color:red" bgcolor=blue>x</p>', "seconds": 0.5},
        },
    }],
}

EXPECTED = (
    '<!doctype html><html lang="da"><meta charset="utf-8">'
    '<meta name="viewport" content="width=device-width,initial-scale=1">'
    "<title>LanguageRig · sammenligning</title><style>"
    ":root{--kaliv-canvas:#0B0A09;--kaliv-surface:#171411;--kaliv-border:#2A2521;--kaliv-text:#F3EFE6}"
    "body{font:16px system-ui;background:var(--kaliv-canvas);color:var(--kaliv-text);"
    "max-width:1100px;margin:40px auto;padding:20px}"
    "section{border-top:1px solid var(--kaliv-border);margin-top:30px;padding-top:16px}"
    ".answers{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:24px}"
    "pre{white-space:pre-wrap;overflow-wrap:anywhere;font:inherit;background:var(--kaliv-surface);"
    "padding:18px;border-radius:8px}"
    "@media(max-width:650px){.answers{grid-template-columns:1fr}}</style>"
    "<h1>LanguageRig · sammenligning</h1>"
    "<p>Vurder dansk, faglig korrekthed og instruktioner. "
    "Automatiske formatkontroller er ikke en samlet kvalitetsdom.</p>"
    "<section><h2>sag-1</h2><p>Sig &quot;hej&quot; &amp; farv det #ff00ff</p>"
    '<div class="answers">'
    "<div><h3>base:&lt;1&gt;</h3>"
    "<pre>&lt;style&gt;body{background:#ff00ff}&lt;/style&gt;</pre><p>1.5 sek.</p></div>"
    "<div><h3>cand:2</h3>"
    "<pre>&lt;p style=&quot;color:red&quot; bgcolor=blue&gt;x&lt;/p&gt;</pre><p>0.5 sek.</p></div>"
    "</div></section></html>"
)


class ReportPaletteTests(unittest.TestCase):
    def test_the_four_roles_are_kalivs_dark_roles(self):
        self.assertEqual(KALIV_ROLES, ROLES)

    def test_the_rendered_page_is_exactly_the_expected_page(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "comparison.html"
            render_comparison(REPORT, path)
            self.assertEqual(path.read_text(encoding="utf-8"), EXPECTED)


if __name__ == "__main__":
    unittest.main()
