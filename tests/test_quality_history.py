"""Quality history: append-only, hash-chained ledger of gate verdicts (X-V02, ModelRig #2541)."""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path

from languagerig.cli import main
from languagerig.core import LanguageRigError
from languagerig.evaluate import evaluate
from languagerig.history import GENESIS, _lock, _unlock, default_ledger, record, show

from test_eval_gate import CASES, MANIFEST, correct_answer, ollama


def cli(*argv) -> tuple[int, dict | None, str]:
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = main(list(argv))
    text = out.getvalue()
    return code, (json.loads(text) if text.strip() else None), err.getvalue()


class QualityHistoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = [json.loads(line) for line in CASES.read_text(encoding="utf-8").splitlines()]
        cls.tmp = Path(tempfile.mkdtemp(prefix="languagerig-history-"))
        good = {c["prompt"]: correct_answer(c) for c in cls.cases if c["checks"]}
        worse = dict(good)
        lost = next(c for c in cls.cases if c["checks"])
        worse[lost["prompt"]] = "forkert svar"
        cls.lost_id = lost["id"]
        with ollama({"base:1": good, "cand:1": good}) as url:
            evaluate(CASES, cls.tmp / "pass", url=url, baseline="base:1", candidate="cand:1")
        with ollama({"base:1": good, "cand:1": worse}) as url:
            evaluate(CASES, cls.tmp / "fail", url=url, baseline="base:1", candidate="cand:1")
        cls.pass_cmp = cls.tmp / "pass" / "comparison.json"
        cls.fail_cmp = cls.tmp / "fail" / "comparison.json"

    def setUp(self):
        self.dir = Path(tempfile.mkdtemp(prefix="ledger-", dir=self.tmp))
        self.ledger = self.dir / "eval" / "quality-history.jsonl"

    def copy(self, source: Path, name: str, change=None) -> Path:
        data = json.loads(source.read_text(encoding="utf-8"))
        if change:
            change(data)
        target = self.dir / name
        target.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        return target

    def test_records_pass_and_fail_as_a_verified_series(self):
        first = record(MANIFEST, self.pass_cmp, self.ledger)
        second = record(MANIFEST, self.fail_cmp, self.ledger)
        self.assertTrue(first["recorded"] and second["recorded"])
        self.assertEqual(first["entry"]["prev_sha256"], GENESIS)
        self.assertEqual(second["entry"]["prev_sha256"], first["tip_sha256"])
        self.assertEqual(second["entry"]["regressed_case_ids"], [self.lost_id])
        history = show(self.ledger)
        self.assertEqual(history["chain"], "intact")
        self.assertEqual([r["verdict"] for r in history["rows"]], ["PASS", "FAIL"])
        self.assertEqual([r["seq"] for r in history["rows"]], [1, 2])
        self.assertEqual(history["rows"][1]["regressions"], 1)
        self.assertEqual(history["rows"][0]["candidate_digest"], "bbb")
        self.assertEqual(history["tip_sha256"], second["tip_sha256"])
        self.assertEqual(history["tip_sha256"], hashlib.sha256(self.ledger.read_bytes().splitlines(True)[-1]).hexdigest())

    def test_the_verdict_is_recomputed_never_taken_from_the_comparison(self):
        def claim_success(data):
            data["verdict"] = "PASS"
            for row in data["results"]:
                for model in row["models"].values():
                    for check in model.get("checks", []):
                        check["passed"] = True
        tampered = self.copy(self.fail_cmp, "claims-pass.json", claim_success)
        entry = record(MANIFEST, tampered, self.ledger)["entry"]
        self.assertEqual(entry["verdict"], "FAIL")
        self.assertEqual(entry["regressed_case_ids"], [self.lost_id])

    def test_not_comparable_is_recorded_as_such(self):
        other = self.copy(self.pass_cmp, "other-bytes.json", lambda d: d.update(cases_sha256="0" * 64))
        entry = record(MANIFEST, other, self.ledger)["entry"]
        self.assertEqual(entry["verdict"], "NOT_COMPARABLE")
        self.assertIsNone(entry["candidate"])
        self.assertEqual(show(self.ledger)["rows"][0]["candidate_digest"], None)

    def test_the_same_comparison_is_recorded_once(self):
        record(MANIFEST, self.pass_cmp, self.ledger)
        before = self.ledger.read_bytes()
        again = record(MANIFEST, self.pass_cmp, self.ledger)
        self.assertFalse(again["recorded"])
        self.assertEqual(again["already_recorded_seq"], 1)
        self.assertEqual(self.ledger.read_bytes(), before)

    def test_a_broken_ledger_is_refused_and_nothing_is_appended(self):
        record(MANIFEST, self.pass_cmp, self.ledger)
        record(MANIFEST, self.fail_cmp, self.ledger)
        good = self.ledger.read_bytes()
        lines = good.splitlines(True)
        first = json.loads(lines[0])
        first["candidate_pass_rate"] = 1.0 if first["candidate_pass_rate"] != 1.0 else 0.5
        edited = json.dumps(first, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode() + b"\n"
        damage = {
            "edited first line": edited + lines[1],
            "reordered": lines[1] + lines[0],
            "line removed": lines[1],
            "truncated": good[:-5],
            "final line ending lost": good[:-1],
            "not json": b"{not json\n" + lines[1],
            "other format": json.dumps({"format": "x", "seq": 1}).encode() + b"\n",
        }
        for name, raw in damage.items():
            with self.subTest(name):
                self.ledger.write_bytes(raw)
                with self.assertRaises(LanguageRigError):
                    show(self.ledger)
                with self.assertRaises(LanguageRigError):
                    record(MANIFEST, self.copy(self.pass_cmp, "new.json", lambda d: d.update(note=name)), self.ledger)
                self.assertEqual(self.ledger.read_bytes(), raw, "a refused ledger is never written to")

    def test_unreadable_input_writes_nothing(self):
        bad = self.dir / "bad.json"
        bad.write_text("{", encoding="utf-8")
        with self.assertRaises(LanguageRigError):
            record(MANIFEST, bad, self.ledger)
        self.assertFalse(self.ledger.exists())
        code, _, err = cli("history", "record", str(MANIFEST), str(bad), "--ledger", str(self.ledger))
        self.assertEqual(code, 2)
        self.assertIn("Cannot read comparison", err)

    def test_a_second_writer_is_refused_while_the_ledger_is_locked(self):
        record(MANIFEST, self.pass_cmp, self.ledger)
        before = self.ledger.read_bytes()
        with self.ledger.open("ab+") as holder:
            _lock(holder)
            try:
                with self.assertRaises(LanguageRigError) as ctx:
                    record(MANIFEST, self.fail_cmp, self.ledger)
                self.assertIn("another process", str(ctx.exception))
            finally:
                _unlock(holder)
        self.assertEqual(self.ledger.read_bytes(), before)
        self.assertTrue(record(MANIFEST, self.fail_cmp, self.ledger)["recorded"])

    def test_cli_record_and_show_use_the_workspace_ledger(self):
        workspace = self.dir / "ws"
        code, out, _ = cli("--workspace", str(workspace), "history", "record", str(MANIFEST), str(self.fail_cmp))
        self.assertEqual(code, 0, "recording a FAIL verdict succeeds; the verdict lives in the entry")
        self.assertEqual(out["entry"]["verdict"], "FAIL")
        self.assertTrue(default_ledger(workspace).exists())
        code, out, _ = cli("--workspace", str(workspace), "history", "show")
        self.assertEqual(code, 0)
        self.assertEqual(out["entries"], 1)
        self.assertEqual(out["rows"][0]["verdict"], "FAIL")
        default_ledger(workspace).write_bytes(b"broken\n")
        code, _, err = cli("--workspace", str(workspace), "history", "show")
        self.assertEqual(code, 2)
        self.assertIn("line 1", err)

    def test_an_empty_or_missing_ledger_is_an_empty_series(self):
        self.assertEqual(show(self.ledger)["entries"], 0)
        self.assertEqual(show(self.ledger)["tip_sha256"], GENESIS)
        self.assertFalse(self.ledger.exists(), "show never creates the ledger")


if __name__ == "__main__":
    unittest.main()
