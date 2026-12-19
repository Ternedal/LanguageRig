"""Quality history: append-only, hash-chained ledger of gate verdicts (X-V02, ModelRig #2541)."""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from languagerig.cli import main
from languagerig.core import LanguageRigError
from languagerig.evaluate import evaluate
import languagerig.gate as gate_module
import languagerig.history as history_module
from languagerig.history import GENESIS, _lock, _unlock, default_ledger, record, show

from test_eval_gate import CASES, MANIFEST, correct_answer, ollama


def chain(entries: list[dict]) -> bytes:
    """Serialise entries as a ledger with a valid seq/prev chain, whatever their content."""
    out, prev = b"", GENESIS
    for number, entry in enumerate(entries, start=1):
        entry = dict(entry)
        entry.setdefault("seq", number)
        entry["prev_sha256"] = prev
        line = json.dumps(entry, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode() + b"\n"
        out += line
        prev = hashlib.sha256(line).hexdigest()
    return out


def cli(*argv) -> tuple[int, dict | None, str]:
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = main(list(argv))
    text = out.getvalue()
    return code, (json.loads(text) if text.strip() else None), err.getvalue()


def show_raw(raw: bytes) -> int:
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "h.jsonl"
        path.write_bytes(raw)
        return show(path)["entries"]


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

    def test_manifest_digest_is_that_of_the_bytes_the_verdict_was_computed_from(self):
        evals = self.dir / "evals"
        shutil.copytree(MANIFEST.parent, evals)
        manifest = evals / MANIFEST.name
        original = manifest.read_bytes()
        real_gate = history_module.gate

        def gate_then_change_manifest(m, c):
            verdict = real_gate(m, c)
            manifest.write_bytes(original.replace(b'"name"', b'"name" ', 1))  # other bytes, same meaning
            return verdict
        with mock.patch.object(history_module, "gate", gate_then_change_manifest):
            entry = record(manifest, self.pass_cmp, self.ledger)["entry"]
        self.assertNotEqual(hashlib.sha256(manifest.read_bytes()).hexdigest(), entry["manifest_sha256"])
        self.assertEqual(entry["manifest_sha256"], hashlib.sha256(original).hexdigest())

    def test_gate_binds_both_digests_to_the_bytes_it_judged(self):
        evals = self.dir / "evals"
        shutil.copytree(MANIFEST.parent, evals)
        manifest = evals / MANIFEST.name
        comparison = self.copy(self.pass_cmp, "cmp.json")
        m0, c0 = manifest.read_bytes(), comparison.read_bytes()
        real_judge = gate_module.judge

        def judge_while_files_change(*args):
            manifest.write_bytes(m0 + b"\n")
            comparison.write_bytes(c0 + b" ")
            return real_judge(*args)
        with mock.patch.object(gate_module, "judge", judge_while_files_change):
            verdict = gate_module.gate(manifest, comparison)
        self.assertEqual(verdict["manifest_sha256"], hashlib.sha256(m0).hexdigest())
        self.assertEqual(verdict["comparison_sha256"], hashlib.sha256(c0).hexdigest())

    def test_an_entry_that_breaks_the_schema_is_refused_and_nothing_is_appended(self):
        record(MANIFEST, self.pass_cmp, self.ledger)
        good = json.loads(self.ledger.read_bytes().splitlines()[0])
        nc = dict(good, verdict="NOT_COMPARABLE", baseline=None, candidate=None, model_digests=None,
                  candidate_pass_rate=None, passed=None, total_checks=None, per_category=None,
                  regressed_case_ids=[], improved_case_ids=[], reasons=["not comparable"])
        self.assertEqual(show_raw(chain([dict(nc, seq=1)])), 1, "a well-formed NOT_COMPARABLE entry is valid")
        bad = {
            "model_digests is a list": dict(good, model_digests=["aaa", "bbb"]),
            "seq is 1.0": dict(good, seq=1.0),
            "seq is true": dict(good, seq=True),
            "extra field": dict(good, note="x"),
            "missing field": {k: v for k, v in good.items() if k != "per_category"},
            "pass rate above 1": dict(good, candidate_pass_rate=2),
            "passed names other models": dict(good, passed={"x": 1, "y": 1}),
            "reasons not texts": dict(good, reasons=[1]),
            "calibrated is text": dict(good, calibrated="no"),
            "NOT_COMPARABLE with a candidate": dict(nc, candidate="cand:1"),
            "NOT_COMPARABLE with cases": dict(nc, regressed_case_ids=["a"]),
        }
        for name, entry in bad.items():
            with self.subTest(name):
                entry = {k: v for k, v in entry.items() if k not in ("prev_sha256",)}
                raw = chain([entry])
                self.ledger.write_bytes(raw)
                with self.assertRaises(LanguageRigError):
                    show(self.ledger)
                with self.assertRaises(LanguageRigError):
                    record(MANIFEST, self.fail_cmp, self.ledger)
                self.assertEqual(self.ledger.read_bytes(), raw)
                code, _, _ = cli("history", "show", "--ledger", str(self.ledger))
                self.assertEqual(code, 2)
        line = chain([good]).rstrip(b"\n")
        for name, raw in {"duplicate key": line[:-1] + b',"seq":1}\n',
                          "NaN": line.replace(b'"candidate_pass_rate":1.0', b'"candidate_pass_rate":NaN') + b"\n"}.items():
            with self.subTest(name):
                if name == "NaN":
                    self.assertIn(b"NaN", raw)
                self.ledger.write_bytes(raw)
                with self.assertRaises(LanguageRigError):
                    show(self.ledger)

    def test_an_entry_whose_numbers_disagree_is_refused(self):
        """N5: counts, rate, reasons and case lists must agree with each other, as gate() produces them."""
        record(MANIFEST, self.fail_cmp, self.ledger)
        fail = json.loads(self.ledger.read_bytes().splitlines()[0])
        names = (fail["baseline"], fail["candidate"])
        cat = next(iter(fail["per_category"]))

        def bump(entry, path, delta):
            entry = json.loads(json.dumps(entry))
            node = entry
            for key in path[:-1]:
                node = node[key]
            node[path[-1]] += delta
            return entry
        def over_total(entry, side):
            """One category passes more than it has, another one less; the sums stay right."""
            entry = json.loads(json.dumps(entry))
            cats = entry["per_category"]
            full = next(k for k, v in cats.items() if v[side] == v["total"])
            spare = next(k for k, v in cats.items() if k != full and v[side] > 0)
            cats[full][side] += 1
            cats[spare][side] -= 1
            return entry
        bad = {
            "category totals exceed total_checks": bump(fail, ["per_category", cat, "total"], 1),
            "category passes exceed its total": over_total(fail, "candidate"),
            "baseline category passes exceed its total": over_total(fail, "baseline"),
            "per_category disagrees with baseline passed": bump(fail, ["passed", names[0]], -1),
            "per_category disagrees with passed": dict(
                bump(fail, ["passed", names[1]], -1),
                candidate_pass_rate=round((fail["passed"][names[1]] - 1) / fail["total_checks"], 4)),
            "pass rate not passed / total": dict(fail, candidate_pass_rate=round(fail["candidate_pass_rate"] - 0.01, 4)),
            "FAIL without reasons": dict(fail, reasons=[]),
            "PASS with reasons": dict(fail, verdict="PASS"),
            "repeated regressed case": dict(fail, regressed_case_ids=fail["regressed_case_ids"] * 2),
            "repeated improved case": dict(fail, improved_case_ids=["x", "x"]),
            "empty reason": dict(fail, reasons=[""]),
            "blank reason": dict(fail, reasons=[" "]),
        }
        nc = dict(fail, verdict="NOT_COMPARABLE", baseline=None, candidate=None, model_digests=None,
                  candidate_pass_rate=None, passed=None, total_checks=None, per_category=None,
                  regressed_case_ids=[], improved_case_ids=[], reasons=[])
        bad["NOT_COMPARABLE without a reason"] = nc
        self.assertEqual(show(self.ledger)["entries"], 1, "the real FAIL entry itself is consistent")
        for name, entry in bad.items():
            with self.subTest(name):
                raw = chain([{k: v for k, v in entry.items() if k != "prev_sha256"}])
                self.ledger.write_bytes(raw)
                with self.assertRaises(LanguageRigError) as ctx:
                    show(self.ledger)
                self.assertNotIn("fields differ", str(ctx.exception), "refused for its numbers, not its shape")
                with self.assertRaises(LanguageRigError):
                    record(MANIFEST, self.pass_cmp, self.ledger)
                self.assertEqual(self.ledger.read_bytes(), raw)

    def make_set(self, rename: dict) -> tuple[Path, Path]:
        """A pinned eval set like danish-core with some case ids renamed; returns (manifest, cases)."""
        evals = self.dir / "evals"
        evals.mkdir()
        rows = [json.loads(line) for line in CASES.read_text(encoding="utf-8").splitlines()]
        for row in rows:
            row["id"] = rename.get(row["id"], row["id"])
        cases = evals / "set.jsonl"
        cases.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
        manifest.update(cases_file=cases.name, cases_sha256=hashlib.sha256(cases.read_bytes()).hexdigest())
        path = evals / "set.manifest.json"
        path.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
        return path, cases

    def test_blank_and_empty_case_ids_accepted_by_the_gate_are_recorded(self):
        """P2.1 (review of #15): the history is never stricter about case ids than judge()."""
        for case_id in (" ", ""):
            with self.subTest(repr(case_id)):
                self.dir = Path(tempfile.mkdtemp(prefix="ids-", dir=self.tmp))
                ledger = self.dir / "h.jsonl"
                manifest, cases = self.make_set({self.lost_id: case_id})
                data = json.loads(self.fail_cmp.read_text(encoding="utf-8"))
                data["cases_sha256"] = hashlib.sha256(cases.read_bytes()).hexdigest()
                for row in data["results"]:
                    if row["id"] == self.lost_id:
                        row["id"] = case_id
                comparison = self.copy(self.fail_cmp, "cmp.json", lambda d: d.update(data))
                verdict = gate_module.gate(manifest, comparison)
                self.assertEqual(verdict["verdict"], "FAIL")
                self.assertEqual([r["id"] for r in verdict["regressed_cases"]], [case_id])
                entry = record(manifest, comparison, ledger)["entry"]
                self.assertEqual(entry["regressed_case_ids"], [case_id])
                self.assertEqual(show(ledger)["rows"][0]["regressions"], 1)

    def test_a_blank_case_id_goes_through_evaluate_and_the_gate_into_the_history(self):
        manifest, cases = self.make_set({self.lost_id: " "})
        rows = [json.loads(line) for line in cases.read_text(encoding="utf-8").splitlines()]
        good = {c["prompt"]: correct_answer(c) for c in rows if c["checks"]}
        worse = dict(good)
        worse[next(c for c in rows if c["id"] == " ")["prompt"]] = "forkert svar"
        with ollama({"base:1": good, "cand:1": worse}) as url:
            evaluate(cases, self.dir / "run", url=url, baseline="base:1", candidate="cand:1")
        entry = record(manifest, self.dir / "run" / "comparison.json", self.ledger)["entry"]
        self.assertEqual((entry["verdict"], entry["regressed_case_ids"]), ("FAIL", [" "]))

    def test_extra_digests_in_the_comparison_are_not_part_of_the_verdict(self):
        """N10 (review of #15): the gate only judges two models, so only their digests are recorded."""
        extra = self.copy(self.fail_cmp, "extra.json",
                          lambda d: d["model_digests"].update({"extra": 123, "other:1": None}))
        verdict = gate_module.gate(MANIFEST, extra)
        self.assertEqual(verdict["verdict"], "FAIL")
        self.assertEqual(set(verdict["model_digests"]), {"base:1", "cand:1"})
        entry = record(MANIFEST, extra, self.ledger)["entry"]
        self.assertEqual(entry["model_digests"], {"base:1": "aaa", "cand:1": "bbb"})
        self.assertEqual(show(self.ledger)["rows"][0]["candidate_digest"], "bbb")
        # An entry that carries a third digest is not what the gate produces, and is refused.
        line = json.loads(self.ledger.read_bytes())
        line["model_digests"]["extra"] = "ccc"
        raw = chain([{k: v for k, v in line.items() if k != "prev_sha256"}])
        self.ledger.write_bytes(raw)
        with self.assertRaises(LanguageRigError):
            show(self.ledger)
        self.assertEqual(self.ledger.read_bytes(), raw)

    def test_a_judged_entry_follows_the_gates_rules_for_names_and_digests(self):
        """X-V02e (review N11 of #16): the gate calls these NOT_COMPARABLE, so a
        judged history entry carrying them is not something the gate wrote."""
        entry = record(MANIFEST, self.fail_cmp, self.ledger)["entry"]
        base, cand = entry["baseline"], entry["candidate"]

        def with_digests(digests):
            return dict(entry, model_digests=digests)

        def renamed(new_base):
            e = json.loads(json.dumps(entry))
            e["baseline"] = new_base
            e["model_digests"] = {new_base: e["model_digests"][base], cand: e["model_digests"][cand]}
            e["passed"] = {new_base: e["passed"][base], cand: e["passed"][cand]}
            return e

        digest_rule = "model_digests is not exactly a digest for each of the two models"
        bad = {
            "blank baseline digest": (with_digests({base: " ", cand: "bbb"}), digest_rule),
            "blank candidate digest": (with_digests({base: "aaa", cand: "\t"}), digest_rule),
            "same digest for both models": (with_digests({base: "aaa", cand: "aaa"}),
                                            "a judged entry has the same digest for both models"),
            "blank baseline name": (renamed("  "), "a judged entry lacks two different model names"),
        }
        for name, (bad_entry, reason) in bad.items():
            with self.subTest(name):
                raw = chain([{k: v for k, v in bad_entry.items() if k != "prev_sha256"}])
                self.ledger.write_bytes(raw)
                with self.assertRaises(LanguageRigError) as ctx:
                    show(self.ledger)
                self.assertIn(reason, str(ctx.exception))
                self.assertEqual(self.ledger.read_bytes(), raw)
        # The same inputs are NOT_COMPARABLE at the gate, which is why the history may refuse them.
        # Review N13 of #17: each with the gate's own reason, blank names included.
        for name, (mutate, reason) in {
            "same digest": (lambda d: d["model_digests"].update({"cand:1": d["model_digests"]["base:1"]}),
                            "baseline and candidate have the same digest: the same model twice"),
            "blank digest": (lambda d: d["model_digests"].update({"cand:1": "  "}),
                             "comparison lacks an Ollama digest for both models"),
            "blank baseline name": (lambda d: d.update(baseline="  "),
                                    "comparison does not name two different, non-empty models"),
            "blank candidate name": (lambda d: d.update(candidate="\t"),
                                     "comparison does not name two different, non-empty models"),
        }.items():
            with self.subTest(gate=name):
                cmp = self.copy(self.fail_cmp, f"{name.replace(' ', '_')}.json", mutate)
                verdict = gate_module.gate(MANIFEST, cmp)
                self.assertEqual((verdict["verdict"], verdict["reasons"]), ("NOT_COMPARABLE", [reason]))

    def test_removing_complete_entries_at_the_end_is_not_detected_by_the_chain(self):
        """Documented limitation: a prefix of a valid ledger is valid; only an external tip shows it."""
        record(MANIFEST, self.pass_cmp, self.ledger)
        record(MANIFEST, self.fail_cmp, self.ledger)
        tip = show(self.ledger)["tip_sha256"]
        lines = self.ledger.read_bytes().splitlines(True)
        self.ledger.write_bytes(lines[0])
        shorter = show(self.ledger)
        self.assertEqual(shorter["entries"], 1)
        self.assertNotEqual(shorter["tip_sha256"], tip, "only a tip kept elsewhere reveals the removal")
        self.ledger.write_bytes(b"")
        self.assertEqual(show(self.ledger)["entries"], 0)

    def test_a_schema_valid_change_of_the_last_entry_is_not_detected_by_the_chain(self):
        """Documented limitation: no later entry binds the last one; only an external tip shows it."""
        record(MANIFEST, self.pass_cmp, self.ledger)
        record(MANIFEST, self.fail_cmp, self.ledger)
        tip = show(self.ledger)["tip_sha256"]
        lines = self.ledger.read_bytes().splitlines(True)
        last = json.loads(lines[1])
        self.assertEqual(last["verdict"], "FAIL")
        last["verdict"], last["reasons"] = "PASS", []
        edited = json.dumps(last, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode() + b"\n"
        self.ledger.write_bytes(lines[0] + edited)
        history = show(self.ledger)
        self.assertEqual([r["verdict"] for r in history["rows"]], ["PASS", "PASS"], "the edit passes verification")
        self.assertNotEqual(history["tip_sha256"], tip, "only a tip kept elsewhere reveals it")
        # The same edit to an entry that is followed by another one is refused.
        first = json.loads(lines[0])
        first["verdict"] = "FAIL"
        first["reasons"] = ["x"]
        edited_first = json.dumps(first, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode() + b"\n"
        self.ledger.write_bytes(edited_first + lines[1])
        with self.assertRaises(LanguageRigError):
            show(self.ledger)

    def test_a_writer_in_another_process_is_refused_while_the_ledger_is_locked(self):
        record(MANIFEST, self.pass_cmp, self.ledger)
        before = self.ledger.read_bytes()
        with self.ledger.open("ab+") as holder:
            _lock(holder)
            try:
                child = subprocess.run(
                    [sys.executable, "-m", "languagerig", "history", "record", str(MANIFEST), str(self.fail_cmp),
                     "--ledger", str(self.ledger)], capture_output=True, text=True, timeout=60)
            finally:
                _unlock(holder)
        self.assertEqual(child.returncode, 2, child.stderr)
        self.assertIn("another process", child.stderr)
        self.assertEqual(self.ledger.read_bytes(), before)

    def test_an_empty_or_missing_ledger_is_an_empty_series(self):
        self.assertEqual(show(self.ledger)["entries"], 0)
        self.assertEqual(show(self.ledger)["tip_sha256"], GENESIS)
        self.assertFalse(self.ledger.exists(), "show never creates the ledger")


if __name__ == "__main__":
    unittest.main()
