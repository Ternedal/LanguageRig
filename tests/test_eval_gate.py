"""The versioned Danish eval set and its regression gate (G09, ModelRig #2541)."""
from __future__ import annotations

import contextlib
import io
import json
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from languagerig.cli import main
from languagerig.core import LanguageRigError, file_digest
from languagerig.evaluate import check_response, evaluate, normalize_answer
from languagerig.gate import judge, load_manifest, verify_cases

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "evals" / "danish-core-v1.manifest.json"
CASES = ROOT / "evals" / "danish-core-v1.jsonl"


def correct_answer(case: dict) -> str:
    check = case["checks"][0]
    if check["kind"] == "json_keys":
        return json.dumps({k: "x" for k in check["value"]})
    return check["value"][0] if check["kind"] == "one_of" else check["value"]


@contextlib.contextmanager
def ollama(answers: dict[str, dict[str, str]]):
    """A loopback Ollama stand-in answering by model and exact prompt."""
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send(self, value):
            data = json.dumps(value).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            self.send({"models": [{"name": "base:1", "digest": "aaa"}, {"name": "cand:1", "digest": "bbb"}]})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            prompt = body["messages"][-1]["content"]
            self.send({"done": True, "message": {"content": answers[body["model"]].get(prompt, "ved ikke noget")}})

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=lambda: server.serve_forever(poll_interval=0.01), daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


class EvalSetTests(unittest.TestCase):
    def setUp(self):
        self.cases = [json.loads(line) for line in CASES.read_text(encoding="utf-8").splitlines()]
        self.manifest = load_manifest(MANIFEST)
        self.tmp = Path(tempfile.mkdtemp(prefix="languagerig-gate-"))

    def run_comparison(self, base: dict, cand: dict, name="cmp") -> dict:
        with ollama({"base:1": base, "cand:1": cand}) as url:
            return evaluate(CASES, self.tmp / name, url=url, baseline="base:1", candidate="cand:1")

    def all_correct(self) -> dict:
        return {c["prompt"]: correct_answer(c) for c in self.cases if c["checks"]}

    def test_manifest_pins_the_shipped_case_bytes(self):
        self.assertEqual(verify_cases(self.manifest, MANIFEST), CASES.resolve())
        self.assertEqual(file_digest(CASES), self.manifest["cases_sha256"])
        self.assertEqual(self.manifest["case_count"], len(self.cases))
        counts = {}
        for case in self.cases:
            counts[case["category"]] = counts.get(case["category"], 0) + 1
        self.assertEqual(self.manifest["categories"], counts)
        self.assertFalse(self.manifest["thresholds"]["calibrated"], "no baseline has been measured on the rig")

    def test_every_case_is_valid_and_has_one_deterministic_answer(self):
        ids = [c["id"] for c in self.cases]
        self.assertEqual(len(ids), len(set(ids)))
        for case in self.cases:
            if case["category"] == "review":
                self.assertEqual(case["checks"], [], case["id"])
                continue
            self.assertEqual(len(case["checks"]), 1, case["id"])
            self.assertTrue(check_response(correct_answer(case), case["checks"])[0]["passed"], case["id"])
            self.assertFalse(check_response("forkert svar", case["checks"])[0]["passed"], case["id"])

    def test_one_of_tolerates_case_spacing_and_one_final_stop_only(self):
        check = [{"kind": "one_of", "value": ["København"]}]
        for ok in ("København", " københavn ", "KØBENHAVN.", "København!"):
            self.assertTrue(check_response(ok, check)[0]["passed"], ok)
        for bad in ("Det er København", "København..", "Kbh", ""):
            self.assertFalse(check_response(bad, check)[0]["passed"], bad)
        self.assertEqual(normalize_answer("  Ved   ikke. "), "ved ikke")

    def test_identical_models_pass_and_a_lost_check_fails_with_the_case_named(self):
        good = self.all_correct()
        cmp_same = self.run_comparison(good, good, "same")
        verdict = judge(cmp_same, self.manifest)
        self.assertEqual(verdict["verdict"], "PASS", verdict["reasons"])
        self.assertEqual(verdict["passed"]["cand:1"], verdict["total_checks"])
        self.assertFalse(verdict["calibrated"])
        self.assertIn("human review", verdict["quality_claim"])

        worse = dict(good)
        worse[next(c["prompt"] for c in self.cases if c["id"] == "tal-70")] = "syvti"
        verdict = judge(self.run_comparison(good, worse, "worse"), self.manifest)
        self.assertEqual(verdict["verdict"], "FAIL")
        self.assertEqual([r["id"] for r in verdict["regressed_cases"]], ["tal-70"])
        self.assertTrue(any("numerals" in r for r in verdict["reasons"]))

    def test_improvement_is_reported_not_a_failure(self):
        good = self.all_correct()
        base = dict(good)
        base[next(c["prompt"] for c in self.cases if c["id"] == "flertal-gås")] = "gåser"
        verdict = judge(self.run_comparison(base, good, "better"), self.manifest)
        self.assertEqual(verdict["verdict"], "PASS")
        self.assertEqual([r["id"] for r in verdict["improved_cases"]], ["flertal-gås"])

    def test_other_bytes_partial_runs_and_malformed_results_are_not_comparable(self):
        good = self.all_correct()
        comparison = self.run_comparison(good, good, "base")
        for mutate, needle in (
            (lambda c: c.update(cases_sha256="0" * 64), "other case bytes"),
            (lambda c: c.update(status="failed"), "status"),
            (lambda c: c.update(candidate=c["baseline"]), "two different"),
            (lambda c: c["results"][0]["models"].pop(c["candidate"]), "lacks comparable"),
            (lambda c: c["results"][0]["models"][c["candidate"]]["checks"][0].update(passed="yes"), "lacks comparable"),
            (lambda c: c.update(results=[]), "no results"),
        ):
            mutated = json.loads(json.dumps(comparison))
            mutate(mutated)
            verdict = judge(mutated, self.manifest)
            self.assertEqual(verdict["verdict"], "NOT_COMPARABLE", needle)
            self.assertIn(needle, verdict["reasons"][0])

    def test_floor_and_tolerance_come_from_the_manifest(self):
        good = self.all_correct()
        worse = dict(good)
        worse[next(c["prompt"] for c in self.cases if c["id"] == "datid-gå")] = "gå"
        comparison = self.run_comparison(good, worse, "tol")
        total_only = json.loads(json.dumps(self.manifest))
        total_only["thresholds"].update(max_total_regressions=0, max_category_regressions=5)
        verdict = judge(comparison, total_only)
        self.assertEqual(verdict["verdict"], "FAIL")
        self.assertTrue(any("limit 0" in r and "category" not in r for r in verdict["reasons"]))
        lenient = json.loads(json.dumps(self.manifest))
        lenient["thresholds"].update(max_total_regressions=1, max_category_regressions=1)
        self.assertEqual(judge(comparison, lenient)["verdict"], "PASS")
        lenient["thresholds"]["min_candidate_pass_rate"] = 1.0
        self.assertEqual(judge(comparison, lenient)["verdict"], "FAIL")

    def test_a_changed_case_file_or_bad_manifest_is_refused(self):
        copy = self.tmp / "set"
        copy.mkdir()
        (copy / "danish-core-v1.jsonl").write_bytes(CASES.read_bytes().replace(b"\n", b"\r\n"))
        (copy / "m.json").write_text(MANIFEST.read_text(encoding="utf-8"), encoding="utf-8")
        with self.assertRaises(LanguageRigError):
            verify_cases(load_manifest(copy / "m.json"), copy / "m.json")
        bad = json.loads(MANIFEST.read_text(encoding="utf-8"))
        for key, value in (("max_total_regressions", -1), ("max_category_regressions", True),
                           ("min_candidate_pass_rate", 2), ("calibrated", "no")):
            broken = json.loads(json.dumps(bad))
            broken["thresholds"][key] = value
            (copy / "b.json").write_text(json.dumps(broken), encoding="utf-8")
            with self.assertRaises(LanguageRigError, msg=key):
                load_manifest(copy / "b.json")

    def test_cli_exit_codes(self):
        good = self.all_correct()
        self.run_comparison(good, good, "cli")
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(main(["gate", str(MANIFEST), str(self.tmp / "cli" / "comparison.json")]), 0)
        self.assertEqual(json.loads(out.getvalue())["verdict"], "PASS")
        broken = self.tmp / "broken.json"
        broken.write_text(json.dumps({"format": "languagerig-comparison/v1", "status": "running"}), encoding="utf-8")
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(main(["gate", str(MANIFEST), str(broken)]), 1)
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(main(["gate", str(MANIFEST), str(self.tmp / "missing.json")]), 2)


if __name__ == "__main__":
    unittest.main()
