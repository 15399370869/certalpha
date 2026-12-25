import sys
import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from certalpha.research_feedback import ResearchFeedback, render_feedback
from certalpha.experiment_protocol import update_best, make_rollback_config, needs_rollback, record_note
from certalpha.incremental_evaluation import evaluate_increment
from certalpha.llm_evolve import LLMEvolutionSearch


def run_record(score=0.2, **changes):
    rec = {"runId": "r1", "kind": "prescreen", "status": "success",
           "factor": {"expression": "rank(close)", "universe": "hs300", "data_source": "static"},
           "dateRange": {"start": "2020-01-01", "end": "2021-01-01"},
           "result": {"metrics": {"icir": score},
                      "fingerprints": {"protocol": "p1", "code": "c1", "data": "d1"}}}
    rec.update(changes)
    return rec


class FeedbackTests(unittest.TestCase):
    def test_holdout_and_unknown_are_excluded_even_from_reasons(self):
        for partition in ("holdout", "confirm", "unknown"):
            fb = ResearchFeedback("x", reason="SECRET", partition=partition)
            self.assertNotIn("SECRET", render_feedback([fb]))
            with self.assertRaises(ValueError):
                fb.prompt_record()

    def test_incomplete_exploration_scope_is_quarantined(self):
        record = ResearchFeedback("x", partition="exploration", reason="SECRET", metrics={"icir": 1})
        self.assertEqual(render_feedback([record]), "[]")

    def test_metrics_allowlist_and_nonfinite(self):
        fb = ResearchFeedback("x", partition="exploration",
                              metrics={"icir": 0.1, "rankic": float("nan"), "holdout_ic": 99},
                              scope=dict(data_start="2020-01-01", data_end="2021-01-01", metric_start="2020-01-01", metric_end="2021-01-01",
                                         universe="test", protocol_name="test", protocol_version="1", protocol_hash="p",
                                         code_version="c", data_version="d", phase="exploration", holdout_touched=False,
                                         feedback_allowed=True, label_available="2021-01-01", data_source="fixture", exploration_cutoff="2021-01-01"))
        record = fb.prompt_record()
        self.assertEqual(record["observed_metrics"], {"icir": 0.1})


class ProtocolTests(unittest.TestCase):
    def test_cross_scope_never_competes(self):
        state = {}
        self.assertTrue(update_best(run_record(0.9), state))
        first = state["active_protocol"]
        rec = run_record(0.1)
        rec["result"]["fingerprints"]["data"] = "d2"
        self.assertTrue(update_best(rec, state))
        self.assertEqual(len(state["best_by_protocol"]), 2)
        self.assertEqual(make_rollback_config(state, first)["icir"], 0.9)
        self.assertFalse(needs_rollback(rec, state))

    def test_missing_scope_and_legacy_cannot_rollback(self):
        state = {"best": {"factor": {}, "metrics": {"icir": 1}}}
        self.assertIsNone(make_rollback_config(state))
        rec = run_record(); del rec["result"]["fingerprints"]["data"]
        self.assertFalse(update_best(rec, state))
        self.assertIsNone(make_rollback_config(state))

    def test_confirmation_is_not_exploration_best(self):
        state = {}; update_best(run_record(), state)
        rec = run_record(10, kind="confirm")
        rec["result"]["metrics"].update(holdout_passed=True, pool_admitted=True)
        self.assertFalse(update_best(rec, state))
        self.assertIsNone(make_rollback_config(state))
        self.assertIn("r1", state["certified_records"])

    def test_nan_and_failed_not_best(self):
        for rec in (run_record(float("nan")), run_record(1, status="failed")):
            self.assertFalse(update_best(rec, {}))

    def test_last_advances(self):
        state = {"last": {"expression": "old"}}
        record_note("x", {"expression": "new"}, {}, {}, state)
        self.assertEqual(state["last"]["expression"], "new")


class RepairTests(unittest.TestCase):
    def test_retry_contains_error_and_audit_chain(self):
        class Client:
            def __init__(self): self.prompts = []
            def chat(self, system, user):
                self.prompts.append(user)
                return "Final Alpha: " + ("bad_operator(close)" if len(self.prompts) == 1 else "rank(close)")
        dates = pd.bdate_range("2020-01-01", periods=50)
        panel = pd.DataFrame({"a": np.arange(50)}, index=dates)
        client = Client()
        with tempfile.TemporaryDirectory() as tmp:
            obj = LLMEvolutionSearch(client, panel, panel, dates[25], dates[40],
                [{"expression": "rank(close)"}, {"expression": "rank(volume)"}],
                pop=3, n_gen=1, workdir=tmp)
            # A deterministic parent pair, real parse/AST validation, stub metrics.
            class RNG:
                def __init__(self): self.n = 0
                def integers(self, n): self.n += 1; return (self.n - 1) % 2
            obj.rng = RNG()
            self.assertEqual(obj.panel.index.max(), dates[40])
            with patch.object(obj, "_icir", return_value=.1), \
                 patch("certalpha.trial_ledger.increment", side_effect=range(1, 20)), \
                 patch("certalpha.trial_ledger.append_observation"):
                obj.run()
            self.assertEqual(len(client.prompts), 2)
            self.assertIn("bad_operator(close)", client.prompts[1])
            self.assertIn("validation", client.prompts[1])
            records = [json.loads(l) for l in Path(tmp, "attempts.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(records[1]["parent_trial_id"], records[0]["trial_id"])
            self.assertEqual(records[0]["failure_type"], "ast_contract")
            self.assertEqual(records[0]["error_location"]["operator"], "bad_operator")

    def test_undefined_metric_is_failure(self):
        class Client:
            def chat(self, *args): return "Final Alpha: rank(close)"
        dates = pd.date_range("2020-01-01", periods=3)
        frame = pd.DataFrame({"x": [1, 2, 3]}, index=dates)
        with tempfile.TemporaryDirectory() as tmp:
            obj = LLMEvolutionSearch(Client(), frame, frame, dates[1], dates[2], [], workdir=tmp)
            with patch.object(obj, "_icir", return_value=float("nan")):
                result = obj._evolve_one("close", "volume", 0)
            self.assertFalse(result.valid)
            self.assertEqual(result.failure_stage, "sample")


class IncrementTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3)
        dates = pd.bdate_range("2020-01-01", periods=75)
        self.frame = pd.DataFrame({"date": np.repeat(dates, 10), "instrument": list(range(10)) * 75})
        self.frame["label_end"] = self.frame.date + pd.Timedelta(days=1)
        self.frame["base"] = rng.normal(size=750)
        self.frame["candidate"] = rng.normal(size=750)
        self.frame["target"] = self.frame.candidate + rng.normal(scale=.1, size=750)
        self.protocol = dict(train_start=str(dates[0]), train_end=str(dates[39]),
            valid_start=str(dates[40]), valid_end=str(dates[74] + pd.Timedelta(days=2)),
            holdout_start="2021-01-01", universe="synthetic10", data_version="test1",
            code_version="test1", label="synthetic_nextday", cost_assumptions="not_evaluated", ridge_alpha=1)

    def test_known_increment_and_same_rows(self):
        out = evaluate_increment(self.frame, ["base"], "candidate", self.protocol)
        self.assertGreater(out["delta_metrics"]["rankic"], .7)
        self.assertEqual(out["status"], "exploration_only")
        self.assertEqual(out["n_valid"], 350)

    def test_holdout_label_rejected(self):
        self.frame.loc[0, "label_end"] = pd.Timestamp("2021-01-02")
        with self.assertRaisesRegex(ValueError, "holdout"):
            evaluate_increment(self.frame, ["base"], "candidate", self.protocol)

    def test_training_label_purged(self):
        first = evaluate_increment(self.frame, ["base"], "candidate", self.protocol)
        self.frame.loc[:9, "label_end"] = pd.Timestamp(self.protocol["valid_start"])
        second = evaluate_increment(self.frame, ["base"], "candidate", self.protocol)
        self.assertEqual(first["n_train"] - second["n_train"], 10)

    def test_target_cannot_be_feature_and_duplicates_rejected(self):
        with self.assertRaises(ValueError):
            evaluate_increment(self.frame, ["target"], "candidate", self.protocol)
        with self.assertRaises(ValueError):
            evaluate_increment(pd.concat([self.frame, self.frame.iloc[:1]]), ["base"], "candidate", self.protocol)

    def test_validation_labels_do_not_change_fit(self):
        # Both feature predictions are independent of validation labels: flipping
        # those labels must flip IC exactly without altering model selection.
        first = evaluate_increment(self.frame, ["base"], "candidate", self.protocol)
        self.frame.loc[self.frame.date >= self.protocol["valid_start"], "target"] *= -1
        second = evaluate_increment(self.frame, ["base"], "candidate", self.protocol)
        for arm in ("baseline", "augmented"):
            self.assertAlmostEqual(first["metrics"][arm]["ic"], -second["metrics"][arm]["ic"])


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    print(json.dumps({"passed": result.testsRun - len(result.failures) - len(result.errors),
                      "total": result.testsRun, "status": "pass" if result.wasSuccessful() else "fail"}))
    raise SystemExit(0 if result.wasSuccessful() else 1)
