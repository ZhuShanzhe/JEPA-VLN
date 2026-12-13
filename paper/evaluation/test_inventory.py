"""Synthetic offline checks. No simulator, dataset or network access needed."""
import json
from pathlib import Path
import tempfile
import unittest

from accept_replay import verify_responses
from inventory import directory, publish, score, sha, verify_files
from prepare import materialize, selected


def entry(status="ready"):
    return dict(ordinal=1, episode_id="demo", quota=2, native=dict(status="skip_accepted"),
                system=dict(status=status))


def episode():
    return dict(episode_id="demo", target_mode="many", required_target_count=2, max_steps_budget=300,
                action_protocol="goat", timed_out=False, failure_reason="incomplete_finish",
                paper=dict(status="ok", steps=[dict(step=0, action=6), dict(step=1, action=0)]),
                steps_taken=2, finished_by_agent=True,
                report_events=[dict(step=0, near_targets=[7], new_targets=[7], within_quota_targets=[],
                                    over_quota_targets=[])], found_count=1, approached_target_ids=[7],
                true_positive_count=1, false_positive_count=0, repeat_report_count=0, success=False)


class InventoryChecks(unittest.TestCase):
    def test_complete_failure_counts(self):
        self.assertFalse(score(episode(), entry())["success"])

    def test_one_report_can_gain_two(self):
        ep = episode()
        ep["report_events"][0].update(near_targets=[7, 8], new_targets=[7, 8])
        ep.update(found_count=2, approached_target_ids=[7, 8], true_positive_count=2,
                  success=True, failure_reason=None)
        self.assertTrue(score(ep, entry())["success"])

    def test_repetition_is_already_inside_errors(self):
        ep = episode()
        ep["paper"]["steps"] = [dict(step=i, action=a) for i, a in enumerate([6, 6, 0])]
        ep["report_events"].append(dict(step=1, near_targets=[7], new_targets=[],
                                             within_quota_targets=[], over_quota_targets=[7]))
        ep.update(steps_taken=3, false_positive_count=1, repeat_report_count=1)
        self.assertEqual(score(ep, entry())["false_positive_count"], 1)
        ep["false_positive_count"] = 2
        with self.assertRaises(ValueError):
            score(ep, entry())

    def test_quarantine_engineering_and_partial(self):
        for overrides in (dict(timed_out=True), dict(failure_reason="service_down"),
                          dict(steps_taken=90), dict(episode_id="other"), dict(report_events=[]),
                          dict(true_positive_count=2), dict(max_steps_budget=299)):
            with self.assertRaises(ValueError):
                score(dict(episode(), **overrides), entry())
        ep = episode()
        ep["paper"]["steps"][-1]["action"] = 1
        ep["finished_by_agent"] = False
        with self.assertRaises(ValueError):
            score(ep, entry())

    def test_skip_complete_and_hold_partial(self):
        for state in ("skip_development", "skip_verified", "await_native", "hold_review", "hold_existing"):
            self.assertEqual(selected([entry(state)]), [])
            with self.assertRaises(ValueError):
                selected([entry(state)], 1)

    def test_reject_unknown_id_or_missing_baseline(self):
        for n in (0, -1, 2):
            with self.assertRaises(ValueError):
                selected([entry()], n)
        item = entry()
        item["native"]["status"] = "missing"
        with self.assertRaises(ValueError):
            selected([item], 1)

    def test_refuse_overwrite(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d).resolve()
            f = root / "one"
            publish(f, b"record")
            publish(f, b"record")
            with self.assertRaises(ValueError):
                publish(f, b"different")
            self.assertEqual(f.read_bytes(), b"record")

    def test_isolated_reservation(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d).resolve()
            raw = {"sub/first.py": b"pass\n"}
            built = raw, b"placeholder", {"sha256": {k: sha(v) for k, v in raw.items()}}
            stage = materialize(root, entry(), built)
            self.assertEqual(stage, directory(root, 1))
            self.assertTrue((stage / "release_live.json").is_file())
            with self.assertRaises(FileExistsError):
                materialize(root, entry(), built)
            with self.assertRaises(ValueError):
                materialize(root, entry("skip_development"), built)
            (stage / "sub/first.py").write_bytes(b"changed")
            with self.assertRaises(ValueError):
                verify_files(stage, built[2]["sha256"])

    def test_missing_evidence_or_wrong_router(self):
        with tempfile.TemporaryDirectory() as d:
            trial = Path(d).resolve()
            with self.assertRaises(ValueError):
                verify_responses(trial)
            for group in ("astra_upper_private", "astra_caption_private"):
                parent = trial / group / "call"
                parent.mkdir(parents=True)
                req = dict(request_id="one", provider="apiyi", model="gpt-6.2-sol", payload_sha256=sha(b"Q"))
                ack = dict(req, response_sha256=sha(b"R"), replayed=False, status=200)
                publish(parent / "request.json", json.dumps(req).encode())
                publish(parent / "request.body", b"Q")
                publish(parent / "response.body", b"R")
                publish(parent / "accepted.json", json.dumps(ack).encode())
            self.assertEqual(verify_responses(trial)["responses"], 2)
            (parent / "accepted.json").write_text(json.dumps(dict(ack, replayed=True)))
            with self.assertRaises(ValueError):
                verify_responses(trial)


if __name__ == "__main__":
    unittest.main()
