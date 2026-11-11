"""Tests for the freeze and one-time evaluation gates.

Everything runs in a temporary directory with synthetic files; the real
project is never frozen and no Test label is read.

Run from the project root:
    python experiments/final_evaluation/test_freeze.py
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from experiments.final_evaluation.freeze import (
    CONFIG_PATH, FROZEN_STATUS, RECORD_PATH, amend, build_record, file_sha256, freeze, read_record,
    verify_record, write_record,
)
from experiments.final_evaluation.run_final_evaluation import check_attempts

SPLITS = {"train": "a", "validation": "b", "inputs": "c", "labels": "d"}


class FakeProject:
    def __enter__(self):
        self.root = Path(tempfile.mkdtemp())
        (self.root / "src").mkdir()
        (self.root / "src" / "model.py").write_text("x = 1\n")
        (self.root / CONFIG_PATH).parent.mkdir(parents=True)
        (self.root / RECORD_PATH).parent.mkdir(parents=True, exist_ok=True)
        write_record(self.root / CONFIG_PATH, {"context_length_hours": 72,
                                             "status": "development_protocol_not_final_test",
                                             "final_evaluation_approval": None})
        run = self.root / "results" / "development" / "run1"
        (run / "checkpoints").mkdir(parents=True)
        checkpoint = run / "checkpoints" / "model.joblib"
        checkpoint.write_bytes(b"model")
        self.checkpoint = checkpoint
        write_record(run / "manifest.json", {"status": "completed", "checkpoint": {
            "path": "results/development/run1/checkpoints/model.joblib",
            "sha256": file_sha256(checkpoint), "reload_verified": True}})
        return self

    def __exit__(self, *exc):
        shutil.rmtree(self.root, ignore_errors=True)


class FreezeTests(unittest.TestCase):
    def test_freeze_sets_status_and_token(self):
        with FakeProject() as p:
            record = freeze(p.root, "run1", "Group 21", SPLITS)
            config = read_record(p.root / CONFIG_PATH)
            self.assertEqual(config["status"], FROZEN_STATUS)
            self.assertEqual(config["final_evaluation_approval"], record["approval_token"])
            self.assertEqual(verify_record(p.root, record, SPLITS), [])

    def test_freeze_is_one_way(self):
        with FakeProject() as p:
            freeze(p.root, "run1", "Group 21", SPLITS)
            with self.assertRaises(FileExistsError):
                freeze(p.root, "run1", "Group 21", SPLITS)

    def test_freeze_requires_signature_and_verified_checkpoint(self):
        with FakeProject() as p:
            with self.assertRaises(ValueError):
                build_record(p.root, "run1", "  ", SPLITS)
            p.checkpoint.write_bytes(b"tampered")
            with self.assertRaisesRegex(ValueError, "hash"):
                build_record(p.root, "run1", "Group 21", SPLITS)

    def test_any_change_after_freeze_is_detected(self):
        changes = {
            "source": lambda p: (p.root / "src" / "model.py").write_text("x = 2\n"),
            "new source": lambda p: (p.root / "src" / "extra.py").write_text("y = 1\n"),
            "configuration": lambda p: write_record(p.root / CONFIG_PATH, {
                **read_record(p.root / CONFIG_PATH), "context_length_hours": 48}),
            "checkpoint": lambda p: p.checkpoint.write_bytes(b"retrained"),
        }
        for expected, change in changes.items():
            with self.subTest(expected), FakeProject() as p:
                record = freeze(p.root, "run1", "Group 21", SPLITS)
                change(p)
                problems = verify_record(p.root, record, SPLITS)
                self.assertTrue(any(expected.split()[-1] in x for x in problems), problems)
        with FakeProject() as p:
            record = freeze(p.root, "run1", "Group 21", SPLITS)
            self.assertIn("split files changed after freezing",
                          verify_record(p.root, record, {**SPLITS, "train": "z"}))

    def test_multiple_joblib_artifacts_and_tamper_rejection(self):
        with FakeProject() as p:
            second = p.root / "results" / "development" / "run2"
            (second / "checkpoints").mkdir(parents=True)
            checkpoint = second / "checkpoints" / "model.joblib"
            checkpoint.write_bytes(b"second-model")
            write_record(second / "manifest.json", {"status": "completed", "model": "lstm_mse", "checkpoint": {
                "path": "results/development/run2/checkpoints/model.joblib", "sha256": file_sha256(checkpoint), "reload_verified": True}})
            record = build_record(p.root, ["run1", "run2"], "Group 21", SPLITS)
            self.assertEqual([m["run_id"] for m in record["models"]], ["run1", "run2"])
            checkpoint.write_bytes(b"tampered")
            self.assertTrue(any("checkpoint changed" in problem for problem in verify_record(p.root, record, SPLITS)))

    def test_amend_archives_old_record_and_issues_new_token(self):
        with FakeProject() as p:
            first = freeze(p.root, "run1", "Group 21", SPLITS)
            first["attempts"].append({"status": "completed"})
            write_record(p.root / RECORD_PATH, first)
            with self.assertRaises(ValueError):
                amend(p.root, "run1", "Group 21", " ", SPLITS)
            record = amend(p.root, "run1", "Group 21", "model code corrected", SPLITS)
            self.assertNotEqual(record["approval_token"], first["approval_token"])
            self.assertEqual(record["attempts"], [])
            self.assertEqual(record["supersedes"]["attempts"], [{"status": "completed"}])
            self.assertEqual(read_record(p.root / record["supersedes"]["archived_record"]), first)
            self.assertEqual(verify_record(p.root, record, SPLITS), [])
            self.assertEqual(read_record(p.root / CONFIG_PATH)["final_evaluation_approval"], record["approval_token"])

    def test_rejects_artifact_path_escape(self):
        with FakeProject() as p:
            manifest = read_record(p.root / "results" / "development" / "run1" / "manifest.json")
            manifest["checkpoint"]["path"] = "../../outside.joblib"
            write_record(p.root / "results" / "development" / "run1" / "manifest.json", manifest)
            with self.assertRaises(ValueError):
                build_record(p.root, "run1", "Group 21", SPLITS)

        check_attempts({"attempts": []}, None)
        with self.assertRaises(SystemExit):
            check_attempts({"attempts": [{"status": "failed"}]}, None)
        check_attempts({"attempts": [{"status": "failed"}]}, "fixed a crash in output writing")
        with self.assertRaises(SystemExit):
            check_attempts({"attempts": [{"status": "completed"}]}, "try again")

    def test_real_final_evaluation_cannot_start_again(self):
        """Before the freeze it refuses for lack of a record; after it, it never repeats."""
        result = subprocess.run(
            [sys.executable, str(PROJECT_ROOT / "experiments" / "final_evaluation" / "run_final_evaluation.py")],
            capture_output=True, text=True, cwd=PROJECT_ROOT)
        self.assertNotEqual(result.returncode, 0)
        if not (PROJECT_ROOT / RECORD_PATH).exists():
            self.assertIn("No freeze record", result.stderr)
        else:
            self.assertTrue("Refusing to run" in result.stderr or "already been completed" in result.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
