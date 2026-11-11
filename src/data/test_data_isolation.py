"""Enforce the data-isolation rules.

Static part: parse every .py file under src/ and experiments/ and fail if code
outside the allowlist references raw or sealed data, reads files with pandas or
NumPy loaders, or calls the final-evaluation entry point.

Runtime part: check the access layer on synthetic split files, so this test
never loads the real Test labels.

Run from the project root:
    python src/data/test_data_isolation.py
"""
from __future__ import annotations

import ast
import json
import re
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data import data_access as da
from src.data.config import sha256

SCANNED_DIRS = ("src", "experiments")
THIS_FILE = "src/data/test_data_isolation.py"
# Files that may touch data files directly, and why.
RAW_READERS = {
    "src/data/split_data.py",       # creates the split files from the raw CSV
    "src/data/compare_raw_csv.py",  # one-off raw-file audit, already run
    "src/data/config.py",           # hashes the raw file for split_data.py
}
ACCESS_LAYER = "src/data/data_access.py"
FINAL_EVALUATION_DIR = "experiments/final_evaluation/"

FILE_READERS = {"read_csv", "read_table", "read_excel", "read_parquet", "read_json",
                "read_pickle", "loadtxt", "genfromtxt", "fromfile", "ZipFile"}
PRIVATE_ACCESS_NAMES = {"_read_split", "_manifest", "SPLIT_DIR", "SPLIT_MANIFEST",
                        "verify_canonical_file"}
FINAL_NAMES = {"load_test_targets_for_final_evaluation", "DataAccessPolicy"}
# Model code gets data only from fit()/predict() in src/evaluation/harness.py.
MODEL_DIR = "src/models/"
MODEL_FORBIDDEN = {"data_access", "load_inputs_for_development", "load_partition",
                   "fit_training_target_scaler", "harness", "make_requests", "run_forecaster"}
FORBIDDEN_STRINGS = re.compile(
    r"^data$|(^|[/\\])(raw|sealed|splits|processed)([/\\]|$)|PRSA_data|test_labels|"
    r"air_clean|final_evaluation|\.zip$",
)


def _docstring_ids(tree: ast.AST) -> set[int]:
    ids = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            body = getattr(node, "body", [])
            if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
                ids.add(id(body[0].value))
    return ids


def scan_file(path: Path, relative: str) -> list[str]:
    """Return rule violations for one source file."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=relative)
    docstrings = _docstring_ids(tree)
    is_final = relative.startswith(FINAL_EVALUATION_DIR)
    problems = []
    for node in ast.walk(tree):
        line = getattr(node, "lineno", "?")
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            # The final-evaluation folder may use its own name (e.g. config keys, paths).
            text = node.value.replace("final_evaluation", "") if is_final else node.value
            if id(node) not in docstrings and FORBIDDEN_STRINGS.search(text):
                problems.append(f"{relative}:{line} data path or token {node.value!r}")
        names = []
        if isinstance(node, ast.Name):
            names.append(node.id)
        elif isinstance(node, ast.Attribute):
            names.append(node.attr)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names.extend(alias.name.split(".")[-1] for alias in node.names)
        for name in names:
            if name in FILE_READERS:
                problems.append(f"{relative}:{line} direct file reader {name}")
            if name in PRIVATE_ACCESS_NAMES:
                problems.append(f"{relative}:{line} private access-layer name {name}")
            if name in FINAL_NAMES and not is_final:
                problems.append(f"{relative}:{line} final-evaluation API {name}")
            if relative.startswith(MODEL_DIR) and name in MODEL_FORBIDDEN:
                problems.append(f"{relative}:{line} model code requests data via {name}")
        if isinstance(node, ast.ImportFrom) and not is_final and "final_evaluation" in (node.module or ""):
            problems.append(f"{relative}:{line} imports the final-evaluation package")
    return problems


def scan_project() -> list[str]:
    problems = []
    for directory in SCANNED_DIRS:
        for path in sorted((PROJECT_ROOT / directory).rglob("*.py")):
            relative = path.relative_to(PROJECT_ROOT).as_posix()
            if relative in RAW_READERS | {ACCESS_LAYER, THIS_FILE}:
                continue
            problems.extend(scan_file(path, relative))
    return problems


class StaticIsolationTest(unittest.TestCase):
    def test_no_code_bypasses_the_access_layer(self):
        problems = scan_project()
        self.assertEqual(problems, [], "\n" + "\n".join(problems))

    def test_scanner_catches_known_bypasses(self):
        bad = (
            'import pandas as pd\n'
            'from pathlib import Path\n'
            'from src.data.data_access import load_test_targets_for_final_evaluation\n'
            'df = pd.read_csv(Path("data") / "raw" / "x.csv")\n'
            'labels = open("data/sealed/test_labels.csv")\n'
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.py"
            path.write_text(bad, encoding="utf-8")
            problems = scan_file(path, "experiments/bad.py")
        joined = "\n".join(problems)
        for expected in ("read_csv", "'data'", "'raw'", "sealed", "final-evaluation API"):
            self.assertIn(expected, joined)

    def test_scanner_blocks_models_loading_data(self):
        bad = "from src.data.data_access import load_inputs_for_development\n"
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad_model.py"
            path.write_text(bad, encoding="utf-8")
            problems = scan_file(path, "src/models/trained/bad_model.py")
        self.assertTrue(any("model code requests data" in p for p in problems), problems)

    def test_access_layer_never_names_the_raw_file(self):
        source = (PROJECT_ROOT / ACCESS_LAYER).read_text(encoding="utf-8")
        tree = ast.parse(source)
        docstrings = _docstring_ids(tree)
        strings = [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant)
                   and isinstance(n.value, str) and id(n) not in docstrings]
        self.assertFalse([s for s in strings if "raw" in s or "PRSA" in s], strings)

    def test_sealed_directory_holds_only_test_labels(self):
        sealed = PROJECT_ROOT / "data" / "sealed"
        self.assertEqual(sorted(p.name for p in sealed.iterdir()), ["test_labels.csv"])
        self.assertNotIn("pm2.5", pd.read_csv(
            PROJECT_ROOT / "data" / "splits" / "test_inputs.csv", nrows=0).columns)


class SyntheticSplits:
    """Temporary project root with tiny synthetic split files."""

    def __enter__(self):
        self.tmp = Path(tempfile.mkdtemp())
        files = {}
        times = pd.date_range("2014-01-01", periods=3, freq="h")
        tables = {
            "train": pd.DataFrame({"timestamp": times, "year": 2010, "pm2.5": [1.0, 2.0, 3.0]}),
            "validation": pd.DataFrame({"timestamp": times, "year": 2013, "pm2.5": [4.0, 5.0, 6.0]}),
            "test_inputs": pd.DataFrame({"timestamp": times, "year": 2014, "TEMP": [0.0, 1.0, 2.0]}),
            "test_labels": pd.DataFrame({"timestamp": times, "pm2.5": [7.0, 8.0, 9.0]}),
        }
        for name, table in tables.items():
            folder = "data/sealed" if name == "test_labels" else "data/splits"
            (self.tmp / folder).mkdir(parents=True, exist_ok=True)
            path = self.tmp / folder / f"{name}.csv"
            table.to_csv(path, index=False, na_rep="NA")
            files[name] = {"path": f"{folder}/{name}.csv", "rows": len(table), "sha256": sha256(path)}
        manifest = self.tmp / "data/splits/split_manifest.json"
        manifest.write_text(json.dumps({"files": files}), encoding="utf-8")
        self.saved = (da.PROJECT_ROOT, da.SPLIT_MANIFEST, da.ACCESS_LOG, da.load_config)
        da.PROJECT_ROOT, da.SPLIT_MANIFEST = self.tmp, manifest
        da.ACCESS_LOG = self.tmp / "access_log.jsonl"
        return self

    def freeze(self, token: str):
        da.load_config = lambda: {"status": "frozen_for_final_evaluation",
                                  "final_evaluation_approval": token}

    def __exit__(self, *exc):
        da.PROJECT_ROOT, da.SPLIT_MANIFEST, da.ACCESS_LOG, da.load_config = self.saved
        shutil.rmtree(self.tmp, ignore_errors=True)


class RuntimeAccessTest(unittest.TestCase):
    def test_development_access_hides_test_targets(self):
        with SyntheticSplits():
            self.assertIn("pm2.5", da.load_inputs_for_development("train").columns)
            self.assertIn("pm2.5", da.load_inputs_for_development("validation").columns)
            self.assertNotIn("pm2.5", da.load_inputs_for_development("test").columns)
            with self.assertRaises(da.DataAccessError):
                da.load_partition("test")

    def test_final_access_denied_until_frozen(self):
        with SyntheticSplits() as splits:
            da.load_config = lambda: {"status": "development_protocol_not_final_test",
                                      "final_evaluation_approval": None}
            for token in (None, "guess"):
                with self.assertRaises(da.DataAccessError):
                    da.load_test_targets_for_final_evaluation(token)
            splits.freeze("approved-token")
            with self.assertRaises(da.DataAccessError):
                da.load_test_targets_for_final_evaluation("wrong-token")
            frame = da.load_test_targets_for_final_evaluation("approved-token")
            self.assertEqual(frame["pm2.5"].tolist(), [7.0, 8.0, 9.0])
            log = [json.loads(line) for line in da.ACCESS_LOG.read_text().splitlines()]
            self.assertEqual([r["allowed"] for r in log if r["action"] == "read_target"],
                             [False, False, False, True])

    def test_modified_split_file_is_rejected(self):
        with SyntheticSplits() as splits:
            path = splits.tmp / "data/splits/train.csv"
            path.write_text(path.read_text() + "2014-01-01 03:00:00,2010,99.0\n")
            with self.assertRaisesRegex(da.DataAccessError, "Hash mismatch"):
                da.load_inputs_for_development("train")

    def test_real_split_manifest_matches_files(self):
        for name, entry in json.loads(da.SPLIT_MANIFEST.read_text(encoding="utf-8"))["files"].items():
            if name == "test_labels":
                # Development checks must not open sealed bytes, even for hashing.
                self.assertRegex(entry["sha256"], r"^[0-9a-f]{64}$")
                continue
            self.assertEqual(sha256(PROJECT_ROOT / entry["path"]), entry["sha256"], name)


if __name__ == "__main__":
    unittest.main(verbosity=2)
