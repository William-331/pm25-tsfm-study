# Data access policy

For the complete raw-data reconstruction, sample eligibility, per-model transforms, sample counts and code map, see [数据预处理与模型输入流程](PREPROCESSING_RECONSTRUCTION.md).

## Data layout

| Location | Contents | Who may read it |
|---|---|---|
| `data/raw/` | Original CSV files, never modified | Formal input: `src/data/split_data.py`; audit-only exceptions: `compare_raw_csv.py` and `scripts/reconstruct_preprocessing.py` |
| `data/splits/train.csv` | 2010–2012, with `pm2.5` | Development code, through the access layer |
| `data/splits/validation.csv` | 2013, with `pm2.5` | Development code, through the access layer |
| `data/splits/test_inputs.csv` | 2014, **without** `pm2.5` | Development code, through the access layer |
| `data/splits/split_manifest.json` | Row counts and SHA-256 of every split file | Access layer |
| `data/sealed/test_labels.csv` | 2014 timestamps and `pm2.5` only | Final evaluation; the documented post-hoc audit may compare stored rows without model fitting |

The split files are created once from the canonical CSV:

```powershell
python src/data/split_data.py
```

The script verifies the canonical SHA-256 (`4127f868775e31b3956522adc0ec75af8937dde6a3896e8beed3a376c6d27f1c`), prints row counts only, and refuses to overwrite an existing split file with different content. Rejoining the Test labels and concatenating the partitions preserves the canonical rows, original field values and missing positions; it is not a byte-for-byte CSV reproduction because timestamps and serialization differ.

The user-requested post-hoc preprocessing audit reads the original data, existing feature table and stored split files solely to verify equivalence. It does not train models or run final evaluation. Its code lives outside the frozen experiment sources, under `scripts/`; it is not a development-data access route.

## Development access

```python
from src.data.data_access import load_inputs_for_development

train = load_inputs_for_development("train")
validation = load_inputs_for_development("validation")
test_inputs = load_inputs_for_development("test")   # no pm2.5 column
```

The access layer never opens `data/raw/`. Before each load it checks the file's SHA-256 against the manifest, so an edited split file is rejected. Each access is appended to `results/data_audit/access_log.jsonl`.

## How models receive data

Models never call the access layer. Experiment scripts load the partitions and pass them through `src/evaluation/harness.py`:

- `fit_forecaster(model, train)` gives the model a copy of Training (2010–2012) and rejects any other years.
- `make_requests(frame, horizons)` turns Validation (or, later, Test) into one request per forecast origin: the origin time, the horizon, and a read-only array of the 72 PM2.5 values ending at the origin. The targets stay in a separate table held by the harness.
- `run_forecaster(model, requests, held_out, partition)` calls `model.predict(requests)` and attaches the targets only afterwards. Every model receives the same requests, including those whose target is missing, so a model cannot infer which labels are unavailable.

Any model must implement `fit(train)` and `predict(requests)`. Code in `src/models/` that imports the access layer or the harness fails the isolation test.

## Final evaluation access

Test labels are read only by `load_test_targets_for_final_evaluation(approval=...)`, and only when:

1. `experiments/experiment_config.json` has `"status": "frozen_for_final_evaluation"`; and
2. the supplied approval token equals `final_evaluation_approval` in that file.

The current configuration is frozen and the completed evaluation is `results/final/20261110T155715Z`. Code that calls this function must live in `experiments/final_evaluation/`, and no other code may import that folder. The runner also enforces the freeze record and prevents repeating a completed evaluation.

## Freeze and one-time final evaluation

Freezing ends model development. Do it only when every model is finished.

```powershell
python experiments/final_evaluation/freeze.py --run-id <development run id> --signed-by "<names>" --confirm
python experiments/final_evaluation/run_final_evaluation.py
```

`freeze.py` accepts one or more completed development runs (`--run-id` may be repeated), and requires every selected artifact to have completed status and reload verification. It writes `experiments/final_evaluation/freeze_record.json` with the SHA-256 of the configuration, every `.py` file in `src/` and `experiments/`, every split file, and each selected model artifact, plus model class/revision/point-statistic metadata, signer, time and a new approval token. Tree/LSTM joblib checkpoints and TSFM local `model.safetensors` + `config.json` artifacts are supported. Paths are project-relative and validated before recording. It then sets the configuration to `frozen_for_final_evaluation`. It refuses to freeze twice.

`run_final_evaluation.py` refuses to start if any of those hashes differ or if a model artifact is missing/unsupported. It gives every selected model the identical request set, writes the attempt into the freeze record before opening the Test labels, then saves the complete prediction table before calculating metrics. A completed evaluation cannot be repeated. A failed attempt can be retried only with `--rerun-reason "..."`, which is kept in the record.

Joblib checkpoints are loaded only when their hash matches the recorded value; TSFM local weights/config are likewise hash-checked. The selected TSFM development run (`20261110T112553Z_09d6633c`) contains the required local artifact metadata and completed reload verification; its two models are included in the completed six-model final evaluation.

## Automatic enforcement

```powershell
python src/data/test_data_isolation.py
```

This test parses every `.py` file under `src/` and `experiments/` and fails if code outside the allowlist:

- names a data path (`data`, `raw`, `sealed`, `splits`, `processed`, the raw file name, `test_labels`);
- calls a file loader such as `read_csv`, `loadtxt`, or `ZipFile`;
- uses private access-layer names, or calls the final-evaluation API outside `experiments/final_evaluation/`.

It also checks, on synthetic files, that development access hides Test targets, that final access is denied without a frozen configuration and correct token, and that a modified split file is rejected. Run it before every experiment.

## Limitations

- This is code-level isolation. Windows file permissions are unchanged, so a process could still open `data/raw/` or `data/sealed/` directly. The static test prevents this in project code; it cannot prevent it in an interactive session or notebook.
- The approval token is a deliberate gate, not a secret.
- Validation labels are visible during development by design. They are used for model selection, so Validation scores are development scores.
- 2014 exploratory statistics were inspected earlier in the project. This cannot be undone. Test results must not be described as coming from completely unseen data.
