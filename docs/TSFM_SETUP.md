# Local TSFM setup

The wrappers use `timesfm==3.0.2` (whose checkpoint API is TimesFM 2.5) and `chronos-forecasting==2.3.2`. Checkpoints are local-only directories that contain only the README, config and safetensors weights, loaded with `local_files_only=True`.

| Model | Hugging Face repo | Revision | Point forecast |
|---|---|---|---|
| TimesFM 2.5 (200M) | `google/timesfm-2.5-200m-pytorch` | `1d952420fba87f3c6dee4f240de0f1a0fbc790e3` | model point output |
| Chronos-2 | `amazon/chronos-2` | `29ec3766d36d6f73f0696f85560a422f50e8498c` | median of quantile output |

- `src/models/tsfm/timesfm.py` and `src/models/tsfm/chronos2.py` accept only finite 72-value contexts of shape `(72,)` and horizons 1, 6, 12 or 24. They deduplicate identical contexts, batch requests per horizon, and pass writable copies to the libraries.
- `device="cpu"` or `device="cuda"` must be chosen explicitly. A CUDA request fails if CUDA is unavailable; there is no silent CPU fallback.
- No wrapper imports the data-access layer. `experiments/trained_models/run_tsfm_development.py` reads Training/Validation through the access layer, runs the common harness, and records package versions, revisions, weight/config hashes, device, timing and a fresh-wrapper replay check.

## Environments

- `.venv-gpu/` (project-only): Python 3.14, PyTorch 2.15.0+cu132, NVIDIA RTX 5070. Used for the GPU Validation run `results/development/20261110T112553Z_09d6633c` and the final evaluation.
- The CPU Validation run `results/development/20261110T072628Z_1b757c96` gave identical metrics to the GPU run.

Run the wrapper tests from the project root:

```powershell
$env:PYTHONPATH = (Get-Location).Path
.venv-gpu\Scripts\python.exe src\models\tsfm\test_tsfm.py
```
