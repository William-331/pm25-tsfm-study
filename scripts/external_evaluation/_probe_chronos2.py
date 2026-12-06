"""Probe Chronos-2 quantile output shape and ordering (read-only, one context)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from chronos import Chronos2Pipeline

model_dir = Path("pretrained_downloads_28fa52bdd1fe/chronos2")
pipeline = Chronos2Pipeline.from_pretrained(model_dir, device_map="cuda", local_files_only=True)
print("quantiles:", pipeline.quantiles)
print("n_quantiles:", len(pipeline.quantiles))

ctx = np.full(72, 50.0, dtype=np.float32)
raw = pipeline.predict([ctx], prediction_length=24, batch_size=1, context_length=72)
a = raw[0].detach().cpu().numpy()
print("tensor shape (variates, quantiles, horizon):", a.shape)
print("Q50 (idx 10):", round(float(a[0, 10, -1]), 4))
print("Q90 (idx 18):", round(float(a[0, 18, -1]), 4))
print("Q95 (idx 19):", round(float(a[0, 19, -1]), 4))
print("Q99 (idx 20):", round(float(a[0, 20, -1]), 4))
print("median-of-all-quantiles (current wrapper):", round(float(np.median(a[0, :, -1])), 4))
