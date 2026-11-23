"""Inference-only TimesFM batching; frozen weights/settings/horizon calls preserved."""
from src.models.tsfm.timesfm import TimesFMForecaster

class BatchedTimesFMForecaster(TimesFMForecaster):
    def _load(self):
        model=super()._load()
        model.global_batch_size=256
        return model
