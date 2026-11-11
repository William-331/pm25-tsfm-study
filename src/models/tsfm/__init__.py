"""Local-only zero-shot forecasting wrappers."""
from .timesfm import TimesFMForecaster
from .chronos2 import Chronos2Forecaster

__all__ = ["TimesFMForecaster", "Chronos2Forecaster"]
