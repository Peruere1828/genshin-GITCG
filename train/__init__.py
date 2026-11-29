"""Training kernel: CVPN policy/value network, replay data, value calibration.

- ``model``: CVPN (policy + value) network over tokenized observations
- ``data``: scripted-expert replay collection and payload (de)serialization
- ``value_calibration``: Platt scaling and the value-head gate (W1-B)
"""

from .data import Sample, collect_samples, sample_stats
from .model import CVPN, CVPNConfig, collate, config_for_encoder

__all__ = [
    "Sample",
    "collect_samples",
    "sample_stats",
    "CVPN",
    "CVPNConfig",
    "collate",
    "config_for_encoder",
]
