"""Response schemas (only where a fixed shape is useful; analytics payloads are documented in dataset_analytics.py)."""

from __future__ import annotations

from typing import Dict

from pydantic import BaseModel


class CheckpointStatus(BaseModel):
    sha256: str
    verified: bool


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model: str
    fusion_head_seed: int
    checkpoints: Dict[str, CheckpointStatus]
    disclaimer: str
