"""Versioned latent packets for the unified latent communication bus."""
from __future__ import annotations

import hashlib
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np

from .alignment import AlignmentMap

PACKET_SCHEMA = "sonapse-platonic.latent-packet/1"


@dataclass
class LatentPacket:
    source_model: str
    source_version: str
    target: str
    source_layer: str
    alignment_version: Optional[str]
    dims: int
    task_type: str
    payload: List[List[float]]
    confidence: float = 1.0
    timestamp: float = field(default_factory=time.time)
    recurrent_state: Optional[Dict[str, Any]] = None
    provenance: Optional[str] = None
    schema: str = PACKET_SCHEMA
    checksum: str = ""

    def compute_checksum(self) -> str:
        arr = np.asarray(self.payload, dtype=np.float32)
        h = hashlib.sha256(arr.tobytes())
        h.update(f"{self.source_model}|{self.source_version}|{self.target}|{self.source_layer}|"
                 f"{self.alignment_version}|{self.dims}|{self.task_type}".encode())
        return h.hexdigest()

    def seal(self) -> "LatentPacket":
        self.checksum = self.compute_checksum()
        return self

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class PacketRejected(Exception):
    pass


def make_packet(z: np.ndarray, *, source_model: str, source_version: str, target: str, layer: str,
                amap: Optional[AlignmentMap], task_type: str, confidence: float = 1.0,
                provenance: Optional[str] = None) -> LatentPacket:
    z = np.atleast_2d(np.asarray(z, dtype=np.float32))
    return LatentPacket(source_model, source_version, target, layer, amap.version() if amap else None,
                        int(z.shape[1]), task_type, z.tolist(), float(confidence), provenance=provenance).seal()


def validate_packet(p: LatentPacket, *, expected_target: str, expected_alignment: Optional[str],
                    expected_dims: int, max_age_s: float = 3600.0, min_confidence: float = 0.0,
                    now: Optional[float] = None) -> np.ndarray:
    """Return payload array or raise PacketRejected (malformed / stale / incompatible)."""
    now = time.time() if now is None else now
    if p.schema != PACKET_SCHEMA:
        raise PacketRejected(f"schema {p.schema}")
    if p.checksum != p.compute_checksum():
        raise PacketRejected("checksum mismatch")
    if p.target != expected_target:
        raise PacketRejected(f"target {p.target} != {expected_target}")
    if expected_alignment is not None and p.alignment_version != expected_alignment:
        raise PacketRejected("alignment version mismatch (map recalibrated?)")
    arr = np.asarray(p.payload, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != expected_dims or p.dims != expected_dims:
        raise PacketRejected(f"dims {arr.shape} != {expected_dims}")
    if not np.isfinite(arr).all():
        raise PacketRejected("non-finite payload")
    if now - p.timestamp > max_age_s:
        raise PacketRejected("stale packet")
    if p.confidence < min_confidence:
        raise PacketRejected("confidence below threshold")
    return arr
