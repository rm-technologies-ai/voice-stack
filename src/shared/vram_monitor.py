"""
Real-time VRAM monitoring utility.

Tracks GPU memory usage across voice-stack components.
Prevents OOM by checking headroom before loading models (SRP).
"""

import time
from dataclasses import dataclass, field

from src.shared.model_manager import MODEL_VRAM


def _gpu_total_mem(props) -> int:
    """Compat: torch >=2.8 renamed total_mem to total_memory."""
    return getattr(props, "total_memory", None) or getattr(props, "total_mem", 0)


@dataclass
class Snapshot:
    """A point-in-time VRAM measurement."""

    label: str
    timestamp: float
    allocated_mb: float
    reserved_mb: float
    free_mb: float


class VRAMMonitor:
    """GPU VRAM budget tracker."""

    def __init__(self, budget_mb: int = 7500):
        self.budget_mb = budget_mb
        self.snapshots: list[Snapshot] = []
        self._torch = None

        try:
            import torch
            self._torch = torch
        except ImportError:
            pass

    @property
    def available(self) -> bool:
        return self._torch is not None and self._torch.cuda.is_available()

    def current(self) -> dict:
        """Current VRAM usage."""
        if not self.available:
            return {"allocated_mb": 0, "reserved_mb": 0, "free_mb": 0, "total_mb": 0}

        torch = self._torch
        total = _gpu_total_mem(torch.cuda.get_device_properties(0)) / (1024**2)
        allocated = torch.cuda.memory_allocated(0) / (1024**2)
        reserved = torch.cuda.memory_reserved(0) / (1024**2)

        return {
            "allocated_mb": round(allocated),
            "reserved_mb": round(reserved),
            "free_mb": round(total - reserved),
            "total_mb": round(total),
        }

    def headroom(self) -> int:
        """MB available within budget."""
        status = self.current()
        return max(0, self.budget_mb - status["reserved_mb"])

    def can_load(self, model_key: str) -> bool:
        """Check if model fits within remaining VRAM budget."""
        required = MODEL_VRAM.get(model_key, 0)
        if required == 0:
            return True
        return self.headroom() >= required

    def snapshot(self, label: str) -> Snapshot:
        """Take a named VRAM snapshot."""
        status = self.current()
        snap = Snapshot(
            label=label,
            timestamp=time.time(),
            allocated_mb=status["allocated_mb"],
            reserved_mb=status["reserved_mb"],
            free_mb=status["free_mb"],
        )
        self.snapshots.append(snap)
        return snap

    def report(self) -> str:
        """Format all snapshots as a report string."""
        if not self.snapshots:
            return "No snapshots recorded."

        lines = [
            f"VRAM Report (budget: {self.budget_mb}MB)",
            "-" * 55,
            f"{'Label':<25} {'Alloc':>8} {'Rsrvd':>8} {'Free':>8}",
            "-" * 55,
        ]
        for s in self.snapshots:
            lines.append(
                f"{s.label:<25} {s.allocated_mb:>7.0f}M {s.reserved_mb:>7.0f}M {s.free_mb:>7.0f}M"
            )

        status = self.current()
        lines.append("-" * 55)
        lines.append(
            f"{'CURRENT':<25} {status['allocated_mb']:>7.0f}M {status['reserved_mb']:>7.0f}M {status['free_mb']:>7.0f}M"
        )
        lines.append(f"Headroom: {self.headroom()}MB")

        return "\n".join(lines)
