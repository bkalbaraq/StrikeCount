"""The session's running totals."""

from __future__ import annotations

from dataclasses import dataclass

from ..detection import StrikeEvent


@dataclass
class StrikeTally:
    left: int = 0
    right: int = 0

    @property
    def total(self) -> int:
        return self.left + self.right

    def add(self, event: StrikeEvent) -> bool:
        """Count a strike event. Returns True if it was counted (rejected ones are ignored)."""
        if not event.counted:
            return False
        if event.side == "left":
            self.left += 1
        else:
            self.right += 1
        return True

    def reset(self) -> None:
        self.left = self.right = 0

    def per_minute(self, elapsed_s: float) -> float:
        """Strikes per minute. Shown as 0 for the first few seconds, when it would be meaningless."""
        return 0.0 if elapsed_s < 5.0 else self.total * 60.0 / elapsed_s
