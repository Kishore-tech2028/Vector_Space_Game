from __future__ import annotations

from dataclasses import dataclass, field

from .math3d import colley_ranking


@dataclass
class PilotLeaderboard:
    pilots: list[str] = field(default_factory=lambda: ["Astra", "Nova", "Orion", "Lyra"])
    results: list[tuple[int, int]] = field(default_factory=lambda: [(0, 1), (0, 2), (2, 1), (3, 0), (3, 2), (1, 3)])

    def rankings(self) -> list[tuple[str, float]]:
        return colley_ranking(self.pilots, self.results)
