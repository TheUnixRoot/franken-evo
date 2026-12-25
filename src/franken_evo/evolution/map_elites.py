"""2D MAP-Elites grid and Pareto frontier utilities for franken-evo."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

ANATOMY_BINS = ("pruned_fast", "standard", "recurrent_deep")
SPECIALTY_BINS = ("fim_specialist", "balanced", "json_formal_specialist")


def classify_anatomy(
    num_layers: int,
    base_num_layers: int,
    pruned_fast_delta: int = -2,
    standard_delta: int = 2,
) -> str:
    """Assign X-axis anatomy/latency niche from layer count relative to base N."""
    if num_layers < base_num_layers + pruned_fast_delta:
        return "pruned_fast"
    if num_layers > base_num_layers + standard_delta:
        return "recurrent_deep"
    return "standard"


def classify_specialty(
    fim_score: float,
    json_formal_score: float,
    margin: float = 0.05,
) -> str:
    """Assign Y-axis capability niche from FIM vs JSON+Formal scores."""
    diff = fim_score - json_formal_score
    if diff > margin:
        return "fim_specialist"
    if diff < -margin:
        return "json_formal_specialist"
    return "balanced"


def _is_better_record(candidate: dict[str, Any], incumbent: dict[str, Any]) -> bool:
    c_score = float(candidate.get("score", 0.0))
    i_score = float(incumbent.get("score", 0.0))
    if abs(c_score - i_score) > 1e-9:
        return c_score > i_score
    c_tps = float(candidate.get("tok_per_sec", 0.0))
    i_tps = float(incumbent.get("tok_per_sec", 0.0))
    if abs(c_tps - i_tps) > 1e-6:
        return c_tps > i_tps
    c_ppl = (candidate.get("g0") or {}).get("ppl")
    i_ppl = (incumbent.get("g0") or {}).get("ppl")
    if c_ppl is not None and i_ppl is not None:
        return float(c_ppl) < float(i_ppl)
    return False


@dataclass
class MapElitesGrid:
    """2D MAP-Elites archive indexed by 'anatomy:specialty' cell keys."""

    base_num_layers: int
    pruned_fast_delta: int = -2
    standard_delta: int = 2
    specialty_margin: float = 0.05
    cells: dict[str, dict[str, Any]] = field(default_factory=dict)

    def cell_for(self, record: dict[str, Any]) -> str:
        x = classify_anatomy(
            int(record["num_layers"]),
            self.base_num_layers,
            self.pruned_fast_delta,
            self.standard_delta,
        )
        y = classify_specialty(
            float(record.get("fim_score", 0.0)),
            float(record.get("json_formal_score", 0.0)),
            self.specialty_margin,
        )
        return f"{x}:{y}"

    def try_insert(self, record: dict[str, Any]) -> tuple[bool, str]:
        """Insert a record if evaluated and better than the current cell occupant."""
        if record.get("status") != "evaluated":
            return False, ""
        cell_key = self.cell_for(record)
        summary = {
            "genome_id": record["genome_id"],
            "role_tag": record.get("role_tag", "mutant"),
            "mutation_op": record.get("mutation_op", ""),
            "num_layers": int(record["num_layers"]),
            "score": float(record.get("score", 0.0)),
            "fim_score": float(record.get("fim_score", 0.0)),
            "json_score": float(record.get("json_score", 0.0)),
            "formal_score": float(record.get("formal_score", 0.0)),
            "json_formal_score": float(record.get("json_formal_score", 0.0)),
            "tok_per_sec": float(record.get("tok_per_sec", 0.0)),
            "peak_vram_mib": float(record.get("peak_vram_mib", 0.0)),
            "ppl": (record.get("g0") or {}).get("ppl"),
            "cell": cell_key,
            "genome": record["genome"],
        }
        incumbent = self.cells.get(cell_key)
        if incumbent is None or _is_better_record(summary, incumbent):
            self.cells[cell_key] = summary
            return True, cell_key
        return False, cell_key

    def elites(self) -> list[dict[str, Any]]:
        return sorted(
            self.cells.values(),
            key=lambda r: (float(r["score"]), float(r["tok_per_sec"])),
            reverse=True,
        )

    def best(self) -> dict[str, Any] | None:
        all_elites = self.elites()
        return all_elites[0] if all_elites else None

    def to_matrix(self) -> dict[str, Any]:
        """Return structured matrix payload for CLI summaries and web heatmap."""
        rows = []
        for y in SPECIALTY_BINS:
            row_cells = []
            for x in ANATOMY_BINS:
                key = f"{x}:{y}"
                occ = self.cells.get(key)
                row_cells.append(
                    {
                        "cell": key,
                        "anatomy": x,
                        "specialty": y,
                        "occupied": occ is not None,
                        "elite": occ,
                    }
                )
            rows.append({"specialty": y, "cells": row_cells})
        return {
            "anatomy_bins": list(ANATOMY_BINS),
            "specialty_bins": list(SPECIALTY_BINS),
            "occupied_count": len(self.cells),
            "total_cells": len(ANATOMY_BINS) * len(SPECIALTY_BINS),
            "rows": rows,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "base_num_layers": self.base_num_layers,
            "pruned_fast_delta": self.pruned_fast_delta,
            "standard_delta": self.standard_delta,
            "specialty_margin": self.specialty_margin,
            "cells": self.cells,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MapElitesGrid:
        return cls(
            base_num_layers=int(data["base_num_layers"]),
            pruned_fast_delta=int(data.get("pruned_fast_delta", -2)),
            standard_delta=int(data.get("standard_delta", 2)),
            specialty_margin=float(data.get("specialty_margin", 0.05)),
            cells=dict(data.get("cells", {})),
        )


def compute_pareto_frontier(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Compute non-dominated Pareto frontier maximizing (score, tok_per_sec)."""
    valid = [r for r in records if r.get("status") == "evaluated"]
    if not valid:
        return []
    # Deduplicate by genome_id keeping best score
    by_id: dict[str, dict[str, Any]] = {}
    for rec in valid:
        gid = rec["genome_id"]
        if gid not in by_id or _is_better_record(rec, by_id[gid]):
            by_id[gid] = rec
    candidates = list(by_id.values())

    frontier: list[dict[str, Any]] = []
    for a in candidates:
        sa, ta = float(a.get("score", 0.0)), float(a.get("tok_per_sec", 0.0))
        dominated = False
        for b in candidates:
            if a["genome_id"] == b["genome_id"]:
                continue
            sb, tb = float(b.get("score", 0.0)), float(b.get("tok_per_sec", 0.0))
            if (sb >= sa and tb >= ta) and (sb > sa or tb > ta):
                dominated = True
                break
        if not dominated:
            frontier.append(a)
    frontier.sort(key=lambda r: (float(r.get("score", 0.0)), -float(r.get("tok_per_sec", 0.0))), reverse=True)
    return frontier
