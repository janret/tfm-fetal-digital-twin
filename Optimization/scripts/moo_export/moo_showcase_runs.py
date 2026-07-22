"""Canonical mapping for the 12-patient MOO showcase batch (Jun 2026)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple


@dataclass(frozen=True)
class ShowcaseSlot:
    slot: int
    patient_id: int
    results_dir: str
    label: str
    job_id: int | None = None
    notes: str = ""

    @property
    def solution_filename(self) -> str:
        return f"slot{self.slot:02d}_{self.patient_id}_{self.label}.json"


SHOWCASE_SLOTS: Tuple[ShowcaseSlot, ...] = (
    ShowcaseSlot(1, 952, "results/952_20260622_121957_moo", "grouped", 2262287),
    ShowcaseSlot(
        2,
        933,
        "results/933_20260625_101830_moo_grouped_slot2_rerun",
        "grouped",
        2266223,
        "Valid grouped rerun; original 933_20260622_121956_moo collided with per-BM/20.",
    ),
    ShowcaseSlot(3, 924, "results/924_20260622_121957_moo", "grouped", 2262289),
    ShowcaseSlot(4, 814, "results/814_20260622_121956_moo", "grouped", 2262290),
    ShowcaseSlot(5, 952, "results/952_20260622_121956_moo", "per_biomarker_20", 2262291),
    ShowcaseSlot(6, 933, "results/933_20260622_121956_moo", "per_biomarker_20", 2262292),
    ShowcaseSlot(7, 924, "results/924_20260623_210747_moo", "per_biomarker_20", 2262293),
    ShowcaseSlot(8, 814, "results/814_20260624_122002_moo", "per_biomarker_20", 2262294),
    ShowcaseSlot(9, 952, "results/952_20260624_122001_moo", "per_biomarker_8", 2262295),
    ShowcaseSlot(10, 933, "results/933_20260624_122002_moo", "per_biomarker_8", 2262296),
    ShowcaseSlot(11, 924, "results/924_20260624_122002_moo", "per_biomarker_8", 2262297),
    ShowcaseSlot(12, 814, "results/814_20260624_122001_moo", "per_biomarker_8", 2262298),
)


def showcase_runs_for_export() -> List[Tuple[int, str]]:
    """(patient_id, results_dir) pairs for snapshot export batch jobs."""
    return [(s.patient_id, s.results_dir) for s in SHOWCASE_SLOTS]
