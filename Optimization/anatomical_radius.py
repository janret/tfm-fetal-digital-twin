"""Anatomical vessel radii from effective gestational age (Read_results_Jan.ipynb).

Radii are GA polynomials. When estimated fetal weight (EFW) is available,
an effective anatomical GA is derived from EFW (Gallivan growth inversion)
and used in place of chronological GA.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

# Gallivan growth formula coefficients (log10 EFW vs GA)
_GALLIVAN_A = 0.0016
_GALLIVAN_B = -0.1458
_GALLIVAN_C_INTERCEPT = 0.2508

DEFAULT_ANATOMICAL_GA_WEEKS = 36.0


def get_effective_ga_from_efw(efw_grams: float) -> float:
    """Invert Gallivan growth formula: EFW (g) → effective anatomical GA (weeks)."""
    weight = float(efw_grams)
    if not np.isfinite(weight) or weight <= 0.0:
        raise ValueError(f"efw_grams must be a positive finite value, got {efw_grams!r}")

    c = math.log10(weight) - _GALLIVAN_C_INTERCEPT
    discriminant = _GALLIVAN_B**2 - 4.0 * _GALLIVAN_A * c
    if discriminant < 0.0:
        raise ValueError(
            f"Cannot invert Gallivan formula for EFW={weight:.1f} g (discriminant < 0)."
        )
    # Realistic root: smaller GA for a given weight when growth-restricted
    ga_effective = (-_GALLIVAN_B - math.sqrt(discriminant)) / (2.0 * _GALLIVAN_A)
    return float(ga_effective)


def resolve_anatomical_ga_weeks(
    ga_weeks: Optional[float] = None,
    *,
    efw_grams: Optional[float] = None,
) -> float:
    """Return GA used for anatomical radius polynomials.

    Priority: finite EFW → effective GA from Gallivan; else finite chronological GA.
    """
    if efw_grams is not None and np.isfinite(float(efw_grams)) and float(efw_grams) > 0.0:
        return get_effective_ga_from_efw(float(efw_grams))
    if ga_weeks is not None and np.isfinite(float(ga_weeks)):
        return float(ga_weeks)
    return DEFAULT_ANATOMICAL_GA_WEEKS


@dataclass(frozen=True)
class AnatomicalRadiiCm:
    """All anatomical radii (cm) from Read_results_Jan.ipynb at one effective GA."""

    ga_weeks_used: float
    ga_weeks_chronological: Optional[float]
    efw_grams: Optional[float]
    ga_source: str  # "efw" | "chronological" | "default"

    r_rea: float
    r_FO: float
    r_MCA: float
    r_ivc: float
    r_svc: float
    r_ua: float
    r_da: float
    radius_bct: float
    radius_lsca: float
    radius_rsca: float
    radius_lcca: float
    radius_ist: float
    radius_dAoA: float
    radius_aAoA: float
    radius_aAo: float
    radius_tAo: float
    r_AbAo: float
    radius_pA: float


def _cbrt_sum_radii(*radii: float) -> float:
    """Equivalent radius from summed cubed branch radii (parallel conductance model)."""
    total = sum(float(r) ** 3 for r in radii)
    if total <= 0.0:
        return float("nan")
    return float(total ** (1.0 / 3.0))


def compute_anatomical_radii_cm(
    ga_weeks: Optional[float] = None,
    *,
    efw_grams: Optional[float] = None,
) -> AnatomicalRadiiCm:
    """Compute all notebook anatomical radii at the resolved effective GA."""
    ga_used = resolve_anatomical_ga_weeks(ga_weeks, efw_grams=efw_grams)
    ga_chrono = None if ga_weeks is None or not np.isfinite(float(ga_weeks)) else float(ga_weeks)
    efw = None if efw_grams is None or not np.isfinite(float(efw_grams)) else float(efw_grams)

    if efw is not None and efw > 0.0:
        ga_source = "efw"
    elif ga_chrono is not None:
        ga_source = "chronological"
    else:
        ga_source = "default"

    ga = ga_used

    r_rea = 0.05 * (0.5863 + 0.07719 * ga)
    r_FO = 0.05 * math.exp(2.47 - 489.24 * ga ** (-2) - 0.000194 * ga**2)
    r_MCA = 0.05 * (0.5863 + 0.07719 * ga)
    r_ivc = 0.5 * (-0.06911 + 0.01636 * ga)
    r_svc = 0.5 * (-0.1326 + 0.0164 * ga)
    r_ua = 0.05 * (-0.0045 * ga**2 + 0.363 * ga - 3.6897)
    r_da = (-0.1655 + 0.121125 * ga) / (0.0028 * ga + 0.798) / 20.0
    radius_bct = 0.05 * (-1.78 + 0.18 * ga)
    radius_lsca = 0.05 * (-1.2169 + 0.1233 * ga)
    radius_rsca = 0.05 * (-1.2169 + 0.1233 * ga)
    radius_lcca = 0.05 * (-1.5228 + 0.1428 * ga)
    radius_ist = (-1.39 + 0.189 * ga) / 20.0
    radius_dAoA = _cbrt_sum_radii(radius_ist, radius_lsca)
    radius_aAoA = _cbrt_sum_radii(radius_dAoA, radius_lcca)
    radius_aAo = _cbrt_sum_radii(radius_aAoA, radius_bct)
    radius_tAo = 0.05 * (-2.3834 + 0.2367 * ga)
    r_AbAo = 0.05 * (-2.065 + 0.212 * ga)
    radius_pA = 0.05 * (-2.77 + 0.30 * ga)

    return AnatomicalRadiiCm(
        ga_weeks_used=ga_used,
        ga_weeks_chronological=ga_chrono,
        efw_grams=efw,
        ga_source=ga_source,
        r_rea=r_rea,
        r_FO=r_FO,
        r_MCA=r_MCA,
        r_ivc=r_ivc,
        r_svc=r_svc,
        r_ua=r_ua,
        r_da=r_da,
        radius_bct=radius_bct,
        radius_lsca=radius_lsca,
        radius_rsca=radius_rsca,
        radius_lcca=radius_lcca,
        radius_ist=radius_ist,
        radius_dAoA=radius_dAoA,
        radius_aAoA=radius_aAoA,
        radius_aAo=radius_aAo,
        radius_tAo=radius_tAo,
        r_AbAo=r_AbAo,
        radius_pA=radius_pA,
    )


# Keys used by compute_radius segment / vessel lookup
AORTA_SEGMENT_RADIUS_ATTR = {
    "aa": "radius_aAo",
    "lvo": "radius_aAo",
    "aaa": "radius_aAoA",
    "daa": "radius_dAoA",
    "ai": "radius_ist",
    "isthmus": "radius_ist",
    "ao": "r_AbAo",
    "ao2": "r_AbAo",
    "descending": "r_AbAo",
}
