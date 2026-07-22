> Part of the public Optimization docs. See [../README.md](../README.md) for the variant map and layout.

# Flow to Velocity Conversion in the Optimization Process

This document describes how volumetric flow rate $Q(t)$ (in $\text{cm}^3/\text{s}$) is converted to peak centerline Doppler velocity $V(t)$ (in $\text{cm}/\text{s}$) during optimization.

| Module | Role |
| :--- | :--- |
| [`flow_to_velocity.py`](flow_to_velocity.py) | $Q \leftrightarrow V$ conversion, `VesselConfig`, profile factor $k$, Womersley |
| [`anatomical_radius.py`](anatomical_radius.py) | EFW $\rightarrow$ effective GA, notebook radius polynomials |
| [`compute_radius.py`](compute_radius.py) | Vessel radius/diameter API used by the builders above |
| [`compute_radius_legacy.py`](compute_radius_legacy.py) | Previous Poiseuille/resistance radii (rollback); DV `Adv` area |
| [`blood_viscosity.py`](blood_viscosity.py) | $\mu(\text{GA})$ and IUGR scaling for $\nu$ in Womersley |
| [`optimise.py`](optimise.py) | Wires patient GA/EFW, flow scaling, and vessel configs at runtime |

---

## 1. Mathematical Formulation

To compare model-derived simulated flows with clinical Doppler velocity measurements:

$$V(t) = \frac{Q(t)}{A \cdot k}$$

Where:
* $Q(t)$ — volumetric flow rate ($\text{cm}^3/\text{s}$)
* $A = \pi (d/2)^2 = \pi R^2$ — cross-sectional area ($\text{cm}^2$)
* $d$ — vessel diameter ($\text{cm}$), $R$ — radius ($\text{cm}$)
* $k$ — velocity profile correction factor

Implemented in `convert_flow_to_velocity()` / `convert_velocity_to_flow()` via `_resolve_denominator()`:

$$\text{denominator} = A \cdot k \qquad\Rightarrow\qquad V = Q / \text{denominator}$$

### Velocity profile correction factor ($k$)

Allowed values: `static_plug`, `static_parabolic`, `dynamic_womersley` (`ALLOWED_METHODOLOGIES`).

1. **`static_parabolic`** (UA): $k = 0.5$
2. **`static_plug`**: $k = 1.0$ (supported but not used by current vessel builders)
3. **`dynamic_womersley`** (MCA, AoI, AO2, DV):

   Womersley number:
   $$W = d \sqrt{\frac{f \pi}{2 \nu}}, \qquad f = \frac{\text{HR (bpm)}}{60}$$

   Ponzini-inspired $k(W)$ (`_womersley_to_k`), clamped to $[0.5,\,1.0]$:
   $$k(W) = 0.5 + 0.5 \left(\frac{W^2}{W^2 + 2.0}\right)$$

   `dynamic_womersley` requires `hr_bpm` in `convert_flow_to_velocity()`.

### Kinematic viscosity $\nu$

For Womersley, production code passes vessel-specific $\nu$ from `resolve_kinematic_viscosity_cm2_s(ga_weeks, vessel, is_iugr=...)`:

$$\nu = \frac{\mu}{\rho}, \qquad \rho = 1060\ \text{kg/m}^3$$

$\mu$ comes from `blood_viscosity.py` at **effective anatomical GA** ($GA_{\text{eff}}$) in `optimise.py`. If callers omit explicit $\nu$, `DEFAULT_KINEMATIC_VISCOSITY_CM2_S = 0.04` is used as a fallback.

---

## 2. Effective anatomical gestational age ($GA_{\text{eff}}$)

Radii use polynomials from `Read_results_Jan.ipynb` evaluated at $GA_{\text{eff}}$ (`resolve_anatomical_ga_weeks` in `anatomical_radius.py`):

| Priority | Input | $GA_{\text{eff}}$ |
| :--- | :--- | :--- |
| 1 | Finite `efw_grams` | Gallivan inversion of EFW |
| 2 | Finite `ga_weeks` | Chronological GA |
| 3 | Neither | `DEFAULT_ANATOMICAL_GA_WEEKS = 36.0` |

### Gallivan EFW inversion

```python
# log10(EFW) = 0.0016·GA² - 0.1458·GA + 0.2508  →  solve for GA
c = log10(efw_grams) - 0.2508
GA_eff = (-(-0.1458) - sqrt(0.1458² - 4·0.0016·c)) / (2·0.0016)
```

(`get_effective_ga_from_efw()` takes the smaller, physiologically realistic root.)

**Note:** `is_iugr` does **not** change anatomical radii; it only scales dynamic viscosity $\mu$ for UA and MCA.

---

## 3. Anatomical radius polynomials

All radii in **cm**, with $GA = GA_{\text{eff}}$. Implemented in `compute_anatomical_radii_cm()`.

| Symbol | Formula |
| :--- | :--- |
| $r_{\text{rea}}$ | $0.05(0.5863 + 0.07719 \cdot GA)$ |
| $r_{\text{FO}}$ | $0.05 \exp(2.47 - 489.24 \cdot GA^{-2} - 0.000194 \cdot GA^2)$ |
| $r_{\text{MCA}}$ | $0.05(0.5863 + 0.07719 \cdot GA)$ |
| $r_{\text{ivc}}$ | $0.5(-0.06911 + 0.01636 \cdot GA)$ |
| $r_{\text{svc}}$ | $0.5(-0.1326 + 0.0164 \cdot GA)$ |
| $r_{\text{UA}}$ | $0.05(-0.0045 \cdot GA^2 + 0.363 \cdot GA - 3.6897)$ |
| $r_{\text{DA}}$ | $(-0.1655 + 0.121125 \cdot GA) / (0.0028 \cdot GA + 0.798) / 20$ |
| $r_{\text{bct}}$ | $0.05(-1.78 + 0.18 \cdot GA)$ |
| $r_{\text{lsca}}$ | $0.05(-1.2169 + 0.1233 \cdot GA)$ |
| $r_{\text{rsca}}$ | $0.05(-1.2169 + 0.1233 \cdot GA)$ |
| $r_{\text{lcca}}$ | $0.05(-1.5228 + 0.1428 \cdot GA)$ |
| $r_{\text{ist}}$ | $(-1.39 + 0.189 \cdot GA) / 20$ |
| $r_{\text{dAoA}}$ | $\sqrt[3]{r_{\text{ist}}^3 + r_{\text{lsca}}^3}$ |
| $r_{\text{aAoA}}$ | $\sqrt[3]{r_{\text{dAoA}}^3 + r_{\text{lcca}}^3}$ |
| $r_{\text{aAo}}$ | $\sqrt[3]{r_{\text{aAoA}}^3 + r_{\text{bct}}^3}$ |
| $r_{\text{tAo}}$ | $0.05(-2.3834 + 0.2367 \cdot GA)$ |
| $r_{\text{AbAo}}$ | $0.05(-2.065 + 0.212 \cdot GA)$ |
| $r_{\text{pA}}$ | $0.05(-2.77 + 0.30 \cdot GA)$ |

Diameter for flow conversion: $d = 2R$.

### Aortic segment → anatomical radius (`compute_aorta_radius_cm`)

| Segment key | Anatomical radius used |
| :--- | :--- |
| `ai`, `isthmus` | $r_{\text{ist}}$ |
| `ao2`, `ao`, `descending` | $r_{\text{AbAo}}$ |
| `aa`, `lvo` | $r_{\text{aAo}}$ |
| `aaa` | $r_{\text{aAoA}}$ |
| `daa` | $r_{\text{dAoA}}$ |

---

## 4. Vessels in the optimization pipeline

Summary of what `flow_to_velocity.py` builders produce:

| Vessel | Builder | Radius API | Methodology | $GA_{\text{eff}}$ / EFW |
| :--- | :--- | :--- | :--- | :--- |
| **UA** | `build_umbilical_artery_config` | `compute_ua_diameter_cm` | `static_parabolic` | `ga_weeks`, `efw_grams` |
| **MCA** | `VesselConfig` in `optimise.py` | `compute_mca_diameter_cm` | `dynamic_womersley` | `ga_weeks`, `efw_grams` |
| **AoI** | `build_aorta_config("ai", ...)` | `compute_aorta_diameter_cm` | `dynamic_womersley` | `ga_weeks`, `efw_grams` |
| **AO2** | `build_aorta_config("ao2", ...)` | `compute_aorta_diameter_cm` | `dynamic_womersley` | `ga_weeks`, `efw_grams` |
| **DV** | `build_ductus_venosus_config` | `compute_dv_diameter_cm` (legacy) | `dynamic_womersley` | `GA_eff` for area lower bound only |

Builder signatures accept optional `efw_grams`, `is_iugr`, `model`, and `t_final` (legacy DV only needs `model`).

### A. Umbilical artery (UA)

* **Radius:** $r_{\text{UA}}$ at $GA_{\text{eff}}$.
* **Flow scaling** (`optimise.py`): model reports combined parallel UA flow; clinical Doppler is single artery:
  $$Q_{\text{single}} = Q_{\text{model}} / 2$$
* **Viscosity:** $\mu_{\text{UA}} = \mu_{\text{healthy}}(GA_{\text{eff}}) \times (1 \text{ or } 0.0055/0.0040 \text{ if IUGR})$

### B. Middle cerebral artery (MCA)

* **Radius:** $r_{\text{MCA}}$ at $GA_{\text{eff}}$.
* **Flow:** model MCA branch flow used directly (no notebook ICA $\times 0.75 \times 0.74312$ scaling in production).
* **Viscosity:** $\mu_{\text{MCA}} = \mu_{\text{healthy}}(GA_{\text{eff}}) \times (1 \text{ or } 0.0030/0.0033 \text{ if IUGR})$
* **Fallback:** $d = 0.25\ \text{cm}$ (`MCA_REFERENCE_DIAMETER_CM`) if radius computation fails.

### C. Aortic isthmus (AoI)

* **Radius:** $r_{\text{ist}}$ at $GA_{\text{eff}}$ via `build_aorta_config("ai", ...)`.
* **Viscosity:** $\mu_{\text{Ao}} = \mu_{\text{healthy}}(GA_{\text{eff}})$ (no IUGR branch).
* **Fallback:** $d = 0.395\ \text{cm}$ (`AI_REFERENCE_DIAMETER_CM`).

### D. Descending abdominal aorta (AO2)

* **Radius:** $r_{\text{AbAo}}$ at $GA_{\text{eff}}$ via `build_aorta_config("ao2", ...)`.
* Same Womersley / viscosity treatment as AoI.

### E. Ductus venosus (DV)

No notebook anatomical radius. `build_ductus_venosus_config` delegates to `compute_radius_legacy.py`:

$$A_{\text{model}} = 1.0 \cdot Adv$$
$$A_{GA} = \text{linear interpolate}(GA_{\text{eff}};\ 20\ \text{wk} \to 0.008\ \text{cm}^2,\ 40\ \text{wk} \to 0.04\ \text{cm}^2)$$
$$A_{\text{effective}} = \max(A_{\text{model}}, A_{GA}), \qquad R = \sqrt{A_{\text{effective}} / \pi}$$

When `efw_grams` is set, `resolve_anatomical_ga_weeks` supplies $GA_{\text{eff}}$ for the $A_{GA}$ lower bound.

* **Fallback:** $d = 0.1182916\ \text{cm}$ (`DV_REFERENCE_DIAMETER_CM`).

---

## 5. `flow_to_velocity.py` API

### `VesselConfig`

```python
VesselConfig(name: str, diameter_cm: float, methodology: str)
```

### Core conversion

```python
convert_flow_to_velocity(q_array, vessel_config, hr_bpm=None, kinematic_viscosity_cm2_s=0.04)
convert_velocity_to_flow(v_array, vessel_config, hr_bpm=None, kinematic_viscosity_cm2_s=0.04)
```

### Viscosity helper

```python
resolve_kinematic_viscosity_cm2_s(ga_weeks, vessel, is_iugr=False)
# vessel: "ua" | "mca" | "aorta" | "aoi" | "ai" | "dv"
```

---

## 6. Integration in `optimise.py`

At velocity overlay time (`_compute_velocity_overlays`):

1. **`GA_eff`** — `resolve_anatomical_ga_weeks(PATIENT_GA, efw_grams=PATIENT_EFW)` when EFW is available (`EFW_ecoIMPACT`).
2. **UA** — `build_umbilical_artery_config(ga_weeks, efw_grams=..., is_iugr=...)`; flow halved before conversion.
3. **MCA** — `compute_mca_diameter_cm(ga_weeks, efw_grams=..., is_iugr=...)` wrapped in `VesselConfig(..., methodology="dynamic_womersley")`.
4. **AoI** — `build_aorta_config("ai", ga_weeks=..., efw_grams=..., is_iugr=...)`.
5. **DV** — `build_ductus_venosus_config(ga_weeks=..., efw_grams=..., is_iugr=...)`.
6. **$\nu$ per vessel** — `resolve_kinematic_viscosity_cm2_s(GA_eff, vessel, is_iugr=...)` passed into each `convert_flow_to_velocity` call.
7. **HR** — model period `T` or patient BPM map (`PSV_BPM_BY_METRIC`).

---

## 7. Legacy Poiseuille radii

The previous Poiseuille and resistance-based radius calculation methodology is preserved for rollback in [compute_radius_legacy.py](compute_radius_legacy.py). For full details on the equations, viscosity assumptions, and segment configurations, see the legacy reference guide: [flow_to_velocity_legacy.md](flow_to_velocity_legacy.md).
