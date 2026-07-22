> Part of the public Optimization docs. See [../README.md](../README.md) for the variant map and layout.

# Legacy Flow-to-Velocity Conversion (Poiseuille / Resistance-Based)

This document describes the **legacy** (Poiseuille/resistance-based) vessel radius and diameter calculation logic, which is preserved in [compute_radius_legacy.py](compute_radius_legacy.py) for rollback. 

---

## 1. Umbilical Artery (UA) Legacy Logic

* **Method**: Poiseuille resistance inversion for two parallel arteries.
* **Equation**:
  $$R_{\text{vessel}} = \left(\frac{4 \mu L_{\text{cord}}}{\pi R^4}\right) \frac{1}{n^2} \implies R = \left(\frac{4 \mu L_{\text{cord}}}{\pi R_{\text{vessel}} \cdot n^2}\right)^{1/4}$$
  Since there are two parallel arteries: $n^2 = 2^2 = 4$
  $$R_{\text{UA}} = \left(\frac{\mu L_{\text{cord}}}{\pi R_{\text{vessel}}}\right)^{1/4}$$
* **GA-Dependent Cord Length ($L_{\text{cord}}$)**:
  * $40.0\ \text{cm}$ if $GA < 32.0$ weeks
  * $50.0\ \text{cm}$ if $GA \ge 32.0$ weeks
* **GA-Dependent Blood Viscosity ($\mu$)**:
  * Healthy: $\mu_{\text{healthy}}(GA) = (1.15 + 0.075 \cdot GA) \times 10^{-3}\ \text{Pa}\cdot\text{s}$
  * IUGR: $\mu_{\text{IUGR}}(GA) = \mu_{\text{healthy}}(GA) \times \frac{0.0055}{0.0040}$ (plateau ratio)
* **Model Parameter**: `Parameters.Rua` (fallback `Parameters.R_L_ub`)

---

## 2. Middle Cerebral Artery (MCA) Legacy Logic

* **Method**: Poiseuille resistance inversion of single internal carotid artery (ICA) branch as a proxy for MCA.
* **Equation**:
  $$R_{\text{vessel}} = \frac{8 \mu L}{\pi R^4} \implies R = \left(\frac{8 \mu L}{\pi R_{\text{vessel}}}\right)^{1/4}$$
* **GA-Dependent Length ($L$)**:
  * $1.1\ \text{cm}$ if $GA < 32.0$ weeks
  * $1.5\ \text{cm}$ if $GA \ge 32.0$ weeks
* **GA-Dependent Blood Viscosity ($\mu$)**:
  * Healthy: $\mu_{\text{healthy}}(GA)$
  * IUGR: $\mu_{\text{IUGR}}(GA) = \mu_{\text{healthy}}(GA) \times \frac{0.0030}{0.0033}$ (plateau ratio)
* **Model Parameter**: `Parameters.R_L_ICA` (Left) or `Parameters.R_R_ICA` (Right)

---

## 3. Ductus Venosus (DV) Legacy Logic (Vena Contracta)

* **Method**: Geometric area-to-radius conversion assuming a Vena Contracta area coefficient of **0.7**.
* **Equation**:
  $$A_{\text{effective}} = 0.7 \cdot A_{\text{model}} \implies R_{\text{DV}} = \sqrt{\frac{0.7 \cdot A_{\text{model}}}{\pi}}$$
* **Model Parameter**: `Parameters.Adv`

---

## 4. Aorta Legacy Logic

* **Method**: Poiseuille resistance inversion utilizing implicit segment lengths (except for segment `ao2` / Descending Aorta, which uses an area proxy).
* **Segment specifications**:
  * **Ascending Aorta (`aa`/`lvo`)**: $L = 4.41728\ \text{cm}$, parameter `Parameters.Raa`
  * **Proximal Arch (`aaa`)**: $L = 0.883129\ \text{cm}$, parameter `Parameters.RaAoA`
  * **Distal Arch (`daa`)**: $L = 1.12403\ \text{cm}$, parameter `Parameters.RdAoA`
  * **Aortic Isthmus (`ai`/`isthmus`)**: $L = 0.160163\ \text{cm}$, parameter `Parameters.Risthm`
  * **Descending/Abdominal Aorta (`ao2`/`ao`/`descending`)**: Geometric area conversion from model valve area parameter `Parameters.Aao` without viscosity/length dependencies:
    $$R = \sqrt{\frac{A_{\text{ao}}}{\pi}}$$
