# Sensitivity Analysis Parameter Constraints Report

This document details the physiological and structural constraints applied to parameters during the sensitivity analyses (SA) in the `SA` folder, verified against the results in the `results_morris_then_sobol` and `results_sobol_only` runs.

## Summary of Constraint Types
To maintain physiological realism and prevent the generation of physically impossible states during sampling, several types of constraints were enforced:

1. **R-C Coupling Constraint (`RC_coupling`)**:
   - **Concept**: Applied to large blood vessels (with `tau_type = 'VESSEL'`). Resistance ($R$) and Compliance ($C$) are coupled such that the time constant $\tau = R \times C$ remains constant. When the sampler proposes a change to $R$ by a multiplier, the corresponding $C$ is adjusted inversely to maintain $\tau$.
   - **Exclusion**: Organ microvascular beds (with `tau_type = 'ORGAN'`) are excluded from this coupling, allowing their resistance and compliance to vary independently.

2. **Symmetry Constraint (`symmetry_LR`)**:
   - **Concept**: Left-right anatomical structures (such as cerebral and upper body arteries/veins) are constrained to have approximately symmetric values within a small tolerance (±5.0%). This prevents unphysiological asymmetrical brain or arm perfusions. In sampling, the average multiplier of the pair is applied to both parameters.

3. **Scale Together Constraint (`scale_together`)**:
   - **Concept**: Groups of related parameters are scaled as a single unit (using the same multiplier). This is used for ventricular and atrial unstressed volumes, and heart wall volumes, so they increase or decrease proportionally.

4. **Hierarchy Constraint (`hierarchy`)**:
   - **Concept**: Establishes mathematical inequalities between parameters (e.g., $Aao > Apv$ for aortic vs pulmonary valve areas under fetal conditions, or parameters relative to cardiac cycle period $T$). If a sample violates the ordering, the values are swapped or corrected with a safety margin.

5. **Sum Equality Constraint (`sum_equality`)**:
   - **Concept**: Enforces additive relations, such as non-contractile mid-wall area of chambers being equal to the sum of their constituent parts (e.g., $Amdead\_la = Ami + Apv$).

6. **Approximation Constraint (`approximation`)**:
   - **Concept**: Ensures parameters remain close to each other (e.g., Mitral Valve Area $Ami$ and Tricuspid Valve Area $Atr$).

7. **Temporal Ratio & Sum Limit (`temporal_ratio`, `temporal_sum_limit`)**:
   - **Concept**: Enforces timing constraints on the cardiac cycle. For instance, the sum of contraction start times and durations ($sact + p\_tact$) must be strictly less than the total cardiac cycle period ($T$).

## Applied Constraints by Parameter
Below is the list of parameters and their specific constraints:

| Parameter | Group / Subgroup | Description | Applied Constraints & Values |
| --- | --- | --- | --- |
| `Parameters.Aao` | 2. VALVES / Valve Area | Area Aortic | Hierarchy (`Aao` > `Apv`)<br>Hierarchy (enforced: `Parameters.Aao > Parameters.Apv`) |
| `Parameters.Adv` | 3. SHUNTS / Ductus Venosus | Area Ductus Venosus | None (Independent) |
| `Parameters.Amdead_la` | 1. HEART / Heart Property | Area Dead LA | Sum Equality (`Amdead_la` = Ami + Apv) |
| `Parameters.Amdead_lv` | 1. HEART / Heart Property | Area Dead LV | Sum Equality (`Amdead_lv` = Ami + Aao) |
| `Parameters.Amdead_ra` | 1. HEART / Heart Property | Area Dead RA | Sum Equality (`Amdead_ra` = Atri + Afo) |
| `Parameters.Amdead_rv` | 1. HEART / Heart Property | Area Dead RV | Sum Equality (`Amdead_rv` = Atr + Apv) |
| `Parameters.Ami` | 2. VALVES / Valve Area | Area Mitral | Approximation (`Ami` ≈ `Atr`) |
| `Parameters.Amref_la` | 1. HEART / Heart Property | Area Ref LA | None (Independent) |
| `Parameters.Amref_lv` | 1. HEART / Heart Property | Area Ref LV | None (Independent) |
| `Parameters.Amref_ra` | 1. HEART / Heart Property | Area Ref RA | None (Independent) |
| `Parameters.Amref_rv` | 1. HEART / Heart Property | Area Ref RV | None (Independent) |
| `Parameters.Apv` | 2. VALVES / Valve Area | Area Pulmonary | Hierarchy (`Aao` > `Apv`)<br>Hierarchy (enforced: `Parameters.Aao > Parameters.Apv`) |
| `Parameters.Atr` | 2. VALVES / Valve Area | Area Tricuspid | Approximation (`Atr` ≈ `Ami`) |
| `Parameters.B_param` | 4. PLACENTA / Geom | Placenta Parameter B | None (Independent) |
| `Parameters.BdAoA` | 3. SHUNTS / Ductus Art. | Geom DA/Arch | None (Independent) |
| `Parameters.Bda` | 3. SHUNTS / Ductus Art. | Geom Param DA | None (Independent) |
| `Parameters.Bisthm` | 12. AORTA / Geometry | Geom Isthmus | None (Independent) |
| `Parameters.Bmpa` | 13. PULM ART / Trunk | Geom Main Pulm Art | None (Independent) |
| `Parameters.C0` | 1. HEART / Constant | Cardiac Constant | None (Independent) |
| `Parameters.C_L_CCA` | 6/7. BRAIN (L) / Cerebral | Comp Com Carotid Left | Symmetry L/R (counterpart: `Palameters.C_L_CCA`, tol: 5.0%)<br>Symmetry L/R (enforced: `Parameters.C_R_CCA`, L≈R (±5.0%)) |
| `Parameters.C_L_ICA` | 6/7. BRAIN (L) / Cerebral | Comp Int Carotid Left | Symmetry L/R (counterpart: `Palameters.C_L_ICA`, tol: 5.0%)<br>Symmetry L/R (enforced: `Parameters.C_R_ICA`, L≈R (±5.0%)) |
| `Parameters.C_L_SC` | 8/9. ARMS (L) / Upper Limb | Comp Subclavian Left | Symmetry L/R (counterpart: `Palameters.C_L_SC`, tol: 5.0%)<br>Symmetry L/R (enforced: `Parameters.C_R_SC`, L≈R (±5.0%)) |
| `Parameters.C_L_br` | 5. LUNGS / Bronchial (L) | Comp Bronchial Left | None (Independent) |
| `Parameters.C_L_ub` | 8/9. ARMS (L) / Upper Limb | Comp Upper Body L | Symmetry L/R (counterpart: `Palameters.C_L_ub`, tol: 5.0%)<br>Symmetry L/R (enforced: `Parameters.C_R_ub`, L≈R (±5.0%)) |
| `Parameters.C_R_CCA` | 6/7. BRAIN (R) / Cerebral | Comp Com Carotid Right | Symmetry L/R (counterpart: `Palameters.C_R_CCA`, tol: 5.0%)<br>Symmetry L/R (enforced: `Parameters.C_L_CCA`, L≈R (±5.0%)) |
| `Parameters.C_R_ICA` | 6/7. BRAIN (R) / Cerebral | Comp Int Carotid Right | Symmetry L/R (counterpart: `Palameters.C_R_ICA`, tol: 5.0%)<br>Symmetry L/R (enforced: `Parameters.C_L_ICA`, L≈R (±5.0%)) |
| `Parameters.C_R_SC` | 8/9. ARMS (R) / Upper Limb | Comp Subclavian Right | Symmetry L/R (counterpart: `Palameters.C_R_SC`, tol: 5.0%)<br>Symmetry L/R (enforced: `Parameters.C_L_SC`, L≈R (±5.0%)) |
| `Parameters.C_R_br` | 5. LUNGS / Bronchial (R) | Comp Bronchial Right | None (Independent) |
| `Parameters.C_R_ub` | 8/9. ARMS (R) / Upper Limb | Comp Upper Body R | Symmetry L/R (counterpart: `Palameters.C_R_ub`, tol: 5.0%)<br>Symmetry L/R (enforced: `Parameters.C_L_ub`, L≈R (±5.0%)) |
| `Parameters.CaAoA` | 12. AORTA / Arch | Comp Aortic Arch A | RC Coupling (coupled with `Parameters.RaAoA`, tau_constant (R*C preserved)) |
| `Parameters.Caa` | 12. AORTA / Wall | Comp Ascending Aorta | RC Coupling (coupled with `Parameters.Raa`, tau_constant (R*C preserved)) |
| `Parameters.Cao1` | 12. AORTA / Wall | Comp Aorta 1 | RC Coupling (coupled with `Parameters.Rdtao`, tau_constant (R*C preserved)) |
| `Parameters.Cao2` | 12. AORTA / Wall | Comp Aorta 2 | RC Coupling (coupled with `Parameters.Rdaao`, tau_constant (R*C preserved)) |
| `Parameters.Cbct` | 12. AORTA / Arch | Comp Brachiocephalic | RC Coupling (coupled with `Parameters.Rbct`, tau_constant (R*C preserved)) |
| `Parameters.CdAoA` | 3. SHUNTS / Ductus Art. | Compliance DA/Arch | RC Coupling (coupled with `Parameters.RdAoA`, tau_constant (R*C preserved)) |
| `Parameters.Cfoo` | 4. PLACENTA / Compliance | Proximal Compliance | RC Coupling (coupled with `Parameters.Rplac_prox`, tau_constant (R*C preserved)) |
| `Parameters.Che` | 15. ABDOMEN / Organs | Comp Hepatic? | None (Independent) |
| `Parameters.Cinte` | 15. ABDOMEN / Organs | Comp Intestine | None (Independent) |
| `Parameters.Cisthm` | 12. AORTA / Geometry | Comp Isthmus | None (Independent) |
| `Parameters.Civc` | 14. VEINS / Systemic Return | Comp Inf Vena Cava | RC Coupling (coupled with `Parameters.Rivc`, tau_constant (R*C preserved)) |
| `Parameters.Ckid` | 15. ABDOMEN / Organs | Comp Kidney | None (Independent) |
| `Parameters.Cleg` | 11. LEGS / Lower Limb | Comp Legs | None (Independent) |
| `Parameters.Clung` | 5. LUNGS / Vasculature | Lung Compliance | None (Independent) |
| `Parameters.Cpa` | 13. PULM ART / Trunk | Comp Pulmonary Art | RC Coupling (coupled with `Parameters.Rpa`, tau_constant (R*C preserved)) |
| `Parameters.Cplac` | 4. PLACENTA / Compliance | Placenta Compliance | RC Coupling (coupled with `Parameters.Rplac`, tau_constant (R*C preserved)) |
| `Parameters.Csvc` | 14. VEINS / Systemic Return | Comp Sup Vena Cava | RC Coupling (coupled with `Parameters.Rsvc`, tau_constant (R*C preserved)) |
| `Parameters.Cua` | 4. PLACENTA / Compliance | Umbilical Artery Comp | RC Coupling (coupled with `Parameters.Rua`, tau_constant (R*C preserved)) |
| `Parameters.Cuv` | 4. PLACENTA / Compliance | Umbilical Vein Comp | RC Coupling (coupled with `Parameters.Ruv`, tau_constant (R*C preserved)) |
| `Parameters.Kdv_fo` | 3. SHUNTS / Foramen Ovale | Coeff DV to FO | None (Independent) |
| `Parameters.Kdv_ra` | 3. SHUNTS / Ductus Venosus | Coeff DV to RA | None (Independent) |
| `Parameters.L_L_CCA` | 6/7. BRAIN (L) / Cerebral | Inertia Com Carotid L | Symmetry L/R (counterpart: `Palameters.L_L_CCA`, tol: 5.0%)<br>Symmetry L/R (enforced: `Parameters.L_R_CCA`, L≈R (±5.0%)) |
| `Parameters.L_L_ICA` | 6/7. BRAIN (L) / Cerebral | Inertia Int Carotid L | Symmetry L/R (counterpart: `Palameters.L_L_ICA`, tol: 5.0%)<br>Symmetry L/R (enforced: `Parameters.L_R_ICA`, L≈R (±5.0%)) |
| `Parameters.L_L_SC` | 8/9. ARMS (L) / Upper Limb | Inertia Subclavian L | Symmetry L/R (counterpart: `Palameters.L_L_SC`, tol: 5.0%)<br>Symmetry L/R (enforced: `Parameters.L_R_SC`, L≈R (±5.0%)) |
| `Parameters.L_R_CCA` | 6/7. BRAIN (R) / Cerebral | Inertia Common Carotid Right | Symmetry L/R (enforced: `Parameters.L_L_CCA`, L≈R (±5.0%)) |
| `Parameters.L_R_CCO` | 6/7. BRAIN (R) / Cerebral | Inertia Com Carotid R | Symmetry L/R (counterpart: `Palameters.L_R_CCO`, tol: 5.0%) |
| `Parameters.L_R_ICA` | 6/7. BRAIN (R) / Cerebral | Inertia Int Carotid R | Symmetry L/R (counterpart: `Palameters.L_R_ICA`, tol: 5.0%)<br>Symmetry L/R (enforced: `Parameters.L_L_ICA`, L≈R (±5.0%)) |
| `Parameters.L_R_SC` | 8/9. ARMS (R) / Upper Limb | Inertia Subclavian R | Symmetry L/R (counterpart: `Palameters.L_R_SC`, tol: 5.0%)<br>Symmetry L/R (enforced: `Parameters.L_L_SC`, L≈R (±5.0%)) |
| `Parameters.L_min_ao` | 2. VALVES / Valve Inertia | Inertia Aortic | None (Independent) |
| `Parameters.L_min_fo` | 2. VALVES / Valve Inertia | Inertia Foramen Ovale | None (Independent) |
| `Parameters.L_min_mi` | 2. VALVES / Valve Inertia | Inertia Mitral | None (Independent) |
| `Parameters.L_min_pv` | 2. VALVES / Valve Inertia | Inertia Pulmonary | None (Independent) |
| `Parameters.L_min_tr` | 2. VALVES / Valve Inertia | Inertia Tricuspid | None (Independent) |
| `Parameters.L_param` | 4. PLACENTA / Geom | Placenta Parameter L | None (Independent) |
| `Parameters.LaAoA` | 12. AORTA / Arch | Inertia Aortic Arch A | None (Independent) |
| `Parameters.Laa` | 12. AORTA / Wall | Inertia Asc Aorta | None (Independent) |
| `Parameters.Lbct` | 12. AORTA / Arch | Inertia Brachioceph | None (Independent) |
| `Parameters.LdAoA` | 3. SHUNTS / Ductus Art. | Inertia DA to Arch | None (Independent) |
| `Parameters.Lda` | 3. SHUNTS / Ductus Art. | Inertia Ductus Art | None (Independent) |
| `Parameters.Ldv` | 3. SHUNTS / Ductus Venosus | Inertia Ductus Venosus | None (Independent) |
| `Parameters.Listhm` | 12. AORTA / Geometry | Length Isthmus | None (Independent) |
| `Parameters.Lpa` | 13. PULM ART / Trunk | Inertia Pulmonary Art | None (Independent) |
| `Parameters.Lscini` | 1. HEART / Heart Property | Sarcomere Init Length | None (Independent) |
| `Parameters.Ps_Coronary` | 16. CORONARY / Perfusion | P Setpoint Coronary | None (Independent) |
| `Parameters.R0_Coronary` | 16. CORONARY / Perfusion | Res Coronary 0 | None (Independent) |
| `Parameters.R_L_CCA` | 6/7. BRAIN (L) / Cerebral | Res Com Carotid Left | Symmetry L/R (counterpart: `Palameters.R_L_CCA`, tol: 5.0%)<br>Symmetry L/R (enforced: `Parameters.R_R_CCA`, L≈R (±5.0%)) |
| `Parameters.R_L_ICA` | 6/7. BRAIN (L) / Cerebral | Res Int Carotid Left | Symmetry L/R (counterpart: `Palameters.R_L_ICA`, tol: 5.0%)<br>Symmetry L/R (enforced: `Parameters.R_R_ICA`, L≈R (±5.0%)) |
| `Parameters.R_L_SC` | 8/9. ARMS (L) / Upper Limb | Res Subclavian Left | Symmetry L/R (counterpart: `Palameters.R_L_SC`, tol: 5.0%)<br>Symmetry L/R (enforced: `Parameters.R_R_SC`, L≈R (±5.0%)) |
| `Parameters.R_L_br` | 5. LUNGS / Bronchial (L) | Res Bronchial Left | None (Independent) |
| `Parameters.R_L_br_p` | 5. LUNGS / Bronchial (L) | Res Bronchial Prox L | None (Independent) |
| `Parameters.R_L_ub` | 8/9. ARMS (L) / Upper Limb | Res Upper Body L | Symmetry L/R (counterpart: `Palameters.R_L_ub`, tol: 5.0%)<br>Symmetry L/R (enforced: `Parameters.R_R_ub`, L≈R (±5.0%)) |
| `Parameters.R_L_ub_p` | 8/9. ARMS (L) / Upper Limb | Res UB Proximal L | Symmetry L/R (counterpart: `Palameters.R_L_ub_p`, tol: 5.0%)<br>Symmetry L/R (enforced: `Parameters.R_R_ub_p`, L≈R (±5.0%)) |
| `Parameters.R_R_CCA` | 6/7. BRAIN (R) / Cerebral | Res Com Carotid Right | Symmetry L/R (counterpart: `Palameters.R_R_CCA`, tol: 5.0%)<br>Symmetry L/R (enforced: `Parameters.R_L_CCA`, L≈R (±5.0%)) |
| `Parameters.R_R_ICA` | 6/7. BRAIN (R) / Cerebral | Res Int Carotid Right | Symmetry L/R (counterpart: `Palameters.R_R_ICA`, tol: 5.0%)<br>Symmetry L/R (enforced: `Parameters.R_L_ICA`, L≈R (±5.0%)) |
| `Parameters.R_R_SC` | 8/9. ARMS (R) / Upper Limb | Res Subclavian Right | Symmetry L/R (counterpart: `Palameters.R_R_SC`, tol: 5.0%)<br>Symmetry L/R (enforced: `Parameters.R_L_SC`, L≈R (±5.0%)) |
| `Parameters.R_R_br` | 5. LUNGS / Bronchial (R) | Res Bronchial Right | None (Independent) |
| `Parameters.R_R_br_p` | 5. LUNGS / Bronchial (R) | Res Bronchial Prox R | None (Independent) |
| `Parameters.R_R_ub` | 8/9. ARMS (R) / Upper Limb | Res Upper Body R | Symmetry L/R (counterpart: `Palameters.R_R_ub`, tol: 5.0%)<br>Symmetry L/R (enforced: `Parameters.R_L_ub`, L≈R (±5.0%)) |
| `Parameters.R_R_ub_p` | 8/9. ARMS (R) / Upper Limb | Res UB Proximal R | Symmetry L/R (counterpart: `Palameters.R_R_ub_p`, tol: 5.0%)<br>Symmetry L/R (enforced: `Parameters.R_L_ub_p`, L≈R (±5.0%)) |
| `Parameters.RaAoA` | 12. AORTA / Arch | Res Aortic Arch A | RC Coupling (coupled with `Parameters.CaAoA`, tau_constant (R*C preserved)) |
| `Parameters.Raa` | 12. AORTA / Wall | Res Ascending Aorta | RC Coupling (coupled with `Parameters.Caa`, tau_constant (R*C preserved)) |
| `Parameters.Rbct` | 12. AORTA / Arch | Res Brachiocephalic | RC Coupling (coupled with `Parameters.Cbct`, tau_constant (R*C preserved)) |
| `Parameters.RdAoA` | 3. SHUNTS / Ductus Art. | Res DA to Aortic Arch | RC Coupling (coupled with `Parameters.CdAoA`, tau_constant (R*C preserved)) |
| `Parameters.Rda` | 3. SHUNTS / Ductus Art. | Resistance Ductus Art | Negative Correlation with `Rdv_fo` |
| `Parameters.Rdaao` | 3. SHUNTS / Ductus Art. | Res DA to Aorta | RC Coupling (coupled with `Parameters.Cao2`, tau_constant (R*C preserved)) |
| `Parameters.Rdtao` | 12. AORTA / Wall | Res Desc Aorta | RC Coupling (coupled with `Parameters.Cao1`, tau_constant (R*C preserved)) |
| `Parameters.Rdv_fo` | 3. SHUNTS / Foramen Ovale | Resistance DV to FO | Negative Correlation with `Rda` |
| `Parameters.Rdv_ra` | 3. SHUNTS / Ductus Venosus | Res DV to RA | None (Independent) |
| `Parameters.Relg` | 11. LEGS / Lower Limb | Res Legs | None (Independent) |
| `Parameters.Rfa` | 4. PLACENTA / Resistance | Fetal Arterioles Res | None (Independent) |
| `Parameters.Rfv` | 14. VEINS / Systemic Return | Res Femoral Vein | None (Independent) |
| `Parameters.Rha` | 15. ABDOMEN / Organs | Res Hepatic Artery | None (Independent) |
| `Parameters.Rhv` | 15. ABDOMEN / Organs | Res Hepatic Vein | None (Independent) |
| `Parameters.Risthm` | 12. AORTA / Geometry | Res Isthmus | None (Independent) |
| `Parameters.Rivc` | 14. VEINS / Systemic Return | Res Inf Vena Cava | RC Coupling (coupled with `Parameters.Civc`, tau_constant (R*C preserved)) |
| `Parameters.Rivc_la` | 14. VEINS / Systemic Return | Res IVC to LA? | None (Independent) |
| `Parameters.Rivc_ra` | 14. VEINS / Systemic Return | Res IVC to RA | None (Independent) |
| `Parameters.Rla` | 1. HEART / Pulmonary Vein | Resistance to LA (Pulm Vein) | None (Independent) |
| `Parameters.Rlung` | 5. LUNGS / Vasculature | Lung Resistance | None (Independent) |
| `Parameters.Rmea` | 15. ABDOMEN / Organs | Res Mesenteric Art | None (Independent) |
| `Parameters.Rpa` | 13. PULM ART / Trunk | Res Pulmonary Art | RC Coupling (coupled with `Parameters.Cpa`, tau_constant (R*C preserved)) |
| `Parameters.Rplac` | 4. PLACENTA / Resistance | Total Placenta Res | RC Coupling (coupled with `Parameters.Cplac`, tau_constant (R*C preserved)) |
| `Parameters.Rplac_prox` | 4. PLACENTA / Resistance | Proximal Placenta Res | RC Coupling (coupled with `Parameters.Cfoo`, tau_constant (R*C preserved)) |
| `Parameters.Rporv` | 3. SHUNTS / Foramen Ovale | Res. Portal/FO Valve | Negative Correlation with `Rda` |
| `Parameters.Rrea` | 15. ABDOMEN / Organs | Res Renal Artery | None (Independent) |
| `Parameters.Rrev` | 15. ABDOMEN / Organs | Res Renal Vein | None (Independent) |
| `Parameters.Rsvc` | 14. VEINS / Systemic Return | Res Sup Vena Cava | RC Coupling (coupled with `Parameters.Csvc`, tau_constant (R*C preserved)) |
| `Parameters.Rua` | 4. PLACENTA / Resistance | Umbilical Artery Res | RC Coupling (coupled with `Parameters.Cua`, tau_constant (R*C preserved)) |
| `Parameters.Ruv` | 4. PLACENTA / Resistance | Umbilical Vein Res | RC Coupling (coupled with `Parameters.Cuv`, tau_constant (R*C preserved)) |
| `Parameters.T` | 1. HEART / Timing | Cardiac Cycle Period | None (Independent) |
| `Parameters.Vla0` | 1. HEART / Unstressed Vol | V0 Left Atrium | Scale Together (scaled as one unit (n=4)) |
| `Parameters.Vlv0` | 1. HEART / Unstressed Vol | V0 Left Ventricle | Approximation (`Vlv0` ≈ `Vrv0`)<br>Scale Together (scaled as one unit (n=4)) |
| `Parameters.Vra0` | 1. HEART / Unstressed Vol | V0 Right Atrium | Symmetry L/R (counterpart: `Palameters.Vla0`, tol: 5.0%)<br>Scale Together (scaled as one unit (n=4)) |
| `Parameters.Vrv0` | 1. HEART / Unstressed Vol | V0 Right Ventricle | Approximation (`Vrv0` ≈ `Vlv0`)<br>Scale Together (scaled as one unit (n=4)) |
| `Parameters.Vwall_la` | 1. HEART / Heart Property | Wall Volume LA | Scale Together (scaled as one unit (n=3)) |
| `Parameters.Vwall_lv` | 1. HEART / Heart Property | Wall Volume LV | Scale Together (scaled as one unit (n=3)) |
| `Parameters.Vwall_ra` | 1. HEART / Heart Property | Wall Volume RA | Scale Together (scaled as one unit (n=3)) |
| `Parameters.Vwall_rv` | 1. HEART / Heart Property | Wall Volume RV | None (Independent) |
| `Parameters.delay_la` | 1. HEART / Timing | Delay Left Atrium | Temporal Ratio (`Parameters.delay_la` relative to `Parameters.T`)<br>Approximation (`delay_ra` ≈ `delay_la`) |
| `Parameters.delay_lv` | 1. HEART / Timing | Delay Left Ventricle | Temporal Ratio (`Parameters.delay_lv` relative to `Parameters.T`)<br>Approximation (`delay_rv` ≈ `delay_lv`) |
| `Parameters.delay_ra` | 1. HEART / Timing | Delay Right Atrium | Temporal Ratio (`Parameters.delay_ra` relative to `Parameters.T`)<br>Approximation (`delay_ra` ≈ `delay_la`) |
| `Parameters.delay_rv` | 1. HEART / Timing | Delay Right Ventricle | Temporal Ratio (`Parameters.delay_rv` relative to `Parameters.T`)<br>Approximation (`delay_rv` ≈ `delay_lv`) |
| `Parameters.kS_a` | 1. HEART / Stiffness | Stiffness Slope Atria | Hierarchy (`kS_a` < `kS_v`) |
| `Parameters.kS_v` | 1. HEART / Stiffness | Stiffness Slope Ventricle | Hierarchy (`kS_v` > `kS_a`) |
| `Parameters.k_Coronary` | 16. CORONARY / Perfusion | Gain Coronary | None (Independent) |
| `Parameters.n_Coronary` | 16. CORONARY / Perfusion | Exp Coronary | None (Independent) |
| `Parameters.p_tact_a` | 1. HEART / Activation | Time Activation Atria | Temporal Sum Limit (`Parameters.sact_a + Parameters.p_tact_a` < `Parameters.T`)<br>Hierarchy (`p_tact_a` < `T`) |
| `Parameters.p_tact_v` | 1. HEART / Activation | Time Activation Ventricle | Temporal Sum Limit (`Parameters.sact_v + Parameters.p_tact_v` < `Parameters.T`)<br>Hierarchy (`p_tact_v` < `T`) |
| `Parameters.p_trise_a` | 1. HEART / Elastance Shape | Time Rise Atria | None (Independent) |
| `Parameters.p_trise_v` | 1. HEART / Elastance Shape | Time Rise Ventricle | None (Independent) |
| `Parameters.sact_a` | 1. HEART / Activation | Start Activation Atria | Temporal Sum Limit (`Parameters.sact_a + Parameters.p_tact_a` < `Parameters.T`)<br>Hierarchy (`p_tact_a` < `T`) |
| `Parameters.sact_v` | 1. HEART / Activation | Start Activation Ventricles | Temporal Sum Limit (`Parameters.sact_v + Parameters.p_tact_v` < `Parameters.T`)<br>Hierarchy (`p_tact_v` < `T`) |

## Validation / Logged Constraints in Results
The constraint enforcement was identical in both `results_morris_then_sobol` and `results_sobol_only`. The following specific constraints were logged as successfully applied during sampling:

### 1. Active R-C Coupled Vessel Pairs
The time constant $\tau = R \times C$ was preserved for the following 13 vessel pairs:
- **Vessel Segment / Group**: 12. AORTA - tau_constant (R*C preserved)
  - Parameters: `Parameters.RdAoA` and `Parameters.CdAoA`
- **Vessel Segment / Group**: 4. PLACENTA - tau_constant (R*C preserved)
  - Parameters: `Parameters.Rplac` and `Parameters.Cplac`
- **Vessel Segment / Group**: 4. PLACENTA - tau_constant (R*C preserved)
  - Parameters: `Parameters.Rplac_prox` and `Parameters.Cfoo`
- **Vessel Segment / Group**: 4. PLACENTA - tau_constant (R*C preserved)
  - Parameters: `Parameters.Rua` and `Parameters.Cua`
- **Vessel Segment / Group**: 4. PLACENTA - tau_constant (R*C preserved)
  - Parameters: `Parameters.Ruv` and `Parameters.Cuv`
- **Vessel Segment / Group**: 12. AORTA - tau_constant (R*C preserved)
  - Parameters: `Parameters.Rdaao` and `Parameters.Cao2`
- **Vessel Segment / Group**: 12. AORTA - tau_constant (R*C preserved)
  - Parameters: `Parameters.Raa` and `Parameters.Caa`
- **Vessel Segment / Group**: 12. AORTA - tau_constant (R*C preserved)
  - Parameters: `Parameters.Rdtao` and `Parameters.Cao1`
- **Vessel Segment / Group**: 12. AORTA - tau_constant (R*C preserved)
  - Parameters: `Parameters.Rbct` and `Parameters.Cbct`
- **Vessel Segment / Group**: 12. AORTA - tau_constant (R*C preserved)
  - Parameters: `Parameters.RaAoA` and `Parameters.CaAoA`
- **Vessel Segment / Group**: 13. PULM ART - tau_constant (R*C preserved)
  - Parameters: `Parameters.Rpa` and `Parameters.Cpa`
- **Vessel Segment / Group**: 14. VEINS - tau_constant (R*C preserved)
  - Parameters: `Parameters.Rivc` and `Parameters.Civc`
- **Vessel Segment / Group**: 14. VEINS - tau_constant (R*C preserved)
  - Parameters: `Parameters.Rsvc` and `Parameters.Csvc`

### 2. Active Scale Together Groups
- `Parameters.Vla0`, `Parameters.Vlv0`, `Parameters.Vra0`, `Parameters.Vrv0`: scaled as one unit (n=4)
- `Parameters.Vwall_la`, `Parameters.Vwall_lv`, `Parameters.Vwall_ra`: scaled as one unit (n=3)

### 3. Active Symmetry L/R Enforcements (±5.0%)
Symmetry was enforced on the following Left/Right pairs (making their values equal to their average):
- `Parameters.R_R_ICA` <--> `Parameters.R_L_ICA` (L≈R (±5.0%))
- `Parameters.R_R_CCA` <--> `Parameters.R_L_CCA` (L≈R (±5.0%))
- `Parameters.C_R_ICA` <--> `Parameters.C_L_ICA` (L≈R (±5.0%))
- `Parameters.C_R_CCA` <--> `Parameters.C_L_CCA` (L≈R (±5.0%))
- `Parameters.L_R_ICA` <--> `Parameters.L_L_ICA` (L≈R (±5.0%))
- `Parameters.L_R_CCA` <--> `Parameters.L_L_CCA` (L≈R (±5.0%))
- `Parameters.R_R_SC` <--> `Parameters.R_L_SC` (L≈R (±5.0%))
- `Parameters.C_R_SC` <--> `Parameters.C_L_SC` (L≈R (±5.0%))
- `Parameters.L_R_SC` <--> `Parameters.L_L_SC` (L≈R (±5.0%))
- `Parameters.R_R_ub` <--> `Parameters.R_L_ub` (L≈R (±5.0%))
- `Parameters.C_R_ub` <--> `Parameters.C_L_ub` (L≈R (±5.0%))
- `Parameters.R_R_ub_p` <--> `Parameters.R_L_ub_p` (L≈R (±5.0%))

### 4. Active Hierarchy Enforcements
- Enforced: `Parameters.Aao > Parameters.Apv`
- Enforced: `Parameters.Aao > Parameters.Apv`