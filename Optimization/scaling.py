from typing import Dict, List, Tuple, Optional, Any
import numpy as np
import math

def normalized_to_absolute(
    x_norm: np.ndarray,
    param_names: List[str],
    nominal_values: Dict[str, float],
    bounds_mult: Dict[str, Tuple[float, float]],
) -> np.ndarray:
    """Map CMA-ES vector to absolute values without hard bounds."""
    abs_vals = []
    for i, pname in enumerate(param_names):
        nom = nominal_values[pname]
        lo_m, hi_m = bounds_mult[pname]
        lo_abs = nom * lo_m
        hi_abs = nom * hi_m
        val = lo_abs + float(x_norm[i]) * (hi_abs - lo_abs)
        abs_vals.append(val)
    return np.array(abs_vals)

def _absolute_to_normalized(
    abs_values: np.ndarray,
    param_names: List[str],
    nominal_values: Dict[str, float],
    bounds_mult: Dict[str, Tuple[float, float]],
) -> np.ndarray:
    x_norm = np.zeros(len(param_names), dtype=np.float64)
    for i, pname in enumerate(param_names):
        nom = nominal_values[pname]
        lo_m, hi_m = bounds_mult[pname]
        lo_abs = nom * lo_m
        hi_abs = nom * hi_m
        if hi_abs > lo_abs:
            x_norm[i] = (abs_values[i] - lo_abs) / (hi_abs - lo_abs)
        else:
            x_norm[i] = 0.5
    return x_norm



# ---------------------------------------------------------------------------
# Physiological scaling (from scaling_mireia/scaling.py)
# ---------------------------------------------------------------------------

# Brain
BRAIN_R = {"R_R_br", "R_L_br", "R_R_br_p", "R_L_br_p"}
BRAIN_C = {"C_R_br", "C_L_br"}

# Lungs
LUNG_R = {"Rlung"}
LUNG_C = {"Clung"}

# Ductus venosus
DV_R = {"Rdv_ra", "Rdv_fo"}
DV_L = {"Ldv"}

# Ductus arteriosus
DA_R = {"Rda"}
DA_L = {"Lda"}

# Foramen ovale (only D is scaled)
FO_D = {"Dfo"}

# Placenta
PLAC_R = {"Rplac", "Rplac_prox"}
PLAC_C = {"Cplac", "Cplacprox"}

# Resistance of the rest of the body
R_SCALE = {
"Raa","RaAoA","RdAoA","Rpa","Rla","Rsvc","Ruv","Rivc","Rbct",
"R_R_SC","R_L_SC","R_R_ICA","R_L_ICA","Risthm","Rdtao",
"Rrev","Rporv","Rfv","Rua","Rhv",
"R_R_ub","R_L_ub","R_R_CCA","R_L_CCA", "Rdaao",
"R_R_ub_p","R_L_ub_p","Rfa",
"Rha","Rivc_ra","Rivc_la","Rmea","Relg","R0_Coronary",
"Rrea"
}

# Compliance of the rest of the body
C_SCALE = {
"Caa","CaAoA","CdAoA","Cpa","Csvc","Cao2","Cuv","Civc",
"Cbct","C_R_SC","C_R_ICA","C_L_ICA","C_L_SC","Cisthm","Cao1",
"Ckid","Cinte","Cleg","Cua","Che",
"C_R_ub","C_R_CCA","C_L_CCA","C_L_ub"
}

# Inertia of the rest of the body
L_SCALE = {
"Laa","LaAoA","LdAoA","Lpa","Lbct","L_R_SC","L_R_ICA","L_L_ICA",
"L_L_SC","Listhm","L_L_CCA","L_R_CCO"
}

# Wall volumes
V_SCALE = {
"Vwall_la","Vwall_lv","Vwall_ra","Vwall_rv"
}

# Unstressed volumes
V0_SCALE = {
"Vla0","Vlv0","Vra0","Vrv0"
}

# Reference areas
A_SCALE_R = {
"Amref_ra","Amref_rv"
}
A_SCALE_L = {
"Amref_la","Amref_lv"
}

# Valves areas
A_VALVE_SCALE = {
"Ami", "Atr", "Aao", "Apv", "Adv", "Afo", "Amdead_ra", "Amdead_la", "Atrdead_rv", "Atrdead_lv"
}

# Stress
STRESS_SCALE = {
"spas_a", "sact_a", "spas_v"
}

STRESS_SCALE_V = {
"sact_v"
}

# B parameters
B_SCALE = {
"BdAoA", "Bisthm", "Bmpa", "Bda"
}

# Time
T_SCALE = {
"p_tact_a", "p_tact_v"
}

T_DECAY_SCALE = {
"p_td_a", "p_td_v"
}

# Aorta
R_A_SCALE = {
"Raa", "RaAoA", "RdAoA"
}

C_A_SCALE = {
"Caa", "CaAoA", "CdAoA"
}

# Pulmonary artery
R_PA_SCALE = {
"Rpa"
}

C_PA_SCALE = {
"Cpa"
}


SCALING_WEIGHT_G = None

def placenta_weight(GA_weeks, FW):
    t_days = GA_weeks * 7.0
    beta = 0.75
    alpha = 247.97 * (t_days ** -0.97)
    return alpha * (FW ** beta)


def scale_parameter_placenta(m, comp, var, b, GA, GA_ref=36, weight_g=None):
    global SCALING_WEIGHT_G
    active_weight = resolve_scaling_weight(GA=GA, weight_g=weight_g if weight_g is not None else SCALING_WEIGHT_G)
    ref_weight = fetal_weight(GA_ref)
    PW = placenta_weight(GA, active_weight)/1000
    PW0 = placenta_weight(GA_ref, ref_weight)/1000

    Y0 = m.getConstant(comp, var)
    Y = Y0 * (PW / PW0) ** b

    m.setConstantOrState0(comp, var, Y)

def fetal_weight(GA):
    """
    GA in weeks
    Returns fetal weight in grams
    """
    return 10**(0.2508 + 0.1458*GA - 0.0016*GA**2)


def resolve_scaling_weight(GA=None, weight_g=None):
    """Return the fetal weight used for scaling.

    Prefer an observed EFW if provided; otherwise estimate from GA.
    """
    if weight_g is not None:
        return float(weight_g)
    if GA is None:
        raise ValueError("Either GA or weight_g must be provided for scaling")
    return float(fetal_weight(GA))


def scaling_param_weight(weight, ref_param, b, reference_weight_g=2666.86):
    """Scale a reference parameter with fetal weight.

    `ref_param` is the reference parameter value (e.g., baseline volume),
    `weight` is fetal weight in grams, and `b` is the exponent.
    The default reference weight is kept to match the colleague's original script.
    """
    return ref_param * (weight / reference_weight_g) ** b

def scale_parameter(m, comp, var, b, GA, GA_ref=36, weight_g=None):
    global SCALING_WEIGHT_G
    W = resolve_scaling_weight(GA=GA, weight_g=weight_g if weight_g is not None else SCALING_WEIGHT_G) / 1000
    W0 = fetal_weight(GA_ref)/1000

    if hasattr(m, 'statesNames') and (comp, var) in m.statesNames:
        Y0 = m.states0[m.statesNames[(comp, var)]]
    else:
        Y0 = m.getConstant(comp, var)
    Y = Y0 * (W / W0) ** b

    m.setConstantOrState0(comp, var, Y)

def is_foo(var):
    return 'foo' in var.lower()

def is_volume_initial_variable(var):
    return var == 'V' or var == 'Vcav' or var.endswith('_init')

def apply_full_scaling(m, GA, weight_g=None):

    global SCALING_WEIGHT_G
    SCALING_WEIGHT_G = resolve_scaling_weight(GA=GA, weight_g=weight_g)
    weight = SCALING_WEIGHT_G

    for comp, var in m.getAllNames():

        # Scale initial chamber volumes using the same GA-dependent rules
        # used in `escalat.py` (more nuanced than simple b=1.0).
        if is_volume_initial_variable(var) and comp in ("LV", "RV", "LA", "RA"):
            # choose exponent per compartment and GA ranges
            if 22 < GA < 25:
                b_lv = 1.07; b_rv = 1.06; b_la = 1.07; b_ra = 1.06
            elif 25 < GA <= 26:
                b_lv = 1.08; b_rv = 1.05; b_la = 1.08; b_ra = 1.05
            elif 18 < GA <= 22:
                b_lv = 1.02; b_rv = 1.00; b_la = 1.02; b_ra = 1.00
            else:
                b_lv = 1.10; b_rv = 1.05; b_la = 1.10; b_ra = 1.05

            if comp == "LV":
                new_val = scaling_param_weight(weight, 23.5, b_lv)
            elif comp == "RV":
                new_val = scaling_param_weight(weight, 23.5, b_rv)
            elif comp == "LA":
                new_val = scaling_param_weight(weight, 23.5, b_la)
            else:  # RA
                new_val = scaling_param_weight(weight, 23.5, b_ra)

            m.setConstantOrState0(comp, var, new_val)
            continue

        if comp != "Parameters":
            continue

        if is_foo(var):
            continue

        # Brain
        if var in BRAIN_R:
            scale_parameter(m, comp, var, b=-1.1, GA=GA); continue
        if var in BRAIN_C:
            scale_parameter(m, comp, var, b=+1.47, GA=GA); continue

        # Lungs
        if var in LUNG_R:
            scale_parameter(m, comp, var, b=-1.2, GA=GA); continue
        if var in LUNG_C:
            scale_parameter(m, comp, var, b=+1.6, GA=GA); continue

        # Ductus venosus
        if var in DV_R:
            scale_parameter(m, comp, var, b=-0.55, GA=GA); continue
        if var in DV_L:
            scale_parameter(m, comp, var, b=-0.33, GA=GA); continue

        # Ductus arteriosus
        if var in DA_R:
            scale_parameter(m, comp, var, b=-1.0, GA=GA); continue
        if var in DA_L:
            scale_parameter(m, comp, var, b=-0.33, GA=GA); continue

        # Foramen ovale
        if var in FO_D:
            scale_parameter(m, comp, var, b=-0.6, GA=GA); continue
        
        # Placenta
        if var in PLAC_R:
            scale_parameter(m, comp, var, b=-1.0, GA=GA); continue
        if var in PLAC_C:
            scale_parameter(m, comp, var, b=+1.33, GA=GA); continue

        # Aorta
        if var in R_A_SCALE:
            if GA <= 24:
                scale_parameter(m, comp, var, b=-1.1, GA=GA); continue
            else:
                scale_parameter(m, comp, var, b=-1.0, GA=GA); continue

        if var in C_A_SCALE:
            if GA <= 24:
                scale_parameter(m, comp, var, b=+2.0, GA=GA); continue
            else:
                scale_parameter(m, comp, var, b=+1.33, GA=GA); continue

        # Pulmonary artery
        if var in R_PA_SCALE:
            if GA <= 24:
                scale_parameter(m, comp, var, b=-1.1, GA=GA); continue
            else:
                scale_parameter(m, comp, var, b=-1.0, GA=GA); continue
        if var in C_PA_SCALE:
            if GA <= 24:
                scale_parameter(m, comp, var, b=+1.1, GA=GA); continue
            else:
                scale_parameter(m, comp, var, b=+1.33, GA=GA); continue

        # Standard scaling
        if var in R_SCALE:
            scale_parameter(m, comp, var, b=-1.0, GA=GA); continue

        elif var in C_SCALE:
            scale_parameter(m, comp, var, b=+1.33, GA=GA); continue

        elif var in L_SCALE:
            scale_parameter(m, comp, var, b=-0.33, GA=GA); continue
        
        
        # Volumes and areas
        elif var in V_SCALE:
            scale_parameter(m, comp, var, b=+1.0, GA=GA)

        elif var in V0_SCALE:
            scale_parameter(m, comp, var, b=+1.0, GA=GA)

        elif var in A_SCALE_L:
            scale_parameter(m, comp, var, b=+0.67, GA=GA)

        elif var in A_SCALE_R:
            scale_parameter(m, comp, var, b=+0.67, GA=GA)

        elif var in A_VALVE_SCALE:
            scale_parameter(m, comp, var, b=+0.67, GA=GA)

        elif var in STRESS_SCALE:
            scale_parameter(m, comp, var, b=+0.1, GA=GA)

        elif var in STRESS_SCALE_V:
            if GA <= 24:
                scale_parameter(m, comp, var, b=+0.2, GA=GA)
            else:
                scale_parameter(m, comp, var, b=+0.2, GA=GA)

        elif var in B_SCALE:
            scale_parameter(m, comp, var, b=-2.0, GA=GA)

        elif var in T_SCALE:
            if GA <= 24:
                scale_parameter(m, comp, var, b=+0.05, GA=GA)
            else:   
                scale_parameter(m, comp, var, b=+0.05, GA=GA)

        elif var in T_DECAY_SCALE:
            if GA <= 24:
                scale_parameter(m, comp, var, b=+0.1, GA=GA)
            else:
                scale_parameter(m, comp, var, b=+0.1, GA=GA)