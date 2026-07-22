"""clinical_metrics.py
================
Clinical descriptions, normal ranges, and categorisation for all 45
fetal cardiovascular output metrics used in the SA dashboard.

Import this module to access:
    METRIC_INFO           -- per-metric labels, units, descriptions, normal ranges
    CATEGORY_ORDER        -- ordered list of physiological categories
    CLINICAL_GROUPS       -- expert-recommended four groups A-D
    METRIC_CLINICAL_GROUP -- metric key -> group letter (A-D)
    CLINICAL_GROUP_ORDER  -- ["A", "B", "C", "D"]
    HERO_METRICS          -- key clinical markers for dedicated tornado focus
    RATIO_PORTRAITS       -- ratio metrics and their numerator/denominator
    GROUP_COLORS          -- anatomical system colour palette
"""

# ---------------------------------------------------------------------------
# Clinical descriptions for every output metric
# ---------------------------------------------------------------------------
METRIC_INFO = {
    "PI_AoV": {
        "label": "PI - Aortic Valve (LV outflow)",
        "heatmap_label": "PI AoV",
        "category": "Pulsatility Index",
        "unit": "dimensionless",
        "description": (
            "Pulsatility Index at the aortic valve, computed as "
            "(peak - trough) / time-averaged mean over the last 3 cardiac cycles. "
            "Measures the pulsatile character of left-ventricular outflow."
        ),
        "clinical": (
            "Reflects downstream systemic vascular resistance and LV contractility. "
            "Elevated values occur with increased afterload or reduced myocardial function."
        ),
        "normal_range": "2-5 (term fetus)",
    },
    "PI_PV": {
        "label": "PI - Pulmonary Valve (RV outflow)",
        "heatmap_label": "PI PV",
        "category": "Pulsatility Index",
        "unit": "dimensionless",
        "description": (
            "Pulsatility Index at the pulmonary valve (RV outflow tract). "
            "Reflects pulmonary vascular resistance (PVR). In the fetus, PVR is normally "
            "high because the lungs are fluid-filled and collapsed."
        ),
        "clinical": (
            "Elevated with increased PVR (pulmonary hypertension) or DA constriction. "
            "Premature reduction in PVR lowers PI_PV."
        ),
        "normal_range": "2-5 (term fetus)",
    },
    "PI_MV": {
        "label": "PI - Mitral Valve (LV inflow)",
        "heatmap_label": "PI MV",
        "category": "Pulsatility Index",
        "unit": "dimensionless",
        "description": (
            "Pulsatility Index at the mitral valve. "
            "Reflects the pulsatile nature of pulmonary venous return into the LV."
        ),
        "clinical": (
            "Increases with impaired LV diastolic filling (stiff LV). "
            "Correlated with E/A ratio: low E/A implies high PI_MV."
        ),
        "normal_range": "2-5",
    },
    "PI_TV": {
        "label": "PI - Tricuspid Valve (RV inflow)",
        "heatmap_label": "PI TV",
        "category": "Pulsatility Index",
        "unit": "dimensionless",
        "description": (
            "Pulsatility Index at the tricuspid valve. "
            "Reflects the pulsatile character of systemic venous return into the RV."
        ),
        "clinical": (
            "Elevated with RV diastolic dysfunction or tricuspid regurgitation. "
            "Retrograde jet from regurgitation appears as higher pulsatility."
        ),
        "normal_range": "2-5",
    },
    "PI_AI": {
        "label": "PI - Aortic Isthmus (redistribution marker)",
        "heatmap_label": "PI Aortic Isthmus",
        "category": "Pulsatility Index",
        "unit": "dimensionless",
        "description": (
            "Pulsatility Index at the aortic isthmus - the short aortic segment "
            "between the left subclavian artery and the ductus arteriosus. "
            "At this anatomical point, ascending aorta (brain supply) and "
            "descending aorta (placenta supply via the DA) compete for flow. "
            "Formula: (max - min) / mean over the last 3 cycles."
        ),
        "clinical": (
            "One of the earliest signs of fetal cardiovascular redistribution in FGR. "
            "Normal: forward flow throughout the cardiac cycle. "
            "Abnormal: absent or reversed diastolic flow -> significant retrograde flow "
            "from descending toward ascending aorta, indicating brain-sparing. "
            "Used in the PORTO and TRUFFLE trials as a late-stage marker before DV reversal."
        ),
        "normal_range": "1.5-3.5",
    },
    "PI_DA": {
        "label": "PI - Ductus Arteriosus",
        "heatmap_label": "PI DA",
        "category": "Pulsatility Index",
        "unit": "dimensionless",
        "description": (
            "Pulsatility Index at the ductus arteriosus - the vessel connecting "
            "the main pulmonary artery to the descending aorta, bypassing the lungs."
        ),
        "clinical": (
            "Premature constriction of the DA (e.g. from maternal NSAID use) "
            "markedly raises PI_DA and can lead to neonatal pulmonary hypertension. "
            "Clinically, PI_DA > 3 after 28 weeks triggers fetal surveillance."
        ),
        "normal_range": "2-5",
    },
    "PI_DV": {
        "label": "PI - Ductus Venosus (central venous)",
        "heatmap_label": "PI DV",
        "category": "Pulsatility Index",
        "unit": "dimensionless",
        "description": (
            "Pulsatility Index at the ductus venosus - the fetal vessel shunting "
            "oxygenated umbilical blood directly to the right heart, bypassing hepatic circulation. "
            "PI_DV = (S peak - a trough) / time-averaged mean."
        ),
        "clinical": (
            "One of the most important markers in FGR staging (TRUFFLE trial). "
            "Elevated PI_DV -> raised central venous pressure / right heart dysfunction. "
            "Absent a-wave: high cardiovascular risk. "
            "Reversed a-wave: imminent risk of intrauterine death or hydrops fetalis."
        ),
        "normal_range": "0.8-1.5",
    },
    "PI_UA": {
        "label": "PI - Umbilical Artery (placental resistance)",
        "heatmap_label": "PI UA",
        "category": "Pulsatility Index",
        "unit": "dimensionless",
        "description": (
            "Pulsatility Index at the umbilical artery. "
            "The umbilical arteries carry deoxygenated fetal blood to the placenta. "
            "PI = (systolic peak - end-diastolic flow) / mean. "
            "Computed over the last 3 cardiac cycles."
        ),
        "clinical": (
            "Primary Doppler marker of placental vascular resistance. "
            "Elevated PI_UA -> reduced villous vascularisation / obliterative endarteritis. "
            "Absent end-diastolic flow (AEDF): ~50% of pregnancies deliver within 2 weeks. "
            "Reversed end-diastolic flow (REDF): emergency delivery usually indicated."
        ),
        "normal_range": "0.9-1.9 at 36 wk",
    },
    "PI_MCA": {
        "label": "PI - Middle Cerebral Artery (brain-sparing)",
        "heatmap_label": "PI MCA",
        "category": "Pulsatility Index",
        "unit": "dimensionless",
        "description": (
            "Pulsatility Index at the middle cerebral artery, estimated in the model as "
            "0.75 x (Q_ICAL + Q_ICAR) x 0.743 (bilateral ICA scaled to MCA equivalent). "
            "PI = (peak - trough) / mean over last 3 cycles."
        ),
        "clinical": (
            "Low PI_MCA = cerebral vasodilation (brain-sparing response). "
            "The brain-sparing reflex: when placental resistance rises, the fetus "
            "redistributes blood to the brain by vasodilating cerebral arterioles. "
            "PI_MCA < 5th centile for gestation -> brain-sparing. "
            "CPR = PI_MCA / PI_UA is the key combined clinical threshold."
        ),
        "normal_range": "1.4-2.2 at 36 wk",
    },
    "CPR": {
        "label": "Cerebroplacental Ratio (CPR = PI_MCA / PI_UA)",
        "heatmap_label": "CPR (MCA/UA)",
        "category": "Redistribution",
        "unit": "dimensionless",
        "description": (
            "CPR = PI_MCA / PI_UA. "
            "Combines cerebral and placental Doppler indices into a single ratio capturing "
            "the balance between cerebral and placental resistance. "
            "High CPR -> no redistribution. Low CPR -> brain-sparing."
        ),
        "clinical": (
            "CPR < 1.0 -> brain-sparing: the most used clinical cut-off for FGR diagnosis. "
            "CPR < 5th centile associated with significantly increased risk of adverse "
            "perinatal outcome even in apparently normally grown fetuses (late FGR). "
            "Used in PORTO II trial and recommended by ISUOG guidelines for FGR surveillance."
        ),
        "normal_range": ">= 1.08 at 36 wk (CPR < 1.0 is screen-positive)",
    },
    "Qo_mean_AoV": {
        "label": "Mean Flow - Aortic Valve",
        "heatmap_label": "Flow AoV",
        "category": "Mean Flow",
        "unit": "mL/s",
        "description": (
            "Time-averaged mean flow rate across the aortic valve, computed over the last 3 cycles. "
            "Directly proportional to LV cardiac output (CO_LV = Qo_mean_AoV x 60 mL/min)."
        ),
        "clinical": "Decreased with reduced LV contractility, aortic stenosis, or low preload.",
        "normal_range": "~2-7 mL/s (term fetus)",
    },
    "Qo_mean_PV": {
        "label": "Mean Flow - Pulmonary Valve",
        "heatmap_label": "Flow PV",
        "category": "Mean Flow",
        "unit": "mL/s",
        "description": (
            "Time-averaged mean flow across the pulmonary valve. "
            "In the fetus, Qo_mean_PV > Qo_mean_AoV because the RV is the dominant ventricle "
            "and the DA shunts additional flow to the descending aorta."
        ),
        "clinical": "Decreases with pulmonary stenosis, right heart dysfunction, or DA constriction.",
        "normal_range": "~3-8 mL/s",
    },
    "Qo_mean_MV": {
        "label": "Mean Flow - Mitral Valve (LV inflow)",
        "heatmap_label": "Flow MV",
        "category": "Mean Flow",
        "unit": "mL/s",
        "description": (
            "Time-averaged inflow through the mitral valve. "
            "Represents pulmonary venous return directed to the left ventricle."
        ),
        "clinical": "Decreased with mitral stenosis, elevated LV filling pressure, or reduced preload.",
        "normal_range": "~2-7 mL/s",
    },
    "Qo_mean_TV": {
        "label": "Mean Flow - Tricuspid Valve (RV inflow)",
        "heatmap_label": "Flow TV",
        "category": "Mean Flow",
        "unit": "mL/s",
        "description": (
            "Time-averaged inflow through the tricuspid valve. "
            "Represents systemic venous return entering the right ventricle."
        ),
        "clinical": "Increased with volume overload; decreased with tricuspid stenosis or RV failure.",
        "normal_range": "~3-8 mL/s",
    },
    "Qo_mean_AI": {
        "label": "Mean Flow - Aortic Isthmus",
        "heatmap_label": "Flow Aortic Isthmus",
        "category": "Mean Flow",
        "unit": "mL/s",
        "description": (
            "Time-averaged net flow at the aortic isthmus over the last 3 cycles. "
            "Positive = net antegrade flow toward the descending aorta. "
            "Negative = net retrograde flow (severe brain-sparing redistribution)."
        ),
        "clinical": (
            "Negative Qo_mean_AI is a severe sign of redistribution: "
            "net flow at the isthmus reverses, meaning more blood flows from the "
            "descending to ascending aorta than forward."
        ),
        "normal_range": "> 0 mL/s",
    },
    "Qo_mean_DA": {
        "label": "Mean Flow - Ductus Arteriosus",
        "heatmap_label": "Flow DA",
        "category": "Mean Flow",
        "unit": "mL/s",
        "description": (
            "Time-averaged flow through the ductus arteriosus. "
            "DA shunts deoxygenated blood from the pulmonary artery to the descending aorta, "
            "bypassing the non-functional fetal lungs."
        ),
        "clinical": (
            "Decreased Qo_mean_DA with DA constriction (e.g. NSAIDs). "
            "DA normally closes after birth; premature constriction risks severe neonatal pulmonary hypertension."
        ),
        "normal_range": "~2-6 mL/s",
    },
    "Qo_mean_DV": {
        "label": "Mean Flow - Ductus Venosus",
        "heatmap_label": "Flow DV",
        "category": "Mean Flow",
        "unit": "mL/s",
        "description": (
            "Time-averaged flow through the ductus venosus. "
            "DV shunts oxygenated umbilical blood directly to the right heart (bypassing the liver). "
            "Normally ~20-30% of umbilical venous return."
        ),
        "clinical": (
            "Increased DV shunting -> hepatic hypoperfusion. "
            "Decreased DV flow may occur with placental insufficiency."
        ),
        "normal_range": "~0.5-2 mL/s",
    },
    "Qo_mean_UA": {
        "label": "Mean Flow - Umbilical Artery (placental perfusion)",
        "heatmap_label": "Flow UA",
        "category": "Mean Flow",
        "unit": "mL/s",
        "description": (
            "Time-averaged flow in the umbilical artery - the net placental perfusion. "
            "Blood flows from the fetal heart through the iliac arteries to the placenta "
            "and returns oxygenated via the umbilical vein."
        ),
        "clinical": (
            "Reduced Qo_mean_UA -> impaired placental gas exchange -> fetal hypoxaemia. "
            "Directly linked to PI_UA: high resistance = low mean flow."
        ),
        "normal_range": "~2-5 mL/s",
    },
    "Qo_mean_MCA": {
        "label": "Mean Flow - MCA (cerebral perfusion)",
        "heatmap_label": "Flow MCA",
        "category": "Mean Flow",
        "unit": "mL/s",
        "description": (
            "Time-averaged flow in the MCA territory (bilateral ICA scaled by 0.743). "
            "Represents the mean cerebral blood supply."
        ),
        "clinical": (
            "Increased Qo_mean_MCA with brain-sparing vasodilation. "
            "Elevated cerebral flow compensates for reduced oxygen content in placental insufficiency."
        ),
        "normal_range": "~1-3 mL/s",
    },
    "SV_LV": {
        "label": "Stroke Volume - Left Ventricle",
        "heatmap_label": "SV LV",
        "category": "Ventricular Function",
        "unit": "mL",
        "description": (
            "Volume of blood ejected by the left ventricle per beat. "
            "Computed by integrating positive aortic valve flow over the ejection phase "
            "of the last complete cardiac cycle."
        ),
        "clinical": (
            "Decreased SV_LV -> impaired LV systolic function (reduced contractility or high afterload). "
            "In the fetus, LV output preferentially supplies the brain and coronary circulation."
        ),
        "normal_range": "1-3 mL (36 wk)",
    },
    "SV_RV": {
        "label": "Stroke Volume - Right Ventricle",
        "heatmap_label": "SV RV",
        "category": "Ventricular Function",
        "unit": "mL",
        "description": (
            "Volume of blood ejected by the right ventricle per beat. "
            "RV is the dominant fetal ventricle, pumping ~55-60% of combined cardiac output."
        ),
        "clinical": (
            "SV_RV > SV_LV is normal in the fetus. "
            "Reduced SV_RV with raised RV afterload (pulmonary hypertension, DA constriction)."
        ),
        "normal_range": "1-3 mL (36 wk)",
    },
    "CO_LV": {
        "label": "Cardiac Output - Left Ventricle",
        "heatmap_label": "CO LV",
        "category": "Ventricular Function",
        "unit": "mL/min",
        "description": (
            "Left-ventricular cardiac output = SV_LV x heart rate. "
            "Formula: CO_LV = SV_LV / T_cardiac x 60."
        ),
        "clinical": (
            "Key index of global cardiovascular function. "
            "Combined cardiac output (CO_LV + CO_RV) is ~400-500 mL/min/kg at term. "
            "Reduced CO_LV with LV dysfunction, high afterload, or bradycardia."
        ),
        "normal_range": "150-400 mL/min",
    },
    "CO_RV": {
        "label": "Cardiac Output - Right Ventricle",
        "heatmap_label": "CO RV",
        "category": "Ventricular Function",
        "unit": "mL/min",
        "description": (
            "Right-ventricular cardiac output = SV_RV x heart rate."
        ),
        "clinical": (
            "Normally >= CO_LV in the fetus. "
            "CO_RV drops with increased pulmonary vascular resistance or RV dysfunction."
        ),
        "normal_range": "150-400 mL/min",
    },
    "E_peak_MV": {
        "label": "E-wave Peak - Mitral (early filling)",
        "heatmap_label": "E-peak MV",
        "category": "Diastolic Function",
        "unit": "mL/s",
        "description": (
            "Peak early-diastolic inflow through the mitral valve (E-wave). "
            "The E-wave represents passive ventricular relaxation driving blood from "
            "the left atrium into the LV in early diastole."
        ),
        "clinical": (
            "In the fetal heart, the myocardium is less compliant than in adults, "
            "so the E-wave is normally smaller than the A-wave. "
            "Reduced E-wave amplitude -> impaired LV relaxation / reduced compliance."
        ),
        "normal_range": "< A-wave (E/A < 1)",
    },
    "A_peak_MV": {
        "label": "A-wave Peak - Mitral (atrial contraction)",
        "heatmap_label": "A-peak MV",
        "category": "Diastolic Function",
        "unit": "mL/s",
        "description": (
            "Peak late-diastolic inflow through the mitral valve driven by "
            "left atrial contraction (A-wave). "
            "Occurs at end-diastole when the atrial systole pushes remaining blood into the LV."
        ),
        "clinical": (
            "Normally A > E in the fetus (E/A < 1). "
            "Elevated A-wave with raised LV end-diastolic pressure (LV stiffness)."
        ),
        "normal_range": "> E-wave",
    },
    "E_A_MV": {
        "label": "E/A Ratio - Mitral (LV diastolic function)",
        "heatmap_label": "E/A MV",
        "category": "Diastolic Function",
        "unit": "dimensionless",
        "description": (
            "Ratio of early (E) to late (A) diastolic inflow at the mitral valve. "
            "Reflects the relative contribution of passive relaxation vs atrial contraction "
            "to LV filling."
        ),
        "clinical": (
            "Normal fetal value < 1 (atrial contraction dominates, immature LV relaxation). "
            "E/A ratio increases toward 1.0 in late gestation (maturing LV). "
            "E/A > 1.0 in the fetus is abnormal -> suggests severe diastolic dysfunction "
            "or high atrial pressure (e.g. hydrops fetalis)."
        ),
        "normal_range": "0.5-0.8 (increases toward term)",
    },
    "E_peak_TV": {
        "label": "E-wave Peak - Tricuspid (early filling)",
        "heatmap_label": "E-peak TV",
        "category": "Diastolic Function",
        "unit": "mL/s",
        "description": (
            "Peak early-diastolic inflow through the tricuspid valve. "
            "Mirrors the mitral E-wave but for the right ventricle."
        ),
        "clinical": "Reduced E-wave -> impaired RV relaxation; elevated with volume overload.",
        "normal_range": "< A-wave (E/A < 1)",
    },
    "A_peak_TV": {
        "label": "A-wave Peak - Tricuspid (atrial contraction)",
        "heatmap_label": "A-peak TV",
        "category": "Diastolic Function",
        "unit": "mL/s",
        "description": (
            "Peak late-diastolic inflow through the tricuspid valve driven "
            "by right atrial contraction."
        ),
        "clinical": (
            "Elevated A-wave with raised RV filling pressure. "
            "In DV reversal states, retrograde flow at the tricuspid is common."
        ),
        "normal_range": "> E-wave",
    },
    "E_A_TV": {
        "label": "E/A Ratio - Tricuspid (RV diastolic function)",
        "heatmap_label": "E/A TV",
        "category": "Diastolic Function",
        "unit": "dimensionless",
        "description": (
            "Ratio of early to late diastolic inflow at the tricuspid valve. "
            "Analogous to E/A_MV but for the right ventricle."
        ),
        "clinical": (
            "Normal: < 1 in the fetus. "
            "RV diastolic dysfunction (e.g. from placental insufficiency) -> E/A_TV approaches 1. "
            "E/A_TV > 1 -> severe RV dysfunction; often co-occurs with DV a-wave reversal."
        ),
        "normal_range": "0.5-0.8",
    },
    "AI_sys_integral": {
        "label": "Aortic Isthmus - Systolic Integral",
        "heatmap_label": "AI Systolic Integral",
        "category": "Aortic Isthmus",
        "unit": "mL",
        "description": (
            "Volume of blood flowing through the aortic isthmus during "
            "the systolic ejection phase (when the aortic valve is open). "
            "Positive value = net antegrade forward systolic flow."
        ),
        "clinical": (
            "Decreases with reduced LV systolic output. "
            "Always positive in the healthy fetus. "
            "Reduced AI_sys_integral with compromised LV contractility."
        ),
        "normal_range": "> 0 mL",
    },
    "AI_dias_integral": {
        "label": "Aortic Isthmus - Diastolic Integral",
        "heatmap_label": "AI Diastolic Integral",
        "category": "Aortic Isthmus",
        "unit": "mL",
        "description": (
            "Net volume flow at the aortic isthmus during diastole "
            "(total cycle integral minus systolic integral). "
            "Negative = net retrograde (backward) diastolic flow."
        ),
        "clinical": (
            "Negative AI_dias_integral means that during diastole, blood flows "
            "backward from the descending aorta toward the brain. "
            "This is the quantitative basis for the Isthmic Flow Index (IFI). "
            "Retrograde diastolic flow at the isthmus is a marker of brain-sparing redistribution."
        ),
        "normal_range": ">= 0 mL",
    },
    "AI_IFI": {
        "label": "Isthmic Flow Index (IFI = total / systolic integral)",
        "heatmap_label": "AI IFI",
        "category": "Aortic Isthmus",
        "unit": "dimensionless",
        "description": (
            "IFI = (total cycle integral) / (systolic integral). "
            "If the entire cardiac cycle has net forward flow, IFI > 1. "
            "If there is net diastolic retrograde flow, IFI drops toward or below 1. "
            "Phase-based definition matching clinical Doppler (not the older ante/retro split)."
        ),
        "clinical": (
            "IFI > 1.0 -> healthy: positive diastolic contribution. "
            "0 < IFI < 1 -> net retrograde diastolic flow: abnormal redistribution. "
            "IFI < 0 -> total cycle net flow is retrograde: severe brain-sparing / cardiac compromise. "
            "IFI has been proposed as more sensitive than PI_AI because it explicitly "
            "distinguishes diastolic flow direction."
        ),
        "normal_range": "> 1.0",
    },
    "DV_S_peak": {
        "label": "DV S-wave Peak (systolic peak flow)",
        "heatmap_label": "DV S-peak (flow)",
        "category": "Ductus Venosus",
        "unit": "mL/s",
        "description": (
            "Peak systolic flow in the ductus venosus waveform (S-wave). "
            "Coincides with ventricular systole when the right atrium relaxes "
            "and DV flow is pulled into the right heart."
        ),
        "clinical": (
            "Reduced S-peak -> raised right atrial pressure or reduced DV shunting. "
            "Normal DV triphasic waveform: S > D > a."
        ),
        "normal_range": "Highest peak of the three-wave DV waveform",
    },
    "DV_D_peak": {
        "label": "DV D-wave Peak (early diastolic peak flow)",
        "heatmap_label": "DV D-peak (flow)",
        "category": "Ductus Venosus",
        "unit": "mL/s",
        "description": (
            "Peak early-diastolic flow in the ductus venosus (D-wave). "
            "Occurs during ventricular diastole when the tricuspid valve opens "
            "and right atrial pressure briefly drops."
        ),
        "clinical": (
            "Normally D < S. "
            "Reduction of D-wave is an earlier sign of cardiac compromise than a-wave reversal."
        ),
        "normal_range": "Second peak (D < S)",
    },
    "DV_a_wave": {
        "label": "DV a-wave (atrial contraction trough)",
        "heatmap_label": "DV a-wave (flow)",
        "category": "Ductus Venosus",
        "unit": "mL/s",
        "description": (
            "Late-diastolic flow (trough) in the ductus venosus corresponding to "
            "right atrial contraction. "
            "Normally forward (positive). "
            "Reversed (negative) a-wave is a clinically critical sign."
        ),
        "clinical": (
            "Reversed a-wave (DV_a_wave < 0) = right atrial contraction pushes blood backward "
            "through the DV into the umbilical vein. "
            "This sign indicates severe right heart failure or elevated right atrial pressure. "
            "In the TRUFFLE trial, reversed DV a-wave was used as the trigger for delivery "
            "to prevent perinatal death in very preterm FGR."
        ),
        "normal_range": "> 0 mL/s",
    },
    "DV_PIv": {
        "label": "DV Venous Pulsatility Index (PIv)",
        "heatmap_label": "DV PIv",
        "category": "Ductus Venosus",
        "unit": "dimensionless",
        "description": (
            "Venous Pulsatility Index of the ductus venosus: "
            "PIv = (S_peak - a_trough) / |time-averaged mean|. "
            "Captures the full dynamic range of DV pulsatility."
        ),
        "clinical": (
            "Elevated DV_PIv -> raised right-heart afterload, cardiac dysfunction, or volume overload. "
            "Predictive of adverse perinatal outcome even before a-wave reversal occurs. "
            "Normal range increases slightly toward term as heart rate slows."
        ),
        "normal_range": "0.5-0.9",
    },
    "DV_a_wave_reversed": {
        "label": "DV a-wave Reversed (binary flag)",
        "heatmap_label": "DV a-wave reversed",
        "category": "Ductus Venosus",
        "unit": "0 / 1",
        "description": (
            "Binary indicator: 1 if the DV a-wave is reversed (< 0), 0 if forward. "
            "Derived directly from DV_a_wave < 0."
        ),
        "clinical": (
            "DV a-wave reversal = one of the most ominous signs in fetal Doppler surveillance. "
            "In TRUFFLE, it was the primary delivery trigger in extremely preterm FGR. "
            "Associated with 2-5x increase in perinatal mortality vs absent a-wave."
        ),
        "normal_range": "0 (no reversal)",
    },
    "PSV_UA": {
        "label": "PSV - Umbilical Artery (peak systolic flow)",
        "heatmap_label": "PSV UA",
        "category": "Peripheral Flow",
        "unit": "mL/s",
        "description": (
            "Peak systolic flow in the umbilical artery. "
            "Driven by peak LV/RV ejection and transmitted through the aorta."
        ),
        "clinical": (
            "Reflects combined cardiac contractility and placental vascular tone. "
            "PSV rises with anaemia (increased cardiac output). "
            "Less specific than RI or PI for placental assessment."
        ),
        "normal_range": "Depends on HR and cardiac output",
    },
    "EDV_UA": {
        "label": "EDV - Umbilical Artery (end-diastolic flow)",
        "heatmap_label": "EDV UA",
        "category": "Peripheral Flow",
        "unit": "mL/s",
        "description": (
            "End-diastolic flow in the umbilical artery - the flow remaining just before "
            "the next systole. In a low-resistance circuit, forward flow persists throughout diastole."
        ),
        "clinical": (
            "EDV_UA <= 0 = absent or reversed end-diastolic flow (AREDF). "
            "AREDF signals critical placental insufficiency: the placental vascular bed "
            "has collapsed to the point that passive diastolic flow has stopped or reversed. "
            "Absent EDV: median time to delivery ~2 weeks. "
            "Reversed EDV: urgent delivery usually indicated."
        ),
        "normal_range": "> 0 mL/s",
    },
    "RI_UA": {
        "label": "RI - Umbilical Artery (Resistive Index = (PSV-EDV)/PSV)",
        "heatmap_label": "RI UA",
        "category": "Peripheral Flow",
        "unit": "dimensionless",
        "description": (
            "Resistive Index at the umbilical artery: RI = (PSV - EDV) / PSV. "
            "Also known as the Pourcelot Index. "
            "Values range 0-1 when EDV > 0; exceeds 1 or is undefined when EDV <= 0."
        ),
        "clinical": (
            "Simpler to compute than PI; widely used in daily clinical practice. "
            "Elevated RI_UA -> increased placental resistance. "
            "RI_UA > 0.70 after 28 weeks -> elevated risk of IUGR. "
            "Less sensitive than PI at the extreme ends because it normalises by PSV alone."
        ),
        "normal_range": "0.55-0.75 at 36 wk",
    },
    "PSV_MCA": {
        "label": "PSV - MCA (peak systolic flow)",
        "heatmap_label": "PSV MCA",
        "category": "Peripheral Flow",
        "unit": "mL/s",
        "description": (
            "Peak systolic flow in the middle cerebral artery territory. "
            "PSV_MCA scales with haematocrit and cardiac output."
        ),
        "clinical": (
            "Elevated PSV_MCA (MoM > 1.5) is the primary screening marker for fetal anaemia "
            "(sensitivity ~95% for moderate/severe anaemia with few false positives). "
            "Also rises during brain-sparing, but less specifically than PI_MCA."
        ),
        "normal_range": "Gestational-age dependent (MoM 1.5 = screen-positive for anaemia)",
    },
    "EDV_MCA": {
        "label": "EDV - MCA (end-diastolic flow)",
        "heatmap_label": "EDV MCA",
        "category": "Peripheral Flow",
        "unit": "mL/s",
        "description": (
            "End-diastolic flow in the MCA. "
            "Elevated EDV_MCA reflects low cerebrovascular resistance (vasodilation)."
        ),
        "clinical": (
            "Increased EDV_MCA -> cerebral vasodilation (brain-sparing). "
            "Combined elevated EDV_MCA + reduced EDV_UA -> RI_MCA drops, RI_UA rises: "
            "the classic FGR redistribution pattern."
        ),
        "normal_range": "Positive throughout cardiac cycle",
    },
    "RI_MCA": {
        "label": "RI - MCA (cerebrovascular resistance)",
        "heatmap_label": "RI MCA",
        "category": "Peripheral Flow",
        "unit": "dimensionless",
        "description": (
            "Resistive Index at the MCA: RI = (PSV - EDV) / PSV. "
            "Measures cerebrovascular resistance."
        ),
        "clinical": (
            "Reduced RI_MCA combined with elevated RI_UA is the classic brain-sparing pattern in FGR. "
            "RI_MCA normally decreases with gestation (vasodilation with maturation). "
            "The ratio RI_UA / RI_MCA mirrors CPR and can serve as an alternative redistribution index."
        ),
        "normal_range": "0.70-0.85 at 36 wk",
    },
    "MPI_LV": {
        "label": "MPI / Tei Index - Left Ventricle",
        "heatmap_label": "MPI/Tei Index LV",
        "category": "Ventricular Function",
        "unit": "dimensionless",
        "description": (
            "Myocardial Performance Index (Tei Index) of the LV: "
            "MPI = (IVCT + IVRT) / ET, "
            "where IVCT = isovolumetric contraction time, "
            "IVRT = isovolumetric relaxation time, ET = ejection time. "
            "Approximation: IVCT + IVRT ~ T_cycle - ET - FT (FT = AV valve open time). "
            "Computed from MV (AV valve) and AoV (semilunar valve) timing."
        ),
        "clinical": (
            "Elevated MPI -> combined systolic and diastolic impairment. "
            "Advantage: single index capturing global ventricular function. "
            "MPI_LV > 0.56 in the fetus is considered abnormal. "
            "Early marker of cardiomyopathy in IUGR, diabetic fetopathy, or anaemia."
        ),
        "normal_range": "0.36-0.56",
    },
    "MPI_RV": {
        "label": "MPI / Tei Index - Right Ventricle",
        "heatmap_label": "MPI/Tei Index RV",
        "category": "Ventricular Function",
        "unit": "dimensionless",
        "description": (
            "Myocardial Performance Index of the RV. "
            "Same formula as MPI_LV but computed from TV (AV valve) and PV (semilunar valve) timing."
        ),
        "clinical": (
            "Elevated MPI_RV -> RV systolic/diastolic dysfunction. "
            "Elevated in pulmonary hypertension, right heart failure, severe anaemia. "
            "MPI_RV > 0.56 is abnormal. "
            "In FGR with placental insufficiency, MPI_RV typically rises before MPI_LV."
        ),
        "normal_range": "0.36-0.56",
    },
}

# ---------------------------------------------------------------------------
# Velocity biomarkers (cm/s) derived from flow peaks (mL/s)
# See SA/Biomarkers.md §"Converting Flow Peaks (mL/s) to Velocity (cm/s)"
# and SA/convert_flow_to_velocity.py for the derivation.
# ---------------------------------------------------------------------------
METRIC_INFO.update({
    # --- Ductus venosus velocity peaks ---
    "v_DV_S_peak": {
        "label": "DV S-wave Velocity (systolic peak, cm/s)",
        "heatmap_label": "v DV S-peak",
        "category": "Ductus Venosus Velocity",
        "unit": "cm/s",
        "description": (
            "Peak systolic velocity in the ductus venosus waveform, derived as "
            "v = Q_S / (0.7 * Adv) where Adv = 0.0157 cm² "
            "(see Bifurcation_1in_2out_nonlinear3.cellml). "
            "Clinically equivalent to the DV S-wave measured by pulsed-wave Doppler."
        ),
        "clinical": (
            "Reduced S-peak velocity → raised right atrial pressure or reduced DV shunting. "
            "Normal DV triphasic waveform: S > D > a."
        ),
        "normal_range": "Highest peak of the three-wave DV waveform",
    },
    "v_DV_D_peak": {
        "label": "DV D-wave Velocity (early diastolic peak, cm/s)",
        "heatmap_label": "v DV D-peak",
        "category": "Ductus Venosus Velocity",
        "unit": "cm/s",
        "description": (
            "Peak early-diastolic velocity in the ductus venosus, derived as "
            "v = Q_D / (0.7 * Adv)."
        ),
        "clinical": (
            "Normally D < S.  Reduction of D-wave is an earlier sign of "
            "cardiac compromise than a-wave reversal."
        ),
        "normal_range": "Second peak (D < S)",
    },
    "v_DV_a_wave": {
        "label": "DV a-wave Velocity (atrial contraction trough, cm/s)",
        "heatmap_label": "v DV a-wave",
        "category": "Ductus Venosus Velocity",
        "unit": "cm/s",
        "description": (
            "Late-diastolic velocity in the ductus venosus corresponding to right atrial "
            "contraction, derived as v = Q_a / (0.7 * Adv).  Normally forward (positive). "
            "Reversed (negative) a-wave velocity is a clinically critical sign."
        ),
        "clinical": (
            "Reversed a-wave (v_DV_a_wave < 0) = severe right heart failure or "
            "elevated right atrial pressure.  Delivery trigger in the TRUFFLE trial."
        ),
        "normal_range": "> 0 cm/s",
    },
    # --- Mitral valve velocity peaks (diastolic filling) ---
    "v_E_peak_MV": {
        "label": "E-wave Velocity - Mitral (early filling, cm/s)",
        "heatmap_label": "v E-peak MV",
        "category": "Diastolic Function Velocity",
        "unit": "cm/s",
        "description": (
            "Peak early-diastolic inflow velocity through the mitral valve, derived as "
            "v = Q_E / Ami where Ami = 0.553 cm² (mitral annular area, annular approximation). "
            "Clinically equivalent to the E-wave velocity measured by pulsed Doppler at "
            "the mitral leaflet tips."
        ),
        "clinical": (
            "In the fetal heart, E-wave velocity is normally smaller than A-wave. "
            "Reduced E-wave velocity → impaired LV relaxation / reduced compliance."
        ),
        "normal_range": "< A-wave (E/A < 1)",
    },
    "v_A_peak_MV": {
        "label": "A-wave Velocity - Mitral (atrial contraction, cm/s)",
        "heatmap_label": "v A-peak MV",
        "category": "Diastolic Function Velocity",
        "unit": "cm/s",
        "description": (
            "Peak late-diastolic inflow velocity through the mitral valve driven by "
            "left atrial contraction, derived as v = Q_A / Ami (Ami = 0.553 cm²)."
        ),
        "clinical": (
            "Normally A > E in the fetus (E/A < 1). "
            "Elevated A-wave velocity with raised LV end-diastolic pressure."
        ),
        "normal_range": "> E-wave",
    },
    # --- Tricuspid valve velocity peaks (diastolic filling) ---
    "v_E_peak_TV": {
        "label": "E-wave Velocity - Tricuspid (early filling, cm/s)",
        "heatmap_label": "v E-peak TV",
        "category": "Diastolic Function Velocity",
        "unit": "cm/s",
        "description": (
            "Peak early-diastolic inflow velocity through the tricuspid valve, derived as "
            "v = Q_E / Atr where Atr = 0.596 cm² (tricuspid annular area, annular approximation)."
        ),
        "clinical": "Reduced E-wave velocity → impaired RV relaxation; elevated with volume overload.",
        "normal_range": "< A-wave (E/A < 1)",
    },
    "v_A_peak_TV": {
        "label": "A-wave Velocity - Tricuspid (atrial contraction, cm/s)",
        "heatmap_label": "v A-peak TV",
        "category": "Diastolic Function Velocity",
        "unit": "cm/s",
        "description": (
            "Peak late-diastolic inflow velocity through the tricuspid valve driven by "
            "right atrial contraction, derived as v = Q_A / Atr (Atr = 0.596 cm²)."
        ),
        "clinical": (
            "Elevated A-wave velocity with raised RV filling pressure. "
            "In DV reversal states, retrograde flow at the tricuspid is common."
        ),
        "normal_range": "> E-wave",
    },
    # --- Umbilical artery velocity peaks (assumed diameter) ---
    "v_PSV_UA": {
        "label": "PSV - Umbilical Artery Velocity (cm/s)",
        "heatmap_label": "v PSV UA",
        "category": "Peripheral Flow Velocity",
        "unit": "cm/s",
        "description": (
            "Peak systolic velocity in the umbilical artery, derived as "
            "v = Q_PSV / A_UA where A_UA = π(D_UA/2)² and D_UA is a "
            "gestational-age-dependent diameter assumption "
            "(default: 0.30 cm ≈ 3 mm at 36 wk, see convert_flow_to_velocity.py). "
            "The lumped-parameter model does not expose an explicit UA cross-sectional "
            "area variable; this conversion uses an external diameter assumption."
        ),
        "clinical": (
            "PSV_UA velocity rises with anaemia (increased cardiac output). "
            "Less specific than RI or PI for placental assessment."
        ),
        "normal_range": "Gestational-age dependent",
    },
    "v_EDV_UA": {
        "label": "EDV - Umbilical Artery Velocity (cm/s)",
        "heatmap_label": "v EDV UA",
        "category": "Peripheral Flow Velocity",
        "unit": "cm/s",
        "description": (
            "End-diastolic velocity in the umbilical artery, derived as "
            "v = Q_EDV / A_UA (same assumed diameter as v_PSV_UA)."
        ),
        "clinical": (
            "v_EDV_UA ≤ 0 = absent or reversed end-diastolic velocity (AEDV/REDV). "
            "Signals critical placental insufficiency."
        ),
        "normal_range": "> 0 cm/s",
    },
    # --- MCA velocity peaks (assumed diameter, proxy signal) ---
    "v_PSV_MCA": {
        "label": "PSV - MCA Velocity (cm/s)",
        "heatmap_label": "v PSV MCA",
        "category": "Peripheral Flow Velocity",
        "unit": "cm/s",
        "description": (
            "Peak systolic velocity in the MCA territory, derived as "
            "v = Q_PSV_MCA / A_MCA where A_MCA = π(D_MCA/2)² and D_MCA is a "
            "gestational-age-dependent diameter assumption "
            "(default: 0.25 cm ≈ 2.5 mm at 36 wk, see convert_flow_to_velocity.py). "
            "Note: the MCA signal in this model is a bilateral ICA proxy "
            "(0.75 * (Q_ICA_L + Q_ICA_R) * 0.743); velocity conversion is approximate."
        ),
        "clinical": (
            "Elevated PSV_MCA (MoM > 1.5) is the primary screening marker for fetal anaemia. "
            "Also rises during brain-sparing."
        ),
        "normal_range": "Gestational-age dependent (MoM 1.5 = screen-positive for anaemia)",
    },
    "v_EDV_MCA": {
        "label": "EDV - MCA Velocity (cm/s)",
        "heatmap_label": "v EDV MCA",
        "category": "Peripheral Flow Velocity",
        "unit": "cm/s",
        "description": (
            "End-diastolic velocity in the MCA territory, derived as "
            "v = Q_EDV_MCA / A_MCA (same assumed diameter as v_PSV_MCA)."
        ),
        "clinical": (
            "Elevated EDV_MCA velocity → cerebral vasodilation (brain-sparing). "
            "Combined elevated v_EDV_MCA + reduced v_EDV_UA: classic FGR redistribution pattern."
        ),
        "normal_range": "Positive throughout cardiac cycle",
    },
})

CATEGORY_ORDER = [
    "Pulsatility Index",
    "Redistribution",
    "Ventricular Function",
    "Diastolic Function",
    "Mean Flow",
    "Aortic Isthmus",
    "Ductus Venosus",
    "Peripheral Flow",
    "Ductus Venosus Velocity",
    "Diastolic Function Velocity",
    "Peripheral Flow Velocity",
]

# ---------------------------------------------------------------------------
# Clinical groups (A-D) as recommended by fetal-echo expert
# ---------------------------------------------------------------------------
CLINICAL_GROUPS = {
    "A": {
        "name":  "A – Cardiac Function & Filling",
        "short": "A – Cardiac Function",
        "color": "#e53935",
        "metrics": [
            "SV_LV", "CO_LV", "SV_RV", "CO_RV", "MPI_LV", "MPI_RV",
            "PI_MV", "Qo_mean_MV", "E_peak_MV", "A_peak_MV", "E_A_MV",
            "PI_TV", "Qo_mean_TV", "E_peak_TV", "A_peak_TV", "E_A_TV",
        ],
        "description": (
            "Evaluate the overall work, efficiency, and filling of the fetal heart. "
            "The Myocardial Performance Index (MPI / Tei Index) is a critical marker "
            "of combined systolic and diastolic dysfunction, especially in growth-restricted fetuses. "
            "Ventricular filling through the atrioventricular valves is assessed via the mitral (left) "
            "and tricuspid (right) valves; the E/A ratio reflects the balance between passive relaxation "
            "and atrial contraction — in the fetus E/A < 1 is normal (atrial contraction dominates)."
        ),
    },
    "B": {
        "name":  "B – Arterial Outflow & Central Shunts",
        "short": "B – Arterial Outflow",
        "color": "#ff8f00",
        "metrics": [
            "PI_AoV", "Qo_mean_AoV",
            "PI_PV", "Qo_mean_PV",
            "PI_DA", "Qo_mean_DA",
            "PI_AI", "Qo_mean_AI", "AI_sys_integral", "AI_dias_integral", "AI_IFI",
        ],
        "description": (
            "Blood leaving the heart and bypassing the non-functioning fetal lungs via the "
            "Ductus Arteriosus (DA) and Aortic Isthmus (AI). "
            "The Isthmic Flow Index (IFI) is vital for detecting brain-sparing redistribution "
            "in hypoxia: retrograde diastolic isthmus flow is an early warning sign."
        ),
    },
    "C": {
        "name":  "C – Venous Return & Liver Bypass",
        "short": "C – Venous Return",
        "color": "#2e7d32",
        "metrics": [
            "PI_DV", "Qo_mean_DV",
            "DV_S_peak", "DV_D_peak", "DV_a_wave", "DV_PIv", "DV_a_wave_reversed",
        ],
        "description": (
            "Oxygenated blood from the placenta reaches the fetal heart via the Ductus Venosus (DV). "
            "A reversed DV a-wave is a severe clinical warning sign of fetal distress and "
            "high right-atrial pressure; it was used as the delivery trigger in the TRUFFLE trial."
        ),
    },
    "D": {
        "name":  "D – Peripheral Resistance (Placental & Cerebral)",
        "short": "D – Peripheral Resistance",
        "color": "#8e24aa",
        "metrics": [
            "PI_UA", "Qo_mean_UA", "PSV_UA", "EDV_UA", "RI_UA",
            "PI_MCA", "Qo_mean_MCA", "PSV_MCA", "EDV_MCA", "RI_MCA",
            "CPR",
        ],
        "description": (
            "The most common standard Doppler measurements used in daily clinical practice "
            "to assess fetal wellbeing in IUGR. "
            "The Cerebroplacental Ratio (CPR = PI_MCA / PI_UA) is highly sensitive for fetal hypoxia; "
            "CPR < 1 signals brain-sparing. "
            "Absent or reversed end-diastolic flow in the umbilical artery (EDV_UA ≤ 0) "
            "indicates critical placental insufficiency."
        ),
    },
}

# Map every metric key → clinical group letter
METRIC_CLINICAL_GROUP: dict[str, str] = {}
for _grp_key, _grp_val in CLINICAL_GROUPS.items():
    for _m in _grp_val["metrics"]:
        METRIC_CLINICAL_GROUP[_m] = _grp_key

CLINICAL_GROUP_ORDER = list(CLINICAL_GROUPS.keys())  # ["A", "B", "C", "D"]

# Hero metrics recommended for dedicated tornado focus
HERO_METRICS = ["CPR", "MPI_LV", "MPI_RV", "DV_PIv", "AI_IFI"]

# Ratio metrics eligible for phase-portrait view {key: (numerator_metric, denominator_metric)}
RATIO_PORTRAITS = {
    "E_A_MV": ("E_peak_MV", "A_peak_MV"),
    "E_A_TV": ("E_peak_TV", "A_peak_TV"),
    "CPR":    ("PI_MCA",    "PI_UA"),
    "AI_IFI": ("AI_sys_integral", "AI_dias_integral"),
}

GROUP_COLORS = {
    "1. HEART":       "#e53935",
    "2. VALVES":      "#c62828",
    "3. SHUNTS":      "#ff8f00",
    "4. PLACENTA":    "#8e24aa",
    "5. LUNGS":       "#1e88e5",
    "6/7. BRAIN (L)": "#fdd835",
    "6/7. BRAIN (R)": "#f9a825",
    "8/9. ARMS (L)":  "#78909c",
    "8/9. ARMS (R)":  "#90a4ae",
    "11. LEGS":       "#6d4c41",
    "12. AORTA":      "#1565c0",
    "13. PULM ART":   "#0277bd",
    "14. VEINS":      "#2e7d32",
    "15. ABDOMEN":    "#00838f",
    "16. CORONARY":   "#f4511e",
}

