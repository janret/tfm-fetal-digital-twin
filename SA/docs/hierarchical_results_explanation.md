# Understanding the Hierarchical Sensitivity Analysis Results

This document explains the hierarchical decomposition framework used to organize and aggregate the sensitivity analysis (SA) results in the `SA` folder. To make the large parameter space (over 120+ parameters) interpretable, results are structured across **four nested levels of aggregation**.

---

## The 4 Levels of the Hierarchy

Aggregating raw sensitivity indices helps identify whether overall system behavior is driven by specific parameters, general anatomical zones, or functional systems. The hierarchy is organized as follows:

```mermaid
graph TD
    L4[Level 4: System / Global average] --> L3[Level 3: Anatomical/Functional Groups]
    L3 --> L2[Level 2: Subgroups within components]
    L2 --> L1[Level 1: Individual Parameters]
    
    style L1 fill:#f9f,stroke:#333,stroke-width:2px
    style L2 fill:#bbf,stroke:#333,stroke-width:2px
    style L3 fill:#ddf,stroke:#333,stroke-width:2px
    style L4 fill:#fff,stroke:#333,stroke-width:2px
```

### 1. Level 1: Individual Parameters (`level1_parameters.csv`)
* **Concept**: The raw sensitivity indices computed directly by SALib (e.g., Morris or Sobol indices) for each individual parameter.
* **Metrics**:
  * $\mu^*$ (mu_star): A measure of the parameter's direct influence or absolute importance on the target biomarker.
  * $\sigma$ (sigma): A measure of the parameter's non-linear effects and interactions with other parameters.

### 2. Level 2: Subgroups (`level2_subgroups.csv`)
* **Concept**: Parameters are grouped into functional subgroups (e.g., `Unstressed Vol`, `Elastance Shape`, `Vasculature`, `Resistance`, `Compliance`).
* **Aggregation & Normalization**:
  * Simply taking the average of sensitivity indices would bias subgroups with fewer parameters, or allow subgroups with many low-sensitivity parameters to appear less important than they are.
  * **Size Normalization**: To prevent this disparity, the average index value is normalized by dividing by the square root of the subgroup's parameter count ($\sqrt{n_{params}}$):
    $$\mu^*_{\text{normalized}} = \frac{\mu^*_{\text{avg}}}{\sqrt{\max(1, n_{\text{params}})}}$$
  * If the size ratio between the largest and smallest subgroup exceeds $10\times$, the framework logs a warning recommending that users focus on the normalized metrics for fair comparison.

### 3. Level 3: Groups (`level3_groups.csv`)
* **Concept**: Aggregated at the major component/anatomical system level (e.g., `1. HEART`, `2. VALVES`, `3. SHUNTS`, `4. PLACENTA`, `5. LUNGS`, `12. AORTA`).
* **Aggregation**: Computed as the mean of the Level 2 normalized values for all subgroups belonging to that group.

### 4. Level 4: System (`level4_system.csv`)
* **Concept**: A single global summary representing the average sensitivity indices across all active parameters in the model.

---

## Dynamic Visualizations (Tornado Plots)

To accommodate the difference in size between these levels, the plotting module in [hierarchical_analysis.py](hierarchical_analysis.py) dynamically adjusts the figsize of the four-panel tornado plots:
* For smaller hierarchies (fewer subgroups), it uses a default size of $(14, 10)$ inches.
* For larger hierarchies, it scales dynamically according to the number of subgroups $S$:
  $$\text{Width} = 20 + \frac{S}{5}, \quad \text{Height} = 12 + \frac{S}{8}$$
This prevents label overlapping or cutoff when rendering extensive parameter sets.

---

## Concrete Examples from Cluster Results

Below are examples of how these hierarchical levels display in the actual output files of `results_morris_then_sobol`.

### Example A: Aortic Isthmus Flow Index (`hier_AI_IFI`)

This sensitivity analysis examines which parameters influence flow patterns through the aortic isthmus ($AI\_IFI$).

#### Level 1: Top 5 Parameters
Individual parameters are dominated by ascending aorta geometry/properties and cerebral circulation:
* `Parameters.Raa` (Ascending Aorta Resistance): $\mu^* \approx 0.289$, $\sigma \approx 0.136$
* `Parameters.Caa` (Ascending Aorta Compliance): $\mu^* \approx 0.289$, $\sigma \approx 0.136$
* `Parameters.R_L_br` (Left Brain Resistance): $\mu^* \approx 0.245$, $\sigma \approx 0.094$

#### Level 2: Top Subgroups (Normalized)
When grouped, the general **Wall** properties of the aorta and the main pulmonary artery **Trunk** rise to the top:
1. **Wall** (`12. AORTA`): $\mu^*_{\text{normalized}} \approx 0.049$ ($n_{params} = 7$)
2. **Trunk** (`13. PULM ART`): $\mu^*_{\text{normalized}} \approx 0.026$ ($n_{params} = 4$)
3. **Vasculature** (`5. LUNGS`): $\mu^*_{\text{normalized}} \approx 0.022$ ($n_{params} = 2$)

#### Level 3: Top Groups
At the system group level, the pulmonary artery and the lungs are the primary drivers of isthmus flow index sensitivity:
1. `13. PULM ART`: $\mu^*_{\text{avg}} \approx 0.053$
2. `5. LUNGS`: $\mu^*_{\text{avg}} \approx 0.044$
3. `4. PLACENTA`: $\mu^*_{\text{avg}} \approx 0.038$

---

### Example B: Left Ventricular Cardiac Output (`hier_CO_LV`)

This analysis evaluates parameter impact on left ventricular cardiac output ($CO\_LV$).

#### Level 1: Top Parameters
* `Parameters.Amref_la` (Reference Mid-wall Area of Left Atrium): $\mu^* \approx 52.49$
* `Parameters.Cleg` (Compliance of Legs): $\mu^* \approx 47.07$
* `Parameters.C_R_ub` (Compliance of Upper Body Right): $\mu^* \approx 39.79$

#### Level 2: Top Subgroups
1. **Vasculature** (`5. LUNGS`): $\mu^*_{\text{normalized}} \approx 9.21$ ($n_{params} = 2$)
2. **Lower Limb** (`11. LEGS`): $\mu^*_{\text{normalized}} \approx 7.43$ ($n_{params} = 3$)
3. **Pulmonary Vein** (`1. HEART`): $\mu^*_{\text{normalized}} \approx 4.24$ ($n_{params} = 1$)

#### Level 3: Top Groups
1. `5. LUNGS`: $\mu^*_{\text{avg}} \approx 13.07$
2. `11. LEGS`: $\mu^*_{\text{avg}} \approx 12.86$
3. `8/9. ARMS (R)`: $\mu^*_{\text{avg}} \approx 4.79$
