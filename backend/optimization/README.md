# SupplyPrescript — Optimization Engine Architecture (Week 2 Design)

> **Status:** Specification & Design Phase (Week 1 Deliverable)  
> **Target Implementation:** Week 2 (SciPy Prescriptive Optimization Engine)

---

## 1. Overview & System Purpose

The **SupplyPrescript Optimization Engine** forms the prescriptive layer of the system. While the Week 1 ML engine provides **predictive analytics** (disruption probability $P(\text{disruption})$ and expected delay days $\hat{D}$), the Week 2 optimization engine computes **actionable interventions** that minimize operational costs, transit delays, stockout penalties, and supply-chain vulnerability under strict business constraints.

```text
                                  +---------------------------------------+
                                  | 1. Disruption Prediction (XGBoost)    |
                                  |    - Disruption Probability P(D)      |
                                  |    - Predicted Delay Days \hat{D}     |
                                  +-------------------+-------------------+
                                                      |
                                                      v
+---------------------------------------------------------------------------------------------------------+
| 2. Prescriptive Decision Space (Week 2 SciPy Engine)                                                    |
|                                                                                                         |
|   +--------------------------+   +-------------------------------+   +------------------------------+   |
|   | Option A: Air Freight    |   | Option B: Secondary Supplier  |   | Option C: Delay Launch       |   |
|   | - High shipping cost     |   | - Supplier price premium      |   | - Minimal direct transport   |   |
|   | - Rapid lead time        |   | - High reliability baseline   |   | - Higher commercial impact   |   |
|   | - Minimal expected delay |   | - Moderate transit delay      |   | - Lead time buffer           |   |
|   +--------------------------+   +-------------------------------+   +------------------------------+   |
+-----------------------------------------------------+---------------------------------------------------+
                                                      |
                                                      v
+---------------------------------------------------------------------------------------------------------+
| 3. Multi-Objective Optimization Formulation & Pareto Evaluation                                         |
|    Min Z = w_1 * Cost + w_2 * Delay Penalty + w_3 * Disruption Risk + w_4 * Inventory Impact           |
|    Subject to: Budget <= $20k, Inventory >= 500, Delay <= 14d, Supplier Capacity, Premium <= 10%       |
+-----------------------------------------------------+---------------------------------------------------+
                                                      |
                                                      v
+---------------------------------------------------------------------------------------------------------+
| 4. Recommended Action & Trade-off Ranking                                                               |
|    Output: Recommended Strategy, Estimated Cost, Expected Delay Reduction, Risk Mitigation %           |
+---------------------------------------------------------------------------------------------------------+
```

---

## 2. Prescriptive Option Matrix

When an active shipment is flagged as **MEDIUM** or **HIGH** risk by the ML prediction service, the optimizer evaluates three primary mitigation strategies against the status quo baseline:

| Strategy | Description | Operational Trade-off | Economic Profile |
| :--- | :--- | :--- | :--- |
| **Option A: Air Freight Expediting** | Shift portion or totality of cargo from ocean/road to dedicated air freight. | Drastic reduction in transit time (lead time $\downarrow$ 70–85%) and near-zero weather/congestion delay. | High shipping cost multiplier ($\approx 3.0\times - 4.5\times$ base sea freight). |
| **Option B: Secondary Supplier Split** | Re-allocate volume to pre-qualified secondary or tertiary suppliers closer to destination or with higher reliability. | Lower disruption probability ($P(\text{disruption}) \le 0.15$), mitigated bottleneck risk, moderate transit lead time. | Incurs a negotiated supplier price premium (capped at $\le 10\%$). |
| **Option C: Delay Product Launch** | Postpone the downstream production run or retail launch date to absorb supplier delays without rush freight. | Avoids expedited freight and premium sourcing costs; protects inventory buffers. | Incurs business penalty / lost sales opportunity cost per day of delay. |

---

## 3. Mathematical Optimization Formulation

The Week 2 optimizer will be implemented using `scipy.optimize` (e.g., `scipy.optimize.linprog`, `scipy.optimize.milp`, or `scipy.optimize.minimize` for non-linear risk surfaces).

### 3.1 Decision Variables

Let:
- $x_A \in [0, 1]$: Fraction of shipment volume routed via **Air Freight** (Option A).
- $x_B \in [0, 1]$: Fraction of shipment volume procured from **Secondary Supplier** (Option B).
- $x_0 \in [0, 1]$: Fraction of shipment volume retained in **Baseline Primary Route**.
- $\delta_{\text{launch}} \in [0, \Delta_{\max}]$: Intentional product launch postponement in days (Option C).

$$\text{Conservation of Volume: } x_A + x_B + x_0 = 1, \quad x_A, x_B, x_0 \ge 0$$

### 3.2 Objective Function

The composite objective minimizes the weighted total generalized cost:

$$\min_{\mathbf{x}, \delta_{\text{launch}}} \mathcal{Z} = \mathcal{C}_{\text{financial}}(\mathbf{x}) + \mathcal{P}_{\text{delay}}(\mathbf{x}, \delta_{\text{launch}}) + \mathcal{R}_{\text{risk}}(\mathbf{x}) + \mathcal{I}_{\text{inventory}}(\mathbf{x})$$

Where:

1. **Financial Cost ($\mathcal{C}_{\text{financial}}$):**
   $$\mathcal{C}_{\text{financial}}(\mathbf{x}) = x_0 \cdot C_{\text{base}} + x_A \cdot C_{\text{air}} + x_B \cdot \left(C_{\text{base}} + C_{\text{premium}}\right)$$

2. **Delay Penalty ($\mathcal{P}_{\text{delay}}$):**
   $$\mathcal{P}_{\text{delay}}(\mathbf{x}, \delta_{\text{launch}}) = c_{\text{delay\_day}} \cdot \max\left(0, \hat{D}_{\text{eff}}(\mathbf{x}) - \delta_{\text{launch}}\right) + c_{\text{launch\_delay}} \cdot \delta_{\text{launch}}$$
   where $\hat{D}_{\text{eff}}(\mathbf{x}) = x_0 \hat{D}_0 + x_A \hat{D}_{\text{air}} + x_B \hat{D}_{\text{secondary}}$.

3. **Disruption Risk Penalty ($\mathcal{R}_{\text{risk}}$):**
   $$\mathcal{R}_{\text{risk}}(\mathbf{x}) = c_{\text{risk}} \cdot \left( x_0 P(\text{disruption})_0 + x_A P(\text{disruption})_{\text{air}} + x_B P(\text{disruption})_{\text{sec}} \right)$$

4. **Inventory Impact / Shortage Penalty ($\mathcal{I}_{\text{inventory}}$):**
   $$\mathcal{I}_{\text{inventory}}(\mathbf{x}) = c_{\text{shortage}} \cdot \max\left(0, \text{Demand} - \text{Inventory}_{\text{on\_hand}} - V \cdot (x_A + x_B + x_0)\right)$$

---

## 4. Hard Operational Constraints

In Week 2, the solver will strictly enforce the following enterprise bounds:

1. **Maximum Budget Constraint:**
   $$\mathcal{C}_{\text{financial}}(\mathbf{x}) \le \$20,000$$

2. **Minimum Required Inventory Buffer:**
   $$\text{Inventory}_{\text{projected}} \ge 500\text{ units}$$

3. **Maximum Acceptable Delay Threshold:**
   $$\hat{D}_{\text{eff}}(\mathbf{x}) - \delta_{\text{launch}} \le 14\text{ days}$$

4. **Supplier Capacity Bounds:**
   $$x_B \cdot V \le \text{Capacity}_{\text{secondary\_supplier}}$$

5. **Maximum Secondary Supplier Premium Constraint:**
   $$\frac{C_{\text{premium}}}{C_{\text{base}}} \le 10\% \quad (0.10)$$

---

## 5. Week 2 Implementation Plan

```text
backend/optimization/
├── README.md               <-- Design & formulation (Week 1 - Complete)
├── __init__.py             <-- Package initialization (Week 2)
├── constraints.py          <-- Budget, inventory, delay, & supplier capacity bounds (Week 2)
├── objectives.py           <-- Cost, risk, penalty objective functions (Week 2)
├── solver.py               <-- SciPy optimization routine & decision engine (Week 2)
└── recommender.py          <-- Structured prescription response builder (Week 2)
```

### Expected Prescription Output Format

```json
{
  "status": "optimal",
  "recommended_action": "SPLIT_ALLOCATION",
  "allocations": {
    "baseline_sea": 0.40,
    "air_freight": 0.30,
    "secondary_supplier": 0.30
  },
  "metrics": {
    "total_estimated_cost": 14250.00,
    "expected_delay_days": 3.8,
    "risk_reduction_pct": 68.5,
    "inventory_protected_units": 850
  },
  "comparative_analysis": [
    {"option": "Option A (100% Air)", "cost": 19500.0, "delay_days": 1.2, "feasible": true},
    {"option": "Option B (100% Secondary)", "cost": 12800.0, "delay_days": 5.4, "feasible": true},
    {"option": "Option C (Delay Launch 7d)", "cost": 7800.0, "delay_days": 8.0, "feasible": true}
  ]
}
```
