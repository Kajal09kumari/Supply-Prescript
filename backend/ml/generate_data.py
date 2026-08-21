"""
Synthetic Supply-Chain Dataset Generator for SupplyPrescript.

Generates realistic supply chain shipment records with causal relationships
linking supplier reliability, weather risk, capacity utilization, lead times,
and shipping modes to disruption probability and delay days.
"""

import os
from pathlib import Path
import numpy as np
import pandas as pd


def generate_supply_chain_data(
    num_records: int = 1500,
    random_seed: int = 42
) -> pd.DataFrame:
    """
    Generate synthetic supply-chain records with realistic operational relationships.

    Parameters
    ----------
    num_records : int
        Number of shipment records to generate (default: 1500).
    random_seed : int
        Seed for reproducibility (default: 42).

    Returns
    -------
    pd.DataFrame
        DataFrame containing the generated dataset.
    """
    np.random.seed(random_seed)

    # Identifiers
    shipment_ids = [f"SHP-{1000 + i:05d}" for i in range(num_records)]
    supplier_pool = [f"SUP-{100 + i:03d}" for i in range(30)]
    supplier_ids = np.random.choice(supplier_pool, size=num_records)

    # Categorical attributes
    supplier_types = np.random.choice(
        ["Primary", "Secondary", "Tertiary"],
        size=num_records,
        p=[0.60, 0.30, 0.10]
    )

    origins = np.random.choice(
        ["Shanghai", "Shenzhen", "Mumbai", "Singapore", "Rotterdam", "Busan", "Kaohsiung", "Hamburg"],
        size=num_records
    )

    destinations = np.random.choice(
        ["Delhi", "Chicago", "Frankfurt", "Dubai", "Tokyo", "Sydney", "Sao Paulo", "Los Angeles"],
        size=num_records
    )

    shipping_modes = np.random.choice(
        ["Sea", "Air", "Road", "Rail"],
        size=num_records,
        p=[0.55, 0.20, 0.15, 0.10]
    )

    # Distance generation conditioned loosely on mode
    distance_km = []
    for mode in shipping_modes:
        if mode == "Air":
            dist = np.random.uniform(2000, 15000)
        elif mode == "Sea":
            dist = np.random.uniform(3000, 19000)
        elif mode == "Rail":
            dist = np.random.uniform(800, 6500)
        else:  # Road
            dist = np.random.uniform(200, 3000)
        distance_km.append(round(dist, 1))
    distance_km = np.array(distance_km)

    # Supplier reliability based on supplier type
    supplier_reliability = []
    for stype in supplier_types:
        if stype == "Primary":
            rel = np.random.beta(a=12, b=2)  # Mean ~0.86
        elif stype == "Secondary":
            rel = np.random.beta(a=8, b=3)   # Mean ~0.73
        else:  # Tertiary
            rel = np.random.beta(a=5, b=4)   # Mean ~0.55
        supplier_reliability.append(round(float(np.clip(rel, 0.30, 0.99)), 4))
    supplier_reliability = np.array(supplier_reliability)

    # Historical lead time (days) depends on mode & distance
    historical_lead_time = []
    for mode, dist in zip(shipping_modes, distance_km):
        if mode == "Air":
            base = 2 + (dist / 3000)
        elif mode == "Road":
            base = 1.5 + (dist / 400)
        elif mode == "Rail":
            base = 3 + (dist / 500)
        else:  # Sea
            base = 10 + (dist / 600)
        hlt = max(1.0, np.random.normal(loc=base, scale=base * 0.15))
        historical_lead_time.append(round(float(hlt), 1))
    historical_lead_time = np.array(historical_lead_time)

    # Environmental and Operational factors
    weather_risk = np.round(np.random.beta(a=2, b=5, size=num_records), 4)  # 0.0 to 1.0
    capacity_utilization = np.round(np.random.uniform(0.50, 0.98, size=num_records), 4)
    inventory_level = np.random.randint(100, 2000, size=num_records)
    demand = np.random.randint(150, 2500, size=num_records)

    # Current lead time: realistically tied to historical, supplier reliability, weather, congestion
    lead_time_friction = (
        (1.0 - supplier_reliability) * 0.45
        + weather_risk * 0.30
        + np.maximum(0.0, capacity_utilization - 0.75) * 0.60
    )
    current_lead_time = np.round(
        historical_lead_time * (1.0 + lead_time_friction) + np.random.normal(0, 0.3, size=num_records),
        1
    )
    current_lead_time = np.maximum(historical_lead_time * 0.9, current_lead_time)

    # Shipping cost ($): Air is most expensive, Sea is lowest per km
    shipping_cost = []
    for mode, dist, curr_lt in zip(shipping_modes, distance_km, current_lead_time):
        if mode == "Air":
            cost = 2800 + dist * 1.30 + np.random.normal(200, 50)
        elif mode == "Road":
            cost = 900 + dist * 1.70 + np.random.normal(100, 30)
        elif mode == "Rail":
            cost = 1300 + dist * 0.95 + np.random.normal(120, 40)
        else:  # Sea
            cost = 1900 + dist * 0.42 + np.random.normal(150, 50)
        shipping_cost.append(round(float(max(400.0, cost)), 2))
    shipping_cost = np.array(shipping_cost)

    # Disruption probability calculation (Latent Causal Model)
    mode_risk_map = {"Air": -0.85, "Road": 0.0, "Rail": -0.20, "Sea": 0.50}
    mode_risk = np.array([mode_risk_map[m] for m in shipping_modes])

    inventory_stress = np.maximum(0.0, (demand - inventory_level) / (demand + 1.0))
    lead_time_drift = np.maximum(0.0, (current_lead_time - historical_lead_time) / (historical_lead_time + 1e-5))

    # Composite disruption risk latent score
    z = (
        -3.15
        + 3.60 * (1.0 - supplier_reliability)                      # Strong supplier reliability impact
        + 3.20 * weather_risk                                      # Weather disruption impact
        + 2.80 * np.maximum(0.0, capacity_utilization - 0.78)      # Bottleneck congestion above 78%
        + 2.20 * lead_time_drift                                   # Current vs historical lead time inflation
        + 1.10 * inventory_stress                                  # Inventory deficit stress
        + 0.08 * (distance_km / 3000.0)                            # Route distance friction
        + mode_risk                                                # Mode specific vulnerability
        + np.random.normal(0, 0.25, size=num_records)              # Realistic noise
    )

    disruption_prob = 1.0 / (1.0 + np.exp(-z))
    # Disruption flag: triggered when composite disruption probability crosses 0.50
    disrupted = (z >= 0.0).astype(int)

    # Delay days target (for regression)
    mode_delay_adj = {"Air": -2.0, "Road": 0.5, "Rail": 0.0, "Sea": 3.0}
    delay_days = []
    for is_dis, prob, d_km, mode, hlt, clt, w_risk, s_rel, c_util in zip(
        disrupted, disruption_prob, distance_km, shipping_modes, historical_lead_time,
        current_lead_time, weather_risk, supplier_reliability, capacity_utilization
    ):
        if is_dis == 1:
            # Meaningful operational delays
            expected_delay = (
                3.5
                + prob * 8.5
                + (clt - hlt) * 0.75
                + w_risk * 5.0
                + (1.0 - s_rel) * 4.0
                + np.maximum(0.0, c_util - 0.80) * 6.0
                + mode_delay_adj[mode]
                + np.random.normal(0, 0.9)
            )
            actual_delay = max(2.0, expected_delay)
        else:
            # Minor operational delay (0 to ~1.5 days)
            jitter = np.random.exponential(scale=0.30)
            actual_delay = 0.0 if jitter < 0.25 else jitter
            actual_delay = min(1.8, actual_delay)
        delay_days.append(round(float(actual_delay), 1))
    delay_days = np.array(delay_days)

    df = pd.DataFrame({
        "shipment_id": shipment_ids,
        "supplier_id": supplier_ids,
        "supplier_type": supplier_types,
        "origin": origins,
        "destination": destinations,
        "shipping_mode": shipping_modes,
        "distance_km": distance_km,
        "historical_lead_time": historical_lead_time,
        "current_lead_time": current_lead_time,
        "supplier_reliability": supplier_reliability,
        "inventory_level": inventory_level,
        "demand": demand,
        "weather_risk": weather_risk,
        "capacity_utilization": capacity_utilization,
        "shipping_cost": shipping_cost,
        "delay_days": delay_days,
        "disrupted": disrupted
    })

    return df


def main():
    """Main execution function to generate and save data."""
    output_dir = Path("data")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / "supply_chain_data.csv"

    print("Generating synthetic supply chain dataset...")
    df = generate_supply_chain_data(num_records=1500, random_seed=42)
    df.to_csv(output_file, index=False)

    num_rows, num_cols = df.shape
    disruption_pct = (df["disrupted"].mean()) * 100
    avg_delay = df["delay_days"].mean()
    avg_cost = df["shipping_cost"].mean()

    print("\nDataset generated successfully.\n")
    print(f"Rows: {num_rows}")
    print(f"Columns: {num_cols}\n")
    print(f"Disrupted shipments: {disruption_pct:.1f}%")
    print(f"Average delay: {avg_delay:.1f} days")
    print(f"Average shipping cost: ${avg_cost:,.0f}")
    print(f"\nSaved to: {output_file.resolve()}")


if __name__ == "__main__":
    main()
