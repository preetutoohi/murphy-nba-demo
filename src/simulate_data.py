import os
import numpy as np
import pandas as pd


def generate_debt_collection_data(n_samples: int = 5000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    # Debtor profile features
    days_past_due = rng.integers(5, 120, size=n_samples)
    balance = np.round(rng.uniform(2000, 75000, size=n_samples), 2)
    past_pickup_rate = np.round(rng.beta(2, 4, size=n_samples), 3)
    whatsapp_reply_rate = np.round(rng.beta(2.5, 3.5, size=n_samples), 3)
    preferred_hour = rng.choice([10, 14, 18, 19], size=n_samples, p=[0.25, 0.20, 0.35, 0.20])
    calls_this_week = rng.choice([0, 1, 2, 3], size=n_samples, p=[0.40, 0.30, 0.20, 0.10])
    opted_out_whatsapp = rng.choice([0, 1], size=n_samples, p=[0.85, 0.15])

    # Randomized historical actions (for unbiased uplift learning)
    actions = ["no_contact", "sms_reminder", "whatsapp_morning", "voice_evening"]
    action = rng.choice(actions, size=n_samples, p=[0.25, 0.25, 0.25, 0.25])

    # Baseline probability of paying with NO contact ("Always-Takers")
    base_pay_prob = (
        0.18
        - 0.001 * days_past_due
        + 0.08 * past_pickup_rate
        + 0.06 * whatsapp_reply_rate
    )
    base_pay_prob = np.clip(base_pay_prob, 0.02, 0.65)

    # True causal uplift by action and debtor segment
    uplift = np.zeros(n_samples)

    # SMS gives small steady lift on early-stage accounts
    sms_mask = action == "sms_reminder"
    uplift[sms_mask] = np.where(days_past_due[sms_mask] < 45, 0.03, 0.01)

    # WhatsApp works strongly when opted in and user replies on chat
    wa_mask = (action == "whatsapp_morning") & (opted_out_whatsapp == 0)
    uplift[wa_mask] = 0.04 + 0.12 * whatsapp_reply_rate[wa_mask]

    # Voice evening works well for higher balances if not over-called; hurts if fatigued
    voice_mask = action == "voice_evening"
    high_val = balance[voice_mask] > 15000
    not_fatigued = calls_this_week[voice_mask] < 2
    uplift[voice_mask] = np.where(
        not_fatigued,
        np.where(high_val, 0.09 + 0.10 * past_pickup_rate[voice_mask], 0.04),
        -0.05,  # "Sleeping dog" effect when called too much
    )

    final_pay_prob = np.clip(base_pay_prob + uplift, 0.01, 0.90)
    paid = rng.binomial(1, final_pay_prob)

    # Recovery fraction (partial or full payment)
    recovery_fraction = np.where(paid == 1, rng.uniform(0.4, 1.0, size=n_samples), 0.0)
    recovered_amount = np.round(balance * recovery_fraction, 2)

    df = pd.DataFrame({
        "debtor_id": [f"DBT_{10000 + i}" for i in range(n_samples)],
        "days_past_due": days_past_due,
        "balance": balance,
        "past_pickup_rate": past_pickup_rate,
        "whatsapp_reply_rate": whatsapp_reply_rate,
        "preferred_hour": preferred_hour,
        "calls_this_week": calls_this_week,
        "opted_out_whatsapp": opted_out_whatsapp,
        "action": action,
        "true_uplift": np.round(uplift, 4),
        "paid": paid,
        "recovered_amount": recovered_amount,
    })

    os.makedirs("data", exist_ok=True)
    output_path = os.path.join("data", "synthetic_collections.csv")
    df.to_csv(output_path, index=False)
    print(f"Saved {len(df)} rows to {output_path}")
    print(df.groupby("action")[["paid", "recovered_amount"]].mean().round(3))
    return df


if __name__ == "__main__":
    generate_debt_collection_data()