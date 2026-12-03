import requests

BASE_URL = "http://127.0.0.1:8000"

print("Health:", requests.get(f"{BASE_URL}/health", timeout=5).json())

high_value_debtor = {
    "debtor_id": "DBT_20001",
    "days_past_due": 20,
    "balance": 55000.0,
    "past_pickup_rate": 0.70,
    "whatsapp_reply_rate": 0.75,
    "preferred_hour": 19,
    "calls_this_week": 0,
    "opted_out_whatsapp": 0,
    "do_not_call": 0,
    "use_exploration": False,
}
rec = requests.post(f"{BASE_URL}/recommend", json=high_value_debtor, timeout=5).json()
print(
    "\nHigh-value debtor recommendation:",
    rec["recommended_action"],
    "at hour",
    rec["recommended_hour"],
)
for row in rec["ranked_actions"]:
    print(
        f"  {row['action']}: uplift={row['predicted_uplift']}, "
        f"net_val={row['net_expected_value']}, bandit_score={row['bandit_score']}"
    )

restricted_debtor = {
    "debtor_id": "DBT_20002",
    "days_past_due": 40,
    "balance": 18000.0,
    "past_pickup_rate": 0.20,
    "whatsapp_reply_rate": 0.60,
    "preferred_hour": 10,
    "calls_this_week": 3,
    "opted_out_whatsapp": 1,
    "do_not_call": 0,
    "use_exploration": False,
}
rec_restricted = requests.post(
    f"{BASE_URL}/recommend", json=restricted_debtor, timeout=5
).json()
print("\nRestricted debtor recommendation:", rec_restricted["recommended_action"])
print("  Blocked:", rec_restricted["blocked_actions"])

outcome_resp = requests.post(
    f"{BASE_URL}/outcome",
    json={"action": rec["recommended_action"], "realized_net_value": 1450.0},
    timeout=5,
).json()
print("\nLogged outcome:", outcome_resp)