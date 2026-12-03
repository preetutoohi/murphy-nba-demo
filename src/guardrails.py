from dataclasses import dataclass
from typing import Dict, List


ALLOWED_ACTIONS = [
    "no_contact",
    "sms_reminder",
    "whatsapp_morning",
    "voice_evening",
]

ACTION_TO_HOUR = {
    "no_contact": None,
    "sms_reminder": 11,
    "whatsapp_morning": 10,
    "voice_evening": 19,
}


@dataclass
class GuardrailResult:
    allowed_actions: List[str]
    blocked_reasons: Dict[str, str]


def evaluate_guardrails(debtor: dict) -> GuardrailResult:
    """
    Filter candidate actions using compliance, opt-out, and cadence/fatigue rules.
    """
    allowed: List[str] = []
    blocked: Dict[str, str] = {}

    calls_this_week = int(debtor.get("calls_this_week", 0))
    opted_out_whatsapp = int(debtor.get("opted_out_whatsapp", 0))
    days_past_due = int(debtor.get("days_past_due", 0))
    do_not_call = int(debtor.get("do_not_call", 0))

    for action in ALLOWED_ACTIONS:
        if action == "no_contact":
            allowed.append(action)
            continue

        if do_not_call == 1:
            blocked[action] = "Debtor flagged on Do-Not-Contact / legal hold list"
            continue

        if action == "whatsapp_morning" and opted_out_whatsapp == 1:
            blocked[action] = "Debtor opted out of WhatsApp communications"
            continue

        if action == "voice_evening":
            if calls_this_week >= 3:
                blocked[action] = "Weekly voice call cadence cap (max 3/week) reached"
                continue
            hour = ACTION_TO_HOUR[action]
            if hour is not None and (hour < 8 or hour > 20):
                blocked[action] = "Outside permitted voice contact hours (08:00-20:00)"
                continue

        if action == "sms_reminder" and days_past_due < 1:
            blocked[action] = "Account is not past due"
            continue

        allowed.append(action)

    return GuardrailResult(allowed_actions=allowed, blocked_reasons=blocked)


if __name__ == "__main__":
    sample_debtor = {
        "debtor_id": "DBT_10001",
        "days_past_due": 25,
        "balance": 24000.0,
        "calls_this_week": 3,
        "opted_out_whatsapp": 1,
        "do_not_call": 0,
    }
    res = evaluate_guardrails(sample_debtor)
    print("Allowed:", res.allowed_actions)
    print("Blocked:", res.blocked_reasons)