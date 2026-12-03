import os
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional
import numpy as np
import pandas as pd

from src.guardrails import ACTION_TO_HOUR, ALLOWED_ACTIONS, evaluate_guardrails
from src.uplift_model import UpliftTLearner


ACTION_COST = {
    "no_contact": 0.0,
    "sms_reminder": 0.5,
    "whatsapp_morning": 1.5,
    "voice_evening": 8.0,
}

# Average recovery ratio conditional on payment (from data simulation ~0.70)
EXPECTED_RECOVERY_RATIO = 0.70


@dataclass
class RankedAction:
    action: str
    recommended_hour: Optional[int]
    predicted_pay_prob: float
    predicted_uplift: float
    expected_incremental_recovery: float
    action_cost: float
    net_expected_value: float
    exploration_bonus: float
    bandit_score: float


class NextBestActionPolicyEngine:
    """
    Combines compliance guardrails, T-Learner causal uplift, economic value,
    and bandit exploration to rank actions for a debtor.
    """

    def __init__(
        self,
        uplift_model: Optional[UpliftTLearner] = None,
        exploration_weight: float = 15.0,
        seed: int = 42,
    ) -> None:
        self.uplift_model = uplift_model or UpliftTLearner.load()
        self.exploration_weight = exploration_weight
        self.rng = np.random.default_rng(seed)

        # Tracks impressions and cumulative net value for online bandit updates
        self.arm_counts: Dict[str, int] = {a: 1 for a in ALLOWED_ACTIONS}
        self.arm_value_sum: Dict[str, float] = {a: 0.0 for a in ALLOWED_ACTIONS}

    def record_outcome(self, action: str, realized_net_value: float) -> None:
        if action in self.arm_counts:
            self.arm_counts[action] += 1
            self.arm_value_sum[action] += float(realized_net_value)

    def recommend(self, debtor: dict, use_exploration: bool = True) -> dict:
        guardrail_res = evaluate_guardrails(debtor)

        row_df = pd.DataFrame([{
            "days_past_due": debtor.get("days_past_due", 30),
            "balance": debtor.get("balance", 15000.0),
            "past_pickup_rate": debtor.get("past_pickup_rate", 0.3),
            "whatsapp_reply_rate": debtor.get("whatsapp_reply_rate", 0.4),
            "preferred_hour": debtor.get("preferred_hour", 18),
            "calls_this_week": debtor.get("calls_this_week", 0),
            "opted_out_whatsapp": debtor.get("opted_out_whatsapp", 0),
        }])

        pay_probs = self.uplift_model.predict_pay_probs(row_df).iloc[0].to_dict()
        uplifts = self.uplift_model.predict_uplift(row_df).iloc[0].to_dict()
        balance = float(debtor.get("balance", 15000.0))

        total_pulls = sum(self.arm_counts.values())
        ranked: List[RankedAction] = []

        for act in guardrail_res.allowed_actions:
            p_pay = float(pay_probs[act])
            tau = float(uplifts[act])
            inc_recovery = tau * balance * EXPECTED_RECOVERY_RATIO
            cost = ACTION_COST[act]
            net_val = inc_recovery - cost

            if use_exploration:
                # UCB1-style uncertainty bonus + small stochastic jitter
                ucb = self.exploration_weight * np.sqrt(
                    np.log(max(total_pulls, 2)) / self.arm_counts[act]
                )
                jitter = float(self.rng.normal(0.0, 2.0))
                bonus = round(float(ucb + jitter), 2)
            else:
                bonus = 0.0

            ranked.append(
                RankedAction(
                    action=act,
                    recommended_hour=ACTION_TO_HOUR[act],
                    predicted_pay_prob=round(p_pay, 4),
                    predicted_uplift=round(tau, 4),
                    expected_incremental_recovery=round(inc_recovery, 2),
                    action_cost=cost,
                    net_expected_value=round(net_val, 2),
                    exploration_bonus=bonus,
                    bandit_score=round(net_val + bonus, 2),
                )
            )

        ranked.sort(key=lambda item: item.bandit_score, reverse=True)
        best = ranked[0] if ranked else None

        return {
            "debtor_id": debtor.get("debtor_id", "UNKNOWN"),
            "recommended_action": best.action if best else "no_contact",
            "recommended_hour": best.recommended_hour if best else None,
            "ranked_actions": [asdict(r) for r in ranked],
            "blocked_actions": guardrail_res.blocked_reasons,
        }


if __name__ == "__main__":
    engine = NextBestActionPolicyEngine(
        uplift_model=UpliftTLearner.load(os.path.join("models", "t_learner_uplift.joblib"))
    )
    test_debtor = {
        "debtor_id": "DBT_10042",
        "days_past_due": 22,
        "balance": 42000.0,
        "past_pickup_rate": 0.65,
        "whatsapp_reply_rate": 0.70,
        "preferred_hour": 19,
        "calls_this_week": 0,
        "opted_out_whatsapp": 0,
        "do_not_call": 0,
    }
    decision = engine.recommend(test_debtor, use_exploration=True)
    print("Recommended:", decision["recommended_action"], "at hour:", decision["recommended_hour"])
    for item in decision["ranked_actions"]:
        print(" ", item)
    print("Blocked:", decision["blocked_actions"])