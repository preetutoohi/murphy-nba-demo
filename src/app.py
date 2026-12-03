from typing import Optional
from fastapi import FastAPI
from pydantic import BaseModel, Field

from src.policy_engine import NextBestActionPolicyEngine


class DebtorRequest(BaseModel):
    debtor_id: str = Field(default="DBT_10001")
    days_past_due: int = Field(default=30, ge=0)
    balance: float = Field(default=25000.0, gt=0)
    past_pickup_rate: float = Field(default=0.4, ge=0.0, le=1.0)
    whatsapp_reply_rate: float = Field(default=0.5, ge=0.0, le=1.0)
    preferred_hour: int = Field(default=18, ge=0, le=23)
    calls_this_week: int = Field(default=0, ge=0)
    opted_out_whatsapp: int = Field(default=0, ge=0, le=1)
    do_not_call: int = Field(default=0, ge=0, le=1)
    use_exploration: bool = Field(default=True)


class OutcomeRequest(BaseModel):
    action: str
    realized_net_value: float


app = FastAPI(
    title="Debt Collection Next-Best-Action (NBA) Engine",
    description="Causal Uplift + Compliance Guardrails + Bandit Policy API",
    version="1.0.0",
)

policy_engine: Optional[NextBestActionPolicyEngine] = None


@app.on_event("startup")
def startup_event() -> None:
    global policy_engine
    policy_engine = NextBestActionPolicyEngine()


@app.get("/health")
def health_check() -> dict:
    return {"status": "ok", "model_loaded": policy_engine is not None}


@app.post("/recommend")
def recommend_action(payload: DebtorRequest) -> dict:
    assert policy_engine is not None
    return policy_engine.recommend(
        debtor=payload.model_dump(),
        use_exploration=payload.use_exploration,
    )


@app.post("/outcome")
def log_outcome(payload: OutcomeRequest) -> dict:
    assert policy_engine is not None
    policy_engine.record_outcome(
        action=payload.action,
        realized_net_value=payload.realized_net_value,
    )
    return {
        "status": "recorded",
        "arm_counts": policy_engine.arm_counts,
        "arm_value_sum": {k: round(v, 2) for k, v in policy_engine.arm_value_sum.items()},
    }