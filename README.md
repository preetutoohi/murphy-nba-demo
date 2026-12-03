# Debt Collection Next-Best-Action (NBA) Engine (`murphy-nba-demo`)

An end-to-end fintech Next-Best-Action (NBA) decisioning service that combines **causal uplift modeling**, **hard compliance guardrails**, **expected economic recovery optimization**, and **online bandit exploration** behind a **FastAPI** service.

---

## Architecture & Pipeline

* **`src/simulate_data.py`** — Generates 5,000 synthetic debtor records with heterogeneous treatment effects across candidate actions (`no_contact`, `sms_reminder`, `whatsapp_morning`, `voice_evening`), payment outcomes (`paid`), and `recovered_amount`.
* **`src/guardrails.py`** — Filters candidate actions using regulatory and contact-fatigue constraints (`do_not_call`, weekly voice call cadence caps, permitted contact hours, WhatsApp opt-outs, and delinquency eligibility) before scoring occurs.
* **`src/uplift_model.py`** — Trains a regularized **T-Learner** (`LGBMClassifier` per action arm with `n_estimators=60`, `learning_rate=0.03`, `num_leaves=7`, `max_depth=3`, `min_child_samples=60`, `subsample=0.8`, `subsample_freq=1`, `colsample_bytree=0.8`, `reg_alpha=1.0`, `reg_lambda=5.0`) and estimates causal lift over `no_contact` ($\hat{\tau}_a(x) = \hat{P}(Y=1 \mid X=x, A=a) - \hat{P}(Y=1 \mid X=x, A=\text{no\_contact})$), saving artifacts to `models/t_learner_uplift.joblib`.
* **`src/policy_engine.py`** — Ranks guardrail-eligible actions by combining expected incremental recovery ($\text{uplift} \times \text{balance} \times \text{recovery\_ratio}$), channel cost (`ACTION_COST`), and a UCB1-style exploration bonus with stochastic jitter (`bandit_score`). Also supports online outcome feedback via `record_outcome`.
* **`src/app.py`** — Exposes the live REST API via FastAPI and Uvicorn with `/health`, `/recommend`, and `/outcome` endpoints, plus interactive Swagger UI documentation at `/docs`.
* **`demo_client.py`** — End-to-end Python client script that verifies `/health`, sends high-value and guardrail-restricted debtor payloads to `/recommend`, and logs realized outcomes via `/outcome`.

---

## Setup & Execution

### 1. Install Dependencies & Generate Data
With your `.venv` virtual environment active in the project root:

```bash
pip install -r requirements.txt
python src/simulate_data.py