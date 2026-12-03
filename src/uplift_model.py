import os
from typing import Dict, List
import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split


FEATURE_COLS: List[str] = [
    "days_past_due",
    "balance",
    "past_pickup_rate",
    "whatsapp_reply_rate",
    "preferred_hour",
    "calls_this_week",
    "opted_out_whatsapp",
]

ACTIONS: List[str] = [
    "no_contact",
    "sms_reminder",
    "whatsapp_morning",
    "voice_evening",
]


class UpliftTLearner:
    """
    T-Learner estimating P(paid=1 | X, action=a) for each action a,
    then computing causal uplift relative to no_contact.
    """

    def __init__(self) -> None:
        self.models: Dict[str, LGBMClassifier] = {}

    def fit(self, df: pd.DataFrame) -> Dict[str, float]:
        X = df[FEATURE_COLS]
        y = df["paid"].astype(int)

        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        action_train = df.loc[X_train.index, "action"]
        action_val = df.loc[X_val.index, "action"]

        metrics: Dict[str, float] = {}

        for act in ACTIONS:
            mask_tr = action_train == act
            mask_va = action_val == act

            clf = LGBMClassifier(
                n_estimators=60,
                learning_rate=0.03,
                num_leaves=7,
                max_depth=3,
                min_child_samples=60,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.8,
                reg_alpha=1.0,
                reg_lambda=5.0,
                random_state=42,
                verbose=-1,
            )
            
            clf.fit(X_train[mask_tr], y_train[mask_tr])
            self.models[act] = clf

            if mask_va.sum() > 10 and len(np.unique(y_val[mask_va])) > 1:
                preds = clf.predict_proba(X_val[mask_va])[:, 1]
                metrics[act] = round(float(roc_auc_score(y_val[mask_va], preds)), 4)

        return metrics

    def predict_pay_probs(self, df: pd.DataFrame) -> pd.DataFrame:
        X = df[FEATURE_COLS]
        probs = {}
        for act in ACTIONS:
            probs[act] = self.models[act].predict_proba(X)[:, 1]
        return pd.DataFrame(probs, index=df.index)

    def predict_uplift(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Returns estimated uplift over 'no_contact' for every action.
        """
        probs = self.predict_pay_probs(df)
        baseline = probs["no_contact"]
        uplift_df = pd.DataFrame(index=df.index)
        for act in ACTIONS:
            uplift_df[act] = probs[act] - baseline
        return uplift_df

    def save(self, directory: str = "models") -> str:
        os.makedirs(directory, exist_ok=True)
        path = os.path.join(directory, "t_learner_uplift.joblib")
        joblib.dump(self.models, path)
        return path

    @classmethod
    def load(cls, path: str = os.path.join("models", "t_learner_uplift.joblib")) -> "UpliftTLearner":
        instance = cls()
        instance.models = joblib.load(path)
        return instance


def train_and_evaluate(data_path: str = os.path.join("data", "synthetic_collections.csv")) -> None:
    df = pd.read_csv(data_path)
    learner = UpliftTLearner()
    auc_scores = learner.fit(df)
    saved_path = learner.save()

    est_uplift = learner.predict_uplift(df)
    print(f"Saved T-Learner models to {saved_path}")
    print("Validation ROC-AUC by action arm:", auc_scores)
    print("\nMean predicted uplift over no_contact:")
    print(est_uplift[["sms_reminder", "whatsapp_morning", "voice_evening"]].mean().round(4))

    # Compare predicted vs true uplift on treated rows
    treated_mask = df["action"] != "no_contact"
    pred_on_treated = np.array([
        est_uplift.loc[idx, act] for idx, act in df.loc[treated_mask, "action"].items()
    ])
    true_on_treated = df.loc[treated_mask, "true_uplift"].values
    mae = float(np.mean(np.abs(pred_on_treated - true_on_treated)))
    corr = float(np.corrcoef(pred_on_treated, true_on_treated)[0, 1])
    print(f"\nTreated-arm Uplift MAE: {mae:.4f} | Pearson r with true_uplift: {corr:.4f}")


if __name__ == "__main__":
    train_and_evaluate()