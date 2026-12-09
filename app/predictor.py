"""Model loading, validation, propensity scoring, and 3-Tier operational routing."""

from __future__ import annotations

import io
import json
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = BASE_DIR / "models" / "model_deposito.joblib"
DEFAULT_CONFIG_PATH = BASE_DIR / "models" / "model_config.json"

# Empirically calibrated on the 20% stratified test set (80th & 60th percentiles)
TIER_1_MIN_PROBA = 0.1317
TIER_2_MIN_PROBA = 0.0754

EX_POST_COLUMNS = {"duration", "y"}

TIER_GUIDANCE = {
    "Tier 1 (Top 20%)": "Prioritaskan ke agen senior / RM via cellular (konversi historis 36,7%–52,3%).",
    "Tier 2 (Desil 3–4)": "Hubungi agen reguler saat Golden Months, batasi maks 3 panggilan.",
    "Tier 3 (Sisa 60%)": "Hentikan outbound call; alihkan ke kanal digital berbiaya rendah.",
}


def assign_operational_tier(score: float) -> tuple[str, str]:
    """Map a continuous propensity score to the 3-Tier call center operating model."""
    if score >= TIER_1_MIN_PROBA:
        tier = "Tier 1 (Top 20%)"
    elif score >= TIER_2_MIN_PROBA:
        tier = "Tier 2 (Desil 3–4)"
    else:
        tier = "Tier 3 (Sisa 60%)"
    return tier, TIER_GUIDANCE[tier]


class PropensityService:
    """Encapsulates serialized model loading and ex-ante propensity inference."""

    def __init__(
        self,
        model_path: Path = DEFAULT_MODEL_PATH,
        config_path: Path = DEFAULT_CONFIG_PATH,
    ) -> None:
        self.model_path = Path(model_path)
        self.config_path = Path(config_path)

        with self.config_path.open("r", encoding="utf-8") as f:
            self.config: dict[str, Any] = json.load(f)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.model = joblib.load(self.model_path)

        self.features: list[str] = list(self.config["selected_features"])
        self.optimal_threshold: float = float(self.config["optimal_threshold"])
        self.model_name: str = str(self.config["model_name"])

    def score_dataframe(self, df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
        """Validate required ex-ante features, score rows, and sort descending."""
        if df.empty:
            raise ValueError("Dataset input kosong (0 baris).")

        dropped_ex_post = [c for c in df.columns if c in EX_POST_COLUMNS]
        work_df = df.drop(columns=dropped_ex_post, errors="ignore").copy()

        missing = [c for c in self.features if c not in work_df.columns]
        if missing:
            raise ValueError(f"Kolom wajib tidak ditemukan: {', '.join(missing)}")

        ordered_df = work_df[self.features].copy()
        if ordered_df.isna().any().any():
            null_cols = ordered_df.columns[ordered_df.isna().any()].tolist()
            raise ValueError(f"Terdapat nilai kosong (NaN) pada kolom: {', '.join(null_cols)}")

        probs = self.model.predict_proba(ordered_df)[:, 1]
        scores = np.round(probs, 4)

        result_df = ordered_df.copy()
        result_df["propensity_score"] = scores
        result_df["recommended_call"] = result_df["propensity_score"] >= self.optimal_threshold
        result_df["decision_label"] = np.where(
            result_df["recommended_call"],
            "Prioritas Hubungi (Yes)",
            "Lewati (No)",
        )

        tiers = [assign_operational_tier(float(s)) for s in scores]
        result_df["operational_tier"] = [t[0] for t in tiers]
        result_df["tier_action"] = [t[1] for t in tiers]

        result_df = (
            result_df.sort_values(by="propensity_score", ascending=False)
            .reset_index(drop=True)
        )
        result_df["rank"] = np.arange(1, len(result_df) + 1)
        return result_df, dropped_ex_post

    def predict_single(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Score a single customer dictionary."""
        df_single = pd.DataFrame([payload])[self.features]
        scored, _ = self.score_dataframe(df_single)
        row = scored.iloc[0]
        return {
            "propensity_score": float(row["propensity_score"]),
            "threshold_used": self.optimal_threshold,
            "recommended_call": bool(row["recommended_call"]),
            "decision_label": str(row["decision_label"]),
            "operational_tier": str(row["operational_tier"]),
            "tier_action": str(row["tier_action"]),
        }

    def predict_records(self, records: list[dict[str, Any]]) -> dict[str, Any]:
        """Score a list of customer records and summarize tier distribution."""
        df_in = pd.DataFrame(records)
        return self._build_batch_response(df_in)

    def predict_csv_bytes(self, raw_bytes: bytes) -> tuple[dict[str, Any], pd.DataFrame]:
        """Parse comma- or semicolon-delimited CSV bytes and return scored results."""
        if not raw_bytes:
            raise ValueError("File CSV kosong.")

        text = raw_bytes.decode("utf-8-sig")
        first_line = text.splitlines()[0] if text.splitlines() else ""
        sep = ";" if first_line.count(";") > first_line.count(",") else ","
        df_in = pd.read_csv(io.StringIO(text), sep=sep)
        response = self._build_batch_response(df_in)
        scored_df = pd.DataFrame(response["results"])
        return response, scored_df

    def _build_batch_response(self, df_in: pd.DataFrame) -> dict[str, Any]:
        scored, dropped_ex_post = self.score_dataframe(df_in)
        n_total = len(scored)
        n_call = int(scored["recommended_call"].sum())
        t1 = int((scored["operational_tier"] == "Tier 1 (Top 20%)").sum())
        t2 = int((scored["operational_tier"] == "Tier 2 (Desil 3–4)").sum())
        t3 = int((scored["operational_tier"] == "Tier 3 (Sisa 60%)").sum())

        return {
            "threshold_used": self.optimal_threshold,
            "summary": {
                "total_customers": n_total,
                "recommended_call_count": n_call,
                "recommended_call_pct": round((n_call / n_total) * 100, 2),
                "tier_1_count": t1,
                "tier_2_count": t2,
                "tier_3_count": t3,
                "avg_propensity_score": round(float(scored["propensity_score"].mean()), 4),
                "dropped_ex_post_columns": dropped_ex_post,
            },
            "results": scored.to_dict(orient="records"),
        }
