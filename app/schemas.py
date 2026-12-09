"""Pydantic request and response schemas for the propensity scoring API."""

from typing import Literal
from pydantic import BaseModel, ConfigDict, Field


JobType = Literal[
    "admin.", "blue-collar", "entrepreneur", "housemaid", "management",
    "retired", "self-employed", "services", "student", "technician",
    "unemployed", "unknown",
]
MaritalType = Literal["divorced", "married", "single"]
EducationType = Literal["primary", "secondary", "tertiary", "unknown"]
BinaryFlag = Literal["no", "yes"]
ContactType = Literal["cellular", "telephone", "unknown"]
MonthType = Literal[
    "jan", "feb", "mar", "apr", "may", "jun",
    "jul", "aug", "sep", "oct", "nov", "dec",
]
PoutcomeType = Literal["failure", "other", "success", "unknown"]


class CustomerFeatures(BaseModel):
    """15 ex-ante customer and campaign features available before a phone call."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "age": 51,
                "job": "management",
                "marital": "married",
                "education": "tertiary",
                "default": "no",
                "balance": 469,
                "housing": "no",
                "loan": "no",
                "contact": "cellular",
                "day": 15,
                "month": "apr",
                "campaign": 1,
                "pdays": 181,
                "previous": 2,
                "poutcome": "success",
            }
        }
    )

    age: int = Field(..., ge=18, le=120, description="Usia nasabah (tahun)")
    job: JobType = Field(..., description="Kategori pekerjaan nasabah")
    marital: MaritalType = Field(..., description="Status pernikahan")
    education: EducationType = Field(..., description="Tingkat pendidikan terakhir")
    default: BinaryFlag = Field(..., description="Memiliki kredit macet (yes/no)")
    balance: float = Field(..., description="Rata-rata saldo tahunan (€)")
    housing: BinaryFlag = Field(..., description="Memiliki kredit KPR (yes/no)")
    loan: BinaryFlag = Field(..., description="Memiliki pinjaman pribadi (yes/no)")
    contact: ContactType = Field(..., description="Media komunikasi kontak")
    day: int = Field(..., ge=1, le=31, description="Tanggal rencana kontak (1-31)")
    month: MonthType = Field(..., description="Bulan rencana kontak (jan-dec)")
    campaign: int = Field(..., ge=1, description="Urutan panggilan kampanye berjalan (>= 1)")
    pdays: int = Field(..., ge=-1, description="Hari sejak kampanye sebelumnya (-1 jika belum pernah)")
    previous: int = Field(..., ge=0, description="Jumlah kontak pada kampanye sebelumnya")
    poutcome: PoutcomeType = Field(..., description="Hasil kampanye telemarketing sebelumnya")


class PredictionResponse(BaseModel):
    """Single customer propensity prediction and 3-Tier operational routing."""

    propensity_score: float
    threshold_used: float
    recommended_call: bool
    decision_label: str
    operational_tier: str
    tier_action: str


class ScoredCustomerRow(CustomerFeatures):
    """Customer record enriched with propensity score and operational tier."""

    rank: int
    propensity_score: float
    recommended_call: bool
    decision_label: str
    operational_tier: str
    tier_action: str


class BatchSummary(BaseModel):
    """Aggregate operational metrics for a batch scoring run."""

    total_customers: int
    recommended_call_count: int
    recommended_call_pct: float
    tier_1_count: int
    tier_2_count: int
    tier_3_count: int
    avg_propensity_score: float
    dropped_ex_post_columns: list[str] = Field(default_factory=list)


class BatchPredictionResponse(BaseModel):
    """Batch scoring result sorted descending by propensity score."""

    threshold_used: float
    summary: BatchSummary
    results: list[ScoredCustomerRow]


class HealthResponse(BaseModel):
    """API health status payload."""

    status: str
    model_loaded: bool
    model_name: str
    optimal_threshold: float
    feature_count: int
