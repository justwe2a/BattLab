"""Public experiment and in-process tool contracts."""
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, model_serializer

ModelName = Literal['dummy','variance_linear','ridge','xgboost','elasticnet','lightgbm','logistic_regression','torch_mlp','torch_cnn1d','custom']
Window = Literal['official_11_101','recorded_10_100','early_n','provided_features','history_to_t']

class Schema(BaseModel):
    model_config = ConfigDict(extra='forbid')

class ExperimentConfig(Schema):
    dataset_id: str = 'MATR'
    target_kind: Literal['total_life','remaining_cycles','soh','fault_presence'] = 'total_life'
    ev_scope: Literal['brand3','brand2','brand2+3'] = 'brand2+3'
    threshold_scope: Literal['shared','per_brand'] = 'shared'
    threshold_objective: Literal['f1','f2'] = 'f1'
    vehicle_aggregation: Literal['q90','mean','custom'] = 'q90'
    test_fraction: float = Field(default=.25,gt=0,lt=.5)
    sampling_step: int | None = Field(default=100,ge=1)
    soh_horizon: int | None = Field(default=50,ge=1)
    observation_n: int | None = Field(default=None,ge=3)
    models: list[ModelName] = Field(default_factory=lambda:['variance_linear','ridge','xgboost'],min_length=1)
    window: Window = 'official_11_101'
    despike_capacity: bool = False
    target_transform: Literal['auto','none','log_zscore'] = 'auto'
    eval_mode: Literal['cv5','cv5_and_test'] = 'cv5'

class Plan(Schema):
    base_config: ExperimentConfig | None = None
    retry_of: str | None = None
    tier: Literal['quick','standard','deep'] = 'standard'
    auto_review: bool = False
    custom_observation_input: Literal['features','raw_history'] = 'features'
    custom_request: str | None = None
    goal: str
    config: ExperimentConfig = Field(default_factory=ExperimentConfig)
    dataset: str = 'MATR'
    split: str = 'official_41_42'
    version: int = 0
    branch_id: str = ''
    explanation: str = '训练电芯内五折验证；正式指标由落盘预测独立重算。'

class Metrics(Schema):
    n: int
    RMSE: float
    MAE: float
    MAPE_percent: float
    n_cells: int | None = None
    cell_RMSE: float | None = None
    cell_MAE: float | None = None

    @model_serializer(mode='wrap')
    def omit_unused_cell_metrics(self,handler):
        return {k:v for k,v in handler(self).items() if v is not None}

class ClassificationMetrics(Schema):
    n: int
    AUROC: float | None
    PR_AUC: float | None
    F1: float | None
    Recall: float | None
    FNR: float | None
    FPR: float | None
    confusion_matrix: list[list[int]]
    positive_support: int
    negative_support: int
    reasons: dict[str,str] = Field(default_factory=dict)
    by_brand: dict[str,dict] = Field(default_factory=dict)
    threshold: float | None = None

class RunView(Schema):
    run_id: str
    branch_id: str
    model: ModelName
    config: ExperimentConfig
    metrics: dict[str,Metrics | ClassificationMetrics]
    target_transform_resolved: str
    duration_seconds: float
    artifact_ids: list[str] = Field(default_factory=list)
    cache_hit: bool
    test_exposed: bool

class ProfileInput(Schema):
    dataset_id: str = 'MATR'

class ProfileOutput(Schema):
    dataset: str
    train_cells: int
    test_cells: int
    windows: dict[str,str]
    phenomena: list[str]
    data_card: dict = Field(default_factory=dict)

class RunInput(Schema):
    config: ExperimentConfig = Field(default_factory=ExperimentConfig)

class RunOutput(Schema):
    runs: list[RunView]

class CompareInput(Schema):
    run_ids: list[str] = Field(min_length=1)

class ComparisonRow(Schema):
    dataset_id: str = 'MATR'
    target_kind: str = 'total_life'
    threshold_scope: str = 'shared'
    threshold_objective: str | None = None
    vehicle_aggregation: str | None = None
    ev_scope: str | None = None
    test_fraction: float | None = None
    sampling_step: int | None = None
    soh_horizon: int | None = None
    observation_n: int | None = None
    run_id: str
    branch_id: str
    model: str
    window: str
    despike_capacity: bool
    target_transform: str
    eval_mode: str
    evaluation: Literal['cv5_oof','test']
    metrics: Metrics | ClassificationMetrics

class CompareOutput(Schema):
    rows: list[ComparisonRow]
    differences: list[str]
    note: str = 'CV 与测试分别列出；不同数据集/窗口/处理/目标变换不能当作同条件算法消融。已查看的测试结果用于诊断，不用于调参。'

class ErrorsInput(Schema):
    run_id: str
    evaluation: Literal['cv5_oof','test'] = 'cv5_oof'
    top_k: int = Field(default=5,ge=1,le=42)

class ErrorCell(Schema):
    cell_id: str
    sample_id: str | None = None
    vehicle_id: str | None = None
    error_type: str | None = None
    y_score: float | None = None
    threshold: float | None = None
    y_true: float
    y_pred: float
    error: float
    absolute_error: float
    features: dict[str,float]
    capacity_anomalies: list[dict]

class ErrorsOutput(Schema):
    run_id: str
    model: ModelName
    used_feature_columns: list[str]
    evaluation: str
    cells: list[ErrorCell]

class PlotInput(Schema):
    dataset_id: str = 'MATR'
    kind: Literal['model_comparison','pred_vs_true','cell_capacity_curve','delta_q_curve','roc_pr_curve','confusion_matrix','vehicle_risk_ranking']
    run_ids: list[str] = Field(default_factory=list)
    evaluation: Literal['cv5_oof','test'] = 'cv5_oof'
    cell_id: str | None = None
    first_n: int = Field(default=101,ge=2,le=3000)
    window: Window = 'official_11_101'

class ArtifactView(Schema):
    artifact_id: str
    branch_id: str
    kind: str
    path: str

class PlotOutput(Schema):
    artifacts: list[ArtifactView]
    diagnostics: dict = Field(default_factory=dict)

class BranchInput(Schema):
    description: str = Field(min_length=1)
    parent_branch_id: str | None = None

class BranchOutput(Schema):
    branch_id: str
    parent_branch_id: str | None
    description: str

class RecommendInput(Schema):
    branch_id: str

class ChatInput(Schema):
    message: str = Field(min_length=1)
    branch_id: str | None = None
    analysis_run_id: str | None = None
    analysis_evaluation: Literal['cv5_oof','test'] | None = None

class ConfirmInput(Schema):
    modifications: str = ''
    branch_id: str | None = None
    plan_version: int | None = None

class PlanUpdate(Schema):
    branch_id: str
    plan_version: int
    config: ExperimentConfig
    auto_review: bool | None = None

class CreateExperiment(Schema):
    dataset_id: str = 'MATR'
    title: str = 'MATR 实验'
    mode: Literal['auto','local','deepseek'] = 'auto'
    cloud_consent: bool = Field(default=False, strict=True)

class ChatOutput(Schema):
    state: str
    branch_id: str
    message: str
    plan: Plan | None = None
    events: list[dict] = Field(default_factory=list)
    citations: list[dict] = Field(default_factory=list)
    charts: list[dict] = Field(default_factory=list)
    routing: dict | None = None
