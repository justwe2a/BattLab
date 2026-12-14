export type Config = {
  target_kind?: string;
  ev_scope?: string;
  threshold_scope?:string;
  threshold_objective?: string;
  vehicle_aggregation?: string;
  test_fraction?: number;
  sampling_step?: number | null;
  soh_horizon?: number | null;
  dataset_id: string;
  observation_n: number | null;
  models: string[];
  window: string;
  despike_capacity: boolean;
  target_transform: string;
  eval_mode: string;
};
export type Plan = {
  base_config?: Config | null;
  retry_of?: string | null;
  tier?: string;
  auto_review?: boolean;
  custom_observation_input?: 'features'|'raw_history';
  custom_request?:string;
  goal: string;
  config: Config;
  dataset: string;
  split: string;
  version: number;
  branch_id: string;
};
export type Metrics = {
  n: number;
  AUROC?: number|null; PR_AUC?: number|null; F1?:number|null; Recall?:number|null; FNR?:number|null; FPR?:number|null;
  by_brand?:Record<string,Metrics>; threshold?:number; confusion_matrix?:number[][];
  positive_support?:number; negative_support?:number; reasons?:Record<string,string>;
  RMSE: number;
  MAE: number;
  MAPE_percent: number;
  n_cells?: number;
  cell_RMSE?: number;
  cell_MAE?: number;
};
export type Run = {
  id: string;
  branch_id: string;
  model: string;
  status: string;
  config: Config;
  result: {
    metrics: Record<string, Metrics>;
    target_transform_resolved: string;
  } | null;
};
export type Artifact = {
  id: string;
  branch_id: string;
  run_id?: string | null;
  kind: string;
  path: string;
};
export type Branch = {
  id: string;
  parent_branch_id: string | null;
  description: string;
};
export type Message = {
  id: string;
  branch_id: string;
  role: string;
  payload: Record<string, any>;
};
export type DataCard = {
  feature_columns?: string[];
  feature_names?: Record<string,string>;
  dataset_id: string;
  available?: boolean;
  unavailable_reason?: string;
  name: string;
  table_type: string;
  entities: number;
  train_cells: number;
  test_cells: number;
  split: string;
  label_note: string;
  phenomena: string[];
  config: { observation_n: number; nominal_capacity_ah?: number | null };
};
export type Experiment = {
  retry_task?: {task_id:string; branch_id:string; plan_version:number; status:"failed"|"cancelled"|"interrupted"; error:string} | null;
  active_task?: {task_id:string; status:string} | null;
  archived?:number;
  id: string;
  title: string;
  mode: string;
  state: string;
  dataset_id: string;
  active_branch_id: string;
  pending_plan: Plan | null;
  branches: Branch[];
  runs: Run[];
  artifacts: Artifact[];
  messages: Message[];
  data_card: DataCard;
};
export type ImportConfig = {
  sheet: string | null;
  table_type: string;
  mapping: {
    entity: string | null;
    target: string | null;
    cycle: string | null;
    capacity: string | null;
    features: string[];
  };
  capacity_unit: string | null;
  observation_n: number;
  target_rule: string;
  nominal_capacity_ah: number | null;
  eol_fraction: number;
  name: string;
};
export type Preview = {
  import_id: string;
  filename: string;
  sheets: string[];
  sheet: string | null;
  columns: string[];
  rows: number;
  sample: Record<string, unknown>[];
  inferred: ImportConfig;
  warnings: string[];
  ambiguities: string[];
};
export type ErrorResult = {
  run_id: string;
  evaluation: string;
  cells: {
    cell_id: string;
    sample_id?: string;
    vehicle_id?:string; error_type?:string; y_score?:number; threshold?:number;
    y_true: number;
    y_pred: number;
    absolute_error: number;
    capacity_anomalies: unknown[];
  }[];
};
