export type AnswerType =
  | "categorical"
  | "counting"
  | "numerical"
  | "localization"
  | "spatial"
  | "ocr";

export interface GTBox {
  label: string;
  box: [number, number, number, number];
  role: string;
}

export interface Task {
  id: string;
  generator: string;
  domain: string;
  domainTitle: string;
  stressLevel: number;
  tier: 1 | 2 | 3;
  question: string;
  answer: unknown;
  answerDisplay: string;
  answerType: AnswerType;
  tolerance: { abs: number; rel: number };
  rationale: string;
  boxes: GTBox[];
  predBoxes: { label: string; box: [number, number, number, number] }[];
  image: string;
  size: [number, number];
  stressOps: string[];
  model: string;
  passed: boolean;
  errorType: string;
  latencyMs: number;
  confidence: number;
  rawOutput: string;
  tokens: number;
}

export interface Record_ {
  model: string;
  domain: string;
  generator: string;
  stress_level: number;
  passed: boolean;
  score: number;
  metric: string;
  metric_value: number | null;
  latency_ms: number;
  error_type: string;
  source: string;
  token_usage: number;
  confidence: number | null;
}

export interface Aggregate {
  model: string;
  provider: string;
  n_tasks: number;
  overall_accuracy: number;
  spatial_score: number;
  numerical_precision: number;
  mean_iou: number;
  mean_latency_ms: number;
  total_tokens: number;
  error_breakdown: Record<string, number>;
  matrix: Record<string, Record<string, number>>;
  failure_cliff: { level: number; accuracy: number } | null;
}

export const DOMAINS: { key: string; title: string }[] = [
  { key: "charts", title: "Charts" },
  { key: "spatial", title: "Spatial" },
  { key: "ui", title: "UI" },
  { key: "ocr", title: "OCR" },
];

export const LEVELS = [
  { key: 0, name: "Clean", desc: "Baseline render" },
  { key: 1, name: "Low Contrast", desc: "Contrast crush + palette shift" },
  { key: 2, name: "Visual Noise", desc: "Clutter, distractors, axis noise" },
  { key: 3, name: "Severe", desc: "Blur + rotation + downscale" },
];
