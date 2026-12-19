import type { FeatureSet, ModelName } from "./api";

export const LABELS: Record<ModelName, string> = {
  "logistic-regression": "Logistic regression",
  xgboost: "XGBoost",
  lstm: "LSTM",
  "lstm-focal": "LSTM, focal loss",
};

export const FEATURE_LABELS: Record<FeatureSet, string> = {
  engineered: "engineered features",
  raw: "raw features",
};

/** Color belongs to the model, whatever else is on screen. Raw features draw it dashed. */
export const COLORS: Record<ModelName, string> = {
  "logistic-regression": "var(--series-1)",
  xgboost: "var(--series-2)",
  lstm: "var(--series-3)",
  "lstm-focal": "var(--series-4)",
};

/** A PR-AUC difference, signed. */
export function change(d: number | null | undefined): string {
  if (d == null) return "–";
  return `${d >= 0 ? "+" : "−"}${Math.abs(d).toFixed(3)}`;
}

export const integer = (n: number) => n.toLocaleString("en-US");

export function percent(p: number | null | undefined): string {
  if (p == null) return "–";
  if (p > 0 && p < 0.0001) return "<0.01%";
  return `${(p * 100).toFixed(p < 0.1 ? 2 : 1)}%`;
}

/** Enough digits to tell apart thresholds that crowd against 0 or 1. */
export function threshold(t: number): string {
  const room = Math.min(t, 1 - t);
  if (room <= 0) return String(t);
  return t.toFixed(Math.min(Math.max(4, 2 - Math.floor(Math.log10(room))), 8));
}
