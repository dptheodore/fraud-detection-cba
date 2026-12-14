import type { components } from "./schema";

type Schemas = components["schemas"];
export type ModelSummary = Schemas["ModelSummary"];
export type ModelMetrics = Schemas["ModelMetrics"];
export type Prediction = Schemas["Prediction"];
export type PredictRequest = Schemas["PredictRequest"];
export type ModelName = ModelSummary["name"];
export type View = ModelMetrics["view"];

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`/api${path}`, init);
  if (response.ok) return (await response.json()) as T;
  const detail = await response
    .json()
    .then((body: { detail?: unknown }) => body.detail)
    .catch(() => undefined);
  throw new Error(describe(detail) ?? `The server answered ${response.status}`);
}

function describe(detail: unknown): string | undefined {
  if (typeof detail === "string") return detail;
  if (!Array.isArray(detail)) return undefined;
  return detail
    .map((e: { loc?: unknown[]; msg?: string }) => `${e.loc?.slice(1).join(".")}: ${e.msg}`)
    .join("; ");
}

export const getModels = () => request<ModelSummary[]>("/models");

export function getMetrics(name: ModelName, view: View, threshold?: number) {
  const query = new URLSearchParams({ view });
  if (threshold !== undefined) query.set("threshold", String(threshold));
  return request<ModelMetrics>(`/models/${name}/metrics?${query}`);
}

export const predict = (name: ModelName, body: PredictRequest) =>
  request<Prediction>(`/predict/${name}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
