import { cleanup, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, expect, test, vi } from "vitest";
import type { Comparison, ModelMetrics, ModelSummary, Prediction } from "./api";
import { App } from "./App";
import { change, percent, threshold } from "./format";
import { at } from "./PRChart";
import { PRESETS, toRequest } from "./Predict";

const topline = { pr_auc: 0.5, precision: 0.1, recall: 0.8, fraud_caught_at_5_to_1: 0.6, transactions: 1000, frauds: 10 };
const weighted = { kind: "weighted-cross-entropy" as const, fraud_weight: 233.5 };
const focal = { kind: "focal" as const, gamma: 2, alpha: 0.5 };
const trained = (pr_auc: number, all: number, threshold: number, loss: ModelSummary["variants"][string]["loss"] = weighted) => ({
  status: "trained" as const, version: "a", threshold, target_recall: 0.8, loss,
  metrics: { headline: { ...topline, pr_auc }, all: { ...topline, pr_auc: all } },
});
const untrained = { status: "untrained" as const };
const models: ModelSummary[] = [
  { name: "logistic-regression", variants: { engineered: trained(0.5, 0.7, 0.4), raw: trained(0.3, 0.6, 0.4) } },
  { name: "xgboost", variants: { engineered: trained(0.6, 0.5, 0.6), raw: trained(0.45, 0.5, 0.6) } },
  { name: "lstm", variants: { engineered: untrained, raw: untrained } },
  { name: "lstm-focal", variants: { engineered: untrained, raw: trained(0.2, 0.3, 0.5, focal) } },
];
const curve = [
  { threshold: 0.9, precision: 0.9, recall: 0.2 },
  { threshold: 0.4, precision: 0.1, recall: 0.8 },
  { threshold: 0, precision: 0.01, recall: 1 },
];

let calls: { url: URL; body?: Record<string, unknown> }[];

function comparison(view: "headline" | "all"): Comparison {
  return {
    view,
    rows: models.map((m) => {
      const raw = m.variants.raw?.metrics?.[view] ?? null;
      const engineered = m.variants.engineered?.metrics?.[view] ?? null;
      return { model: m.name, raw, engineered, pr_auc_change: raw && engineered ? engineered.pr_auc - raw.pr_auc : null };
    }),
  };
}

function answer(url: URL): unknown {
  if (url.pathname === "/api/models") return models;
  if (url.pathname === "/api/compare") return comparison(url.searchParams.get("view") as "headline" | "all");
  const [, , kind, name] = url.pathname.split("/");
  const featureSet = (url.searchParams.get("feature_set") ?? "engineered") as "raw" | "engineered";
  if (kind === "predict")
    return { transaction_id: "id-1", model: name, feature_set: featureSet, model_version: "a", score: 0.7, fraud_probability: 0.01, threshold: 0.6, is_flagged: true, is_first_transaction: true, history_length: 0 } as Prediction;
  const used = Number(url.searchParams.get("threshold") ?? 0.4);
  const view = url.searchParams.get("view") as "headline" | "all";
  const row = comparison(view).rows.find((r) => r.model === name)!;
  return {
    name, feature_set: featureSet, view, operating_threshold: 0.4, threshold_used: used, pr_auc: 0.5, fraud_rate: 0.01,
    precision: 0.1, recall: 0.8, pr_curve: curve,
    confusion: { true_positives: used > 0.5 ? 3 : 8, false_positives: 72, false_negatives: 2, true_negatives: 918 },
    raw_vs_engineered: { raw: row.raw, engineered: row.engineered, pr_auc_change: row.pr_auc_change },
  } as ModelMetrics;
}

beforeEach(() => {
  calls = [];
  location.hash = "";
  vi.stubGlobal("fetch", async (path: string, init?: RequestInit) => {
    const url = new URL(path, "http://test");
    calls.push({ url, body: init?.body ? JSON.parse(String(init.body)) : undefined });
    return new Response(JSON.stringify(answer(url)));
  });
});
afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

function section(heading: RegExp) {
  return within(screen.getByRole("heading", { name: heading }).closest("section")!);
}

test("comparison ranks trained models and says which are untrained", async () => {
  render(<App />);
  await screen.findByRole("heading", { name: /Which model/ });
  const ranking = section(/Which model/);
  expect(await ranking.findByText("0.600 (best)")).toBeTruthy();
  expect(ranking.getAllByText("Not trained yet")).toHaveLength(2);
  expect(calls.some((c) => c.url.pathname.includes("/models/lstm"))).toBe(false);
  await userEvent.click(screen.getByLabelText(/All fraud/));
  expect(await section(/Which model/).findByText("0.700 (best)")).toBeTruthy();
});

test("raw against engineered: every model, both feature sets, and the change", async () => {
  render(<App />);
  const table = await screen.findByRole("heading", { name: /Do engineered features help/ });
  const rows = within(table.closest("section")!);
  const xgboost = within((await rows.findByRole("link", { name: "XGBoost" })).closest("tr")!);
  expect(xgboost.getByText("0.450 (best)")).toBeTruthy();
  expect(xgboost.getByText("0.600 (best)")).toBeTruthy();
  expect(xgboost.getByText("+0.150")).toBeTruthy();
  const focal = within(rows.getByRole("link", { name: "LSTM, focal loss" }).closest("tr")!);
  expect(focal.getByText("Not trained")).toBeTruthy();
  expect(focal.getByText("–")).toBeTruthy();
});

test("the feature switch shows the raw variants", async () => {
  render(<App />);
  await screen.findByRole("heading", { name: /Which model/ });
  expect(await section(/Which model/).findByText("0.600 (best)")).toBeTruthy();
  await userEvent.click(screen.getByLabelText(/Raw:/));
  const ranking = section(/Which model .* raw features/);
  expect(await ranking.findByText("0.450 (best)")).toBeTruthy();
  expect(ranking.getByRole("link", { name: "LSTM, focal loss" })).toBeTruthy();
  await waitFor(() =>
    expect(calls.some((c) => c.url.pathname === "/api/models/lstm-focal/metrics" && c.url.searchParams.get("feature_set") === "raw")).toBe(true),
  );
});

test("changing the threshold refetches the confusion matrix", async () => {
  location.hash = "#/models/logistic-regression";
  render(<App />);
  const fraud = within((await screen.findByText("caught")).closest("tr")!);
  expect(fraud.getByText("8")).toBeTruthy();
  const slider = screen.getByRole<HTMLInputElement>("slider");
  Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")!.set!.call(slider, "3");
  slider.dispatchEvent(new Event("input", { bubbles: true }));
  await waitFor(() => expect(screen.getByText("caught").closest("tr")!.textContent).toContain("3 caught"));
});

test("an untrained variant's page says so", async () => {
  location.hash = "#/models/lstm-focal";
  render(<App />);
  expect(await screen.findByText(/has not been trained on engineered features yet/)).toBeTruthy();
  await userEvent.click(screen.getByLabelText(/Raw:/));
  expect(await screen.findByRole("heading", { name: "Raw against engineered features" })).toBeTruthy();
});

test("the focal LSTM's page lists gamma and alpha", async () => {
  location.hash = "#/models/lstm-focal";
  render(<App />);
  await userEvent.click(await screen.findByLabelText(/Raw:/));
  const loss = within(await screen.findByLabelText("Training loss"));
  expect(loss.getByRole("heading", { name: "Training loss: focal" })).toBeTruthy();
  expect(within(loss.getByText("Gamma (γ)").parentElement!).getByText("2")).toBeTruthy();
  expect(within(loss.getByText("Alpha (α)").parentElement!).getByText("0.5")).toBeTruthy();
});

test("a weighted model's page gives its fraud weight", async () => {
  location.hash = "#/models/xgboost";
  render(<App />);
  expect(await screen.findByText(/Each fraud counts 233.5 times/)).toBeTruthy();
  expect(screen.queryByText("Gamma (γ)")).toBeNull();
});

test("a model's page compares its raw and engineered variants", async () => {
  location.hash = "#/models/xgboost";
  render(<App />);
  const heading = await screen.findByRole("heading", { name: "Raw against engineered features" });
  const rows = within(heading.closest("section")!);
  expect(rows.getByText("0.450")).toBeTruthy();
  expect(rows.getByText("0.600")).toBeTruthy();
  expect(rows.getByText(/change PR-AUC by \+0\.150/)).toBeTruthy();
  await waitFor(() => expect(screen.getByText(/Dashed lines are raw features/)).toBeTruthy());
});

test("every trained variant scores the same saved transaction", async () => {
  location.hash = "#/predict";
  render(<App />);
  await userEvent.click(await screen.findByRole("button", { name: "Score transaction" }));
  expect(await screen.findByText(/first transaction/)).toBeTruthy();
  const posts = calls.filter((c) => c.body);
  expect(posts.map((c) => `${c.url.pathname.split("/")[3]}:${c.url.searchParams.get("feature_set")}`)).toEqual([
    "logistic-regression:engineered",
    "logistic-regression:raw",
    "xgboost:engineered",
    "xgboost:raw",
    "lstm-focal:raw",
  ]);
  expect(posts.map((c) => c.body!.transaction_id)).toEqual([undefined, "id-1", "id-1", "id-1", "id-1"]);
});

test("merchant ids keep every digit", () => {
  expect(toRequest(PRESETS["Usual groceries"]!).merchant_id).toBe("4060646732831064559");
});

test("formatting and curve lookup", () => {
  expect(percent(0.8123)).toBe("81.2%");
  expect(percent(null)).toBe("–");
  expect(threshold(0.5)).toBe("0.5000");
  expect(threshold(0.999987)).toBe("0.9999870");
  expect(change(0.15)).toBe("+0.150");
  expect(change(-0.0204)).toBe("−0.020");
  expect(change(null)).toBe("–");
  expect(at(curve, 0.5)?.threshold).toBe(0.4);
});
