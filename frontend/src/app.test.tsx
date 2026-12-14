import { cleanup, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, expect, test, vi } from "vitest";
import type { ModelMetrics, ModelSummary, Prediction } from "./api";
import { App } from "./App";
import { percent, threshold } from "./format";
import { at } from "./PRChart";
import { PRESETS, toRequest } from "./Predict";

const topline = { pr_auc: 0.5, precision: 0.1, recall: 0.8, fraud_caught_at_5_to_1: 0.6, transactions: 1000, frauds: 10 };
const models: ModelSummary[] = [
  { name: "logistic-regression", status: "trained", version: "a", threshold: 0.4, target_recall: 0.8, metrics: { headline: topline, all: { ...topline, pr_auc: 0.7 } } },
  { name: "xgboost", status: "trained", version: "b", threshold: 0.6, target_recall: 0.8, metrics: { headline: { ...topline, pr_auc: 0.6 }, all: topline } },
  { name: "lstm", status: "untrained" },
];
const curve = [
  { threshold: 0.9, precision: 0.9, recall: 0.2 },
  { threshold: 0.4, precision: 0.1, recall: 0.8 },
  { threshold: 0, precision: 0.01, recall: 1 },
];

let calls: { url: URL; body?: Record<string, unknown> }[];

function answer(url: URL): unknown {
  if (url.pathname === "/api/models") return models;
  const [, , kind, name] = url.pathname.split("/");
  if (kind === "predict")
    return { transaction_id: "id-1", model: name, model_version: "a", score: 0.7, fraud_probability: 0.01, threshold: 0.6, is_flagged: true, is_first_transaction: true, history_length: 0 } as Prediction;
  const used = Number(url.searchParams.get("threshold") ?? 0.4);
  return {
    name, view: url.searchParams.get("view"), operating_threshold: 0.4, threshold_used: used, pr_auc: 0.5, fraud_rate: 0.01,
    precision: 0.1, recall: 0.8, pr_curve: curve,
    confusion: { true_positives: used > 0.5 ? 3 : 8, false_positives: 72, false_negatives: 2, true_negatives: 918 },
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

test("comparison ranks trained models and says which are untrained", async () => {
  render(<App />);
  expect(await screen.findByText("0.600 (best)")).toBeTruthy();
  expect(screen.getByText("Not trained yet")).toBeTruthy();
  expect(calls.some((c) => c.url.pathname.includes("lstm"))).toBe(false);
  await userEvent.click(screen.getByLabelText(/All fraud/));
  expect(await screen.findByText("0.700 (best)")).toBeTruthy();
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

test("an untrained model's page says so", async () => {
  location.hash = "#/models/lstm";
  render(<App />);
  expect(await screen.findByText(/has not been trained yet/)).toBeTruthy();
});

test("all models score the same saved transaction", async () => {
  location.hash = "#/predict";
  render(<App />);
  await userEvent.click(await screen.findByRole("button", { name: "Score transaction" }));
  expect(await screen.findByText(/first transaction/)).toBeTruthy();
  const sent = calls.filter((c) => c.body).map((c) => c.body!.transaction_id);
  expect(sent).toEqual([undefined, "id-1"]);
});

test("merchant ids keep every digit", () => {
  expect(toRequest(PRESETS["Usual groceries"]!).merchant_id).toBe("4060646732831064559");
});

test("formatting and curve lookup", () => {
  expect(percent(0.8123)).toBe("81.2%");
  expect(percent(null)).toBe("–");
  expect(threshold(0.5)).toBe("0.5000");
  expect(threshold(0.999987)).toBe("0.9999870");
  expect(at(curve, 0.5)?.threshold).toBe(0.4);
});
