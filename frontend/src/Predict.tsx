import { type FormEvent, useState } from "react";
import {
  FEATURE_SETS,
  type FeatureSet,
  isTrained,
  type ModelName,
  type ModelSummary,
  predict,
  type Prediction,
  type PredictRequest,
} from "./api";
import { FEATURE_LABELS, LABELS, percent, threshold } from "./format";

type Variant = { name: ModelName; featureSet: FeatureSet };
const variantId = (v: Variant) => `${v.name}:${v.featureSet}`;

// Everything is text while it is being edited. Merchant ids stay text: they do not fit in a JS number.
const FIELDS = {
  card: "Card",
  timestamp: "Local time",
  amount: "Amount (USD)",
  use_chip: "How it was made",
  mcc: "Merchant category code",
  merchant_id: "Merchant ID",
  merchant_city: "City",
  merchant_state: "State, or country if abroad",
  errors: "Decline or error code",
} as const;
type Form = Record<keyof typeof FIELDS, string>;

const USUAL: Form = {
  card: "0",
  timestamp: "2020-03-04T12:30",
  amount: "38.20",
  use_chip: "Chip Transaction",
  mcc: "5411",
  merchant_id: "4060646732831064559",
  merchant_city: "La Verne",
  merchant_state: "CA",
  errors: "",
};
export const PRESETS: Record<string, Form> = {
  "Usual groceries": USUAL,
  "Purchase abroad": { ...USUAL, amount: "412.00", mcc: "5732", merchant_id: "1234567890123456789", merchant_city: "Rome", merchant_state: "Italy", use_chip: "Swipe Transaction" },
  "Tiny online test payment": { ...USUAL, amount: "1.07", mcc: "5815", merchant_id: "9876543210987654", merchant_city: " ONLINE", merchant_state: "", use_chip: "Online Transaction", errors: "Bad CVV," },
  "Brand-new card": { ...USUAL, card: "900000" },
};
const KINDS = ["Chip Transaction", "Swipe Transaction", "Online Transaction"] as const;

export function toRequest(form: Form): PredictRequest {
  return {
    ...form,
    card: Number(form.card),
    amount: Number(form.amount),
    mcc: Number(form.mcc),
    use_chip: form.use_chip as PredictRequest["use_chip"],
  };
}

export function Predict({ models }: { models: ModelSummary[] }) {
  const trained: Variant[] = models.flatMap((m) =>
    FEATURE_SETS.filter((f) => isTrained(m, f)).map((featureSet) => ({ name: m.name, featureSet })),
  );
  const [form, setForm] = useState<Form>(USUAL);
  const [choice, setChoice] = useState<string>("all");
  const [results, setResults] = useState<Prediction[]>([]);
  const [error, setError] = useState<string>();
  const [busy, setBusy] = useState(false);

  async function submit(e: FormEvent) {
    e.preventDefault();
    setBusy(true);
    setError(undefined);
    setResults([]);
    try {
      const answers: Prediction[] = [];
      for (const v of choice === "all" ? trained : trained.filter((t) => variantId(t) === choice)) {
        // The first answer's id tells the server that the rest are the same transaction.
        answers.push(
          await predict(v.name, v.featureSet, { ...toRequest(form), transaction_id: answers[0]?.transaction_id }),
        );
      }
      setResults(answers);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  const first = results[0];
  return (
    <section>
      <h2>Score a transaction</h2>
      <p className="muted">
        The card's earlier transactions come from the database. Each transaction you score is saved and becomes part of
        that card's history.
      </p>
      <div className="controls" role="group" aria-label="Examples">
        {Object.entries(PRESETS).map(([name, preset]) => (
          <button key={name} type="button" onClick={() => setForm(preset)}>
            {name}
          </button>
        ))}
      </div>
      <form onSubmit={submit}>
        <div className="fields">
          {(Object.keys(FIELDS) as (keyof Form)[]).map((field) => {
            const common = {
              value: form[field],
              onChange: (e: { target: { value: string } }) => setForm({ ...form, [field]: e.target.value }),
            };
            return (
              <label key={field}>
                {FIELDS[field]}
                {field === "use_chip" ? (
                  <select {...common}>
                    {KINDS.map((k) => (
                      <option key={k}>{k}</option>
                    ))}
                  </select>
                ) : (
                  <input
                    {...common}
                    required={field !== "merchant_state" && field !== "errors"}
                    {...(field === "timestamp" && { type: "datetime-local" })}
                    {...(field === "amount" && { type: "number", step: "0.01" })}
                    {...((field === "card" || field === "mcc") && { type: "number", min: 0, step: 1 })}
                    {...(field === "merchant_id" && { pattern: "-?[0-9]+", inputMode: "numeric" as const })}
                  />
                )}
              </label>
            );
          })}
          <label>
            Model
            <select value={choice} onChange={(e) => setChoice(e.target.value)}>
              <option value="all">All trained models, both feature sets</option>
              {trained.map((v) => (
                <option key={variantId(v)} value={variantId(v)}>
                  {LABELS[v.name]}, {FEATURE_LABELS[v.featureSet]}
                </option>
              ))}
            </select>
          </label>
        </div>
        <button type="submit" className="primary" disabled={busy || !trained.length}>
          {busy ? "Scoring…" : "Score transaction"}
        </button>
      </form>
      {error && <p role="alert">{error}</p>}
      {first && (
        <div role="status">
          <h3>Result</h3>
          <p>
            {first.is_first_transaction
              ? "This is the card's first transaction, so there is no history to compare it with."
              : `Earlier transactions available for this card: ${first.history_length}${first.history_length === 127 ? " (the most an LSTM looks at)" : ""}. The LSTMs read them directly; with engineered features every model also sees counts, spend and amount statistics from the card's last 30 days.`}
          </p>
          <div className="scroll">
            <table>
              <thead>
                <tr>
                  <th>Model</th>
                  <th>Features</th>
                  <th>Decision</th>
                  <th className="num">Fraud probability</th>
                  <th className="num">Score</th>
                  <th className="num">Threshold</th>
                </tr>
              </thead>
              <tbody>
                {results.map((r) => (
                  <tr key={`${r.model}:${r.feature_set}`}>
                    <th scope="row">{LABELS[r.model]}</th>
                    <td>{r.feature_set}</td>
                    <td>{r.is_flagged ? <strong>⚠ Flagged</strong> : "✓ Let through"}</td>
                    <td className="num">{percent(r.fraud_probability)}</td>
                    <td className="num">{threshold(r.score)}</td>
                    <td className="num">{threshold(r.threshold)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="muted">
            The decision compares the score with the threshold. Training counts each fraud many times over, which inflates
            the score; the fraud probability has that undone. Focal loss does not inflate scores in a way that can be
            undone, so that model's probability is calibrated on earlier data instead.
          </p>
        </div>
      )}
    </section>
  );
}
