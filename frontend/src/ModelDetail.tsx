import { useEffect, useState } from "react";
import {
  FEATURE_SETS,
  type FeatureSet,
  getMetrics,
  isTrained,
  type Loss,
  type ModelSummary,
  type View,
} from "./api";
import { change, FEATURE_LABELS, integer, LABELS, percent, threshold as show } from "./format";
import { PRChart } from "./PRChart";
import { useAsync } from "./useAsync";

// The slider moves in log-odds: weighted models crowd their scores against 0 and 1, where a plain
// slider would jump over everything interesting.
const toSlider = (t: number) => Math.min(Math.max(Math.log(t / (1 - t)), -12), 12);
const fromSlider = (s: number) => 1 / (1 + Math.exp(-s));

export function LossSettings({ loss }: { loss: Loss }) {
  if (loss.kind === "focal") {
    return (
      <div aria-label="Training loss">
        <h3>Training loss: focal</h3>
        <dl className="settings">
          <div>
            <dt>Gamma (γ)</dt>
            <dd>{loss.gamma}</dd>
          </div>
          <div>
            <dt>Alpha (α)</dt>
            <dd>{loss.alpha}</dd>
          </div>
        </dl>
        <p className="muted">
          Focal loss scales each transaction's cross-entropy by α for fraud, or 1 − α for legit, and by (1 − p)
          <sup>γ</sup>, where p is how sure the model was of the right answer. Higher γ turns confident answers down more,
          so training concentrates on the hard cases.
        </p>
      </div>
    );
  }
  return (
    <div aria-label="Training loss">
      <h3>Training loss: weighted cross-entropy</h3>
      <p className="muted">
        Each fraud counts {loss.fraud_weight?.toFixed(1)} times, the ratio of legit to fraud in the training split.
      </p>
    </div>
  );
}

function useSettled<T>(value: T, ms: number): T {
  const [settled, setSettled] = useState(value);
  useEffect(() => {
    const timer = setTimeout(() => setSettled(value), ms);
    return () => clearTimeout(timer);
  }, [value, ms]);
  return settled;
}

export function ModelDetail({ model, view, featureSet }: { model: ModelSummary; view: View; featureSet: FeatureSet }) {
  const own = model.variants[featureSet]?.threshold ?? 0.5;
  const [threshold, setThreshold] = useState(own);
  const settled = useSettled(threshold, 120);
  const trained = isTrained(model, featureSet);
  const metrics = useAsync(`${model.name} ${featureSet} ${view} ${settled}`, () =>
    trained ? getMetrics(model.name, featureSet, view, settled) : Promise.resolve(undefined),
  );
  const other: FeatureSet = featureSet === "raw" ? "engineered" : "raw";
  const otherCurve = useAsync(`${model.name} ${other} ${view}`, () =>
    isTrained(model, other) ? getMetrics(model.name, other, view) : Promise.resolve(undefined),
  );
  const m = metrics.data;

  if (!trained) {
    return (
      <section>
        <h2>
          {LABELS[model.name]}, {FEATURE_LABELS[featureSet]}
        </h2>
        <p>This model has not been trained on {FEATURE_LABELS[featureSet]} yet, so there is nothing to show.</p>
      </section>
    );
  }
  const comparison = m?.raw_vs_engineered;
  const loss = model.variants[featureSet]?.loss;
  return (
    <>
      <section>
        <h2>
          {LABELS[model.name]}, {FEATURE_LABELS[featureSet]}
        </h2>
        <div className="controls">
          <label className="grow">
            Threshold: flag a transaction when its score is at least {show(threshold)}
            <input
              type="range"
              min={-12}
              max={12}
              step={0.01}
              value={toSlider(threshold)}
              aria-valuetext={show(threshold)}
              onChange={(e) => setThreshold(fromSlider(Number(e.target.value)))}
            />
          </label>
          <button type="button" onClick={() => setThreshold(own)} disabled={threshold === own}>
            Reset to {show(own)}
          </button>
        </div>
        <p className="muted">Lower catches more fraud and declines more honest customers. Higher does the opposite.</p>
        {loss && <LossSettings loss={loss} />}
        {metrics.error && <p role="alert">Could not load the metrics: {metrics.error}</p>}
        {m && (
          <div aria-busy={metrics.loading}>
            <dl className="tiles">
              <div>
                <dt>Fraud caught (recall)</dt>
                <dd>{percent(m.recall)}</dd>
              </div>
              <div>
                <dt>Alerts that are fraud (precision)</dt>
                <dd>{percent(m.precision)}</dd>
              </div>
              <div>
                <dt>PR-AUC, all thresholds</dt>
                <dd>{m.pr_auc.toFixed(3)}</dd>
              </div>
            </dl>
            <h3>Confusion matrix</h3>
            <div className="scroll">
              <table className="confusion">
                <thead>
                  <tr>
                    <td />
                    <th className="num">Flagged</th>
                    <th className="num">Let through</th>
                  </tr>
                </thead>
                <tbody>
                  <tr>
                    <th scope="row">Fraud</th>
                    <td className="num">
                      <strong>{integer(m.confusion.true_positives)}</strong> <span className="muted">caught</span>
                    </td>
                    <td className="num">
                      <strong>{integer(m.confusion.false_negatives)}</strong> <span className="muted">missed</span>
                    </td>
                  </tr>
                  <tr>
                    <th scope="row">Legit</th>
                    <td className="num">
                      <strong>{integer(m.confusion.false_positives)}</strong> <span className="muted">false alarms</span>
                    </td>
                    <td className="num">
                      <strong>{integer(m.confusion.true_negatives)}</strong> <span className="muted">approved</span>
                    </td>
                  </tr>
                </tbody>
              </table>
            </div>
            <p className="muted">Counts are exact at threshold {show(m.threshold_used)}.</p>
          </div>
        )}
      </section>
      {comparison && (
        <section>
          <h2>Raw against engineered features</h2>
          <div className="scroll">
            <table>
              <thead>
                <tr>
                  <th>Features</th>
                  <th className="num">PR-AUC</th>
                  <th className="num">Recall</th>
                  <th className="num">Precision</th>
                  <th className="num">Caught at 5:1</th>
                </tr>
              </thead>
              <tbody>
                {FEATURE_SETS.map((f) => {
                  const row = comparison[f];
                  return (
                    <tr key={f} aria-current={f === featureSet ? "true" : undefined}>
                      <th scope="row">{FEATURE_LABELS[f]}</th>
                      {row ? (
                        <>
                          <td className="num">{row.pr_auc.toFixed(3)}</td>
                          <td className="num">{percent(row.recall)}</td>
                          <td className="num">{percent(row.precision)}</td>
                          <td className="num">{percent(row.fraud_caught_at_5_to_1)}</td>
                        </>
                      ) : (
                        <td colSpan={4} className="muted">
                          Not trained yet
                        </td>
                      )}
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
          <p className="muted">
            Engineered features change PR-AUC by {change(comparison.pr_auc_change)}. Each feature set has its own threshold, set
            to catch 80% of headline fraud on earlier data.
          </p>
        </section>
      )}
      {m && (
        <section>
          <h2>Precision and recall</h2>
          <PRChart
            fraudRate={m.fraud_rate}
            series={[
              {
                name: m.name,
                featureSet: m.feature_set,
                curve: m.pr_curve,
                point: { recall: m.recall, precision: m.precision },
              },
              ...(otherCurve.data
                ? [{ name: otherCurve.data.name, featureSet: otherCurve.data.feature_set, curve: otherCurve.data.pr_curve }]
                : []),
            ]}
          />
        </section>
      )}
    </>
  );
}
