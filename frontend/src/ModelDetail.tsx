import { useEffect, useState } from "react";
import { getMetrics, type ModelSummary, type View } from "./api";
import { integer, LABELS, percent, threshold as show } from "./format";
import { PRChart } from "./PRChart";
import { useAsync } from "./useAsync";

// The slider moves in log-odds: weighted models crowd their scores against 0 and 1, where a plain
// slider would jump over everything interesting.
const toSlider = (t: number) => Math.min(Math.max(Math.log(t / (1 - t)), -12), 12);
const fromSlider = (s: number) => 1 / (1 + Math.exp(-s));

function useSettled<T>(value: T, ms: number): T {
  const [settled, setSettled] = useState(value);
  useEffect(() => {
    const timer = setTimeout(() => setSettled(value), ms);
    return () => clearTimeout(timer);
  }, [value, ms]);
  return settled;
}

export function ModelDetail({ model, view }: { model: ModelSummary; view: View }) {
  const own = model.threshold ?? 0.5;
  const [threshold, setThreshold] = useState(own);
  const settled = useSettled(threshold, 120);
  const metrics = useAsync(`${model.name} ${view} ${settled}`, () => getMetrics(model.name, view, settled));
  const m = metrics.data;

  if (model.status === "untrained") {
    return (
      <section>
        <h2>{LABELS[model.name]}</h2>
        <p>This model has not been trained yet, so there is nothing to show.</p>
      </section>
    );
  }
  return (
    <>
      <section>
        <h2>{LABELS[model.name]}</h2>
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
      {m && (
        <section>
          <h2>Precision and recall</h2>
          <PRChart
            fraudRate={m.fraud_rate}
            series={[{ name: m.name, curve: m.pr_curve, point: { recall: m.recall, precision: m.precision } }]}
          />
        </section>
      )}
    </>
  );
}
