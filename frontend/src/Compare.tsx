import { type FeatureSet, getComparison, getMetrics, isTrained, type ModelSummary, type View } from "./api";
import { change, COLORS, FEATURE_LABELS, integer, LABELS, percent, threshold } from "./format";
import { at, PRChart } from "./PRChart";
import { useAsync } from "./useAsync";

const RECALLS = [0.5, 0.6, 0.7, 0.8, 0.9];

function RawVersusEngineered({ view }: { view: View }) {
  const comparison = useAsync(`compare ${view}`, () => getComparison(view));
  const rows = comparison.data?.rows ?? [];
  const best = (side: "raw" | "engineered") => Math.max(...rows.map((r) => r[side]?.pr_auc ?? 0));
  const cell = (value: number | undefined, top: number) =>
    value == null ? <span className="muted">Not trained</span> : value === top ? <strong>{value.toFixed(3)} (best)</strong> : value.toFixed(3);

  return (
    <section aria-busy={comparison.loading}>
      <h2>Do engineered features help?</h2>
      <p className="muted">
        PR-AUC on the test period. Raw models see each transaction's own fields; engineered models also see what the card
        did in the hours and days before it: counts and spend over 1 hour to 7 days, a spending velocity ratio, rolling
        mean, median and spread of amounts, and time of day and week as cycles.
      </p>
      {comparison.error && <p role="alert">Could not load the comparison: {comparison.error}</p>}
      {comparison.data && (
        <div className="scroll">
          <table>
            <thead>
              <tr>
                <th>Model</th>
                <th className="num">Raw</th>
                <th className="num">Engineered</th>
                <th className="num">Change</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => (
                <tr key={r.model}>
                  <th scope="row">
                    <span className="key" style={{ background: COLORS[r.model] }} />
                    <a href={`#/models/${r.model}`}>{LABELS[r.model]}</a>
                  </th>
                  <td className="num">{cell(r.raw?.pr_auc, best("raw"))}</td>
                  <td className="num">{cell(r.engineered?.pr_auc, best("engineered"))}</td>
                  <td className={`num ${r.pr_auc_change == null ? "" : r.pr_auc_change >= 0 ? "change-up" : "change-down"}`}>
                    {change(r.pr_auc_change)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}

export function Compare({ models, view, featureSet }: { models: ModelSummary[]; view: View; featureSet: FeatureSet }) {
  const trained = models.filter((m) => isTrained(m, featureSet));
  const key = `${view} ${featureSet} ${trained.map((m) => m.name).join()}`;
  const curves = useAsync(key, () => Promise.all(trained.map((m) => getMetrics(m.name, featureSet, view))));
  const sample = trained[0]?.variants[featureSet]?.metrics?.[view];
  const best = Math.max(...trained.map((m) => m.variants[featureSet]?.metrics?.[view]?.pr_auc ?? 0));

  return (
    <>
      <RawVersusEngineered view={view} />

      <section>
        <h2>Which model finds more fraud, on {FEATURE_LABELS[featureSet]}?</h2>
        {sample && (
          <p className="muted">
            Measured on {integer(sample.transactions)} transactions from July 2018 to March 2020, {integer(sample.frauds)} of
            them fraud. Each threshold was set on earlier data to catch 80% of headline fraud, so recall here can differ.
          </p>
        )}
        <div className="scroll">
          <table>
            <thead>
              <tr>
                <th>Model</th>
                <th className="num">PR-AUC</th>
                <th className="num">Recall</th>
                <th className="num">Precision</th>
                <th className="num">Caught at 5:1</th>
                <th className="num">Threshold</th>
              </tr>
            </thead>
            <tbody>
              {models.map((m) => {
                const variant = m.variants[featureSet];
                const row = variant?.metrics?.[view];
                return (
                  <tr key={m.name}>
                    <th scope="row">
                      <span className="key" style={{ background: COLORS[m.name] }} />
                      {row ? <a href={`#/models/${m.name}`}>{LABELS[m.name]}</a> : LABELS[m.name]}
                    </th>
                    {row && variant?.threshold != null ? (
                      <>
                        <td className="num">
                          {row.pr_auc === best ? <strong>{row.pr_auc.toFixed(3)} (best)</strong> : row.pr_auc.toFixed(3)}
                        </td>
                        <td className="num">{percent(row.recall)}</td>
                        <td className="num">{percent(row.precision)}</td>
                        <td className="num">{percent(row.fraud_caught_at_5_to_1)}</td>
                        <td className="num">{threshold(variant.threshold)}</td>
                      </>
                    ) : (
                      <td colSpan={5} className="muted">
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
          “Caught at 5:1” is the dataset authors' benchmark: the share of fraud caught while allowing at most five false
          alarms per fraud.
        </p>
      </section>

      <section aria-busy={curves.loading}>
        <h2>Precision and recall</h2>
        {curves.error && <p role="alert">Could not load the curves: {curves.error}</p>}
        {curves.data && curves.data[0] && (
          <>
            <PRChart
              fraudRate={curves.data[0].fraud_rate}
              series={curves.data.map((m) => ({
                name: m.name,
                featureSet: m.feature_set,
                curve: m.pr_curve,
                point: { recall: m.recall, precision: m.precision },
              }))}
            />
            <details>
              <summary>Show as a table</summary>
              <table>
                <thead>
                  <tr>
                    <th>Precision when catching</th>
                    {curves.data.map((m) => (
                      <th key={m.name} className="num">
                        {LABELS[m.name]}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {RECALLS.map((r) => (
                    <tr key={r}>
                      <th scope="row">{r * 100}% of fraud</th>
                      {curves.data?.map((m) => (
                        <td key={m.name} className="num">
                          {percent(at(m.pr_curve, r)?.precision)}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </details>
          </>
        )}
      </section>
    </>
  );
}
