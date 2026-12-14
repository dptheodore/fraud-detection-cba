import { getMetrics, type ModelSummary, type View } from "./api";
import { COLORS, integer, LABELS, percent, threshold } from "./format";
import { at, PRChart } from "./PRChart";
import { useAsync } from "./useAsync";

const RECALLS = [0.5, 0.6, 0.7, 0.8, 0.9];

export function Compare({ models, view }: { models: ModelSummary[]; view: View }) {
  const trained = models.filter((m) => m.status === "trained");
  const key = `${view} ${trained.map((m) => m.name).join()}`;
  const curves = useAsync(key, () => Promise.all(trained.map((m) => getMetrics(m.name, view))));
  const sample = trained[0]?.metrics?.[view];
  const best = Math.max(...trained.map((m) => m.metrics?.[view]?.pr_auc ?? 0));

  return (
    <>
      <section>
        <h2>Which model finds more fraud?</h2>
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
                const row = m.metrics?.[view];
                return (
                  <tr key={m.name}>
                    <th scope="row">
                      <span className="key" style={{ background: COLORS[m.name] }} />
                      {row ? <a href={`#/models/${m.name}`}>{LABELS[m.name]}</a> : LABELS[m.name]}
                    </th>
                    {row && m.threshold != null ? (
                      <>
                        <td className="num">
                          {row.pr_auc === best ? <strong>{row.pr_auc.toFixed(3)} (best)</strong> : row.pr_auc.toFixed(3)}
                        </td>
                        <td className="num">{percent(row.recall)}</td>
                        <td className="num">{percent(row.precision)}</td>
                        <td className="num">{percent(row.fraud_caught_at_5_to_1)}</td>
                        <td className="num">{threshold(m.threshold)}</td>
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
