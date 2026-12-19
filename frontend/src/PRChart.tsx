import { type KeyboardEvent, type PointerEvent, useState } from "react";
import type { FeatureSet, ModelMetrics, ModelName } from "./api";
import { COLORS, FEATURE_LABELS, LABELS, percent, threshold } from "./format";

const W = 640;
const H = 380;
const PAD = { top: 12, right: 16, bottom: 44, left: 52 };
const x = (recall: number) => PAD.left + recall * (W - PAD.left - PAD.right);
const y = (precision: number) => H - PAD.bottom - precision * (H - PAD.top - PAD.bottom);
const TICKS = [0, 0.25, 0.5, 0.75, 1];

export interface Series {
  name: ModelName;
  featureSet: FeatureSet;
  curve: ModelMetrics["pr_curve"];
  /** The threshold in use, drawn as a dot. */
  point?: { recall: number; precision: number | null };
}

/** The first point of the curve that reaches this recall: the best threshold for it. */
export function at(curve: Series["curve"], recall: number) {
  return curve.find((p) => p.recall >= recall - 1e-9);
}

const id = (s: Series) => `${s.name}:${s.featureSet}`;

export function PRChart({ series, fraudRate }: { series: Series[]; fraudRate: number }) {
  const [recall, setRecall] = useState<number>();
  const mixed = new Set(series.map((s) => s.featureSet)).size > 1;
  const label = (s: Series) => (mixed ? `${LABELS[s.name]}, ${FEATURE_LABELS[s.featureSet]}` : LABELS[s.name]);
  const Key = ({ s }: { s: Series }) => (
    <span className={s.featureSet === "raw" && mixed ? "key raw" : "key"} style={{ background: COLORS[s.name] }} />
  );

  function move(e: PointerEvent<SVGSVGElement>) {
    const box = e.currentTarget.getBoundingClientRect();
    const px = ((e.clientX - box.left) / box.width) * W;
    const value = (px - PAD.left) / (W - PAD.left - PAD.right);
    setRecall(Math.round(Math.min(Math.max(value, 0), 1) * 100) / 100);
  }
  function key(e: KeyboardEvent) {
    const step = { ArrowLeft: -0.01, ArrowRight: 0.01 }[e.key];
    if (step === undefined) return;
    e.preventDefault();
    setRecall((r) => Math.round(Math.min(Math.max((r ?? 0.8) + step, 0), 1) * 100) / 100);
  }

  return (
    <figure className="chart">
      {series.length > 1 && (
        <ul className="legend">
          {series.map((s) => (
            <li key={id(s)}>
              <Key s={s} />
              {label(s)}
            </li>
          ))}
        </ul>
      )}
      <div className="plot">
        <svg
          viewBox={`0 0 ${W} ${H}`}
          role="img"
          aria-label={`Precision against recall for ${series.map(label).join("; ")}. Arrow keys read values.`}
          tabIndex={0}
          onPointerMove={move}
          onPointerLeave={() => setRecall(undefined)}
          onBlur={() => setRecall(undefined)}
          onFocus={() => setRecall((r) => r ?? 0.8)}
          onKeyDown={key}
        >
          {TICKS.map((t) => (
            <g key={t}>
              <line className="grid" x1={x(0)} x2={x(1)} y1={y(t)} y2={y(t)} />
              <text className="tick" x={x(0) - 8} y={y(t)} dy="0.32em" textAnchor="end">
                {t * 100}%
              </text>
              <text className="tick" x={x(t)} y={y(0) + 18} textAnchor="middle">
                {t * 100}%
              </text>
            </g>
          ))}
          <text className="axis" x={(x(0) + x(1)) / 2} y={H - 6} textAnchor="middle">
            Recall: share of fraud caught
          </text>
          <text className="axis" transform={`translate(12 ${(y(0) + y(1)) / 2}) rotate(-90)`} textAnchor="middle">
            Precision: share of alerts that are fraud
          </text>
          <line className="baseline" x1={x(0)} x2={x(1)} y1={y(fraudRate)} y2={y(fraudRate)} />
          {recall !== undefined && <line className="crosshair" x1={x(recall)} x2={x(recall)} y1={y(0)} y2={y(1)} />}
          {series.map((s) => (
            <polyline
              key={id(s)}
              className={s.featureSet === "raw" && mixed ? "line raw" : "line"}
              stroke={COLORS[s.name]}
              points={s.curve.map((p) => `${x(p.recall).toFixed(1)},${y(p.precision).toFixed(1)}`).join(" ")}
            />
          ))}
          {series.map(
            (s) =>
              s.point?.precision != null && (
                <circle
                  key={id(s)}
                  className="dot"
                  r={5}
                  cx={x(s.point.recall)}
                  cy={y(s.point.precision)}
                  fill={COLORS[s.name]}
                />
              ),
          )}
        </svg>
        {recall !== undefined && (
          <div
            className="tooltip"
            role="status"
            style={recall > 0.5 ? { right: `${100 - (x(recall) / W) * 100 + 2}%` } : { left: `${(x(recall) / W) * 100 + 2}%` }}
          >
            <div className="muted">To catch {Math.round(recall * 100)}% of fraud</div>
            {series.map((s) => {
              const p = at(s.curve, recall);
              return (
                <div key={id(s)}>
                  <Key s={s} />
                  <strong>{percent(p?.precision)}</strong> precision{" "}
                  <span className="muted">
                    {label(s)}
                    {p && ` at ${threshold(p.threshold)}`}
                  </span>
                </div>
              );
            })}
          </div>
        )}
      </div>
      <figcaption className="muted">
        {series.some((s) => s.point) && "Dots mark the threshold in use. "}
        {mixed && "Dashed lines are raw features. "}
        The grey line at the bottom is flagging at random ({percent(fraudRate)} precision).
      </figcaption>
    </figure>
  );
}
