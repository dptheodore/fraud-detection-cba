import { useEffect, useState } from "react";
import { type FeatureSet, getModels, type View } from "./api";
import { Compare } from "./Compare";
import { LABELS } from "./format";
import { ModelDetail } from "./ModelDetail";
import { Predict } from "./Predict";
import { useAsync } from "./useAsync";

function useHash(): string {
  const [hash, setHash] = useState(location.hash);
  useEffect(() => {
    const update = () => setHash(location.hash);
    addEventListener("hashchange", update);
    return () => removeEventListener("hashchange", update);
  }, []);
  return hash.replace(/^#/, "") || "/";
}

export function App() {
  const path = useHash();
  const [view, setView] = useState<View>("headline");
  const [featureSet, setFeatureSet] = useState<FeatureSet>("engineered");
  const models = useAsync("models", getModels);
  const model = models.data?.find((m) => path === `/models/${m.name}`);
  const link = (to: string, text: string) => (
    <a key={to} href={`#${to}`} aria-current={path === to ? "page" : undefined}>
      {text}
    </a>
  );

  return (
    <>
      <header>
        <h1>Fraud Detection CBA</h1>
        <nav>
          {link("/", "Compare")}
          {models.data?.map((m) => link(`/models/${m.name}`, LABELS[m.name]))}
          {link("/predict", "Predict")}
        </nav>
      </header>
      <main>
        {models.error && <p role="alert">Could not load the models: {models.error}</p>}
        {!models.data && !models.error && <p>Loading…</p>}
        {models.data && path !== "/predict" && (
          <fieldset className="views">
            <legend>Fraud that counts</legend>
            <label>
              <input type="radio" name="view" checked={view === "headline"} onChange={() => setView("headline")} />
              Headline: fraud hidden in a card's history
            </label>
            <label>
              <input type="radio" name="view" checked={view === "all"} onChange={() => setView("all")} />
              All fraud, including easy cases
            </label>
          </fieldset>
        )}
        {models.data && path !== "/predict" && (
          <fieldset className="views">
            <legend>Features</legend>
            <label>
              <input
                type="radio"
                name="features"
                checked={featureSet === "engineered"}
                onChange={() => setFeatureSet("engineered")}
              />
              Engineered: the transaction and the card's recent history
            </label>
            <label>
              <input type="radio" name="features" checked={featureSet === "raw"} onChange={() => setFeatureSet("raw")} />
              Raw: the transaction's own fields
            </label>
          </fieldset>
        )}
        {models.data && path === "/" && <Compare models={models.data} view={view} featureSet={featureSet} />}
        {model && <ModelDetail key={`${model.name} ${featureSet}`} model={model} view={view} featureSet={featureSet} />}
        {models.data && path === "/predict" && <Predict models={models.data} />}
        {models.data && !model && path !== "/" && path !== "/predict" && (
          <p>
            There is no page here. <a href="#/">Go to the comparison</a>
          </p>
        )}
      </main>
    </>
  );
}
