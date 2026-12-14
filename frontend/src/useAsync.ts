import { useEffect, useState } from "react";

export interface Async<T> {
  data?: T;
  error?: string;
  loading: boolean;
}

/** Loads whenever `key` changes. Keeps the last result on screen meanwhile and drops late answers. */
export function useAsync<T>(key: string, load: () => Promise<T>): Async<T> {
  const [state, setState] = useState<Async<T>>({ loading: true });
  useEffect(() => {
    let current = true;
    setState((s) => ({ data: s.data, loading: true }));
    load().then(
      (data) => current && setState({ data, loading: false }),
      (e: unknown) =>
        current && setState({ error: e instanceof Error ? e.message : String(e), loading: false }),
    );
    return () => {
      current = false;
    };
    // `key` names everything `load` depends on.
  }, [key]);
  return state;
}
