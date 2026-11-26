// Page settings live in the address bar, so a refreshed or shared link reopens the same view.
// Pages read the URL once for their initial state, then keep it in step as settings change.
import { useEffect, useState } from "react";
import { useSearchParams } from "react-router-dom";
import type { SessionSel } from "./api";

type Value = string | number | boolean | null | undefined;

/** The query string as it was when the page opened (stable for the page's lifetime). */
export function useInitialParams(): URLSearchParams {
  const [params] = useState(() => new URLSearchParams(window.location.search));
  return params;
}

export const readNum = (p: URLSearchParams, key: string): number | null => {
  const v = p.get(key);
  return v !== null && v.trim() !== "" && Number.isFinite(Number(v)) ? Number(v) : null;
};
export const readStr = (p: URLSearchParams, key: string): string | null => p.get(key) || null;

/** Mirror `values` into the query string. Uses replace, so tweaking a setting doesn't add a
 *  back-button step; empty, null and false values are left out to keep links short. */
export function useUrlSync(values: Record<string, Value>) {
  const [, setParams] = useSearchParams();
  const key = JSON.stringify(values);
  useEffect(() => {
    const next = new URLSearchParams();
    for (const [k, v] of Object.entries(values)) {
      if (v === null || v === undefined || v === "" || v === false) continue;
      next.set(k, v === true ? "1" : String(v));
    }
    if (next.toString() !== window.location.search.replace(/^\?/, "")) setParams(next, { replace: true });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key]);
}

/** Session picker state from the URL, with `prefix` for pages that have two pickers. */
export function readSessionSel(p: URLSearchParams, defaults: SessionSel, prefix = ""): SessionSel {
  return {
    year: readNum(p, `${prefix}year`) ?? defaults.year,
    round: readNum(p, `${prefix}round`) ?? defaults.round,
    session: readStr(p, `${prefix}session`) ?? defaults.session,
    driver: readStr(p, `${prefix}driver`) ?? defaults.driver,
    lap: readNum(p, `${prefix}lap`) ?? defaults.lap,
  };
}

export function sessionSelParams(s: SessionSel, prefix = "", withDriver = true): Record<string, Value> {
  const out: Record<string, Value> = { [`${prefix}year`]: s.year, [`${prefix}round`]: s.round, [`${prefix}session`]: s.session };
  if (withDriver) Object.assign(out, { [`${prefix}driver`]: s.driver, [`${prefix}lap`]: s.lap });
  return out;
}
