// Minimal typings for the Plotly bundles (the official @types are heavy and version-sensitive).
declare namespace Plotly {
  type Data = Record<string, unknown>;
  type Layout = Record<string, any>;
}
// The "basic" bundle (scatter, bar and pie traces) is all the app draws, at a quarter of the size.
declare module "plotly.js-basic-dist-min" {
  const Plotly: unknown;
  export default Plotly;
}
declare module "react-plotly.js/factory" {
  import type { ComponentType } from "react";
  interface PlotProps {
    data: Plotly.Data[];
    layout?: Partial<Plotly.Layout>;
    config?: Record<string, unknown>;
    style?: React.CSSProperties;
    useResizeHandler?: boolean;
    onClick?: (event: { points: { x: number; y: number; pointIndex: number; customdata?: unknown }[] }) => void;
  }
  export default function createPlotlyComponent(plotly: unknown): ComponentType<PlotProps>;
}
