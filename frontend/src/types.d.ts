// Minimal typings for the Plotly bundles (the official @types are heavy and version-sensitive).
declare namespace Plotly {
  type Data = Record<string, unknown>;
  type Layout = Record<string, any>;
}
declare module "plotly.js-dist-min" {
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
  }
  export default function createPlotlyComponent(plotly: unknown): ComponentType<PlotProps>;
}
