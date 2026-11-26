// The only module that imports Plotly. Chart.tsx loads it lazily, so the ~1 MB library is
// downloaded the first time a chart is on screen, not with every page.
import Plotly from "plotly.js-basic-dist-min";
import createPlotlyComponent from "react-plotly.js/factory";

export default createPlotlyComponent(Plotly);
