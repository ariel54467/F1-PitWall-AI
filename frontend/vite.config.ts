import { copyFileSync, cpSync, existsSync } from "node:fs";
import { join, resolve } from "node:path";
import { defineConfig, type Plugin } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

// `npm run build:demo` (mode "demo") builds the static demo: the site answers from the saved
// responses in demo/ (backend/scripts/build_demo.py) instead of the API, so dist/ can be hosted
// as plain files. DEMO_BASE sets the path it is served under, e.g. /<repo>/ on GitHub Pages.
function demoFiles(): Plugin {
  let root = "", outDir = "";
  return {
    name: "pitwall-demo-files",
    apply: "build",
    configResolved(c) { root = c.root; outDir = c.build.outDir; },
    closeBundle() {
      const src = join(root, "demo"), dist = resolve(root, outDir);
      if (!existsSync(join(src, "index.json"))) throw new Error("demo/index.json is missing: run `python -m scripts.build_demo` in backend/");
      cpSync(src, join(dist, "demo"), { recursive: true });
      // GitHub Pages serves /coach from coach.html, so the app's routes (as in App.tsx) open with
      // a 200; any other path gets 404.html, and the app then routes the link itself.
      for (const page of ["tyres", "coach", "ers", "upload", "live", "404"]) {
        copyFileSync(join(dist, "index.html"), join(dist, `${page}.html`));
      }
    },
  };
}

export default defineConfig(({ mode }) => ({
  base: mode === "demo" ? process.env.DEMO_BASE ?? "/" : "/",
  plugins: [react(), tailwindcss(), ...(mode === "demo" ? [demoFiles()] : [])],
  build: {
    // Plotly (~1 MB) is only imported lazily by components/PlotlyPlot.tsx, so it lands in its own
    // chunk that is downloaded the first time a chart is shown, not with every page.
    chunkSizeWarningLimit: 1500,
  },
  // In development, /api/* is proxied to the FastAPI backend, so no CORS setup is needed.
  // PITWALL_API_PORT / PITWALL_WEB_PORT move them off 8000 / 5173 (dev.ps1 sets both when Windows
  // has reserved those ports).
  server: {
    port: Number(process.env.PITWALL_WEB_PORT ?? 5173),
    strictPort: process.env.PITWALL_WEB_PORT !== undefined,
    proxy: {
      "/api": {
        target: `http://127.0.0.1:${process.env.PITWALL_API_PORT ?? 8000}`,
        changeOrigin: true,
        rewrite: (path) => path.replace(/^\/api/, ""),
      },
    },
  },
}));
