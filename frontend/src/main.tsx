import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { BrowserRouter } from "react-router-dom";
import App from "./App";
import { DEMO, loadDemo } from "./lib/api";
import "./index.css";

const queryClient = new QueryClient({ defaultOptions: { queries: { retry: 1, refetchOnWindowFocus: false } } });

const app = (
  <StrictMode>
    <QueryClientProvider client={queryClient}>
      {/* BASE_URL is "/" except in a demo build for a sub-path (GitHub Pages: /<repo>/) */}
      <BrowserRouter basename={import.meta.env.BASE_URL}>
        <App />
      </BrowserRouter>
    </QueryClientProvider>
  </StrictMode>
);

const root = createRoot(document.getElementById("root")!);
// The static demo first reads which answers it has, so pages can grey out the rest. If that
// fails, the site still renders and each request reports the problem.
if (DEMO) loadDemo().catch(() => undefined).finally(() => root.render(app));
else root.render(app);
