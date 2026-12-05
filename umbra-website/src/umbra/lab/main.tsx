// Entry of Umbra's interface: index.html here (built into the package) and umbra-lab.html (the site's page) load it.
import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { App } from "./App";
import "./lab.css";

createRoot(document.getElementById("root") as HTMLElement).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
