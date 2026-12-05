import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import "@fontsource-variable/geist";
import "@fontsource-variable/geist-mono";
import "./index.css";
import App from "./App";
import { initBasemaps } from "./components/MapView";

// base-map styles first (the offline copy if the backend has one), so the map never starts on a style it then swaps
initBasemaps().finally(() => createRoot(document.getElementById("root")!).render(<StrictMode><App /></StrictMode>));
