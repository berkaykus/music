import "@fontsource/barlow/400.css";
import "@fontsource/barlow/500.css";
import "@fontsource/barlow/600.css";
import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { App } from "./App";
import "./styles.css";

// A file dropped outside the upload page would otherwise replace the app with that file, and the
// desktop window has no back button to return with.
for (const type of ["dragover", "drop"]) addEventListener(type, (event) => event.preventDefault());

const root = createRoot(document.getElementById("root")!);
if (__ONLINE__)
  void import("./online/Shell").then(({ Shell }) =>
    root.render(
      <StrictMode>
        <Shell>
          <App />
        </Shell>
      </StrictMode>,
    ),
  );
else
  root.render(
    <StrictMode>
      <App />
    </StrictMode>,
  );
