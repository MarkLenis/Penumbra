import type { ReactNode } from "react";
import { AuditPage } from "./AuditPage";
import { UmbraApp } from "./app/App";
import { Umbra } from "./pages/Umbra";

/** The Umbra pages, by the data-page of their html file (umbra.html, umbra-*.html). The public site (mode
 *  "penumbra") has only umbra.html, so the app and the audit page are left out of its bundle. */
export const PAGES: Record<string, () => ReactNode> =
  import.meta.env.VITE_DEPLOY === "penumbra"
    ? { umbra: () => <Umbra /> }
    : {
        umbra: () => <Umbra />,
        "umbra-audit": () => <AuditPage />,
        "umbra-app": () => <UmbraApp />,
      };
