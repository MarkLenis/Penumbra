import type { ReactNode } from "react";
import { AuditPage } from "./AuditPage";
import { UmbraApp } from "./app/App";
import { Umbra } from "./pages/Umbra";

/** The Umbra pages, by the data-page of their html file (umbra.html, umbra-*.html). */
export const PAGES: Record<string, () => ReactNode> = {
  umbra: () => <Umbra />,
  "umbra-audit": () => <AuditPage />,
  "umbra-app": () => <UmbraApp />,
};
