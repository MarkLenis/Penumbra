import type { ReactNode } from "react";
import { Umbra } from "./pages/Umbra";

/** The Umbra pages, by the data-page of their html file (umbra.html, umbra-*.html). */
export const PAGES: Record<string, () => ReactNode> = {
  umbra: () => <Umbra />,
};
