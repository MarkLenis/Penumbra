import type { ReactNode } from "react";
import { content } from "../content";
import { INTRO, PENUMBRA, UMBRA } from "../links";
import "./navbar.css";

const t = content.navbar;

export type Area = "intro" | "penumbra" | "umbra";

/** The bar on top of every page: the start of the site, the research, the product. `area` is the part of the site
 *  the page belongs to; `page` is the page itself. An area puts its own second row under the bar as `children`
 *  (Penumbra: the nine scenes, src/penumbra/components/SceneNav.tsx; the class `navbar-scenes` styles such a row).
 *  The current page is marked for screen readers as well as by its fill. */
export function Navbar({ area, page, children }: { area: Area; page: string; children?: ReactNode }) {
  const current = (a: Area) => (page === a ? "page" : area === a ? "true" : undefined);
  return (
    <header className="navbar">
      <a className="navbar-home" href={INTRO} aria-current={page === "intro" ? "page" : undefined}>
        {t.home}
      </a>
      <nav aria-label={t.label} className="navbar-main">
        <a href={PENUMBRA} aria-current={current("penumbra")}>
          {t.penumbra}
        </a>
        <a href={UMBRA} aria-current={current("umbra")}>
          {t.umbra}
        </a>
      </nav>
      {children}
    </header>
  );
}
