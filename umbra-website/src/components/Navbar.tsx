import { content, fill } from "../content";
import { ALL_SCENES, INTRO, PENUMBRA, UMBRA } from "../scenes";
import "./navbar.css";

const t = content.navbar;

/** The bar on top of every page: the start of the site, the research, the product; on the research's pages also
 *  the nine scenes. The current page is marked for screen readers as well as by its fill. */
export function Navbar({ page }: { page: string }) {
  const inResearch = page === "penumbra" || ALL_SCENES.some((s) => s.id === page);
  return (
    <header className="navbar">
      <a className="navbar-home" href={INTRO} aria-current={page === "intro" ? "page" : undefined}>
        {t.home}
      </a>
      <nav aria-label={t.label} className="navbar-main">
        <a href={PENUMBRA} aria-current={page === "penumbra" ? "page" : inResearch ? "true" : undefined}>
          {t.penumbra}
        </a>
        <a href={UMBRA} aria-current={page === "umbra" ? "page" : undefined} data-dark="true">
          {t.umbra}
        </a>
      </nav>
      {inResearch && page !== "penumbra" && (
        <nav aria-label={t.scenes} className="navbar-scenes">
          <ol>
            {ALL_SCENES.map((s) => (
              <li key={s.id}>
                <a href={s.href} aria-current={s.id === page ? "page" : undefined} title={s.title}>
                  <span className="sr-only">{fill(content.common.scene, { n: s.no })}: </span>
                  <span aria-hidden="true">{s.no}</span>
                  <span className="sr-only">{s.title}</span>
                </a>
              </li>
            ))}
          </ol>
        </nav>
      )}
    </header>
  );
}
