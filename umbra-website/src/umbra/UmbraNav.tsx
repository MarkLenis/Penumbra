import { UMBRA_PAGES } from "./links";

/** The product's own row under the site bar: the main page, how it works, the demo, the docs, the limits. */
export function UmbraNav({ page }: { page: string }) {
  return (
    <nav className="u-subnav" aria-label="Umbra">
      <ol>
        {UMBRA_PAGES.map((p) => (
          <li key={p.id}>
            <a href={p.href} aria-current={p.id === page ? "page" : undefined}>
              {p.label}
            </a>
          </li>
        ))}
      </ol>
    </nav>
  );
}
