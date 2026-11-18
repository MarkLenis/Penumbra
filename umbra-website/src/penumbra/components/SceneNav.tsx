import { content, fill } from "../content";
import { ALL_SCENES } from "../scenes";

/** The second row of the navbar on a scene's page: the nine scenes, the current one marked. */
export function SceneNav({ page }: { page: string }) {
  return (
    <nav aria-label={content.navbar.scenes} className="navbar-scenes">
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
  );
}
