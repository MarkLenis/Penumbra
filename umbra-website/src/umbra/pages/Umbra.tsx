import { Navbar } from "../../shared/components/Navbar";
import { content } from "../content";
import "./umbra.css";

const t = content.umbra;
const APP = "./umbra-app.html";

/** The product in one sentence, and the way into its app (umbra-app.html). The circles are Umbra's mark: the shadow's
 *  dark core, as on the intro's door and the story's last slide. */
export function Umbra() {
  return (
    <div className="umbra-page zone-dark" data-dusk="1">
      <Navbar area="umbra" page="umbra" />
      <main className="umbra-main">
        <svg viewBox="0 0 200 200" aria-hidden="true" className="umbra-mark">
          <circle cx="100" cy="100" r="96" fill="#3a3a3e" />
          <circle cx="100" cy="100" r="68" fill="#1e1e22" />
          <circle cx="100" cy="100" r="40" fill="#060608" />
        </svg>
        <div className="umbra-text">
          <h1 className="umbra-title">{t.title}</h1>
          <p className="umbra-lede">{t.lede}</p>
          <a className="umbra-open mono" href={APP} data-target="app">
            {t.app} →
          </a>
        </div>
      </main>
    </div>
  );
}
