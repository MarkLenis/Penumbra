import { Stamp } from "../../shared/components/Bits";
import { Navbar } from "../../shared/components/Navbar";
import { content } from "../content";
import { PENUMBRA } from "../../shared/links";
import "./umbra.css";

const t = content.umbra;

/** The product. Not built yet: what it will be, in four lines. */
export function Umbra() {
  return (
    <div className="umbra-page zone-dark" data-dusk="1">
      <Navbar area="umbra" page="umbra" />
      <main className="block">
        <div className="col">
          <p className="scene">{t.kicker}</p>
          <h1 className="umbra-title">{t.title}</h1>
          <p className="lede">{t.lede}</p>
          <p>
            <Stamp kind="setup">{t.todo}</Stamp>
          </p>
          <ul className="umbra-items" data-target="components">
            {t.items.map((item) => (
              <li key={item.name}>
                <strong>{item.name}</strong>
                <span>{item.text}</span>
                <span className="umbra-state mono">{t.planned}</span>
              </li>
            ))}
          </ul>
          <p>
            <a className="btn umbra-back" href="./umbra-app.html">
              {t.app} →
            </a>{" "}
            <a className="btn umbra-back" href="./umbra-audit.html">
              {t.audit} →
            </a>
          </p>
          <a className="btn umbra-back" href={PENUMBRA}>
            ← {t.back}
          </a>
        </div>
      </main>
    </div>
  );
}
