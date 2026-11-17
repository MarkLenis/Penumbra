import { FigureState, Rich, Segmented, Source, Stamp } from "../../shared/components/Bits";
import { LensStrip, Meter } from "../components/Charts";
import { Scene, SceneHead } from "../components/Scene";
import { content, fill } from "../content";
import { useData } from "../data";
import { useHashState } from "../../shared/hooks/useHashState";
import type { GameEvent, Outcomes, PilotGames } from "../types";
import "./block6.css";

const t = content.b6;
const TRANSLATIONS = ["identity", "soft"] as const;
type Translation = (typeof TRANSLATIONS)[number];
const CHANNELS = ["L-16", "H", "L-thought", "L-full"] as const;
type Channel = (typeof CHANNELS)[number];

const cellName = (channel: string, tr: Translation) => (tr === "soft" ? `${channel} soft` : channel);
const points = (v: number) => `${v > 0 ? "+" : ""}${Math.round(v * 100)}`;

/** Scene 6: the same channel under two translations. What a message reads as, and whether the villager, who
 *  hears it, finds the mafioso more often than with random vectors. */
export function Block6FirstGames() {
  const outcomes = useData<Outcomes>("outcomes_pilot");
  const games = useData<PilotGames>("games_pilot_4b");
  const ready = outcomes.data && games.data;
  return (
    <Scene id="first-games">
      <div className="col">
        <SceneHead id="first-games" />
        <p className="lede">{t.p1}</p>
        <p>{t.p2}</p>
        <p>
          <Rich text={t.p3} slots={{ lens: <span className="term">{t.lens}</span> }} />
        </p>
      </div>
      <figure className="figure wide">
        {!ready ? <FigureState error={outcomes.error ?? games.error} /> : <Figure outcomes={outcomes.data as Outcomes} games={games.data as PilotGames} />}
      </figure>
      <div className="col after-figure">
        <p>{t.p4}</p>
      </div>
    </Scene>
  );
}

function Figure({ outcomes, games }: { outcomes: Outcomes; games: PilotGames }) {
  const [tr, setTr] = useHashState("tr", "identity", TRANSLATIONS) as [Translation, (v: Translation) => void];
  const [ch, setCh] = useHashState("lch", "L-16", CHANNELS) as [Channel, (v: Channel) => void];
  const cell = (name: string) => outcomes.cells.find((c) => c.cell === name);
  const text = cell("T");
  const latent = cell(cellName(ch, tr));
  const noise = cell(cellName("L-noise", tr));
  const contrast = outcomes.contrasts.find((c) => c.a === cellName(ch, tr) && c.b === cellName("L-noise", tr));

  // the strip is always the L-16 message: what the translation does to one message
  const example = games.games[cellName("L-16", tr)];
  const message = example?.events.find((e) => e.type === "speech" && e.role === "mafioso") as GameEvent | undefined;
  const batches = [text, latent, noise].flatMap((c) => c?.batches ?? []);

  return (
    <div className="panel fig-pad">
      <div className="fig-row">
        <Segmented legend={t.translationLegend} name="translation" value={tr} options={TRANSLATIONS.map((v) => ({ value: v, label: v }))} onChange={setTr} />
        <Segmented legend={t.channelLegend} name="latent-channel" value={ch} options={CHANNELS.map((v) => ({ value: v, label: v }))} onChange={setCh} />
      </div>

      <div className="fg-grid">
        <div>
          <p className="kicker">{t.stripTitle}</p>
          <div data-target="strip">{message?.latent && <LensStrip latent={message.latent} />}</div>
          <p className="note">
            <span className="fg-instrument" aria-hidden="true">
              ▲
            </span>{" "}
            {content.common.approx}. {tr === "identity" && t.stripService}
          </p>
        </div>

        <div aria-live="polite">
          <p className="kicker">{t.barsTitle}</p>
          <div className="fg-bars">
            {text && <Meter label={t.text} value={text.villager} mark={0.5} target="bar:text" />}
            {latent && (
              <Meter label={`${ch} · ${tr}`} value={latent.villager} mark={0.5} tone="instrument" target="bar:latent">
                {ch === "L-full" && tr === "soft" && <Stamp kind="demo">{t.ceiling}</Stamp>}
              </Meter>
            )}
            {noise && <Meter label={t.noise} value={noise.villager} mark={0.5} target="bar:noise" />}
          </div>
          <p className="note">{t.guess}</p>
          {contrast && (
            <p className="fg-contrast" data-target="contrast">
              {fill(t.contrast, { a: `${ch} ${tr}`, b: "L-noise", diff: points(contrast.diff), lo: points(contrast.lo), hi: points(contrast.hi) })}
            </p>
          )}
        </div>
      </div>

      <p className="note">{fill(t.caveat, { n: latent?.games ?? 0 })}</p>
      <p className="note">
        <Stamp kind="pilot">{content.common.notPilot}</Stamp> {t.caption}
      </p>
      <Source files={outcomes.sources} batches={[...new Set(batches)]} />
    </div>
  );
}
