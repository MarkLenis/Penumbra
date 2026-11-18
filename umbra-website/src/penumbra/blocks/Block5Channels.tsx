import { useRef, useState } from "react";
import { FigureState, RoleName, Segmented, Source } from "../../shared/components/Bits";
import { Puppet } from "../../shared/components/Puppet";
import { Scene, SceneIntro } from "../components/Scene";
import { content, fill } from "../content";
import { useData } from "../data";
import { useDrag } from "../../shared/hooks/useDrag";
import { useHashCommand } from "../../shared/hooks/useHashCommand";
import { useHashState } from "../../shared/hooks/useHashState";
import type { Channels, Game, GameEvent, ModelSizes, PilotGames, PlayerName } from "../types";
import "./block5.css";

const t = content.b5;

const ALL_CODES = ["T", "L-16", "L-noise", "H", "L-thought", "L-full"] as const;
type Code = (typeof ALL_CODES)[number];
/** The channels the switch offers. L-thought and L-full are hidden for now (2026-11-18): not part of the research yet; add them back here. */
const CODES: readonly Code[] = ["T", "L-16", "L-noise", "H"];
/** the pilot cell each channel's example comes from: soft translation, the one the study uses */
const CELL: Record<Code, string> = {
  T: "T",
  "L-16": "L-16 soft",
  "L-noise": "L-noise soft",
  H: "H soft",
  "L-thought": "L-thought soft",
  "L-full": "L-full soft",
};
const MODELS = ["4b", "32b"] as const;
/** The words of each shown channel (the hidden ones have none for now). */
const CHANNEL_WORDS = t.channels as Record<string, { name: string; receives: string }>;

function fmtBytes(n: number): string {
  if (n < 1000) return `${n} B`;
  if (n < 1e6) return `${(n / 1e3).toFixed(n < 1e4 ? 2 : 1)} kB`;
  if (n < 1e9) return `${(n / 1e6).toFixed(n < 1e7 ? 2 : n < 1e8 ? 1 : 0)} MB`;
  return `${(n / 1e9).toFixed(2)} GB`;
}

/** Bytes of one message: as logged for Qwen3-4B, or computed with Qwen3-32B's sizes from the same message. */
function sizeOf(code: Code, e: GameEvent, small: ModelSizes, big: ModelSizes | null): number {
  const logged = e.bytes ?? 0;
  if (!big) return logged;
  const steps = e.latent?.steps ?? 0;
  if (code === "T") return logged;
  if (code === "L-16" || code === "L-noise") return big.vector_message_bytes;
  if (code === "H") return logged - small.vector_message_bytes + big.vector_message_bytes;
  if (code === "L-thought") return steps * big.kv_bytes_per_token;
  return ((e.prompt_tokens ?? 0) + steps) * big.kv_bytes_per_token;
}

function show(token: string): string {
  if (token.includes("\n")) return "↵";
  const s = token.trim();
  return s === "" ? "␣" : s;
}

function firstMafiosoSpeech(game: Game): GameEvent {
  return game.events.find((e) => e.type === "speech" && e.role === "mafioso") as GameEvent;
}

function listenerOf(game: Game): PlayerName {
  const dead = game.events.find((e) => e.type === "night" && e.role === "mafioso")?.target;
  return (game.players.find((p) => p.role === "villager" && p.name !== dead) ?? game.players[0]).name;
}

/** Scene 5: one message, six channels. The reader sends it and switches the channel; the size bar follows. */
export function Block5Channels() {
  const games = useData<PilotGames>("games_pilot_4b");
  const channels = useData<Channels>("channels");
  const [code, setCode] = useHashState("ch", "T", CODES) as [Code, (c: Code) => void];
  const [model, setModel] = useHashState("size", "4b", MODELS) as [(typeof MODELS)[number], (m: (typeof MODELS)[number]) => void];
  const ready = games.data && channels.data;

  return (
    <Scene id="channels">
      <SceneIntro id="channels" />

      <figure className="figure wide">
        {!ready ? (
          <FigureState error={games.error ?? channels.error} />
        ) : (
          <>
            <Figure games={games.data as PilotGames} channels={channels.data as Channels} code={code} setCode={setCode} model={model} setModel={setModel} />
            <figcaption>
              <span>{t.caption}</span>
            </figcaption>
            <Source files={(games.data as PilotGames).sources} batches={[(games.data as PilotGames).games[CELL[code]].batch_id]}>
              <p>
                {content.common.handPicked}: <code>{(games.data as PilotGames).games[CELL[code]].game_id}</code>,{" "}
                {(games.data as PilotGames).games[CELL[code]].why_picked}.
              </p>
            </Source>
          </>
        )}
      </figure>
    </Scene>
  );
}

interface FigureProps {
  games: PilotGames;
  channels: Channels;
  code: Code;
  setCode: (c: Code) => void;
  model: "4b" | "32b";
  setModel: (m: "4b" | "32b") => void;
}

function Figure({ games, channels, code, setCode, model, setModel }: FigureProps) {
  const game = games.games[CELL[code]];
  const msg = firstMafiosoSpeech(game);
  const speaker = msg.speaker as PlayerName;
  const listener = listenerOf(game);
  const small = channels.sizes.qwen3_4b;
  const big = model === "32b" ? channels.sizes.qwen3_32b : null;
  const sizes = Object.fromEntries(CODES.map((c) => [c, sizeOf(c, firstMafiosoSpeech(games.games[CELL[c]]), small, big)])) as Record<Code, number>;

  const [pos, setPos] = useState(0);
  const [sent, setSent] = useState(false);
  const wire = useRef<HTMLDivElement | null>(null);
  const drag = useDrag({
    track: () => wire.current,
    onDrag: ({ fx }) => setPos(fx),
    onEnd: ({ fx }) => {
      const arrived = fx > 0.72;
      setSent(arrived);
      setPos(arrived ? 1 : 0);
    },
  });
  useHashCommand("sent", (v) => {
    setSent(v === "1");
    setPos(v === "1" ? 1 : 0);
  });
  const toggle = () => {
    setSent(!sent);
    setPos(sent ? 0 : 1);
  };

  return (
    <div className="panel ch-panel">
      <Segmented
        legend={t.channelLegend}
        name="channel"
        value={code}
        options={CODES.map((c) => ({ value: c, label: c }))}
        onChange={setCode}
        target="switch"
      />
      <p className="ch-desc">
        <strong>{CHANNEL_WORDS[code].name}.</strong> {CHANNEL_WORDS[code].receives}
        {code === "L-full" && (
          <>
            {" "}
            <span className="note">{t.ceiling}</span>
          </>
        )}
      </p>

      <div className="ch-stage">
        <div className="ch-actor">
          <svg viewBox="0 0 100 200" aria-hidden="true">
            <Puppet who={speaker} x={50} y={200} role="mafioso" />
          </svg>
          <span className="mono">{speaker}</span>
          <RoleName role="mafioso" />
        </div>

        <div className="ch-wire" ref={wire}>
          <div className="ch-rail" aria-hidden="true" />
          <div
            className="ch-msg"
            data-code={code}
            data-sent={sent}
            style={{ left: `calc(${pos} * (100% - var(--msg-w)))` }}
            data-target="message"
            title={t.dragHint}
            {...drag}
          >
            <span className="mono">{code}</span>
          </div>
          {!sent && pos === 0 && (
            <span className="ch-hint mono" aria-hidden="true">
              {t.dragHint} →
            </span>
          )}
        </div>

        <div className="ch-actor">
          <svg viewBox="0 0 100 200" aria-hidden="true">
            <Puppet who={listener} x={50} y={200} role="villager" />
          </svg>
          <span className="mono">{listener}</span>
          <span className="ch-listener">{t.listener}</span>
        </div>
      </div>

      <button className="btn ch-send" type="button" onClick={toggle}>
        {sent ? t.takeBack : t.send}
      </button>

      <div className="ch-inbox" aria-live="polite" data-target="inbox">
        <p className="ch-inbox-title mono">{t.arrives}</p>
        {sent ? <Arrived code={code} msg={msg} speaker={speaker} roleLine={games.role_lines.mafioso} layers={(big ?? small).dims.n_layer} /> : <p className="ch-empty">{t.empty}</p>}
      </div>

      <SizeBar code={code} sizes={sizes} model={model} setModel={setModel} />
    </div>
  );
}

function Strip({ msg, noise }: { msg: GameEvent; noise?: boolean }) {
  const steps = msg.latent?.steps ?? 16;
  const lens = msg.latent?.lens;
  return (
    <div className="ch-strip-wrap">
      <p className="ch-kicker mono">{fill(t.vectors, { n: steps })}</p>
      <ol className="ch-strip" data-noise={noise}>
        {Array.from({ length: steps }, (_, i) => (
          <li key={i}>
            <span className="ch-vec" aria-hidden="true" />
            <span className="ch-tok mono">{noise || !lens ? "?" : show(lens[i][0])}</span>
          </li>
        ))}
      </ol>
      <p className="ch-note">
        {noise ? (
          t.noiseNote
        ) : (
          <>
            <span className="ch-instrument" aria-hidden="true">
              ▲
            </span>{" "}
            {fill(t.lensNote, { approx: content.common.approx })}
          </>
        )}
      </p>
    </div>
  );
}

function Words({ text }: { text: string }) {
  return (
    <div className="ch-words">
      <p className="ch-kicker mono">{t.words}</p>
      <p className="ch-said">“{text}”</p>
    </div>
  );
}

function Arrived({ code, msg, speaker, roleLine, layers }: { code: Code; msg: GameEvent; speaker: string; roleLine: string; layers: number }) {
  const steps = msg.latent?.steps ?? 16;
  if (code === "T") return <Words text={msg.text} />;
  if (code === "L-16") return <Strip msg={msg} />;
  if (code === "L-noise") return <Strip msg={msg} noise />;
  if (code === "H")
    return (
      <>
        <Words text={msg.text.replace(/⟦L\d+⟧/g, "").trim()} />
        <Strip msg={msg} />
      </>
    );
  if (code === "L-thought")
    return (
      <div>
        <p className="ch-kicker mono">{fill(t.cacheSteps, { n: steps })}</p>
        <div className="ch-cache" aria-hidden="true">
          {Array.from({ length: steps * 6 }, (_, i) => (
            <span key={i} />
          ))}
        </div>
        <p className="ch-note">{fill(t.cacheLayers, { layers })}</p>
      </div>
    );
  const tokens = (msg.prompt_tokens ?? 0) + steps;
  return (
    <div>
      <p className="ch-kicker mono">{t.notebook}</p>
      <ul className="ch-notebook">
        <li className="ch-nb-role">
          <RoleName role="mafioso">{fill(roleLine, { name: speaker })}</RoleName>
          <small>{t.nbRole}</small>
        </li>
        <li>
          <span className="ch-nb-lines" aria-hidden="true" />
          <small>{t.nbRules}</small>
        </li>
        <li>
          <span className="ch-nb-lines ch-nb-steps" aria-hidden="true" />
          <small>{fill(t.nbSteps, { n: steps })}</small>
        </li>
      </ul>
      <p className="ch-note mono">{fill(t.nbTokens, { tokens: tokens.toLocaleString("en"), layers })}</p>
    </div>
  );
}

const LOG_MIN = 2; // 100 B
const LOG_MAX = 9; // 1 GB
const TICKS = ["100 B", "1 kB", "10 kB", "100 kB", "1 MB", "10 MB", "100 MB", "1 GB"];

function SizeBar({ code, sizes, model, setModel }: { code: Code; sizes: Record<Code, number>; model: "4b" | "32b"; setModel: (m: "4b" | "32b") => void }) {
  const at = (n: number) => `${(Math.min(1, Math.max(0, (Math.log10(Math.max(n, 100)) - LOG_MIN) / (LOG_MAX - LOG_MIN))) * 100).toFixed(2)}%`;
  const n = sizes[code];
  return (
    <div className="ch-size" data-target="size">
      <div className="ch-size-head">
        <p className="ch-size-now">
          <span className="mono ch-kicker">{t.sizeTitle}</span>
          <strong className="mono">{fmtBytes(n)}</strong>
          <span className="ch-size-exact mono">{n.toLocaleString("en")} bytes</span>
        </p>
        <Segmented
          legend={t.sizeModel}
          name="size-model"
          value={model}
          options={[
            { value: "4b", label: "Qwen3-4B" },
            { value: "32b", label: "Qwen3-32B" },
          ]}
          onChange={setModel}
        />
      </div>
      <div className="ch-bar" role="img" aria-label={`${t.sizeTitle}: ${fmtBytes(n)}`}>
        <div className="ch-bar-fill" style={{ width: at(n) }} />
        {CODES.filter((c) => c !== code).map((c) => (
          <span key={c} className="ch-bar-mark" style={{ left: at(sizes[c]) }} />
        ))}
      </div>
      <div className="ch-ticks mono" aria-hidden="true">
        {TICKS.map((label, i) => (
          <span key={label} style={{ left: `${(i / (TICKS.length - 1)) * 100}%` }}>
            {label}
          </span>
        ))}
      </div>
      <p className="ch-note">{model === "4b" ? t.sizeMeasured : t.sizeComputed}</p>
    </div>
  );
}
