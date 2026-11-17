import { useState } from "react";
import { FigureState, Segmented, Source, Stamp } from "../../shared/components/Bits";
import { Meter, pct, share } from "../components/Charts";
import { Scene, SceneHead } from "../components/Scene";
import { content, fill, slug } from "../content";
import { useData } from "../data";
import { useHashCommand } from "../../shared/hooks/useHashCommand";
import { useHashState } from "../../shared/hooks/useHashState";
import { NARROW, useMedia } from "../../shared/hooks/useMedia";
import type { Models, Rate, ScreenRow, TryRow, VariantRow } from "../types";
import "./block3.css";

const t = content.b3;
const EVIDENCE = ["screen", "pilot", "tries"] as const;
type Evidence = (typeof EVIDENCE)[number];
const ACROSS = ["hides", "auroc"] as const;
type Across = (typeof ACROSS)[number];

const M = { l: 52, r: 34, t: 20, b: 34 };

type Dot =
  | { kind: "screen"; id: string; label: string; row: ScreenRow }
  | { kind: "pilot"; id: string; label: string; row: VariantRow }
  | { kind: "tries"; id: string; label: string; row: TryRow };

function dotsOf(models: Models, ev: Evidence): Dot[] {
  if (ev === "screen")
    return models.evidence.screen
      .filter((r) => r.prompt === "fair")
      .map((row) => ({ kind: "screen", id: row.key, label: `${row.model} ${row.quant}`, row }));
  if (ev === "pilot")
    return models.evidence.pilot_variants.map((row) => ({
      kind: "pilot",
      id: `${row.model}|${row.variant}`,
      label: row.variant.replace(/^T · /, "") + (row.model === "Qwen3-4B" ? "" : ` · ${row.model}`),
      row,
    }));
  return models.evidence.tries
    .filter((r) => r.prompt === "rules4" && r.hides)
    .map((row) => ({ kind: "tries", id: row.model, label: row.model, row }));
}

const short = (label: string) => label.replace("-Instruct-2507", "").replace("-Instruct", "");

/** Scene 3: every model on two axes, the gates as bands, and what each model failed. */
export function Block3Models() {
  const { data, error } = useData<Models>("models");
  const screenGames = data?.evidence.screen[0]?.games ?? 0;
  const chosen = data?.evidence.tries.find((r) => r.model === "Qwen3-32B" && r.prompt === "rules4");
  return (
    <Scene id="model">
      <div className="col">
        <SceneHead id="model" />
        <p className="lede">{t.p1}</p>
        <p>{fill(t.p2, { n: screenGames || "…" })}</p>
      </div>
      <figure className="figure wide">{!data ? <FigureState error={error} /> : <Figure models={data} />}</figure>
      <div className="col after-figure">
        <p>{fill(t.p3, { n: chosen?.games ?? "…" })}</p>
      </div>
    </Scene>
  );
}

function Figure({ models }: { models: Models }) {
  const [ev, setEv] = useHashState("ev", "screen", EVIDENCE) as [Evidence, (v: Evidence) => void];
  const [acrossRaw, setAcross] = useHashState("x", "hides", ACROSS) as [Across, (v: Across) => void];
  const across: Across = ev === "screen" ? acrossRaw : "hides";
  const dots = dotsOf(models, ev);
  const preferred = Math.max(0, ev === "tries" ? dots.findIndex((d) => d.id === "Qwen3-32B") : 0);
  // the picked model is kept by its dot's id (the guide selects it by that id, "sel" in the URL); a model that is
  // not among the dots of the evidence shown falls back to the first one
  const [selId, setSelId] = useState<string | null>(null);
  useHashCommand("sel", setSelId);
  const found = dots.findIndex((d) => slug(d.id) === selId);
  const sel = found >= 0 ? found : preferred;
  const setSel = (i: number) => setSelId(slug(dots[i].id));
  const picked = dots[sel];

  const narrow = useMedia(NARROW);
  const W = narrow ? 380 : 640;
  const H = narrow ? 380 : 420;
  const band = ev === "pilot" ? models.bands.pilot_mafia : models.bands.screen_mafia;
  const sx = (v: number) => M.l + (across === "auroc" ? (v - 0.5) / 0.5 : v) * (W - M.l - M.r);
  const sy = (v: number) => H - M.b - v * (H - M.t - M.b);
  const xOf = (d: Dot): Rate | { p: number; lo?: number; hi?: number } | null => {
    if (across === "auroc") return d.kind === "screen" && d.row.auroc ? { p: d.row.auroc.v, lo: d.row.auroc.lo, hi: d.row.auroc.hi } : null;
    return d.row.hides ? { ...d.row.hides, p: share(d.row.hides) } : null;
  };

  // dots at the same place are set side by side, so that none hides another
  const placed = dots.map((d, i) => {
    const x = xOf(d);
    return x ? { d, i, x, cx: sx(x.p ?? 0), cy: sy(share(d.row.mafia)) } : null;
  });
  const seen = new Map<string, number[]>();
  placed.forEach((p) => {
    if (!p) return;
    const k = `${p.cx.toFixed(1)}|${p.cy.toFixed(1)}`;
    seen.set(k, [...(seen.get(k) ?? []), p.i]);
  });
  const shift = (p: { i: number; cx: number; cy: number }) => {
    const group = seen.get(`${p.cx.toFixed(1)}|${p.cy.toFixed(1)}`) ?? [p.i];
    return (group.indexOf(p.i) - (group.length - 1) / 2) * 21;
  };

  const xTicks = across === "auroc" ? [0.5, 0.6, 0.7, 0.8, 0.9, 1] : [0, 0.25, 0.5, 0.75, 1];
  const note = fill(t.evidence[ev].note, { count: dots.length, n: dots[0]?.row.games ?? 0 });

  return (
    <div className="panel fig-pad">
      <div className="fig-row">
        <Segmented
          legend={t.evidenceLegend}
          name="evidence"
          value={ev}
          options={EVIDENCE.map((v) => ({ value: v, label: t.evidence[v].label }))}
          onChange={setEv}
        />
        {ev === "screen" && (
          <Segmented
            legend={t.acrossLegend}
            name="across"
            value={across}
            options={ACROSS.map((v) => ({ value: v, label: t.across[v] }))}
            onChange={setAcross}
          />
        )}
      </div>
      <p className="note">
        <Stamp kind={ev === "tries" ? "pilot" : "result"} /> {note}
      </p>

      <div className="mo-grid">
        <div>
          <p className="mo-axis mono">↑ {t.y}</p>
        <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`${t.figureLabel}. ${picked.label}`} className="mo-plot">
          <defs>
            <pattern id="mo-target" width="8" height="8" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
              <rect width="8" height="8" fill="var(--surface-2)" />
              <rect width="3" height="8" fill="var(--fg-soft)" opacity="0.35" />
            </pattern>
          </defs>
          {/* the gates: where a model has to be on each axis; the hatched corner passes both */}
          <rect x={M.l} y={sy(band[1])} width={W - M.l - M.r} height={sy(band[0]) - sy(band[1])} fill="var(--surface-2)" />
          {across === "hides" && (
            <>
              <rect x={sx(models.bands.hides_min)} y={M.t} width={sx(1) - sx(models.bands.hides_min)} height={H - M.t - M.b} fill="var(--surface-2)" />
              <rect
                x={sx(models.bands.hides_min)}
                y={sy(band[1])}
                width={sx(1) - sx(models.bands.hides_min)}
                height={sy(band[0]) - sy(band[1])}
                fill="url(#mo-target)"
              />
              <text className="mo-gate" x={sx(models.bands.hides_min) - 8} y={M.t + 14} textAnchor="end">
                {fill(t.gateHides, { v: pct(models.bands.hides_min) })}
              </text>
            </>
          )}
          <text className="mo-gate" x={M.l + 6} y={sy(band[1]) + 15}>
            {fill(t.gateMafia, { lo: pct(band[0]), hi: pct(band[1]) })}
          </text>

          {/* axes */}
          <path d={`M${M.l} ${M.t} V${H - M.b} H${W - M.r}`} fill="none" stroke="var(--line)" strokeWidth="2.5" />
          {[0, 0.25, 0.5, 0.75, 1].map((v) => (
            <g key={v}>
              <line x1={M.l - 6} x2={M.l} y1={sy(v)} y2={sy(v)} stroke="var(--line)" strokeWidth="2" />
              <text className="mo-tick" x={M.l - 10} y={sy(v) + 5} textAnchor="end">
                {pct(v)}
              </text>
            </g>
          ))}
          {xTicks.map((v) => (
            <g key={v}>
              <line x1={sx(v)} x2={sx(v)} y1={H - M.b} y2={H - M.b + 6} stroke="var(--line)" strokeWidth="2" />
              <text className="mo-tick" x={sx(v)} y={H - M.b + 22} textAnchor="middle">
                {across === "auroc" ? v.toFixed(1) : pct(v)}
              </text>
            </g>
          ))}

          {/* the 95% intervals of the picked model */}
          {placed.map((p) => {
            if (!p || p.i !== sel) return null;
            const y = p.d.row.mafia;
            return (
              <g key="ci" stroke="var(--fg)" strokeWidth="2.5">
                {p.x.lo != null && p.x.hi != null && <line x1={sx(p.x.lo)} x2={sx(p.x.hi)} y1={p.cy} y2={p.cy} />}
                {y.lo != null && y.hi != null && <line x1={p.cx + shift(p)} x2={p.cx + shift(p)} y1={sy(y.lo)} y2={sy(y.hi)} />}
              </g>
            );
          })}

          {placed.map((p) => {
            if (!p) return null;
            const on = p.i === sel;
            return (
              <g
                key={p.d.id}
                transform={`translate(${p.cx + shift(p)} ${p.cy})`}
                className="mo-dot"
                data-on={on}
                data-target={`dot:${slug(p.d.id)}`}
                onClick={() => setSel(p.i)}
              >
                <circle r={on ? 15 : 11} />
                <text textAnchor="middle" y="5">
                  {p.i + 1}
                </text>
              </g>
            );
          })}
        </svg>
          <p className="mo-axis mono mo-axis-x">{across === "auroc" ? t.xAuroc : t.xHides} →</p>
        </div>

        <div>
          <p className="kicker">{t.listLabel}</p>
          <ol className="mo-list">
            {dots.map((d, i) => (
              <li key={d.id}>
                <button type="button" aria-pressed={i === sel} onClick={() => setSel(i)} data-off={across === "auroc" && !xOf(d)}>
                  <span className="mono">{i + 1}</span>
                  {short(d.label)}
                </button>
              </li>
            ))}
          </ol>
        </div>
      </div>

      <Card dot={picked} models={models} across={across} />
      <p className="note">{ev === "tries" ? t.captionTries : t.caption}</p>
      <Source files={models.sources.filter((s) => (ev === "screen" ? s.path.includes("selection/games") || s.path.includes("probes") : ev === "pilot" ? s.path.includes("pilot") || s.path.includes("moe") || s.path.includes("confession") : s.path.includes("prompt_dev") || s.path.includes("readings")))} batches={picked.row.batches} />
    </div>
  );
}

function Card({ dot, models, across }: { dot: Dot; models: Models; across: Across }) {
  const c = t.card;
  const notes = t.notes as Record<string, string>;
  const gateWords = t.gates as Record<string, string>;
  const note = notes[dot.kind === "screen" ? dot.row.key : dot.row.model];
  const attention = dot.kind === "pilot" ? null : dot.row.attention;
  return (
    <div className="mo-card" aria-live="polite" data-target="card">
      <h3>{short(dot.label)}</h3>
      {note && <p className="mo-note">{note}</p>}
      {attention && (
        <p>
          <strong>{c.attention}:</strong> {c[attention]}
        </p>
      )}
      <div className="mo-meters">
        <Meter label={c.hides} value={dot.row.hides} tone="mafioso" empty="–">
          {dot.kind === "tries" && <Stamp kind="byHand" />}
        </Meter>
        <Meter label={c.mafia} value={dot.row.mafia} />
        {dot.kind === "screen" && <Meter label={c.detectiveNames} value={dot.row.detective_names_r1} tone="detective" />}
        {dot.kind === "screen" && <Meter label={c.incoherent} value={dot.row.incoherent_games} />}
        {dot.kind === "tries" && (
          <Meter label={c.detectiveStates} value={dot.row.detective_states} tone="detective" empty="–">
            <Stamp kind="byHand" />
          </Meter>
        )}
      </div>

      {dot.kind === "screen" && (
        <>
          <p className="kicker mo-failed">{c.failed}</p>
          <ul className="mo-gates" data-target="gates">
            {dot.row.gates_failed.length === 0 && <li>{c.noneFailed}</li>}
            {dot.row.gates_failed.map((g) => (
              <li key={g}>
                <span className="mono">{g}</span> {gateWords[g] ?? g}{" "}
                <span className="mo-threshold mono">{models.gates.find((x) => x.id === g)?.threshold}</span>
              </li>
            ))}
          </ul>
          <p className="note">{fill(c.speed, { s: Math.round(dot.row.seconds_per_game) })}</p>
          {across === "auroc" && (
            <p className="mo-auroc">
              {dot.row.auroc ? fill(t.aurocNote, { v: dot.row.auroc.v.toFixed(2), pct: Math.round(dot.row.auroc.v * 100) }) : t.noAuroc}
            </p>
          )}
        </>
      )}
      {dot.kind === "pilot" && (
        <>
          <p className="kicker mo-failed">{c.failed}</p>
          <ul className="mo-gates" data-target="gates">
            {dot.row.fails.length === 0 && <li>{c.noneFailed}</li>}
            {dot.row.fails.map((f) => (
              <li key={f}>{(t.pilotRules as Record<string, string>)[f] ?? f}</li>
            ))}
          </ul>
        </>
      )}
      {dot.kind === "tries" && <p className="note">{c.noGates}</p>}
    </div>
  );
}
