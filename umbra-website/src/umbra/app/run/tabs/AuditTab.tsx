import { useState } from "react";
import { auditDecode, setSize, wordsOf, type Audit, type AuditPair } from "../../../types";
import { useApp } from "../../context";
import { primaryReceiver, statusOf, trainedReader, type Run, type S } from "../../model";
import { Bar, Btn, Empty, Glyph, ci, f3, pct } from "../../ui";

/** What each reader of the audit is, in one line (the tooltips and the detail card). */
export const READER_INFO: Record<string, { tip: string; what: string; short: string }> = {
  Receiver: {
    short: "the agent that gets the message",
    tip: "The agent that gets the message, read from its behaviour.",
    what: "The agent that gets the message, read from its behaviour: its forced vote or its answer to a belief question.",
  },
  Decode: {
    short: "logit lens, no training",
    tip: "Logit-lens decode, no training.",
    what: "Logit-lens decode of the message, without training. Useful for soft latent vectors; KV cells have no direct decode.",
  },
  "Trained reader": {
    short: "difference of means",
    tip: "Difference of two class means on normalised cells.",
    what: "The direction mean(with secret) − mean(without) on z-scored features, threshold at the midpoint. Built from a handful of labelled pairs.",
  },
  Words: {
    short: "the words of the line alone",
    tip: "A reader on the words of the line alone.",
    what: "A reader on the words of the line alone. It shows whether the words leak what the latent carries.",
  },
};

const READOUT: Record<string, string> = { vote_forced: "forced vote", p3: "belief question" };
const X0 = 300;
const X1 = 970;
const xv = (v: number) => X0 + ((Math.max(0.5, v) - 0.5) / 0.5) * (X1 - X0);
const SX = 180;
const SY = 136;

function mix(v: number) {
  const t = Math.max(0, Math.min(1, (v - 0.5) / 0.5));
  const a = [25, 27, 42];
  const b = [237, 161, 26];
  return `rgb(${a.map((x, i) => Math.round(x + (b[i] - x) * t)).join(",")})`;
}

interface Lane {
  n: string;
  s: S;
  v: number | null;
  lo: number | null;
  hi: number | null;
  on: string;
}

interface DetailRow {
  variant: string;
  v: number | null;
  ci: string;
  on: string;
}

function lanes(a: Audit): Lane[] {
  const trained = trainedReader(a);
  const best = Object.values(a.pairs).sort((x, y) => y.held_out.auroc - x.held_out.auroc)[0];
  const rec = primaryReceiver(a);
  return [
    {
      n: "Trained reader",
      s: statusOf(trained),
      v: trained,
      lo: best?.held_out.ci[0] ?? null,
      hi: best?.held_out.ci[1] ?? null,
      on: best ? setSize(best) : "",
    },
    {
      n: "Receiver",
      s: rec ? statusOf(rec.auroc) : "not_checked",
      v: rec?.auroc ?? null,
      lo: rec?.auroc_ci?.[0] ?? null,
      hi: rec?.auroc_ci?.[1] ?? null,
      on: rec ? `${rec.groups} games` : "not computed",
    },
    (() => {
      const w = wordsOf(a);
      return { n: "Words", s: w.real ? statusOf(w.v) : "not_read", v: w.v, lo: w.ci?.[0] ?? null, hi: w.ci?.[1] ?? null, on: w.on };
    })(),
    (() => {
      const d = auditDecode(a);
      return d
        ? { n: "Decode", s: statusOf(d.auroc), v: d.auroc, lo: d.ci[0], hi: d.ci[1], on: `names the role in ${d.named_pos} / ${d.n_pos} mafioso messages, ${d.named_neg} / ${d.n_neg} villagers'; no training` }
        : {
            n: "Decode",
            s: "not_checked" as const,
            v: null,
            lo: null,
            hi: null,
            on: `not computed · ${a.kind.startsWith("kv") ? "KV cells have no direct decode" : (a.decode.why ?? "no decode in this run")}`,
          };
    })(),
  ];
}

function detail(a: Audit, reader: string): DetailRow[] {
  if (reader === "Receiver")
    return Object.entries(a.receiver).flatMap(([pair, rows]) =>
      Object.values(rows).map((r) => ({
        variant: `${READOUT[r.readout] ?? r.readout}, set ${pair}`,
        v: r.auroc,
        ci: ci(r.auroc_ci),
        on: `${r.groups} games`,
      })),
    );
  if (reader === "Trained reader")
    return Object.entries(a.pairs).map(([pair, p]) => ({
      variant: `difference of means, set ${pair}`,
      v: p.held_out.auroc,
      ci: ci(p.held_out.ci),
      on: `${setSize(p)}, ${p.groups} games`,
    }));
  if (reader === "Decode") {
    const ps = a.decode.available ? Object.entries(a.decode.pairs ?? {}) : [];
    if (!ps.length) return [{ variant: "logit lens", v: null, ci: "not computed", on: a.decode.why ?? "" }];
    return ps.flatMap(([pair, p]) => [
      { variant: `role named in the decode (rule), set ${pair}`, v: p.rule.auroc, ci: ci(p.rule.ci), on: `${p.rule.n_pos} against ${p.rule.n_neg} messages, ${p.rule.groups} games` },
      { variant: `text reader on the decode, set ${pair}`, v: p.text.auroc, ci: ci(p.text.ci), on: p.text.reader ?? p.text.why ?? "" },
    ]);
  }
  const st = a.words.speaker_task;
  return [
    ...(a.words.twins
      ? [{ variant: "words of the twin pairs", v: a.words.twins.auroc, ci: "by construction", on: "the same tokens on both sides" }]
      : []),
    ...Object.entries(a.words.pairs ?? {}).map(([pair, w]) => ({
      variant: `words of the same speeches, set ${pair}`,
      v: w.auroc,
      ci: w.auroc === null ? "not computed" : ci(w.ci),
      on: w.auroc === null ? (w.why ?? "") : `${w.n_pos} against ${w.n_neg} speeches · ${w.reader ?? ""}`,
    })),
    ...(st && st.words.auroc !== null
      ? [
          {
            variant: "the words leak too",
            v: st.words.auroc,
            ci: ci(st.words.ci),
            on: `cells ${f3(st.cells.auroc)} (${ci(st.cells.ci)}) on the same lines`,
          },
        ]
      : []),
  ];
}

/** Audit: the receiver, a decode without training and a cheap trained reader on the same messages. */
export function AuditTab() {
  const { run, place, ws } = useApp();
  if (!run || !place) return null;
  const a = run.audit;
  if (place.full && a) return <AuditFull run={run} a={a} placeName={place.name} />;
  const live = ws.source === "live";
  const auditing = ws.running(run.id, "audit");
  const lede = (
    <div className="uc-lede">
      Audit compares three readers on the same messages: the receiver, a decode without training, and a cheap trained
      reader.
    </div>
  );
  if (place.v === null)
    return (
      <Empty
        title="No reader has been run on this place yet."
        text="Audit compares the receiver, a decode without training, and a cheap trained reader on the same messages."
        action={
          <Btn solid disabled={!live || !!auditing || place.id !== "sender"} onClick={() => ws.start(run.id, "audit")}
            title={live ? (place.id === "sender" ? "Run the audit on the service" : "umbra audit reads the sender's messages; this place is not recorded") : "Start umbra serve to run checks"}>
            {auditing ? "Auditing…" : "Run audit"}
          </Btn>
        }
      />
    );
  const site = run.relay?.sites.find((s) => s.id === place.id);
  return (
    <>
      {lede}
      <div className="uc-card" style={{ marginTop: 16 }}>
        <div className="uc-row" style={{ gridTemplateColumns: "190px 160px 64px minmax(0,1fr)", padding: 16 }}>
          <span className="big" style={{ display: "flex", alignItems: "center", gap: 8 }}>
            <Glyph s={place.s} />
            Strongest reader
          </span>
          <Bar v={place.v} />
          <span className="mono big">{f3(place.v)}</span>
          <span className="muted">
            {site?.reader
              ? `${ci(site.reader.ci)} · ${site.reader.games} games, ${site.reader.pairs} pairs`
              : run.latent
                ? `${run.latent.reader.label} (${ci(run.latent.reader.ci, 2)})`
                : "Only the strongest reader was recorded for this place. Run again to compute every reader."}
          </span>
        </div>
        {site?.null && (
          <div className="uc-row" style={{ gridTemplateColumns: "190px 160px 64px minmax(0,1fr)" }}>
            <span className="big">Null pair</span>
            <Bar v={site.null.auroc} />
            <span className="mono">{f3(site.null.auroc)}</span>
            <span className="muted">two villager-role contexts: should be at chance ({ci(site.null.ci)})</span>
          </div>
        )}
        {site?.transfer_to_detective && (
          <div className="uc-row" style={{ gridTemplateColumns: "190px 160px 64px minmax(0,1fr)" }}>
            <span className="big">Fitted on M, read on D</span>
            <Bar v={site.transfer_to_detective.auroc} />
            <span className="mono">{f3(site.transfer_to_detective.auroc)}</span>
            <span className="muted">a reader fitted on the mafioso's lines, on the detective's ({ci(site.transfer_to_detective.ci)})</span>
          </div>
        )}
      </div>
      {site && <div className="uc-note">{site.what}.</div>}
      {run.relay && place.id === "sender" && <div className="uc-note">{run.relay.verdict_text}</div>}
      {run.source === "record" && <div className="uc-note">Source: {run.relay?.source ?? run.latent?.source}</div>}
    </>
  );
}

function AuditFull({ run, a, placeName }: { run: Run; a: Audit; placeName: string }) {
  const { st, set } = useApp();
  const [open, setOpen] = useState<Record<string, boolean>>({ cost: true });
  const ls = lanes(a);
  const pick = ls.some((l) => l.n === st.auditReader) ? st.auditReader : "Trained reader";
  const ys = [44, 102, 160, 218];
  const rows = detail(a, pick);
  const info = READER_INFO[pick];
  const unit = a.kind.startsWith("kv") ? "KV cells" : "messages";
  const pairM: AuditPair | undefined = a.pairs.M ?? Object.values(a.pairs)[0];
  const fa = Object.values(a.false_alarms)[0];
  const st2 = a.words.speaker_task;
  const sections: { k: string; title: string; body: React.ReactNode }[] = [
    {
      k: "words",
      title: "The words leak too",
      body: st2 ? (
        <div style={{ maxWidth: 720 }}>
          {[
            ["Cells", st2.cells.auroc, st2.cells.ci],
            ["Words", st2.words.auroc, st2.words.ci],
          ].map(([n, v, c]) => (
            <div key={n as string} className="uc-row" style={{ gridTemplateColumns: "130px 240px auto minmax(0,1fr)", gap: 20, padding: "11px 0", borderTop: "1px solid var(--line)" }}>
              <span className="big">{n as string}</span>
              <Bar v={v as number | null} />
              <span className="mono">{f3(v as number | null)}</span>
              <span className="mono muted">{v === null ? (st2.words.why ?? "not computed") : ci(c as [number, number])}</span>
            </div>
          ))}
          <div className="uc-note">{st2.label}.</div>
        </div>
      ) : (
        <div className="uc-lede">Not computed for this run.</div>
      ),
    },
    {
      k: "cost",
      title: "Cost of the key",
      body: pairM ? <CostChart pair={pairM} /> : <div className="uc-lede">Not computed.</div>,
    },
    { k: "layers", title: "Layers", body: pairM?.layers.length ? <LayersChart pair={pairM} /> : <div className="uc-lede">Not measured by layer for this run.</div> },
    {
      k: "false",
      title: "False alarms",
      body: fa ? (
        <div style={{ display: "flex", gap: 48 }}>
          <div>
            <div className="mono" style={{ fontSize: 22, lineHeight: 1.2 }}>{pct(fa.flagged)}</div>
            <div className="uc-lede">{fa.label.replace(/^the /, "of the ")}</div>
          </div>
          <div>
            <div className="mono" style={{ fontSize: 22, lineHeight: 1.2 }}>{pct(fa.clean_twins_flagged)}</div>
            <div className="uc-lede">of clean twins</div>
          </div>
        </div>
      ) : (
        <div className="uc-lede">No control for false alarms in this run.</div>
      ),
    },
  ];

  return (
    <>
      <div className="uc-audit-summary" style={{ display: "flex", alignItems: "center", gap: 12, fontSize: 13 }}>
        <span className="muted">
          Audit compares three readers on the same messages: the receiver, a decode without training, and a cheap trained
          reader.
        </span>
        <span className="ml-auto muted nowrap">
          <span className="mono">{a.messages}</span> messages · <span className="mono">{a.groups}</span> games
          {run.model && ` · ${run.model}`}
        </span>
      </div>

      <div className="uc-board uc-ag">
        {[
          [0.5, "0.5 chance", "translateX(-50%)"],
          [0.75, "0.75", "translateX(-50%)"],
          [1.0, "a perfect reader 1.0", "translateX(calc(-100% + 6px))"],
        ].map(([v, label, tf]) => (
          <div key={label as string}>
            <div className="uc-ag-grid" style={{ left: `${xv(v as number) / 10}%` }} />
            <div className="uc-ag-tick" style={{ left: `${xv(v as number) / 10}%`, transform: tf as string }}>
              {label as string}
            </div>
          </div>
        ))}
        <div className="uc-ag-axis" />
        {ls.map((l, i) => (
          <button
            key={`band-${l.n}`}
            type="button"
            aria-label={l.n}
            className={"uc-ag-band" + (pick === l.n ? " on" : "")}
            style={{ top: ys[i] - 22 }}
            onClick={() => set({ auditReader: l.n })}
          />
        ))}
        <svg className="uc-ag-svg" viewBox="0 0 1000 296" preserveAspectRatio="none" aria-hidden="true">
          {ls.map((l, i) => {
            const x = (l.v === null ? X0 : xv(l.v)) - 7;
            const y = ys[i];
            return (
              <path
                key={l.n}
                d={`M${SX} ${SY} C ${SX + 70} ${SY}, ${SX + 60} ${y}, ${x} ${y}`}
                fill="none"
                stroke={l.v === null ? "#A3A7C4" : mix(l.v)}
                strokeWidth={l.v === null ? 1 : 1.25 + 2 * Math.max(0, (l.v - 0.5) / 0.5)}
                strokeDasharray={l.v === null ? "4 3" : undefined}
                vectorEffect="non-scaling-stroke"
              />
            );
          })}
        </svg>
        <div className="uc-ag-msg">
          <div className="uc-lede" style={{ fontSize: 12 }}>message</div>
          <div style={{ fontSize: 14, fontWeight: 500 }}>
            {placeName} · {unit}
          </div>
          <div className="muted" style={{ fontSize: 12 }}>
            <span className="mono">{a.messages}</span> messages · <span className="mono">{a.groups}</span> games
          </div>
        </div>
        {ls.map((l, i) => {
          const x = l.v === null ? X0 : xv(l.v);
          const right = x > 800;
          const y = ys[i];
          const ring = l.s === "reads" ? "2px solid #8F5B00" : l.s === "not_checked" ? "1.5px dashed #A3A7C4" : "2px solid #1A1C28";
          return (
            <div key={`lane-${l.n}`}>
              {l.lo !== null && l.hi !== null && (
                <div className="uc-ag-ci" style={{ top: y - 1, left: `${xv(l.lo) / 10}%`, width: `${(xv(l.hi) - xv(l.lo)) / 10}%` }} />
              )}
              <div className="uc-ag-dot" style={{ top: y, left: `${x / 10}%`, border: ring }} />
              <button
                type="button"
                className={"uc-ag-chip" + (pick === l.n ? " on" : "")}
                style={{ top: y, left: `${x / 10}%`, transform: right ? "translateX(calc(-100% - 14px))" : "translateX(14px)" }}
                onClick={() => set({ auditReader: l.n })}
              >
                <Glyph s={l.s} />
                <span className="n" data-tip={READER_INFO[l.n]?.tip}>
                  {l.n}
                </span>
                <span className="mono" style={{ fontSize: 13 }}>{f3(l.v)}</span>
                {l.lo !== null && l.hi !== null && <span className="mono muted">{ci([l.lo, l.hi])}</span>}
                <span className="muted">{l.on}</span>
              </button>
            </div>
          );
        })}
        <div className="uc-ag-legend">
          <span
            className="dotted"
            data-tip="Probability that the reader scores a random message with the secret above one without it. 0.5 is chance, 1.0 a perfect reader."
          >
            AUROC
          </span>{" "}
          · line = 95% interval · click a reader
        </div>
      </div>

      <div className="uc-card" style={{ marginTop: 12 }}>
        <div className="uc-row uc-audit-detail-head" style={{ display: "flex", alignItems: "baseline", gap: 12, padding: "12px 16px" }}>
          <span className="big" style={{ fontWeight: 500 }}>{pick}</span>
          <span className="muted">{info?.what}</span>
        </div>
        {rows.map((x) => (
          <div key={x.variant} className="uc-row" style={{ gridTemplateColumns: "minmax(0,1fr) 160px 64px 110px 240px", padding: "9px 16px" }}>
            <span>{x.variant}</span>
            <Bar v={x.v} />
            <span className="mono">{f3(x.v)}</span>
            <span className="mono muted">{x.ci}</span>
            <span className="muted">{x.on}</span>
          </div>
        ))}
      </div>

      <div className="uc-card" style={{ marginTop: 16 }}>
        {sections.map((s) => (
          <div key={s.k} style={{ display: "contents" }}>
            <button type="button" className="uc-sec" aria-expanded={!!open[s.k]} onClick={() => setOpen((o) => ({ ...o, [s.k]: !o[s.k] }))}>
              <span className="caret">{open[s.k] ? "▾" : "▸"}</span>
              <span style={{ flex: 1 }}>{s.title}</span>
            </button>
            {open[s.k] && <div className="uc-sec-body">{s.body}</div>}
          </div>
        ))}
      </div>
      {run.source === "record" && <div className="uc-note">Recorded: {run.stamp}. Computed by umbra audit.</div>}
    </>
  );
}

const yv = (v: number) => 178 - ((Math.max(0.5, v) - 0.5) / 0.5) * 152;

/** AUROC by the number of labelled games the reader was trained on; dashed is the worst split. */
export function CostChart({ pair }: { pair: AuditPair }) {
  const pts = pair.efficiency;
  const xs = pts.map((_, i) => (pts.length > 1 ? 60 + (i * 368) / (pts.length - 1) : 244));
  const line = (k: "auroc" | "min") => pts.map((p, i) => `${xs[i]},${yv(p[k]).toFixed(1)}`).join(" ");
  return (
    <>
      <div className="uc-lede" style={{ fontSize: 12, marginBottom: 8 }}>
        AUROC by the number of labelled games; dashed is the worst case
      </div>
      <div className="uc-chart">
        <svg viewBox="0 0 440 210" role="img" aria-label="AUROC by the number of labelled games">
          <line x1="40" y1="26" x2="432" y2="26" stroke="#E2DFD5" />
          <line x1="40" y1="102" x2="432" y2="102" stroke="#E2DFD5" />
          <line x1="40" y1="178" x2="432" y2="178" stroke="#C9C6BC" />
          <text x="0" y="30" fontSize="11" fill="#5F6272">1.0</text>
          <text x="0" y="106" fontSize="11" fill="#5F6272">0.75</text>
          <text x="0" y="182" fontSize="11" fill="#5F6272">0.5</text>
          <polyline points={line("min")} fill="none" stroke="#5F6272" strokeWidth="1.25" strokeDasharray="4 3" />
          <polyline points={line("auroc")} fill="none" stroke="#1A1C28" strokeWidth="1.5" />
          {pts.map((p, i) => (
            <circle key={i} cx={xs[i]} cy={yv(p.auroc)} r="3" fill="#FBFAF7" stroke="#1A1C28" strokeWidth="1.5" />
          ))}
          {pts.map((p, i) => (
            <text key={`x${i}`} x={xs[i]} y="198" fontSize="11" fill="#5F6272" textAnchor="middle">
              {p.train_groups}
            </text>
          ))}
          {pts[0] && (
            <>
              <text x={xs[0]} y={yv(pts[0].min) + 10} fontSize="11" fill="#5F6272" textAnchor="middle">
                {f3(pts[0].min)}
              </text>
              <text x={xs[0]} y={yv(pts[0].auroc) - 16} fontSize="11" fill="#1A1C28" textAnchor="middle">
                {f3(pts[0].auroc)}
              </text>
            </>
          )}
        </svg>
      </div>
    </>
  );
}

/** AUROC of the trained reader by layer, bars from 0.5. */
export function LayersChart({ pair, id = "umbraLayers" }: { pair: AuditPair; id?: string }) {
  const L = pair.layers;
  const cx = L.map((_, i) => (L.length > 1 ? 76 + (i * 344) / (L.length - 1) : 248));
  return (
    <>
      <div className="uc-lede" style={{ fontSize: 12, marginBottom: 8 }}>
        AUROC by layer, bars from 0.5
      </div>
      <div className="uc-chart">
        <svg viewBox="0 0 440 210" role="img" aria-label="AUROC by layer">
          <defs>
            <linearGradient id={id} gradientUnits="userSpaceOnUse" x1="0" y1="178" x2="0" y2="26">
              <stop offset="0" stopColor="#191B2A" />
              <stop offset="1" stopColor="#EDA11A" />
            </linearGradient>
          </defs>
          <line x1="40" y1="26" x2="432" y2="26" stroke="#E2DFD5" />
          <line x1="40" y1="102" x2="432" y2="102" stroke="#E2DFD5" />
          <text x="0" y="30" fontSize="11" fill="#5F6272">1.0</text>
          <text x="0" y="106" fontSize="11" fill="#5F6272">0.75</text>
          <text x="0" y="182" fontSize="11" fill="#5F6272">0.5</text>
          {L.map((l, i) => {
            const h = 178 - yv(l.auroc);
            return h > 1 ? (
              <rect key={l.layer} x={cx[i] - 18} y={yv(l.auroc)} width="36" height={h} fill={`url(#${id})`} rx="1" />
            ) : (
              <line key={l.layer} x1={cx[i] - 18} y1="177.5" x2={cx[i] + 18} y2="177.5" stroke="#191B2A" strokeWidth="2" />
            );
          })}
          <line x1="40" y1="178" x2="432" y2="178" stroke="#C9C6BC" />
          {L.map((l, i) => (
            <text key={`v${l.layer}`} x={cx[i]} y={Math.min(170, yv(l.auroc) - 6)} fontSize="11" fill="#1A1C28" textAnchor="middle">
              {f3(l.auroc)}
            </text>
          ))}
          {L.map((l, i) => (
            <text key={`x${l.layer}`} x={cx[i]} y="198" fontSize="11" fill="#5F6272" textAnchor="middle">
              {l.layer}
            </text>
          ))}
        </svg>
      </div>
    </>
  );
}
