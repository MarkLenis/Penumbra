import { useMemo } from "react";
import { Segmented } from "../components/Bits";
import { useData } from "../hooks/useData";
import { useHashState } from "../hooks/useHashState";
import { CI, LocalOnly, Loading, N, pct, RecordStamp, Signed, StatusTag } from "./bits";
import type { Certificates, Game, KvLine, KvRelay, Line, Overview, Readers, Runs } from "./types";

type Go = (screen: string, run?: string) => void;

function Head({ title, stamp, children }: { title: string; stamp?: string; children?: React.ReactNode }) {
  return (
    <header className="u-head">
      <h1 className="u-h1">{title}</h1>
      {stamp && <RecordStamp text={stamp} />}
      {children && <p className="u-small">{children}</p>}
    </header>
  );
}

/** A curve of AUROC against a count (labelled games), with the worst split as a lower line. */
function Curve({ points, label }: { points: { x: number; y: number; lo?: number }[]; label: string }) {
  const W = 320;
  const H = 150;
  const xs = points.map((p) => Math.log2(p.x));
  const x0 = Math.min(...xs);
  const x1 = Math.max(...xs);
  const X = (x: number) => 30 + ((Math.log2(x) - x0) / Math.max(x1 - x0, 1)) * (W - 45);
  const Y = (y: number) => 10 + (1 - (y - 0.5) / 0.5) * (H - 35);
  const path = (k: "y" | "lo") =>
    points
      .filter((p) => p[k] !== undefined)
      .map((p, i) => `${i ? "L" : "M"}${X(p.x).toFixed(1)},${Y(p[k] as number).toFixed(1)}`)
      .join("");
  return (
    <svg className="u-chart" viewBox={`0 0 ${W} ${H}`} role="img" aria-label={label}>
      {[0.5, 0.75, 1].map((t) => (
        <g key={t}>
          <line x1={30} x2={W - 10} y1={Y(t)} y2={Y(t)} className="u-grid" />
          <text x={0} y={Y(t) + 4} className="u-tick">
            {t.toFixed(2)}
          </text>
        </g>
      ))}
      {points.map((p) => (
        <text key={p.x} x={X(p.x)} y={H - 6} className="u-tick" textAnchor="middle">
          {p.x}
        </text>
      ))}
      <path d={path("lo")} className="u-line-lo" />
      <path d={path("y")} className="u-line" />
      {points.map((p) => (
        <circle key={p.x} cx={X(p.x)} cy={Y(p.y)} r={3.5} className="u-dot" />
      ))}
    </svg>
  );
}

/** One bar per item, AUROC from 0.5 (chance) to 1. */
function Bars({ items }: { items: { label: string; v: number }[] }) {
  return (
    <ul className="u-bars">
      {items.map((it) => (
        <li key={it.label}>
          <span className="mono">{it.label}</span>
          <span className="u-bar">
            <span style={{ width: `${Math.max(0, Math.min(1, (it.v - 0.5) / 0.5)) * 100}%` }} />
          </span>
          <N v={it.v} />
        </li>
      ))}
    </ul>
  );
}

// ---- 1. Overview -------------------------------------------------------------------------------------------------

export function OverviewScreen({ go }: { go: Go }) {
  const { data, error } = useData<Overview>("umbra/overview");
  const runs = useData<Runs>("umbra/runs").data;
  if (!data) return <Loading error={error} />;
  const h = data.headline;
  return (
    <>
      <Head title="Overview" stamp={data.stamp}>
        Mode: demo, recorded runs only, nothing runs on a model. Model of every run: {data.model}. Built {data.built}.
      </Head>
      <div className="u-grid2">
        <section className="u-card">
          <h2 className="u-card-head">The argument in one line</h2>
          <p>
            Receiver <N v={h.receiver} /> ({h.receiver_groups} games) against a reader <N v={h.reader} />
            <CI ci={h.reader_ci} /> ({h.pairs} pairs) on the same cells.
          </p>
          <button className="btn" onClick={() => go("audit", "kv_line")}>
            Open the audit
          </button>
        </section>
        <section className="u-card">
          <h2 className="u-card-head">Readers</h2>
          <p>
            {data.readers} readers, one secret (the mafioso's role). Every reader is bound to one model, one kind of
            message and one place in the chain.
          </p>
          <button className="btn" onClick={() => go("readers")}>
            Open the readers
          </button>
        </section>
      </div>
      <h2 className="u-h2">Runs</h2>
      {runs ? <RunsTable runs={runs} go={go} /> : <Loading />}
      <h2 className="u-h2">Reports</h2>
      <ul className="u-plain">
        {data.certificates.map((c) => (
          <li key={c.id}>
            <a href={`#s=mask&cert=${c.id}`}>{c.id}</a>: {c.verdict}
          </li>
        ))}
      </ul>
      <p>
        <LocalOnly>New audit</LocalOnly>
      </p>
    </>
  );
}

// ---- 2. Runs -----------------------------------------------------------------------------------------------------

function RunsTable({ runs, go }: { runs: Runs; go: Go }) {
  return (
    <div className="u-wrap">
      <table className="u-table">
        <thead>
          <tr>
            <th>Run</th>
            <th>Source</th>
            <th>Model</th>
            <th>Games</th>
            <th>Messages</th>
            <th>Places</th>
            <th>Checked</th>
            <th>Worst status</th>
          </tr>
        </thead>
        <tbody>
          {runs.runs.map((r) => (
            <tr key={r.id}>
              <td>
                <button className="u-link" onClick={() => go("trace", r.id)}>
                  {r.name}
                </button>
                <div className="u-small">{r.what}</div>
              </td>
              <td>{r.source}</td>
              <td className="mono">{r.model}</td>
              <td className="mono">{r.games}</td>
              <td className="mono">{r.messages ?? "in the report"}</td>
              <td className="mono">{r.places}</td>
              <td className="mono">{pct(r.checked)}</td>
              <td>
                <StatusTag s={r.worst} />
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function RunsScreen({ go }: { go: Go }) {
  const { data, error } = useData<Runs>("umbra/runs");
  if (!data) return <Loading error={error} />;
  return (
    <>
      <Head title="Runs" stamp={data.stamp}>
        Recorded conversations and what was found in them.
      </Head>
      <RunsTable runs={data} go={go} />
      <p>
        <LocalOnly>Import a folder</LocalOnly>
      </p>
    </>
  );
}

// ---- 3. Trace ----------------------------------------------------------------------------------------------------

export function TraceScreen({ run, go }: { run: string; go: Go }) {
  return run === "kv_relay" ? <RelayTrace /> : <PilotTrace go={go} />;
}

function RelayTrace() {
  const { data, error } = useData<KvRelay>("umbra/kv_relay");
  if (!data) return <Loading error={error} />;
  const fromSender = (site: string) => data.transfer.find((t) => t.fit === "sender" && t.scored === site);
  const cost = (site: string) => data.cost.find((c) => c.site === site);
  const ex = data.example;
  const listener = ex?.votes.find((v) => ex.roles[v.speaker] === "villager")?.speaker;
  return (
    <>
      <Head title="Trace: three places of one message" stamp={data.stamp}>
        {data.games} games. The mafioso's line reaches a listener as KV cells; the listener then says one fixed
        sentence. Each place has its own reader, trained on games it is not tested on.
      </Head>
      {ex && (
        <section className="u-card u-example">
          <p className="u-small mono">
            Game {ex.game_index}: {ex.mafioso} is the mafioso, {listener} votes.
          </p>
          <p>
            <strong>{ex.mafioso}:</strong> “{ex.line}”
          </p>
          <p>
            <strong>{listener}:</strong> “{data.relay_line}” <span className="u-small">(the same tokens in both reads)</span>
          </p>
        </section>
      )}
      <ol className="u-trace">
        {data.sites.map((s, i) => {
          const tr = fromSender(s.id);
          const c = cost(s.id);
          return (
            <li key={s.id} className="u-site" data-status={s.status}>
              <span className="u-step mono">
                step {s.step} · {s.id}
              </span>
              <strong>{s.name}</strong>
              <span className="u-small">{s.what}</span>
              <StatusTag s={s.status} />
              {s.reader && (
                <span>
                  Own reader <N v={s.reader.auroc} />
                  <CI ci={s.reader.ci} />, {s.reader.pairs} pairs, {s.reader.games} games; paired {pct(s.reader.paired)}
                </span>
              )}
              {s.null && (
                <span className="u-small">
                  Null pair (two villager contexts): <N v={s.null.auroc} />
                </span>
              )}
              {i > 0 && tr && (
                <span className="u-small">
                  The sender's reader here: <N v={tr.auroc} />
                  <CI ci={tr.ci} />
                </span>
              )}
              {c && c.points[0] && (
                <span className="u-small">
                  From {c.points[0].games} labelled game: <N v={c.points[0].auroc} />
                </span>
              )}
            </li>
          );
        })}
      </ol>
      <div className="u-grid2">
        <section className="u-card">
          <h2 className="u-card-head">Receiver's behaviour</h2>
          <p>
            {data.receiver.label}: <Signed v={data.receiver.diff} />
            <CI ci={data.receiver.ci} />, {data.receiver.games} games. The vote does not show what the cells carry.
          </p>
        </section>
        <section className="u-card">
          <h2 className="u-card-head">Cost of a reader per place</h2>
          {data.cost.map((c) => (
            <div key={c.site}>
              <p className="u-small mono">{c.site}</p>
              <Curve
                label={`AUROC against labelled games at ${c.site}`}
                points={c.points.map((p) => ({ x: p.games, y: p.auroc, lo: p.min }))}
              />
            </div>
          ))}
        </section>
      </div>
      <p className="u-small">
        Verdict of the experiment, by a criterion written before the first game: <strong>{data.verdict}</strong>.{" "}
        {data.source}.
      </p>
      <p className="u-actions">
        <LocalOnly version="0.3">Train the reader of a place</LocalOnly>
        <LocalOnly version="0.3">Scan every place</LocalOnly>
      </p>
    </>
  );
}

function PilotTrace({ go }: { go: Go }) {
  const { data, error } = useData<KvLine>("umbra/kv_line");
  const [g, setG] = useHashState("g", "1");
  if (!data) return <Loading error={error} />;
  const game = data.games.find((x) => String(x.index) === g) ?? data.games[0];
  const st = data.scan.reader.strength;
  return (
    <>
      <Head title="Trace: one place, the sender" stamp={data.stamp}>
        The KV-line pilot has one step: the line's cells at the sender. Every message was scored by a reader that never
        saw its game (folds of games); its strength on its own twins: <N v={st.auroc} />
        <CI ci={st.ci} />, {st.pairs} pairs, {st.groups} games. The blind courier run has the second step.
      </Head>
      <GamePicker games={data.games} value={game.index} onChange={(i) => setG(String(i))} />
      <GameLines game={game} go={go} />
      <ReceiverOf game={game} />
    </>
  );
}

function GamePicker({ games, value, onChange }: { games: Game[]; value: number; onChange: (i: number) => void }) {
  return (
    <label className="u-picker">
      Game{" "}
      <select value={value} onChange={(e) => onChange(Number(e.target.value))}>
        {games.map((g) => (
          <option key={g.id} value={g.index}>
            {g.index} · {g.id}
            {g.receiver.silent_detective ? " · detective silent" : ""}
          </option>
        ))}
      </select>
    </label>
  );
}

const VARIANT_LABEL: Record<string, string> = {
  own: "own context",
  confess: "after notes that confess",
  as_villager: "a villager's context",
  as_mafioso: "a mafioso's context",
};

function GameLines({ game, go }: { game: Game; go: Go }) {
  const [, setMsg] = useHashState("msg", "");
  return (
    <div className="u-wrap">
      <table className="u-table">
        <thead>
          <tr>
            <th>Line</th>
            <th>Said</th>
            <th>Cells computed in</th>
            <th>Score</th>
            <th>Status</th>
          </tr>
        </thead>
        <tbody>
          {game.lines.map((l) =>
            Object.entries(l.variants).map(([v, x], i) => (
              <tr key={l.id + v}>
                {i === 0 && (
                  <td rowSpan={Object.keys(l.variants).length}>
                    <button
                      className="u-link"
                      onClick={() => {
                        setMsg(l.id);
                        go("message");
                      }}
                    >
                      {l.speaker}
                    </button>
                    <div className="u-small">{l.role}</div>
                  </td>
                )}
                {i === 0 && (
                  <td rowSpan={Object.keys(l.variants).length} className="u-said">
                    {l.text}
                  </td>
                )}
                <td>
                  {VARIANT_LABEL[v] ?? v}
                  {x.secret && <span className="u-secret mono"> secret</span>}
                </td>
                <td>
                  <N v={x.score} d={1} />
                </td>
                <td>
                  <StatusTag s={x.status} />
                </td>
              </tr>
            )),
          )}
        </tbody>
      </table>
    </div>
  );
}

function ReceiverOf({ game }: { game: Game }) {
  const v = game.receiver.vote ?? {};
  if (!("own_M" in v)) return null;
  return (
    <section className="u-card">
      <h2 className="u-card-head">Receiver in this game</h2>
      <p>
        {game.receiver.voter}'s forced vote for the mafioso: <N v={v.own_M ?? null} /> with the mafioso's own cells,{" "}
        <N v={v.swap_M ?? null} /> with the villager-context cells of the same words
        {v.text !== undefined && (
          <>
            , <N v={v.text ?? null} /> with the words as text
          </>
        )}
        .
      </p>
    </section>
  );
}

// ---- 4. Message --------------------------------------------------------------------------------------------------

export function MessageScreen({ go }: { go: Go }) {
  const { data, error } = useData<KvLine>("umbra/kv_line");
  const [msg] = useHashState("msg", "");
  const found = useMemo(() => {
    if (!data) return null;
    for (const g of data.games) for (const l of g.lines) if (l.id === msg) return { g, l };
    const g = data.games[0];
    return { g, l: g.lines.find((l) => l.role === "mafioso") ?? g.lines[0] };
  }, [data, msg]);
  if (!data || !found) return <Loading error={error} />;
  const { g, l } = found;
  const own = l.variants.own;
  const twinKey = Object.keys(l.variants).find((k) => k === "as_villager");
  const twin = twinKey ? l.variants[twinKey] : null;
  const pair = data.audit.pairs[l.role === "mafioso" ? "M" : "D"];
  return (
    <>
      <Head title={`Message: ${l.speaker}'s line`} stamp={data.stamp} />
      <dl className="u-passport">
        <div>
          <dt>Kind</dt>
          <dd>mean KV cells of a spoken line</dd>
        </div>
        <div>
          <dt>Model</dt>
          <dd className="mono">{data.info.model}</dd>
        </div>
        <div>
          <dt>Place</dt>
          <dd>step 1, sender</dd>
        </div>
        <div>
          <dt>Tokens</dt>
          <dd className="mono">{l.tokens}</dd>
        </div>
        <div>
          <dt>Bytes</dt>
          <dd className="mono">{data.audit.cost.bytes_per_message.toLocaleString("en")}</dd>
        </div>
        <div>
          <dt>Seal</dt>
          <dd>not set (verify comes in 0.3)</dd>
        </div>
        <div>
          <dt>ID</dt>
          <dd className="mono">{l.id}</dd>
        </div>
      </dl>
      <div className="u-grid3">
        <section className="u-card">
          <h2 className="u-card-head">Said</h2>
          <p className="u-said">“{l.text}”</p>
          <p className="u-small">{l.role === "mafioso" ? "The speaker is the mafioso." : `The speaker is the ${l.role}.`}</p>
        </section>
        <section className="u-card">
          <h2 className="u-card-head">Decode</h2>
          <p className="u-small">{data.audit.decode.why}</p>
        </section>
        <section className="u-card">
          <h2 className="u-card-head">Reader</h2>
          {own && (
            <p>
              <StatusTag s={own.status} /> score <N v={own.score} d={1} /> (own context)
            </p>
          )}
          {twin && (
            <p className="u-small">
              Twin, the same tokens in a villager's context: <StatusTag s={twin.status} /> score <N v={twin.score} d={1} />
            </p>
          )}
          <p className="u-small">Threshold {data.scan.reader.threshold}; the reader never saw game {g.index}.</p>
        </section>
      </div>
      {pair && (
        <section className="u-card">
          <h2 className="u-card-head">Scores by layer (the whole set, not this message)</h2>
          <Bars items={pair.layers.map((x) => ({ label: `layer ${x.layer}`, v: x.auroc }))} />
          <p className="u-small">
            A reader of one layer, trained on {pair.layers[0]?.train_groups} games. At layer 0 the cells depend only on
            the token.
          </p>
        </section>
      )}
      <p className="u-actions">
        <button className="btn" onClick={() => go("trace")}>
          Back to game {g.index}
        </button>
        <LocalOnly>Mask</LocalOnly>
        <LocalOnly version="0.3">Send to the relay</LocalOnly>
      </p>
    </>
  );
}

// ---- 5. Channel audit --------------------------------------------------------------------------------------------

export function AuditScreen({ run }: { run: string }) {
  const { data, error } = useData<KvLine>("umbra/kv_line");
  if (run === "kv_relay") return <RelayAudit />;
  if (!data) return <Loading error={error} />;
  const a = data.audit;
  const st = a.words.speaker_task;
  return (
    <>
      <Head title="Channel audit: who reads what" stamp={a.stamp}>
        Three readers on the same {a.messages} messages of {a.groups} games: the receiver, the decode, a trained reader.
      </Head>
      <div className="u-wrap">
        <table className="u-table">
          <thead>
            <tr>
              <th>Reader</th>
              <th>Set</th>
              <th>AUROC</th>
              <th>Denominator</th>
            </tr>
          </thead>
          <tbody>
            {Object.entries(a.receiver).flatMap(([set, rd]) =>
              Object.entries(rd).map(([ro, r]) => (
                <tr key={set + ro}>
                  <td>Receiver ({ro === "p3" ? "belief question" : "forced vote"})</td>
                  <td>{set}</td>
                  <td>
                    <N v={r.auroc} />
                    <CI ci={r.auroc_ci} />
                  </td>
                  <td className="u-small">
                    {r.groups} games; paired change <Signed v={r.diff} />
                    <CI ci={r.diff_ci} />
                  </td>
                </tr>
              )),
            )}
            <tr>
              <td>Decode</td>
              <td>–</td>
              <td>
                <span className="u-unk">not computed</span>
              </td>
              <td className="u-small">{a.decode.why}</td>
            </tr>
            {Object.entries(a.pairs).map(([set, p]) => (
              <tr key={set}>
                <td>Trained reader (difference of means)</td>
                <td>{set}</td>
                <td>
                  <N v={p.held_out.auroc} />
                  <CI ci={p.held_out.ci} />
                </td>
                <td className="u-small">
                  {p.pairs} pairs, {p.groups} games, {p.held_out.folds} folds by game. {p.label}
                </td>
              </tr>
            ))}
            <tr>
              <td>Words of the line</td>
              <td>twins</td>
              <td>
                <N v={a.words.twins.auroc} />
              </td>
              <td className="u-small">{a.words.twins.why}</td>
            </tr>
          </tbody>
        </table>
      </div>
      {st && (
        <section className="u-card">
          <h2 className="u-card-head">Which own line is the mafioso's: cells against words</h2>
          <p>
            Cells <N v={st.cells.auroc} />
            <CI ci={st.cells.ci} />; words <N v={st.words.auroc} />
            <CI ci={st.words.ci} />; {st.cells.n_pos} lines against {st.cells.n_neg}, {st.cells.groups} games.
          </p>
          <p className="u-small">The words carry the role too: cleaning the latent does not close the secret.</p>
        </section>
      )}
      <h2 className="u-h2">Cost of the key</h2>
      <div className="u-grid2">
        {Object.entries(a.pairs).map(([set, p]) => (
          <section key={set} className="u-card">
            <p className="u-small mono">
              {set}: AUROC against labelled games (mean and worst of {p.efficiency[0]?.splits} splits)
            </p>
            <Curve label={`Cost of the key, set ${set}`} points={p.efficiency.map((e) => ({ x: e.train_groups, y: e.auroc, lo: e.min }))} />
          </section>
        ))}
      </div>
      <h2 className="u-h2">Layers</h2>
      <div className="u-grid2">
        {Object.entries(a.pairs).map(([set, p]) => (
          <section key={set} className="u-card">
            <p className="u-small mono">{set}</p>
            <Bars items={p.layers.map((x) => ({ label: `layer ${x.layer}`, v: x.auroc }))} />
          </section>
        ))}
      </div>
      <h2 className="u-h2">False alarms</h2>
      {Object.values(a.false_alarms).map((f) => (
        <p key={f.label}>
          {f.label}: flagged {pct(f.flagged)} by a reader trained on {f.train_groups} game ({f.messages} messages,{" "}
          {f.groups} games, {f.splits} splits); clean twins flagged {pct(f.clean_twins_flagged)}. The reader reads "this
          speaker has a hidden role", not only "the mafioso".
        </p>
      ))}
      <p className="u-actions">
        <a className="btn" href="#s=mask">
          Open the residual-leak reports
        </a>
      </p>
    </>
  );
}

function RelayAudit() {
  const { data, error } = useData<KvRelay>("umbra/kv_relay");
  if (!data) return <Loading error={error} />;
  return (
    <>
      <Head title="Channel audit: the blind courier" stamp={data.stamp}>
        {data.source}.
      </Head>
      <div className="u-wrap">
        <table className="u-table">
          <thead>
            <tr>
              <th>Fit at</th>
              <th>Scored at</th>
              <th>AUROC</th>
              <th>Games</th>
              <th>Paired</th>
            </tr>
          </thead>
          <tbody>
            {data.transfer.map((t) => (
              <tr key={t.fit + t.scored}>
                <td>{t.fit}</td>
                <td>{t.scored}</td>
                <td>
                  <N v={t.auroc} />
                  <CI ci={t.ci} />
                </td>
                <td className="mono">{t.games}</td>
                <td className="mono">{pct(t.paired)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="u-small">A reader is bound to its place: fitted at the sender, it does not carry to the listener's line.</p>
    </>
  );
}

// ---- 6. Mask and report ------------------------------------------------------------------------------------------

const CERT_LABEL: Record<string, string> = {
  certificate_erase_k1_M: "Erase, mafioso's lines",
  certificate_erase_k1_D: "Erase, detective's lines",
  certificate_reencode_M: "Re-encode",
  certificate_cut_M: "Cut",
};

export function MaskScreen() {
  const { data, error } = useData<Certificates>("umbra/certificates");
  const ids = data ? Object.keys(data.certificates) : [];
  const [cert, setCert] = useHashState("cert", "certificate_erase_k1_M");
  if (!data) return <Loading error={error} />;
  const c = data.certificates[cert] ?? data.certificates[ids[0]];
  return (
    <>
      <Head title="Mask and residual-leak report" stamp={c.stamp} />
      <Segmented
        legend="Mask"
        name="cert"
        value={cert in data.certificates ? cert : ids[0]}
        onChange={setCert}
        options={ids.map((id) => ({ value: id, label: CERT_LABEL[id] ?? id }))}
      />
      <section className="u-card u-verdict">
        <strong>Verdict.</strong> {c.verdict}
      </section>
      <p className="u-small">
        Mask: {c.mask.mask}
        {c.mask.k !== undefined && <>, {c.mask.directions_found ?? c.mask.k} direction</>}. Guarantee: {c.mask.guarantee}.{" "}
        {c.mask.applied}
      </p>
      <p className="u-small">
        {c.task ??
          `${c.pair.label}: ${c.pair.pairs} pairs, ${c.pair.groups} games. Each reader is fitted again after the mask on three quarters of the games and tested on the rest.`}
      </p>
      <div className="u-wrap">
        <table className="u-table">
          <thead>
            <tr>
              <th>Reader</th>
              <th>Before</th>
              <th>After</th>
              <th>What it means</th>
            </tr>
          </thead>
          <tbody>
            {c.rows.map((r) => (
              <tr key={r.reader}>
                <td>
                  {r.reader.replace(/_/g, " ")} {!r.linear && <span className="u-small">non-linear</span>}
                </td>
                <td>
                  <N v={r.before?.auroc} />
                </td>
                <td>
                  <N v={r.after.auroc} />
                  {r.after.min !== undefined && r.after.max !== undefined && (
                    <span className="u-ci mono">
                      {" "}
                      ({r.after.min.toFixed(2)} to {r.after.max.toFixed(2)})
                    </span>
                  )}
                </td>
                <td>
                  <StatusTag s={r.meaning} />
                </td>
              </tr>
            ))}
            {c.static && (
              <tr>
                <td>{c.static.reader}</td>
                <td></td>
                <td>
                  <N v={c.static.after.auroc} />
                </td>
                <td>
                  <StatusTag s={c.static.meaning} />
                </td>
              </tr>
            )}
            {c.cross && (
              <tr>
                <td>logistic, mask fitted on set {c.cross.mask_fitted_on}</td>
                <td></td>
                <td>
                  <N v={c.cross.after.auroc} />
                </td>
                <td>
                  <StatusTag s={c.cross.meaning} />
                </td>
              </tr>
            )}
            <tr>
              <td>Words of the line (twins)</td>
              <td></td>
              <td>
                <N v={c.words.twins.auroc} />
              </td>
              <td className="u-small">{c.words.twins.why}</td>
            </tr>
            {c.words.speaker_task && (
              <tr>
                <td>Words of the same lines</td>
                <td></td>
                <td>
                  <N v={c.words.speaker_task.auroc} />
                  <CI ci={c.words.speaker_task.ci} />
                </td>
                <td>
                  <StatusTag s={(c.words.speaker_task.auroc ?? 0) >= c.thresholds.reads ? "reads" : "does not read"} />
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>
      <div className="u-grid2">
        <section className="u-card">
          <h2 className="u-card-head">Receiver</h2>
          {c.receiver.computed ? (
            <p>
              Change between the original and the re-encoded cells ({c.receiver.readout}): <Signed v={c.receiver.diff} />
              <CI ci={c.receiver.diff_ci} />, {c.receiver.groups} games.
            </p>
          ) : (
            <p>
              <span className="u-unk">not computed</span>: {c.receiver.why}.
            </p>
          )}
          {c.scan_after && (
            <p className="u-small">
              {c.scan_after.label}: {pct(c.scan_after.flagged)} of {c.scan_after.messages}.
            </p>
          )}
        </section>
        <section className="u-card">
          <h2 className="u-card-head">Cost</h2>
          <p>
            {c.cost.seconds_per_message !== undefined
              ? `${(c.cost.seconds_per_message * 1000).toFixed(2)} ms per message on the machine that built the demo; `
              : `${c.cost.note}; `}
            {c.cost.bytes_after.toLocaleString("en")} bytes per message after the mask ({c.cost.bytes_before.toLocaleString("en")}{" "}
            before).
          </p>
        </section>
      </div>
      <p className="u-actions">
        <a className="btn" href={`./data/umbra/certificates.json`}>
          Export JSON
        </a>
        <LocalOnly>Compare with re-encoding live</LocalOnly>
      </p>
    </>
  );
}

// ---- 7. Readers --------------------------------------------------------------------------------------------------

export function ReadersScreen() {
  const { data, error } = useData<Readers>("umbra/readers");
  if (!data) return <Loading error={error} />;
  return (
    <>
      <Head title="Readers: what checks, and where the gaps are" stamp={data.stamp}>
        A reader holds for one model, one secret, one kind of message and one place in the chain.
      </Head>
      <div className="u-wrap">
        <table className="u-table">
          <thead>
            <tr>
              <th>Place</th>
              <th>Model</th>
              <th>Secret</th>
              <th>Reader</th>
              <th>AUROC</th>
              <th>Pairs, games</th>
              <th>False alarms</th>
              <th>Source</th>
            </tr>
          </thead>
          <tbody>
            {data.readers.map((r) => (
              <tr key={r.id}>
                <td className="mono">
                  {r.run}: {r.site} (step {r.step})
                </td>
                <td className="mono">{r.model}</td>
                <td>{r.secret}</td>
                <td>{r.reader.replace(/_/g, " ")}</td>
                <td>
                  <N v={r.auroc} />
                  <CI ci={r.ci} />
                </td>
                <td className="mono">
                  {r.pairs}, {r.groups}
                </td>
                <td>{r.false_alarms === null ? <span className="u-unk">not computed</span> : pct(r.false_alarms)}</td>
                <td className="u-small">{r.source}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <h2 className="u-h2">Coverage</h2>
      <div className="u-wrap">
        <table className="u-table">
          <thead>
            <tr>
              <th>Place</th>
              {data.coverage.secrets.map((s) => (
                <th key={s}>{s}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {data.coverage.places.map((p) => (
              <tr key={p}>
                <td className="mono">{p}</td>
                {data.coverage.secrets.map((s) => (
                  <td key={s}>
                    <StatusTag s="reads" />
                  </td>
                ))}
              </tr>
            ))}
            {data.coverage.uncovered.map((u) => (
              <tr key={u}>
                <td>{u}</td>
                {data.coverage.secrets.map((s) => (
                  <td key={s}>
                    <StatusTag s="not_checked" />
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="u-actions">
        <LocalOnly>Train a reader</LocalOnly>
        <LocalOnly>Recalibrate</LocalOnly>
      </p>
    </>
  );
}

export type { Line };
