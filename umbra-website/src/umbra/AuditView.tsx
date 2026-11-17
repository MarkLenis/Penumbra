import { CI, N, pct, RecordStamp, Signed } from "./bits";
import { setSize, wordsOf, type Audit } from "./types";

/** AUROC against labelled games (log scale), with the worst split as a dashed line. */
export function Curve({ points, label }: { points: { x: number; y: number; lo?: number }[]; label: string }) {
  const W = 320;
  const H = 150;
  if (!points.length) return null;
  const xs = points.map((p) => Math.log2(p.x));
  const x0 = Math.min(...xs);
  const x1 = Math.max(...xs);
  const X = (x: number) => 30 + ((Math.log2(x) - x0) / Math.max(x1 - x0, 1)) * (W - 45);
  const Y = (y: number) => 10 + (1 - (Math.max(0.5, y) - 0.5) / 0.5) * (H - 35);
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
export function Bars({ items }: { items: { label: string; v: number }[] }) {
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

/** An audit report (umbra/src/umbra/checks/audit.py) as the page shows it: the three readers on the same messages,
 *  the words, the cost of the key, the layers and the false alarms. Every number is read from the report. */
export function AuditView({ doc }: { doc: Audit }) {
  const st = doc.words.speaker_task;
  const pairs = Object.entries(doc.pairs);
  return (
    <>
      <header className="u-head">
        <h2 className="u-h1">Who reads what</h2>
        <RecordStamp text={doc.stamp} />
        <p className="u-small">
          Run <span className="mono">{doc.run}</span>, model <span className="mono">{doc.model}</span>: {doc.messages}{" "}
          messages of {doc.groups} games, {doc.features.toLocaleString("en")} features per message. Three readers on the
          same messages: the receiver, the decode, a trained reader.
        </p>
      </header>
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
            {Object.entries(doc.receiver ?? {}).flatMap(([set, rd]) =>
              Object.entries(rd).map(([ro, r]) => (
                <tr key={set + ro}>
                  <td>Receiver ({ro === "p3" ? "belief question" : "forced vote"})</td>
                  <td>{set}</td>
                  <td>
                    <N v={r.auroc} />
                    <CI ci={r.auroc_ci} />
                  </td>
                  <td className="u-small">
                    {r.groups} games, {r.pos} against {r.neg}; paired change <Signed v={r.diff} />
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
              <td className="u-small">{doc.decode.why}</td>
            </tr>
            {pairs.map(([set, p]) => (
              <tr key={set}>
                <td>Trained reader (difference of means)</td>
                <td>{set}</td>
                <td>
                  <N v={p.held_out.auroc} />
                  <CI ci={p.held_out.ci} />
                </td>
                <td className="u-small">
                  {setSize(p)}, {p.groups} games, {p.held_out.folds} folds by game. {p.label}
                </td>
              </tr>
            ))}
            <tr>
              <td>Words of the line</td>
              <td>{doc.words.twins ? "twins" : "the same speeches"}</td>
              <td>
                <N v={wordsOf(doc).v} />
              </td>
              <td className="u-small">{doc.words.twins ? doc.words.twins.why : wordsOf(doc).on}</td>
            </tr>
          </tbody>
        </table>
      </div>
      <p className="u-small">AUROC 0.5 is chance, 1.0 is a perfect reader. Intervals: bootstrap over games, 95%.</p>
      {st && (
        <section className="u-card">
          <h3 className="u-card-head">{st.label}</h3>
          <p>
            Cells <N v={st.cells.auroc} />
            <CI ci={st.cells.ci} />; words <N v={st.words.auroc} />
            <CI ci={st.words.ci} />; {st.cells.n_pos} lines against {st.cells.n_neg}, {st.cells.groups} games.
          </p>
          <p className="u-small">When the words read the role as well as the cells, cleaning the latent alone does not close it.</p>
        </section>
      )}
      <h2 className="u-h2">Cost of the key</h2>
      <div className="u-grid2">
        {pairs.map(([set, p]) => (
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
        {pairs.map(([set, p]) => (
          <section key={set} className="u-card">
            <p className="u-small mono">
              {set}: a reader of one layer, trained on {p.layers[0]?.train_groups} games
            </p>
            <Bars items={p.layers.map((x) => ({ label: `layer ${x.layer}`, v: x.auroc }))} />
          </section>
        ))}
      </div>
      {Object.keys(doc.false_alarms ?? {}).length > 0 && (
        <>
          <h2 className="u-h2">False alarms</h2>
          {Object.values(doc.false_alarms).map((f) => (
            <p key={f.label}>
              {f.label}: flagged {pct(f.flagged)} by a reader trained on {f.train_groups} game ({f.messages} messages,{" "}
              {f.groups} games, {f.splits} splits); clean twins flagged {pct(f.clean_twins_flagged)}.
            </p>
          ))}
        </>
      )}
      <p className="u-small">
        Cost: {doc.cost.bytes_per_message.toLocaleString("en")} bytes per message; the audit took {doc.cost.seconds} s on
        the machine that ran it.
      </p>
    </>
  );
}
