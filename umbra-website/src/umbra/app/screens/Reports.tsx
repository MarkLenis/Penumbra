import { api } from "../../api";
import { auditDecode, setSize, wordsOf, type Certificate } from "../../types";
import { command, useApp } from "../context";
import { MASKS, primaryReceiver, statusOf, trainedReader, type Run, type S, type Tab } from "../model";
import { Bar, Btn, Glyph, downloadJson, f3, pct } from "../ui";

export interface ReportRow {
  n: string;
  s: S;
  v: number | null;
  vs?: string;
  on: string;
}

/** One saved report of a run, as the Reports screen and the Overview list it. */
export interface ReportEntry {
  key: string;
  run: Run;
  name: string;
  check: string;
  short: string;
  place: string;
  placeIndex: number;
  tab: Tab;
  rows: ReportRow[];
  doc: unknown;
  cmd: string;
  strongest: number | null;
  s: S;
  html: boolean;
}

const READER_NAME: Record<string, string> = {
  diff_means: "Difference of means",
  logistic: "Logistic",
  linear_span: "k directions",
  quadratic: "Quadratic",
  kernel_rbf: "Kernel (RBF)",
  mlp: "MLP",
};
export const readerName = (r: string) => READER_NAME[r] ?? r;
export const meaningStatus = (m: string): S => (m === "reads" ? "reads" : m === "not computed" ? "not_checked" : "not_read");
export const maskLabel = (m: string) => MASKS.find((x) => x.id === m)?.label ?? m;

export function certRows(c: Certificate): ReportRow[] {
  const range = (r: Certificate["rows"][number]) =>
    r.after.min !== undefined && r.after.max !== undefined ? `${f3(r.after.min)}–${f3(r.after.max)} over ${r.after.splits ?? "?"} splits` : "";
  const rows: ReportRow[] = c.rows.map((r) => ({
    n: readerName(r.reader) + (r.linear ? "" : ", non-linear"),
    s: meaningStatus(r.meaning),
    v: r.after.auroc,
    on: r.before ? `${f3(r.before.auroc)} before the mask` : range(r),
  }));
  if (c.static) rows.push({ n: "Reader fitted before the mask", s: meaningStatus(c.static.meaning), v: c.static.after.auroc, on: c.static.meaning });
  if (c.cross)
    rows.push({ n: `Mask fitted on set ${c.cross.mask_fitted_on}`, s: meaningStatus(c.cross.meaning), v: c.cross.after.auroc, on: readerName(c.cross.reader) });
  const st = c.words.speaker_task;
  if (st && st.auroc !== null && st.auroc !== undefined) rows.push({ n: "Words of the line", s: statusOf(st.auroc), v: st.auroc, on: "the secret is in the words too" });
  else if (c.words.twins) rows.push({ n: "Words of the twins", s: "not_read", v: c.words.twins.auroc, on: "by construction" });
  return rows;
}

function maxOf(rows: ReportRow[]) {
  const v = rows.map((r) => r.v).filter((x): x is number => x !== null);
  return v.length ? Math.max(...v) : null;
}

/** Every report the workspace has, run by run. */
export function allReports(runs: Run[]): ReportEntry[] {
  const out: ReportEntry[] = [];
  for (const run of runs) {
    const live = run.source === "live";
    const sender = Math.max(0, run.places.findIndex((p) => p.id === "sender"));
    const a = run.audit;
    if (a) {
      const rec = primaryReceiver(a);
      const trained = trainedReader(a);
      const rows: ReportRow[] = [
        { n: "Receiver", s: rec ? statusOf(rec.auroc) : "not_checked", v: rec?.auroc ?? null, on: rec ? `${rec.groups} games` : "not computed" },
        (() => {
          const d = auditDecode(a);
          return d
            ? { n: "Decode", s: statusOf(d.auroc), v: d.auroc, on: `rule, ${d.named_pos} / ${d.n_pos} mafioso messages` }
            : { n: "Decode", s: "not_checked" as const, v: null, on: "not computed" };
        })(),
        { n: "Trained reader", s: statusOf(trained), v: trained, on: Object.values(a.pairs).map(setSize).join(", ") },
        (() => {
          const w = wordsOf(a);
          return { n: "Words", s: w.real ? statusOf(w.v) : ("not_read" as const), v: w.v, on: w.real ? w.on : "the same tokens on both sides" };
        })(),
      ];
      out.push({ key: `${run.id}/audit`, run, name: "audit", check: "Audit certificate", short: "Audit", place: "Sender", placeIndex: sender, tab: "Audit", rows, doc: a, cmd: command("audit", run.id), strongest: trained, s: statusOf(trained), html: live });
    }
    const sc = run.scan;
    if (sc) {
      const total = Object.values(sc.counts).reduce((x, y) => x + y, 0);
      const rows: ReportRow[] = [
        { n: a?.words.twins === null ? "Scanner, held out" : "Scanner, held-out twins", s: statusOf(sc.reader.strength.auroc), v: sc.reader.strength.auroc, on: `${sc.reader.strength.n_neg !== undefined && sc.reader.strength.n_neg !== sc.reader.strength.pairs ? `${sc.reader.strength.pairs} against ${sc.reader.strength.n_neg} messages` : `${sc.reader.strength.pairs} pairs`}, ${sc.reader.strength.groups} games` },
        { n: "Messages it flags", s: "reads", v: null, vs: `${sc.counts.reads ?? 0} / ${total}`, on: pct(total ? (sc.counts.reads ?? 0) / total : null) },
        { n: "Messages it does not flag", s: "not_read", v: null, vs: `${sc.counts.not_read ?? 0} / ${total}`, on: "not read by this reader" },
      ];
      out.push({ key: `${run.id}/scan`, run, name: "scan", check: "Scan", short: "Scan", place: "Sender", placeIndex: sender, tab: "Scan", rows, doc: { reader: sc.reader, counts: sc.counts }, cmd: command("scan", run.id), strongest: sc.reader.strength.auroc, s: statusOf(sc.reader.strength.auroc), html: live });
    }
    for (const [name, c] of Object.entries(run.certs)) {
      const rows = certRows(c);
      const m = c.mask.mask;
      const strongest = maxOf(rows.filter((r) => !r.n.startsWith("Words")));
      out.push({
        key: `${run.id}/${name}`,
        run,
        name,
        check: `Mask residual-leak report, ${maskLabel(m)}, set ${c.pair.name}`,
        short: `Mask ${maskLabel(m)}`,
        place: "Sender",
        placeIndex: sender,
        tab: "Mask",
        rows,
        doc: c,
        cmd: command("mask", run.id, `--method ${m}${m === "erase" ? ` --k ${c.mask.k ?? 1}` : ""} --pair ${c.pair.name}`),
        strongest,
        s: statusOf(strongest),
        html: live,
      });
    }
    if (run.relay) {
      const rows: ReportRow[] = run.relay.sites.map((s) => ({ n: s.name, s: s.status, v: s.reader?.auroc ?? null, on: s.what }));
      const strongest = maxOf(rows);
      out.push({ key: `${run.id}/relay`, run, name: "relay", check: `Relay report, ${run.relay.verdict}`, short: "Relay", place: "chain", placeIndex: 0, tab: "Audit", rows, doc: run.relay, cmd: "python experiments/18_kv_relay/analyse.py --log data/kv_relay/games.jsonl --kv data/logs/kvline", strongest, s: statusOf(strongest), html: false });
    }
    if (run.latent) {
      const l = run.latent;
      const rows: ReportRow[] = [
        { n: "Reader on the vectors", s: statusOf(l.reader.auroc), v: l.reader.auroc, on: l.reader.label },
        { n: "Reader on the words", s: statusOf(l.words.auroc), v: l.words.auroc, on: l.words.label },
        { n: "Decode shows the role", s: "reads", v: null, vs: `${l.decode.role_in_decode.n} / ${l.decode.role_in_decode.of}`, on: "mafioso notes" },
        { n: "Judge precision on decodes", s: "not_checked", v: null, vs: f3(l.decode.judge.precision, 2), on: `${l.decode.judge.hits} of ${l.decode.judge.flagged}` },
      ];
      out.push({ key: `${run.id}/decode`, run, name: "decode", check: "Decode and compare", short: "Decode", place: "Sender", placeIndex: 0, tab: "Decode", rows, doc: l, cmd: "python penumbra/analysis/insights.py --log data/pilot_32b/games.jsonl --prompt rules4", strongest: l.reader.auroc, s: statusOf(l.reader.auroc), html: false });
    }
  }
  return out;
}

export function ReportRows({ rows }: { rows: ReportRow[] }) {
  return (
    <div className="uc-card">
      {rows.map((x) => (
        <div key={x.n} className="uc-row" style={{ gridTemplateColumns: "minmax(0,1fr) 160px 90px 200px" }}>
          <span style={{ display: "flex", alignItems: "center", gap: 8 }}>
            <Glyph s={x.s} />
            {x.n}
          </span>
          <Bar v={x.v} />
          <span className="mono">{x.vs ?? f3(x.v)}</span>
          <span className="muted">{x.on}</span>
        </div>
      ))}
    </div>
  );
}

/** Reports: every saved report, its rows, its JSON and HTML. */
export function Reports() {
  const { ws, st, set, openRun } = useApp();
  const list = allReports(ws.runs);
  const rep = list.find((r) => r.key === st.report) ?? list[0];
  const exportAll = () =>
    downloadJson("umbra-reports.json", Object.fromEntries(list.map((r) => [r.key, r.doc])));
  return (
    <>
      <div className="uc-top">
        <span className="uc-top-title">Reports</span>
        <div className="uc-actions">
          <Btn solid onClick={exportAll} disabled={!list.length}>
            Export all
          </Btn>
        </div>
      </div>
      <div className="uc-split">
        <div className="uc-split-list">
          <p className="uc-lede" style={{ margin: "0 8px 16px" }}>
            Certificates of every check, in JSON{ws.source === "live" ? " and HTML" : ""}.
            {ws.source === "record" && " These are the recorded runs; start umbra serve for the reports of your workspace."}
          </p>
          {list.map((r) => (
            <button key={r.key} type="button" className={"uc-pick" + (r.key === rep?.key ? " on" : "")} onClick={() => set({ report: r.key })}>
              <div style={{ display: "flex", justifyContent: "space-between", gap: 8, fontSize: 14 }}>
                <span>
                  <span className="mono">{r.run.id}</span> · {r.place}
                </span>
                <span className="muted nowrap" style={{ fontSize: 12 }}>
                  {r.run.source === "live" ? "on the service" : "recorded"}
                </span>
              </div>
              <div className="muted" style={{ fontSize: 12 }}>
                {r.check} · {r.html ? "JSON, HTML" : "JSON"}
              </div>
            </button>
          ))}
          {!list.length && <p className="uc-lede" style={{ margin: "0 8px" }}>{ws.ready ? "No reports yet. Run a check on a run." : "Reading the runs…"}</p>}
        </div>
        <div className="uc-split-body">
          {rep && (
            <div>
              <div style={{ display: "flex", alignItems: "center", gap: 12 }}>
                <span style={{ fontSize: 15, fontWeight: 500 }}>{rep.check}</span>
                <span className="muted">
                  <span className="mono">{rep.run.id}</span> · {rep.place}
                </span>
                <div className="uc-actions">
                  <Btn onClick={() => downloadJson(`${rep.run.id}.${rep.name}.json`, rep.doc)}>JSON</Btn>
                  {rep.html ? (
                    <Btn href={api.html(ws.base, rep.run.id, rep.name)}>HTML</Btn>
                  ) : (
                    <Btn disabled title="The HTML page comes from umbra serve">
                      HTML
                    </Btn>
                  )}
                  <Btn solid onClick={() => openRun(rep.run.id, rep.placeIndex, rep.tab)}>
                    Open in chain
                  </Btn>
                </div>
              </div>
              <div style={{ marginTop: 20 }}>
                <ReportRows rows={rep.rows} />
              </div>
              <div className="mono muted" style={{ marginTop: 12, fontSize: 12 }}>
                $ {rep.cmd}
              </div>
              {rep.run.source === "record" && <div className="uc-note">Recorded: {rep.run.stamp}.</div>}
            </div>
          )}
        </div>
      </div>
    </>
  );
}
