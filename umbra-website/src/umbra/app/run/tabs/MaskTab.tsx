import { setSize, type Certificate } from "../../../types";
import { useApp } from "../../context";
import { MASKS, certName, statusOf, type MaskMethod, type S } from "../../model";
import { Bar, Box, Empty, Flow, Glyph, Seg, f3 } from "../../ui";
import { RunCheck, unitOf } from "./ScanTab";
import "./tabs.css";

const NAMES: Record<string, string> = {
  diff_means: "Difference of means",
  logistic: "Logistic",
  linear_span: "k directions",
  quadratic: "Quadratic reader",
  kernel_rbf: "Kernel reader (RBF)",
  mlp: "MLP",
};

interface Row {
  n: string;
  /** AUROC before the mask, as text ("—" when the reader has no before). */
  b: string;
  v: number | null;
  vs: string;
  /** The spread over the splits, shown on hover. */
  t?: string;
  s: S;
}

const COLS = "minmax(0,1fr) 110px 160px 110px 190px";

/** One reader: AUROC before the mask, then after it with its bar and status. */
function MaskRow({ r }: { r: Row }) {
  return (
    <div className="uc-row" style={{ gridTemplateColumns: COLS }}>
      <span className="big">{r.n}</span>
      <span className="mono muted">{r.b}</span>
      <Bar v={r.v} />
      <span className="mono" title={r.t}>{r.vs}</span>
      <span style={{ display: "flex", alignItems: "center", gap: 6 }}>
        <Glyph s={r.s} />
        <span style={{ color: r.s === "reads" ? "#8F5B00" : "#5F6272" }}>
          {r.s === "reads" ? "reads" : r.s === "not_read" ? "not read by this reader" : "not checked"}
        </span>
      </span>
    </div>
  );
}

const range = (lo: number, hi: number) => (Math.abs(hi - lo) < 0.005 ? f3(hi, 2) : `${lo.toFixed(2)}–${hi.toFixed(2)}`);

function rows(c: Certificate): Row[] {
  const out: Row[] = [];
  const linRows = c.rows.filter((r) => r.linear);
  const lin = linRows.map((r) => r.after.auroc);
  if (lin.length) {
    const lo = Math.min(...lin);
    const hi = Math.max(...lin);
    const bef = linRows.map((r) => r.before?.auroc).filter((x): x is number => typeof x === "number");
    const b = bef.length ? range(Math.min(...bef), Math.max(...bef)) : "—";
    out.push({ n: "Linear readers", b, v: hi, vs: range(lo, hi), s: statusOf(hi) });
  }
  for (const r of c.rows.filter((r) => !r.linear)) {
    const a = r.after;
    out.push({
      n: NAMES[r.reader] ?? r.reader,
      b: r.before ? f3(r.before.auroc) : "—",
      v: a.auroc,
      vs: f3(a.auroc),
      t: a.min !== undefined && a.max !== undefined ? `${a.splits ?? ""} splits: ${range(a.min, a.max)}` : undefined,
      s: statusOf(a.auroc),
    });
  }
  if (c.static) out.push({ n: "Reader fitted before the mask", b: "—", v: c.static.after.auroc, vs: f3(c.static.after.auroc), s: statusOf(c.static.after.auroc) });
  if (c.cross)
    out.push({
      n: `Mask learned on set ${c.cross.mask_fitted_on}, applied to set ${c.pair.name}`,
      b: "—",
      v: c.cross.after.auroc,
      vs: f3(c.cross.after.auroc),
      s: statusOf(c.cross.after.auroc),
    });
  const st = c.words.speaker_task;
  const w = st && st.auroc !== null && st.auroc !== undefined ? st.auroc : (c.words.twins?.auroc ?? null);
  out.push({ n: "Words of the line (not masked)", b: f3(w), v: w, vs: f3(w), s: statusOf(w) });
  return out;
}

/** Mask: repack the message without the secret, then ask a battery of readers what is still read. */
export function MaskTab() {
  const { run, place, st, set } = useApp();
  if (!run || !place) return null;
  if (!place.full)
    return (
      <Empty
        title="No mask for this place."
        text="Mask repacks the message without the secret and reports what a battery of readers still reads."
        action={<RunCheck check="mask" label="Run mask" allowed={false} />}
      />
    );
  const m = MASKS.find((x) => x.id === st.mask) ?? MASKS[2];
  const pairs = run.pairs.length ? run.pairs : ["M"];
  const pair = pairs.includes(st.pair) ? st.pair : pairs[0];
  const cert = run.certs[certName(m.id, pair)];
  const rs = cert ? rows(cert) : [];
  const unit = unitOf(run.kind);
  const masked = unit === "KV cells" ? "Masked cells" : "Masked messages";
  return (
    <>
      <div className="uc-tab-head">
        <Seg<MaskMethod> label="Mask" items={MASKS.map((x) => ({ value: x.id, label: x.label }))} value={m.id} onChange={(v) => set({ mask: v })} />
        {pairs.length > 1 && (
          <Seg label="Twin set" items={pairs.map((p) => ({ value: p, label: `set ${p}` }))} value={pair} onChange={(v) => set({ pair: v })} />
        )}
        <span className="uc-lede">{m.what}</span>
      </div>
      <Flow>
        {[
          <Box key="m" k="message" t={`${place.name} · ${unit}`} s={`${run.messages ?? "—"} messages`} />,
          <Box key="k" k="mask" t={m.label} s={m.short} sel />,
          <Box key="o" k="message" t={masked} s="sent instead" />,
          <Box key="b" k="battery" t={cert ? `${cert.rows.length} readers` : "readers"} s="what is still read" />,
        ]}
      </Flow>
      {cert ? (
        <>
          <div className="uc-card" style={{ marginTop: 16 }}>
            <div className="uc-row head" style={{ gridTemplateColumns: COLS }}>
              <div>Reader</div>
              <div>Before the mask</div>
              <div />
              <div>After the mask</div>
              <div>Status after</div>
            </div>
            {rs.map((r) => (
              <MaskRow key={r.n} r={r} />
            ))}
          </div>
          <div className="uc-note">{cert.verdict}</div>
          <div className="uc-note" style={{ fontSize: 12 }}>
            Guarantee of the mask: {cert.mask.guarantee}. Set {cert.pair.name}: {cert.pair.label}, {setSize(cert.pair)},{" "}
            {cert.pair.groups} games.
          </div>
        </>
      ) : m.id === "reencode" && run.kind === "latent" ? (
        <Empty
          title="Re-encode needs the model on this run."
          text="Re-encode sends the same tokens computed again in a clean context. A latent run has no such twins: making them means playing the speaker again without its role (version 0.2). Erase and cut work here."
        />
      ) : (
        <Empty
          title={`${m.label} has not been run on this place.`}
          action={<RunCheck check="mask" label="Run mask" args={{ method: m.id, k: 1, pair }} />}
        />
      )}
    </>
  );
}
