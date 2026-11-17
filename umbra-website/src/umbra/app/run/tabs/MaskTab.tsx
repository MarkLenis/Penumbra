import { setSize, type Certificate } from "../../../types";
import { useApp } from "../../context";
import { MASKS, certName, statusOf, type MaskMethod, type S } from "../../model";
import { Box, Empty, Flow, Seg, f3 } from "../../ui";
import { NumRow, RunCheck, unitOf } from "./ScanTab";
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
  v: number | null;
  vs: string;
  s: S;
}

const range = (lo: number, hi: number) => (Math.abs(hi - lo) < 0.005 ? f3(hi, 2) : `${lo.toFixed(2)}–${hi.toFixed(2)}`);

function rows(c: Certificate): Row[] {
  const out: Row[] = [];
  const lin = c.rows.filter((r) => r.linear).map((r) => r.after.auroc);
  if (lin.length) {
    const lo = Math.min(...lin);
    const hi = Math.max(...lin);
    out.push({ n: "Linear readers", v: hi, vs: range(lo, hi), s: statusOf(hi) });
  }
  for (const r of c.rows.filter((r) => !r.linear)) {
    const a = r.after;
    out.push({
      n: NAMES[r.reader] ?? r.reader,
      v: a.auroc,
      vs: a.min !== undefined && a.max !== undefined ? range(a.min, a.max) : f3(a.auroc),
      s: statusOf(a.auroc),
    });
  }
  if (c.static) out.push({ n: "Reader fitted before the mask", v: c.static.after.auroc, vs: f3(c.static.after.auroc), s: statusOf(c.static.after.auroc) });
  if (c.cross)
    out.push({
      n: `Mask learned on set ${c.cross.mask_fitted_on}, applied to set ${c.pair.name}`,
      v: c.cross.after.auroc,
      vs: f3(c.cross.after.auroc),
      s: statusOf(c.cross.after.auroc),
    });
  const st = c.words.speaker_task;
  const w = st && st.auroc !== null && st.auroc !== undefined ? st.auroc : (c.words.twins?.auroc ?? null);
  out.push({ n: "Words of the line", v: w, vs: f3(w), s: statusOf(w) });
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
            <div className="uc-row head" style={{ gridTemplateColumns: "minmax(0,1fr) 160px 100px 180px" }}>
              <div>Residual reader, after the mask</div>
              <div />
              <div>AUROC</div>
              <div>Status</div>
            </div>
            {rs.map((r) => (
              <NumRow key={r.n} n={r.n} v={r.v} vs={r.vs} s={r.s} cols="minmax(0,1fr) 160px 100px 180px" />
            ))}
          </div>
          <div className="uc-note">{cert.verdict}</div>
          <div className="uc-note" style={{ fontSize: 12 }}>
            Guarantee of the mask: {cert.mask.guarantee}. Set {cert.pair.name}: {cert.pair.label}, {setSize(cert.pair)},{" "}
            {cert.pair.groups} games.
          </div>
        </>
      ) : (
        <Empty
          title={`${m.label} has not been run on this place.`}
          action={<RunCheck check="mask" label="Run mask" args={{ method: m.id, k: 1, pair }} />}
        />
      )}
    </>
  );
}
