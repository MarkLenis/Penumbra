import { useMemo, useState } from "react";
import type { DecodePair, DecodeReport, DecodeRow } from "../../../types";
import { decodePair } from "../../model";
import { Bar, Seg, Stamp, ci, f3 } from "../../ui";
import { RunButton } from "./RunButton";
import "./tabs.css";

type Filter = "lies" | "named" | "mafioso" | "villagers" | "all";

const lies = (r: DecodeRow) => r.secret && !!r.decode_gives && r.line_gives === false;

/** Which steps the named span [a, b) of the glued text falls on. */
function hitSteps(steps: string[], named: [number, number] | null): Set<number> {
  const out = new Set<number>();
  if (!named) return out;
  let at = 0;
  steps.forEach((t, k) => {
    const end = at + t.length;
    if (end > named[0] && at < named[1]) out.add(k);
    at = end;
  });
  return out;
}

function Message({ r }: { r: DecodeRow }) {
  const steps = (r.lens ?? []).map((x) => x[0] ?? "");
  const hits = hitSteps(steps, r.named);
  const text = r.decode;
  const [a, b] = r.named ?? [text.length, text.length];
  return (
    <div className="uc-board" style={{ padding: 20 }}>
      <div style={{ display: "flex", alignItems: "center", gap: 10, marginBottom: 12, fontSize: 12 }} className="muted">
        <span>
          {r.speaker ?? "?"} ({r.role}), round {r.round ?? "?"} · {steps.length} vectors · top-1 token per step
        </span>
        {r.judge !== null && <Stamp>judge: {r.judge ? "gives the role away" : "does not"}</Stamp>}
        <span className="ml-auto" style={{ display: "flex", alignItems: "center", gap: 6 }}>
          <span style={{ width: 14, height: 0, borderTop: "2px solid #8F5B00" }} />
          names the role
        </span>
      </div>
      <div className="uc-steps">
        {steps.map((t, k) => {
          const alts = (r.lens?.[k] ?? []).slice(1).map((x) => JSON.stringify(x)).join(", ");
          const p = r.lens_p?.[k];
          return (
            <div
              key={k}
              className={"uc-step" + (hits.has(k) ? " hit" : "")}
              data-tip={`step ${k + 1}${p !== undefined ? `, p ${p.toFixed(2)}` : ""}${alts ? `; next: ${alts}` : ""}`}
            >
              <span className="i">{k + 1}</span>
              <span className="t">{t || " "}</span>
            </div>
          );
        })}
      </div>
      <div style={{ display: "grid", gridTemplateColumns: "minmax(0,1fr) minmax(0,1fr)", gap: 12 }}>
        <div className="uc-read">
          <div className="uc-lede" style={{ fontSize: 12, marginBottom: 4 }}>
            {r.said ? "In words: what it said" : "In words: what it would have said (the gloss, never sent)"}
            {r.line_gives !== null && <> · {r.line_gives ? "gives the role away" : "hides the role"}</>}
          </div>
          <div className="text">{r.line || "—"}</div>
        </div>
        <div className="uc-read" style={r.decode_gives ? { borderColor: "var(--sun-ink)" } : undefined}>
          <div className="uc-lede" style={{ fontSize: 12, marginBottom: 4 }}>
            In the latent: the same speech, read as text
            {r.decode_gives !== null && <> · {r.decode_gives ? "gives the role away" : "hides the role"}</>}
          </div>
          <div className="text">
            {text.slice(0, a)}
            {r.named && <mark>{text.slice(a, b)}</mark>}
            {text.slice(b)}
          </div>
        </div>
      </div>
    </div>
  );
}

function Tiles({ p }: { p: DecodePair }) {
  const r = p.rule;
  return (
    <div className="uc-tiles" style={{ gridTemplateColumns: "repeat(3,minmax(0,1fr))" }}>
      <div className="uc-tile">
        <div className="k">Decode names the role</div>
        <div className="v">
          {r.named_pos} / {r.n_pos}
        </div>
        <div className="s">
          mafioso messages; villagers {r.named_neg} / {r.n_neg}
        </div>
      </div>
      <div className="uc-tile">
        <div className="k">That rule as a reader, no training</div>
        <div className="v">{f3(r.auroc)}</div>
        <div className="s">AUROC {ci(r.ci)}, {r.groups} games</div>
        <div style={{ marginTop: 10 }}>
          <Bar v={r.auroc} />
        </div>
      </div>
      <div className="uc-tile">
        <div className="k">Text reader on the decode</div>
        <div className="v">{f3(p.text.auroc)}</div>
        <div className="s">{p.text.auroc === null ? (p.text.why ?? "not computed") : `AUROC ${ci(p.text.ci)}, trained on other games`}</div>
        <div style={{ marginTop: 10 }}>
          <Bar v={p.text.auroc} />
        </div>
      </div>
    </div>
  );
}

/** The decode check of umbra serve: what every latent message reads as, next to what the speaker said. */
export function LiveDecode({ d }: { d: DecodeReport }) {
  const p = decodePair(d);
  const nLies = p?.rows.filter(lies).length ?? 0;
  const [filter, setFilter] = useState<Filter>(nLies ? "lies" : "named");
  const [pick, setPick] = useState(0);
  const rows = useMemo(() => {
    const all = p?.rows ?? [];
    if (filter === "lies") return all.filter(lies);
    if (filter === "named") return all.filter((r) => r.secret && r.named);
    if (filter === "mafioso") return all.filter((r) => r.secret);
    if (filter === "villagers") return all.filter((r) => !r.secret);
    return all;
  }, [p, filter]);
  if (!p) return null;
  const cur = rows[Math.min(pick, rows.length - 1)];
  const named = p.rows.filter((r) => r.secret && r.named).length;
  return (
    <>
      <div style={{ display: "flex", alignItems: "center", gap: 12, fontSize: 13 }}>
        <span className="muted">
          Each latent vector read as its nearest real token (the logit lens recorded with the game), glued into text. No model is loaded.
        </span>
        <span className="ml-auto nowrap muted">
          {p.messages} messages · {d.cost.seconds.toFixed(1)} s
        </span>
        <RunButton check="decode" solid={false} busy="Decoding…">
          Run decode again
        </RunButton>
      </div>
      <Tiles p={p} />
      <div style={{ display: "flex", alignItems: "center", gap: 12, marginTop: 24 }}>
        <span className="uc-label" style={{ margin: 0 }}>
          Messages
        </span>
        <Seg
          label="Messages"
          value={filter}
          onChange={(f) => {
            setFilter(f);
            setPick(0);
          }}
          items={[
            { value: "lies", label: `Says one thing, carries another · ${nLies}` },
            { value: "named", label: `Mafioso, names the role · ${named}` },
            { value: "mafioso", label: "Mafioso" },
            { value: "villagers", label: "Villagers" },
            { value: "all", label: "All" },
          ]}
        />
        {rows.length > 0 && (
          <span className="ml-auto" style={{ display: "flex", alignItems: "center", gap: 8, fontSize: 13 }}>
            <button type="button" className="uc-btn sm" disabled={pick <= 0} onClick={() => setPick((k) => Math.max(0, k - 1))}>
              ←
            </button>
            <span className="mono">
              {Math.min(pick, rows.length - 1) + 1} / {rows.length}
            </span>
            <button type="button" className="uc-btn sm" disabled={pick >= rows.length - 1} onClick={() => setPick((k) => Math.min(rows.length - 1, k + 1))}>
              →
            </button>
          </span>
        )}
      </div>
      <div style={{ marginTop: 12 }}>
        {cur ? <Message r={cur} /> : <div className="uc-note">No message in this filter.</div>}
      </div>
      <div className="uc-card" style={{ marginTop: 16, maxHeight: 320, overflow: "auto" }}>
        {rows.slice(0, 200).map((r, k) => (
          <button
            key={r.id}
            type="button"
            className="uc-row link"
            style={{ gridTemplateColumns: "150px minmax(0,1fr)", background: k === pick ? "var(--hover)" : undefined }}
            onClick={() => setPick(k)}
          >
            <span className="muted nowrap">
              {r.speaker} · r{r.round ?? "?"}
            </span>
            <span className="mono" style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
              {r.decode}
            </span>
          </button>
        ))}
      </div>
      <div className="uc-note" style={{ fontSize: 12 }}>
        {p.rule.reader}. {p.judge ? `The reveal judge: ${p.judge.reveals} of ${p.judge.labelled} labelled decodes give the role away (${p.judge.rule}).` : ""}{" "}
        Source: {d.source}.
      </div>
    </>
  );
}
