// Models & Doctor: is the model running on the GPU, and how large a logit change is only hardware noise on this
// machine? After ScreenDoctor of round 4: the model panel (path, offload, context, spec, recent files) beside Doctor's
// six checks and the noise floor every other screen draws.
import { useState } from "react";
import { useLab } from "../data/source";
import { doctorCode } from "../data/repeat";
import { loadModel, runDoctor } from "../data/live";
import { Page, RepeatButton } from "../ui/bits";
import { useShell } from "../ui/shell";
import { Spec, useAction, useBusy } from "./common";

export function Doctor() {
  const lab = useLab();
  const sh = useShell();
  const act = useAction();
  const { pack } = lab;
  const m = pack.model;
  const d = pack.doctor;
  const [path, setPath] = useState(m?.path ?? "");
  const [gpu, setGpu] = useState(m ? m.gpu_layers !== 0 : true);
  const [flash, setFlash] = useState(m?.flash_attn ?? false);
  const [nCtx, setNCtx] = useState(m?.n_ctx ?? 4096);
  const [browse, setBrowse] = useState(false);
  const [busy, during] = useBusy();
  const [dBusy, dDuring] = useBusy();
  const code = doctorCode(m?.path ?? (path || "model.gguf"));

  const load = (p: string) =>
    act(() =>
      during(async () => {
        const mm = await loadModel(p, { gpu, flash, n_ctx: nCtx });
        lab.setPack((x) => ({ ...x, model: mm, doctor: null }));
      }),
    );
  const unload = () =>
    act(async () => {
      await fetch("/api/model/unload", { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" });
      lab.setPack((x) => ({ ...x, model: null, doctor: null }));
    });
  const doctor = () =>
    act(() =>
      dDuring(async () => {
        const dd = await runDoctor();
        lab.setPack((x) => ({ ...x, doctor: dd }));
      }),
    );

  const check = (on: boolean, set: (v: boolean) => void, text: string) => (
    <button style={{ display: "flex", alignItems: "center", gap: 7, fontSize: 13 }} aria-pressed={on} onClick={() => set(!on)}>
      <span className={"ul-check" + (on ? " on" : "")} />
      {text}
    </button>
  );
  const nfMax = d ? Math.max(0.15, d.noise_floor * 1.5, d.typical?.hi ?? 0) : 0.15;
  const pctOf = (v: number) => (100 * v) / nfMax + "%";

  return (
    <Page title="Models & Doctor" question="Is the model running on the GPU, and how large a logit change is only hardware noise on this machine?">
      <div style={{ display: "grid", gridTemplateColumns: sh.narrow ? "minmax(0,1fr)" : "minmax(360px,.85fr) minmax(0,1.3fr)", gap: 24, alignItems: "start" }}>
        <section className="ul-panel">
          <div style={{ display: "flex", flexDirection: "column", gap: 12, padding: "18px 16px 16px" }}>
            <span style={{ fontSize: 14, fontWeight: 600 }}>Model</span>
            <div style={{ position: "relative", display: "flex", gap: 8 }}>
              <input className="ul-field" style={{ flex: 1, height: 32 }} placeholder="path to a .gguf on this machine, or mock" value={path} onChange={(e) => setPath(e.target.value)} onKeyDown={(e) => e.key === "Enter" && load(path)} aria-label="Model path" />
              <button className="ul-btn sm" style={{ height: 32 }} onClick={() => setBrowse(!browse)} aria-expanded={browse}>
                Browse
              </button>
              {browse ? (
                <div className="ul-menu" style={{ left: "auto", right: 0, top: 36 }}>
                  {(m?.recent ?? []).length ? (
                    m?.recent.map((r) => (
                      <button
                        key={r.file}
                        onClick={() => {
                          setPath(r.file);
                          setBrowse(false);
                        }}
                      >
                        <span className="n">{r.file}</span>
                        <span className="v">{r.size}</span>
                      </button>
                    ))
                  ) : (
                    <div className="grp">
                      <span>No recent files. Type the full path: the browser cannot see your folders.</span>
                    </div>
                  )}
                </div>
              ) : null}
            </div>
            <div style={{ display: "flex", alignItems: "center", gap: 16, flexWrap: "wrap" }}>
              {check(gpu, setGpu, "GPU offload, all layers")}
              {check(flash, setFlash, "Flash Attention")}
              <label style={{ display: "flex", alignItems: "center", gap: 8, font: "400 13px/1 var(--mono)", fontStretch: "87.5%", color: "var(--ink-2)" }}>
                n_ctx
                <input className="ul-field" style={{ width: 70, height: 26 }} value={nCtx} onChange={(e) => setNCtx(Number(e.target.value.replace(/\D/g, "")) || 0)} />
              </label>
            </div>
            <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
              <button className="ul-btn-p" disabled={busy} onClick={() => load(path || m?.path || "")}>
                {busy ? "Loading…" : m ? "Reload" : "Load"}
              </button>
              {m ? (
                <button className="ul-btn md" onClick={unload}>
                  Unload
                </button>
              ) : null}
              <button className="ul-ulink" onClick={() => load("mock")}>
                Load mock backend
              </button>
            </div>
          </div>
          {m ? (
            <div style={{ padding: "8px 16px 14px", borderTop: "1px solid var(--hair)" }}>
              <Spec k="file" v={`${m.file}${m.size ? " · " + m.size : ""}`} />
              <Spec k="architecture" v={`${m.arch} · ${m.arch_supported ? "supported" : "untested"}`} />
              <Spec k="quantization" v={m.quant} />
              <Spec k="layers" v={m.layers} />
              <Spec k="d_model" v={m.d_model} />
              <Spec k="heads" v={`${m.heads_q} query · ${m.heads_kv} KV`} />
              <Spec k="vocabulary" v={`${m.vocab.toLocaleString("en")}${m.tied_embeddings ? " · tied embeddings" : ""}`} />
              <Spec k="GPU offload" v={m.gpu_layers === 0 ? "OFF · CPU" : `ON · ${m.gpu_layers < 0 ? m.layers : m.gpu_layers} / ${m.layers} layers`} />
              <Spec k="VRAM" v={`+${m.vram_mib} MiB${pack.machine.vram_total_mib ? ` of ${pack.machine.vram_total_mib}` : ""}`} />
              <Spec k="runtime" v={m.runtime} />
            </div>
          ) : (
            <div style={{ padding: "16px", borderTop: "1px solid var(--hair)", fontSize: 13.5, color: "var(--ink-2)" }}>No model loaded. Probe, Compare and Runs work on saved runs without one; the Inspector, Context & KV and Steering need it.</div>
          )}
          {m?.recent.length ? (
            <div style={{ padding: "12px 16px 16px", borderTop: "1px solid var(--hair)" }}>
              <span className="ul-sub" style={{ fontSize: 12.5 }}>
                Recent
              </span>
              {m.recent.map((r) => (
                <button key={r.file} onClick={() => setPath(r.file)} style={{ display: "grid", gridTemplateColumns: "minmax(0,1fr) 80px 130px", gap: 12, alignItems: "center", width: "100%", minHeight: 29, borderTop: "1px solid var(--row)" }}>
                  <span className="ul-mono" style={{ fontSize: 13, fontStretch: "87.5%", overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                    {r.file}
                  </span>
                  <span className="ul-mono" style={{ fontSize: 12.5, textAlign: "right", color: "var(--ink-2)" }}>
                    {r.size}
                  </span>
                  <span style={{ fontSize: 12, color: r.supported ? "var(--ink-2)" : "var(--warn-icon)" }}>{r.supported ? `${r.arch} · supported` : "untested arch"}</span>
                </button>
              ))}
            </div>
          ) : null}
        </section>

        <section className="ul-panel">
          <div style={{ display: "flex", alignItems: "center", gap: 14, padding: "14px 16px", borderBottom: "1px solid var(--hair)" }}>
            <span style={{ fontSize: 14, fontWeight: 600 }}>Doctor</span>
            {d ? (
              <>
                <span style={{ fontSize: 14, fontWeight: 600 }}>
                  {d.passed} of {d.total} checks passed
                </span>
                <span className="ul-mono" style={{ fontSize: 12.5, color: "var(--ink-2)" }}>
                  ran {d.ran_at} · {d.seconds} s
                </span>
              </>
            ) : (
              <span className="ul-sub">not run on this model yet</span>
            )}
            <span style={{ flex: 1 }} />
            <RepeatButton onClick={() => sh.openRepeat("Doctor", code)} />
            <button className="ul-btn-o" disabled={dBusy || !m} onClick={doctor}>
              {dBusy ? "Running…" : "Run Doctor"}
            </button>
          </div>
          {d ? (
            <>
              <div style={{ display: "grid", gridTemplateColumns: "auto minmax(0,1fr)", gap: "6px 24px", alignItems: "end", padding: "18px 16px 8px" }}>
                <div style={{ display: "flex", flexDirection: "column", gap: 4 }}>
                  <span style={{ fontSize: 12, color: "var(--ink-3)" }}>noise floor on this machine</span>
                  <span>
                    <span className="ul-mono" style={{ fontSize: 24, fontWeight: 600 }}>
                      {d.noise_floor.toFixed(3)}
                    </span>{" "}
                    <span className="ul-mono" style={{ fontSize: 13, color: "var(--ink-2)" }}>
                      relative logit change
                    </span>
                  </span>
                </div>
                <div style={{ position: "relative", height: 40 }}>
                  {d.typical ? (
                    <>
                      <div className="ul-hatch" style={{ left: pctOf(d.typical.lo), width: `calc(${pctOf(d.typical.hi)} - ${pctOf(d.typical.lo)})`, right: "auto", top: 16, height: 8 }} />
                      <span style={{ position: "absolute", left: pctOf((d.typical.lo + d.typical.hi) / 2), top: 0, transform: "translateX(-50%)", fontSize: 11.5, color: "var(--ink-2)", whiteSpace: "nowrap" }}>
                        typical for {d.typical.what}, {d.typical.lo.toFixed(2)}–{d.typical.hi.toFixed(2)}
                      </span>
                    </>
                  ) : null}
                  <div style={{ position: "absolute", left: 0, right: 0, top: 20, height: 1, background: "var(--axis)" }} />
                  <div style={{ position: "absolute", left: pctOf(d.noise_floor), top: 10, height: 20, borderLeft: "2px solid var(--ink)" }} />
                  <span className="ul-mono" style={{ position: "absolute", left: 0, top: 28, fontSize: 11 }}>
                    0
                  </span>
                  <span className="ul-mono" style={{ position: "absolute", right: 0, top: 28, fontSize: 11 }}>
                    {nfMax.toFixed(2)}
                  </span>
                </div>
              </div>
              <p style={{ padding: "4px 16px 16px", fontSize: 13, color: "var(--ink-2)", maxWidth: "88ch", borderBottom: "1px solid var(--hair)" }}>
                Logit differences below this between batch shapes are hardware noise. Contrast and KV transplant draw it as the line under which nothing counts as signal.
              </p>
              <div className="ul-th" style={{ borderTop: 0, padding: "0 16px", gridTemplateColumns: "minmax(200px,1.1fr) minmax(0,2fr) 120px 80px" }}>
                <span>Check</span>
                <span>What it verifies</span>
                <span>Measured</span>
                <span>Result</span>
              </div>
              {d.checks.map((c) => (
                <div key={c.name} className="ul-tr" style={{ padding: "0 16px", gridTemplateColumns: "minmax(200px,1.1fr) minmax(0,2fr) 120px 80px", minHeight: 42 }}>
                  <span className="ul-mono" style={{ fontSize: 13, fontStretch: "87.5%", fontWeight: 500, overflowWrap: "anywhere" }}>
                    {c.name}
                  </span>
                  <span style={{ fontSize: 13 }}>{c.what}</span>
                  <span className="ul-mono" style={{ fontSize: 12.5, fontStretch: "87.5%" }}>
                    {c.measured}
                  </span>
                  <span style={{ fontSize: 13, fontWeight: 500, color: c.result === "failed" ? "var(--accent)" : undefined }}>{c.result}</span>
                </div>
              ))}
            </>
          ) : (
            <p style={{ padding: 16, fontSize: 13.5, color: "var(--ink-2)", maxWidth: "80ch" }}>
              Doctor runs six checks in about ten seconds: capture does not change the logits, the lens agrees with the model, the two capture paths agree, layer-0 K and V ignore context, the KV blob survives a save and restore, and how much the logits move between batch shapes. That last number is the noise floor.
            </p>
          )}
          <div style={{ display: "flex", alignItems: "center", gap: 12, padding: "12px 16px", borderTop: "1px solid var(--hair)" }}>
            <span className="ul-sub">Next: generate an answer and open the lens on any token.</span>
            <span style={{ flex: 1 }} />
            <button className="ul-btn-o" data-tour="open-inspector" onClick={() => sh.nav("inspector")}>
              Open Prompt Inspector →
            </button>
          </div>
        </section>
      </div>
    </Page>
  );
}
