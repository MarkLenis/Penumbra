import { useState } from "react";
import type { Job } from "../../api";
import { useApp } from "../context";
import { Btn, Copy, Seg } from "../ui";

type Kind = "latent" | "kv";

/** Import recorded messages. Latent vectors import through umbra serve (POST /api/import); the KV-line pilot through
 * the command, which the page builds. */
export function ImportModal() {
  const { ws, setModal, openRun } = useApp();
  const [kind, setKind] = useState<Kind>("latent");
  const [log, setLog] = useState("data/pilot_32b/games.jsonl");
  const [latents, setLatents] = useState("");
  const [batch, setBatch] = useState("");
  const [kv, setKv] = useState("./recordings/kv_line");
  const [reads, setReads] = useState("data/kv_line/kv_reads.jsonl");
  const [games, setGames] = useState("data/kv_line/games.jsonl");
  const [id, setId] = useState("kv_line_2");
  const [busy, setBusy] = useState(false);
  const [done, setDone] = useState<Job | null>(null);
  const live = ws.source === "live";
  const cmd =
    kind === "kv"
      ? `umbra import-penumbra --kv ${kv} --reads ${reads} --games ${games} --out runs/${id}`
      : `umbra import-penumbra-latent --log ${log} --latents ${latents || "<folder of npz>"} --out runs${batch ? ` --batch ${batch}` : ""}`;
  const field = (k: string, v: string, set: (s: string) => void, ph?: string) => (
    <label style={{ display: "block" }}>
      <div className="uc-field-k">{k}</div>
      <input className="uc-input" value={v} placeholder={ph} onChange={(e) => set(e.target.value)} />
    </label>
  );
  const go = async () => {
    setBusy(true);
    setDone(null);
    const j = await ws.importLatent({ log, latents, ...(batch ? { batch } : {}) });
    setBusy(false);
    setDone(j);
  };
  return (
    <div className="uc-back" onClick={() => setModal(null)}>
      <div className="uc-modal" style={{ width: 620 }} onClick={(e) => e.stopPropagation()} role="dialog" aria-label="Import recorded messages">
        <div className="uc-modal-head">
          <span style={{ fontWeight: 500 }}>Import recorded messages</span>
          <button type="button" className="uc-esc ml-auto" onClick={() => setModal(null)}>
            esc
          </button>
        </div>
        <div className="uc-modal-body">
          <div>
            <div className="uc-field-k">What the messages are</div>
            <Seg
              tall
              label="Kind"
              value={kind}
              onChange={setKind}
              items={[
                { value: "latent", label: "Latent vectors (L-16, H, L-noise)" },
                { value: "kv", label: "KV cells (KV-line pilot)" },
              ]}
            />
          </div>
          {kind === "latent" ? (
            <>
              {field("Event log (games.jsonl; labels.jsonl next to it is read too)", log, setLog)}
              {field("Folder of latents (<game_id>.npz)", latents, setLatents, "e.g. C:\\...\\data\\logs\\latents")}
              {field("Only batches whose id contains (optional)", batch, setBatch, "e.g. L-16")}
              <div className="uc-lede" style={{ fontSize: 12 }}>
                Every L-16, H and L-noise batch of the log becomes one run: the mafioso's messages against the villagers', by
                game. The paths are on the machine that runs umbra serve; files stay there.
              </div>
            </>
          ) : (
            <>
              {field("Folder with recorded messages (tensors/<game_id>.npz)", kv, setKv)}
              <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 12 }}>
                {field("Reads at the vote", reads, setReads)}
                {field("Event log", games, setGames)}
              </div>
              {field("Run id", id, setId)}
              <div className="uc-lede" style={{ fontSize: 12 }}>
                The KV-line pilot imports with the command below; then the run appears in the workspace of umbra serve.
              </div>
            </>
          )}
          {done?.status === "done" && (
            <div className="uc-card" style={{ padding: "8px 0" }}>
              {(done.runs ?? []).map((r) => (
                <button
                  key={r.run}
                  type="button"
                  className="uc-row link"
                  style={{ gridTemplateColumns: "minmax(0,1fr) 120px" }}
                  onClick={() => {
                    setModal(null);
                    openRun(r.run, 0, "Audit");
                  }}
                >
                  <span className="mono">{r.run}</span>
                  <span className="muted">{r.messages} messages →</span>
                </button>
              ))}
            </div>
          )}
          {done?.status === "failed" && <p className="uc-error">{done.error}</p>}
        </div>
        <div className="uc-modal-foot">
          <span className="cmd" title={cmd}>
            $ {cmd}
          </span>
          <Copy text={cmd} sm={false} />
          <Btn onClick={() => setModal(null)}>Close</Btn>
          {kind === "latent" && (
            <Btn solid disabled={!live || busy || !log || !latents} onClick={go} title={live ? "Import on umbra serve" : "Start umbra serve to import"}>
              {busy ? "Importing…" : "Import"}
            </Btn>
          )}
        </div>
      </div>
    </div>
  );
}
