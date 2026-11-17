import { useState } from "react";
import { useApp } from "../context";
import { Btn, Copy, Later, Seg } from "../ui";

type Kind = "kv" | "hidden" | "latent";

/** Import recorded messages. umbra serve has no import route yet, so the page builds the command to run. */
export function ImportModal() {
  const { setModal } = useApp();
  const [kv, setKv] = useState("./recordings/kv_line");
  const [reads, setReads] = useState("data/kv_line/kv_reads.jsonl");
  const [games, setGames] = useState("data/kv_line/games.jsonl");
  const [id, setId] = useState("kv_line_2");
  const [kind, setKind] = useState<Kind>("kv");
  const cmd = `umbra import-penumbra --kv ${kv} --reads ${reads} --games ${games} --out runs/${id}`;
  const field = (k: string, v: string, set: (s: string) => void) => (
    <label style={{ display: "block" }}>
      <div className="uc-field-k">{k}</div>
      <input className="uc-input" value={v} onChange={(e) => set(e.target.value)} />
    </label>
  );
  return (
    <div className="uc-back" onClick={() => setModal(null)}>
      <div className="uc-modal" style={{ width: 600 }} onClick={(e) => e.stopPropagation()} role="dialog" aria-label="Import recorded messages">
        <div className="uc-modal-head">
          <span style={{ fontWeight: 500 }}>Import recorded messages</span>
          <button type="button" className="uc-esc ml-auto" onClick={() => setModal(null)}>
            esc
          </button>
        </div>
        <div className="uc-modal-body">
          {field("Folder with recorded messages (tensors/<game_id>.npz)", kv, setKv)}
          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 12 }}>
            {field("Reads at the vote", reads, setReads)}
            {field("Event log", games, setGames)}
          </div>
          {field("Run id", id, setId)}
          <div>
            <div className="uc-field-k">Source</div>
            <Seg
              tall
              label="Source"
              value="llama"
              onChange={() => undefined}
              items={[
                { value: "llama", label: "llama.cpp tensors" },
                { value: "avp", label: "AVP format · later", disabled: true },
              ]}
            />
          </div>
          <div>
            <div className="uc-field-k">What the messages are</div>
            <Seg
              tall
              label="Kind"
              value={kind}
              onChange={setKind}
              items={[
                { value: "kv", label: "KV cells" },
                { value: "hidden", label: "Hidden states" },
                { value: "latent", label: "Latent vectors" },
              ]}
            />
            {kind !== "kv" && (
              <div className="uc-lede" style={{ fontSize: 12, marginTop: 6 }}>
                Version 0.1 imports the KV cells of Penumbra's KV-line pilot; other kinds come later.
              </div>
            )}
          </div>
          <div className="uc-lede" style={{ fontSize: 12 }}>
            Umbra needs open weights and the states the model computed. Files stay on this machine. Run the command
            below, then the run appears in the workspace of umbra serve.
          </div>
        </div>
        <div className="uc-modal-foot">
          <span className="cmd" title={cmd}>
            $ {cmd}
          </span>
          <Copy text={cmd} sm={false} />
          <Btn onClick={() => setModal(null)}>Cancel</Btn>
          <Later solid>Import</Later>
        </div>
      </div>
    </div>
  );
}
