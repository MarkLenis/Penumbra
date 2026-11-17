import type { Check } from "../../api";
import { useApp, command } from "../context";
import { CHECK_TABS, PROTECT_TABS, type Tab } from "../model";
import { useState } from "react";
import { Btn, Glyph, Seg, downloadJson } from "../ui";
import { Chain } from "./Chain";
import { AuditTab } from "./tabs/AuditTab";
import { CompareTab } from "./tabs/CompareTab";
import { DecodeTab } from "./tabs/DecodeTab";
import { LieTab } from "./tabs/LieTab";
import { MaskTab } from "./tabs/MaskTab";
import { RelayTab } from "./tabs/RelayTab";
import { ScanTab } from "./tabs/ScanTab";
import { VerifyTab } from "./tabs/VerifyTab";

/** The check a tab runs in `umbra serve` (Lie is locked until its gate test passes). */
export const SERVICE_CHECK: Partial<Record<Tab, Check>> = {
  Audit: "audit",
  Scan: "scan",
  Mask: "mask",
  Decode: "decode",
  Compare: "decode",
  Relay: "relay",
  Verify: "verify",
};

/** One run: its header, the chain of places, and the checks of the picked place. */
export function RunScreen() {
  const { ws, run, place, st, set, setModal } = useApp();
  if (!run || !place)
    return (
      <>
        <div className="uc-top">
          <span className="uc-top-title">Runs</span>
        </div>
        <div className="uc-scroll">
          <div className="uc-page uc-lede">{ws.ready ? "The workspace has no runs." : "Reading the runs…"}</div>
        </div>
      </>
    );

  const live = ws.source === "live";
  const auditing = ws.running(run.id, "audit");
  const tab = st.tab === "Reports" ? "Audit" : st.tab;
  const check = SERVICE_CHECK[tab] ?? tab.toLowerCase();
  const cmd = command(check, run.id);
  const mcp = JSON.stringify({ tool: SERVICE_CHECK[tab] ?? check, arguments: { run: run.id } });
  const tabItem = (t: Tab) => ({ value: t, label: t, extra: t === "Lie" ? "exp." : undefined, dim: t === "Lie" });

  const exportRun = () =>
    downloadJson(`${run.id}.umbra.json`, {
      run: run.id,
      source: run.source,
      stamp: run.stamp,
      audit: run.audit ?? null,
      scan: run.scan ? { reader: run.scan.reader, counts: run.scan.counts } : null,
      certificates: run.certs,
      relay: run.relay ?? null,
      latent: run.latent ?? null,
    });

  return (
    <>
      <div className="uc-top" style={{ gap: 14 }}>
        <div className="uc-crumbs">
          <button type="button" className="link" onClick={() => set({ screen: "runs" })}>
            Runs
          </button>
          <span className="sep">/</span>
          <span className="mono" style={{ fontWeight: 500 }}>
            {run.id}
          </span>
        </div>
        <span className="muted" style={{ fontSize: 13, overflow: "hidden", textOverflow: "ellipsis" }}>
          {run.desc}
          {run.messages !== null && (
            <>
              {" · "}
              <span className="mono">{run.messages}</span> messages
            </>
          )}
          {run.model && ` · ${run.model}`}
          {run.source === "record" && " · recorded"}
        </span>
        <div className="uc-actions">
          <Btn onClick={exportRun} title="Save this run's reports as one JSON file">
            Export
          </Btn>
          <Btn onClick={() => setModal("new")}>New check</Btn>
          <Btn
            solid
            disabled={!live || !!auditing}
            onClick={() => ws.start(run.id, "audit")}
            title={live ? "Run the audit again on the service" : "Start umbra serve to run checks"}
          >
            {auditing ? "Auditing…" : "Run again"}
          </Btn>
        </div>
      </div>

      <Chain />

      <div style={{ flex: 1, minHeight: 0, display: "flex", flexDirection: "column" }}>
        <div className="uc-tabs">
          <span className="uc-tabs-place">
            <Glyph s={place.s} />
            {place.name}
          </span>
          <span className="uc-tabs-group">Check</span>
          <Seg label="Check" items={CHECK_TABS.map(tabItem)} value={tab} onChange={(t) => set({ tab: t })} />
          <span className="uc-tabs-group">Protect</span>
          <Seg label="Protect" items={PROTECT_TABS.map(tabItem)} value={tab} onChange={(t) => set({ tab: t })} />
          <span className="uc-cmd">
            <span className="p">$ </span>
            {cmd}
          </span>
          <span data-tip="Copy as an MCP call">
            <McpCopy text={mcp} />
          </span>
        </div>
        <div className="uc-body">
          <div className="uc-page">
            {ws.error && <p className="uc-error" role="alert">{ws.error}</p>}
            <TabBody tab={tab} />
          </div>
        </div>
      </div>
    </>
  );
}

function McpCopy({ text }: { text: string }) {
  const [done, setDone] = useState(false);
  return (
    <button
      type="button"
      className="uc-mcp"
      onClick={() =>
        navigator.clipboard?.writeText(text).then(() => {
          setDone(true);
          setTimeout(() => setDone(false), 1200);
        }, () => undefined)
      }
    >
      {done ? "Copied" : "MCP"}
    </button>
  );
}

function TabBody({ tab }: { tab: Tab }) {
  switch (tab) {
    case "Scan":
      return <ScanTab />;
    case "Decode":
      return <DecodeTab />;
    case "Compare":
      return <CompareTab />;
    case "Lie":
      return <LieTab />;
    case "Mask":
      return <MaskTab />;
    case "Relay":
      return <RelayTab />;
    case "Verify":
      return <VerifyTab />;
    default:
      return <AuditTab />;
  }
}
