import type { Check } from "../../../api";
import { useApp } from "../../context";
import { Btn } from "../../ui";

/** Starts a check of umbra serve on the current run; says so while it runs and why it cannot when the service is off. */
export function RunButton({
  check,
  args,
  children,
  busy,
  solid = true,
  disabled = false,
}: {
  check: Check;
  args?: Record<string, string | number>;
  children: string;
  busy?: string;
  solid?: boolean;
  disabled?: boolean;
}) {
  const { ws, run } = useApp();
  if (!run) return null;
  const live = ws.source === "live" && run.source === "live";
  const running = ws.running(run.id, check);
  return (
    <Btn
      solid={solid}
      disabled={!live || !!running || disabled}
      onClick={() => ws.start(run.id, check, args)}
      title={live ? `umbra ${check} on ${run.id}` : "Start umbra serve to run checks (a recorded run is read only)"}
    >
      {running ? (busy ?? `${children}…`) : children}
    </Btn>
  );
}
