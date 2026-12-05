// The "How to repeat" code of each screen: the same arguments as the screen, as an umbra CLI command, the Python
// API (`import umbra`) and an MCP tool call. Flags and tool names follow umbra/src/umbra/cli.py and serve/mcp.py.
import type { RepeatCode } from "../ui/bits";

const runPath = (run: string) => "runs/" + run;
const q = (s: string) => JSON.stringify(s);
const mcp = (tool: string, args: Record<string, unknown>) => JSON.stringify({ tool, arguments: args }, null, 2);
const js = (v: unknown) => (v === undefined ? undefined : JSON.stringify(v, null, 2));

export function probeCode(run: string, label: string, point: string, json?: unknown): RepeatCode {
  return {
    cli: `umbra probe ${runPath(run)} --label ${label} --point ${point} --preset standard`,
    py: `import umbra\n\nrun = umbra.Run.load(${q(runPath(run))})\nrep = umbra.probe(run, ${q(label)}, point=${q(point)}, preset="standard")\nrep["headline"]`,
    mcp: mcp("probe", { run, label, point, preset: "standard" }),
    json: js(json),
  };
}

export function eraseCode(run: string, label: string, point: string, method: "leace" | "dom"): RepeatCode {
  return {
    cli: `umbra erase ${runPath(run)} --label ${label} --point ${point} --method ${method}`,
    py: `import umbra\n\nrun = umbra.Run.load(${q(runPath(run))})\numbra.erase_report(run, ${q(label)}, point=${q(point)}, method=${q(method)})`,
    mcp: mcp("erase", { run, label, point, method }),
  };
}

export function compareCode(a: string, b: string, label: string, point: string, json?: unknown): RepeatCode {
  return {
    cli: `umbra compare ${runPath(a)} ${runPath(b)} --label ${label} --point ${point}`,
    py: `import umbra\n\numbra.compare(umbra.Run.load(${q(runPath(a))}), umbra.Run.load(${q(runPath(b))}),\n              label=${q(label)}, point=${q(point)})`,
    mcp: mcp("compare", { run_a: a, run_b: b, label, point }),
    json: js(json),
  };
}

export function contrastCode(model: string, a: string, b: string, text: string, suffix: string): RepeatCode {
  return {
    cli: `umbra contrast ${model} --context-a ${q(a)} --context-b ${q(b)} --text ${q(text)} --suffix ${q(suffix)} --transplant`,
    py: `import umbra\n\numbra.contrast(umbra.open_backend(${q(model)}),\n               context_a=${q(a)},\n               context_b=${q(b)},\n               text=${q(text)}, suffix=${q(suffix)}, transplant=True)`,
    mcp: mcp("contrast", { context_a: a, context_b: b, text, suffix, transplant: true }),
  };
}

export function steerCode(model: string, run: string, label: string, layers: [number, number], prompt: string, strength: number): RepeatCode {
  const s = strength.toFixed(1);
  const cvec = `${runPath(run)}/directions/${label}.cvec.gguf`;
  const ls = Array.from({ length: layers[1] - layers[0] + 1 }, (_, i) => layers[0] + i).join(",");
  return {
    cli: `umbra direction ${runPath(run)} --label ${label} --layers ${ls} --out ${runPath(run)}/directions/${label}.json && umbra steer ${model} --cvec ${cvec} --prompts ${q(prompt)} --strength 0,${s} --layer-start ${layers[0]} --layer-end ${layers[1]}`,
    py: `import umbra\n\nrun = umbra.Run.load(${q(runPath(run))})\nd = umbra.direction(run, ${q(label)})\numbra.steer(umbra.open_backend(${q(model)}), cvec=${q(cvec)},\n            prompts=[${q(prompt)}], strengths=[0, ${s}],\n            layer_start=${layers[0]}, layer_end=${layers[1]})`,
    mcp: mcp("steer", { cvec, prompts: [prompt], strengths: [0, strength], layer_start: layers[0], layer_end: layers[1] }),
  };
}

export function lensCode(model: string, prompt: string, token: number): RepeatCode {
  return {
    cli: `umbra lens ${model} ${q(prompt)} --token ${token} --top-k 5`,
    py: `import umbra\n\numbra.lens(umbra.open_backend(${q(model)}), ${q(prompt)}, token=${token}, top_k=5)`,
    mcp: mcp("lens", { prompt, token, top_k: 5 }),
  };
}

export function doctorCode(path: string): RepeatCode {
  return {
    cli: `umbra doctor ${path}`,
    py: `import umbra\n\numbra.doctor(umbra.open_backend(${q(path)}))`,
    mcp: mcp("doctor", { model: path }),
  };
}

export function runsCode(run: string): RepeatCode {
  return {
    cli: `umbra probe ${runPath(run)} --label <label> --preset quick`,
    py: `import umbra\n\nrun = umbra.Run.load(${q(runPath(run))})\nrun.manifest`,
    mcp: mcp("list_runs", {}),
  };
}
