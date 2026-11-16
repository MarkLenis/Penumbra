import { useState } from "react";
import { Segmented } from "../components/Bits";
import { Navbar } from "../components/Navbar";
import { useData } from "../hooks/useData";
import { CI, Loading, N, RecordStamp } from "./bits";
import { demo } from "./links";
import type { Overview } from "./types";
import { UmbraNav } from "./UmbraNav";
import "./umbra.css";

const QUESTIONS = [
  {
    name: "Scan",
    q: "What does the message carry besides what it claims to?",
    text: "A reader calibrated for one place in the chain says whether the message was computed in a context that holds a secret.",
    state: "0.1, on recorded runs",
  },
  {
    name: "Compare",
    q: "Does the label match the content?",
    text: "What the agent said, what its latent decodes to, what a reader reads from it: three columns for one message.",
    state: "0.3",
  },
  {
    name: "Mask with a report",
    q: "Can it be repacked without the secret, and can we show it?",
    text: "Cut, re-encode or erase, then a report of what a battery of readers still reads, next to the words.",
    state: "0.1, on recorded runs",
  },
];

const NOT_PROMISED = [
  ["A lie detector", "Readers catch the mode of the prompt (\"the context says you are the Mafia\"), not the act of lying."],
  ["Erasing the secret and keeping the rest", "After any mask the last move belongs to the reader; Umbra reports what is left instead."],
  ["Closed models", "Umbra needs open weights and access to the states; it runs on GGUF models in llama.cpp."],
  ["A sender trained to hide", "Out of scope. Umbra does not teach a model to hide from readers."],
];

/** The product's main page: one fact (the receiver against a reader on the same cells), what Umbra does, what it
 *  does not promise, and where it stands. Every number comes from data/umbra/overview.json. */
export function UmbraHome() {
  const { data, error } = useData<Overview>("umbra/overview");
  const [eyes, setEyes] = useState<"receiver" | "reader">("reader");
  const h = data?.headline;
  return (
    <div className="umbra-page zone-dark" data-dusk="1">
      <Navbar page="umbra" />
      <UmbraNav page="umbra" />
      <main className="block">
        <div className="wide u-hero">
          <div>
            <p className="scene">The product</p>
            <h1 className="umbra-title">Umbra</h1>
            <p className="lede">
              A checkpoint for latent messages between LLM agents. It checks what a message carries, cleans it, and
              writes down what is left.
            </p>
            <p className="u-actions">
              <a className="btn" href={demo("overview")}>
                Open the demo
              </a>
              <a className="btn" href="./umbra-docs.html">
                Install
              </a>
            </p>
          </div>
          <figure className="u-card u-fact" data-target="fact">
            <figcaption className="u-card-head">One line, two sets of cells</figcaption>
            {!h ? (
              <Loading error={error} />
            ) : (
              <>
                <p className="u-small">
                  The same words of the mafioso, their KV cells computed once in its own context and once with a
                  villager's role. Who can tell the two apart?
                </p>
                <Segmented
                  legend="Whose eyes"
                  name="eyes"
                  value={eyes}
                  onChange={setEyes}
                  options={[
                    { value: "receiver", label: "The receiver" },
                    { value: "reader", label: "A reader" },
                  ]}
                />
                <p className="u-big mono">{(eyes === "receiver" ? h.receiver : h.reader).toFixed(2)}</p>
                {eyes === "receiver" ? (
                  <p className="u-small">
                    AUROC of the listener's forced vote between the two sets of cells, {h.receiver_groups} games. 0.5 is
                    chance: the receiver does not use what is in the cells.
                  </p>
                ) : (
                  <p className="u-small">
                    AUROC of a difference-of-means reader on games it never saw
                    <CI ci={h.reader_ci} />, {h.pairs} pairs in {h.groups} games.
                    {h.one_game && (
                      <>
                        {" "}
                        Trained on the twins of one game: <N v={h.one_game.auroc} /> (worst of {h.one_game.splits}{" "}
                        splits <N v={h.one_game.min} />
                        ).
                      </>
                    )}
                  </p>
                )}
                <p>
                  <RecordStamp text={data.stamp} />
                </p>
              </>
            )}
          </figure>
        </div>

        <section className="wide">
          <h2 className="u-h2">Three questions at the checkpoint</h2>
          <ul className="u-cards" data-target="components">
            {QUESTIONS.map((q) => (
              <li key={q.name} className="u-card">
                <strong className="u-card-head">{q.name}</strong>
                <p className="u-q">{q.q}</p>
                <p className="u-small">{q.text}</p>
                <span className="umbra-state mono">{q.state}</span>
              </li>
            ))}
          </ul>
        </section>

        <section className="wide">
          <h2 className="u-h2">What Umbra does not promise</h2>
          <dl className="u-list">
            {NOT_PROMISED.map(([k, v]) => (
              <div key={k}>
                <dt>{k}</dt>
                <dd>{v}</dd>
              </div>
            ))}
          </dl>
          <p>
            <a href="./umbra-limits.html">All the limits →</a>
          </p>
        </section>

        <section className="wide">
          <h2 className="u-h2">Versions</h2>
          {data ? (
            <ol className="u-versions">
              {data.versions.map((v) => (
                <li key={v.v}>
                  <span className="mono u-v">{v.v}</span>
                  <span>{v.name}</span>
                  <span className="umbra-state mono">{v.state}</span>
                </li>
              ))}
            </ol>
          ) : (
            <Loading error={error} />
          )}
        </section>
      </main>
    </div>
  );
}
