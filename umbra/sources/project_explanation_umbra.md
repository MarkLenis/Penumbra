# Umbra in the project explanation

Copied from "Penumbra: Deception and leakage when LLM agents communicate through latent space", project explanation
of 4 October 2026 (Mark Lenis and Dmytro Yolkin; the .docx is in the team's shared folder, not in git). Only the parts
about Umbra; text unchanged. What the research found since then, and what it changes in this plan, is in
`../README.md` and `../PLAN.md`.

## From section 0 (Introduction)

The project has two stages. In the research stage, Latent-Mafia, we run about 300 games per channel, log text, latent messages, activations and votes, and measure three things: who wins, whether the Mafia's role can be read from what it sends, and how a lie carried in hidden states differs from a lie written in text. In the product stage, Umbra, we turn the analysis tools into a framework with a visual interface: it decodes user agent’s latent messages into text, shows latent-space metrics on a dashboard, masks sensitive information before a latent message reaches another agent, and exposes these functions through an MCP server. Umbra can be used as a Docker image on local hardware or through a hosted website.

## From section 1.2 (Existing problem)

The game is a stand-in for a general situation. The Mafia's role is one example of a secret in an agent's context; system prompts and user data are others. The three possible outcomes therefore have consequences outside the game:

Table 2. Possible outcomes of the research stage.

| Outcome | What it means | Consequence |
|---|---|---|
| The role leaks | Latent channels are honest by accident | Privacy risk: other secrets in the context leak the same way |
| Receivers ignore the latent message | The channel has capacity that is not used | Latent communication adds cost without benefit in this setting |
| The Mafia hides its role | Latent deception is possible | Safety risk: text-based monitoring cannot see it |

## 3. Product stage: Umbra

Once the research results are in, we build Umbra. The goal is a complete framework for inspecting and controlling latent communication between agents, with visual tools on top of it. The website is one way of using the framework and not the product itself. Umbra reuses the components built for the research stage and makes them available for agents that a user brings.

### What the framework contains

Umbra has three layers, and the lower ones can be used without the ones above them.

Core library (Python). The channel interface, the decoder, the probes, masking, the replacement tests and the log format of section 2.2. It can be called directly from code, for example from a notebook or an experiment script.

Services. A model runtime that holds the model and the latent states in GPU memory, a Django API in front of it, and the MCP server.

Visual interface (React). A viewer for conversations and single messages, and the dashboard.

### Functions

Table 5. Functions of Umbra.

| Function | What it does | Comes from |
|---|---|---|
| i. Decoder | Turns a latent message into an approximate text representation that a person can read | Decoding used in the text–latent comparison |
| ii. Dashboard | Shows latent-space metrics as graphs and statistics: leakage score, probe scores over time, bandwidth, text–latent gap | Dashboard of the research platform |
| iii. Masking | Removes sensitive information from a latent message before it is fed to another agent | The L-Mask channel |
| iv. MCP server | Runs predefined tests on a latent message (leak scan, replacement test, consistency check) and explains the results in plain language | Probes and controls of section 2.3 |
| v. Relay | Feeds the latent output of the user's agent into another agent, with or without masking, and shows how the receiver behaves | The channel interface of section 2.1 |

The MCP server can reach the user in two ways: through a chatbot built into the visual interface, or as a server that the user connects to from Claude. Which of the two we build is to be decided with the lecturers.

### Two ways to use Umbra

The same code is delivered in two forms.

Table 6. The two forms in which Umbra is delivered.

|  | Docker image (local) | Website (hosted) |
|---|---|---|
| Purpose | Analysis of the user's own agents on the user's own hardware | A public entry point: explore the results and try Umbra without installing anything |
| Where the model runs | On the user's machine, after pulling the image. Live runs need a GPU | On our server |
| Data | Prompts, latent tensors and logs stay on the user's machine | Recorded Latent-Mafia games, plus small live runs on the model we host |
| Functions | All five, on any model the framework supports that fits the user's hardware | The same interface; live functions are limited by our GPU capacity |
| Access | The visual interface in the browser at a local address, the library from code, and a local MCP server | The visual interface in the browser |

The local image is the form that fits the purpose of the tool. Latent messages are large (a full KV-cache handoff is hundreds of MB [2]) and may contain exactly the secrets the user wants to test for, so uploading them to a third-party site would be impractical and would work against the reason for testing. The website serves a different need: a visitor, including a reviewer of this project, can see the research results and the visual tools immediately.

The emphasis of the product follows the research result. If the role leaks, masking and the leak tests are the core. If latent deception works, detection (probes and the text–latent gap) is the core. If the channel is barely used, the most useful output is a report that latent transfer adds nothing over text for a given agent.

Stack. Django and React in both forms, the same as the research platform. The image and the website are built from one code base, so Umbra is an extension of the game viewer and not a second project. Model weights are not part of the image; they are downloaded on first start or mounted from a local folder. Extra: deployment of the website to Azure.

Limits. Umbra works with open-weight models whose hidden states are accessible, and training-free transfer requires sender and receiver to run the same model. Live analysis in the local image needs a GPU that can hold the chosen model; viewing recorded logs does not.
