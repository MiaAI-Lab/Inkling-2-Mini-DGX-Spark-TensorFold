# Patch 0050: stray-call rescue

Contributed by **professorpalmer** ([kintsugi-method](https://github.com/professorpalmer/kintsugi-method/)). First shipped in recipe **v3.5**.

![With and without the patch](patch-0050-impact.png)

## The problem

A request that declares no tools is a plain chat or a code-fence agent loop: the client reads the reply and runs any ```` ```python ```` block it finds.
Inkling 2 Mini still sometimes writes its code as a **tool-call block** (a block with a tool header and a JSON payload), even though no tool was offered.
The server then has no tool to match, so it keeps the text and glues the block onto the sentence before it, with no fence.
The client finds no code, the turn is dead, and the model's work is thrown away.

Typical shapes:

- a sentence, then the call glued on: `I'll start by exploring the APIs.print(apis.api_docs.show_api_descriptions(app_name='...'))`;
- a block such as `{ "name": "code", "args": { "language": "python", "code": "print(tools.docs.apps())" } }`;
- a named call such as a `bash` call, or a call with no code at all.

## What the patch does

It changes **how the server reads a finished reply**. It does not touch the model, the tokens, sampling, or the drafter.

- It acts only when **the request declares no tools** and the reply contains a tool-call block. A request that declares tools (with any `tool_choice`) is read exactly as before.
- Code in the block becomes a fenced ```` ```python ```` or ```` ```bash ```` block in `content`.
- A call with no code stays as text under one note line: `(tool call NAME not run: this request declares no tools)`.
- The same rule is used for streamed replies, which are read incrementally and only ever grow, so a streamed reply equals the whole reply.
- For every reply it changes, the server logs `inkling2: a reply on a request with no tools wrote N tool-call block(s); returned in content as a fenced block or a noted call`. Nothing is logged when it is off.

Code: a new `zig/src/server/inkling_stray.zig`, plus small hooks in `inkling_reply.zig`, `chat_inkling.zig`, `chat.zig`, `chat_generation.zig`, `openai.zig`, `prompt.zig` and `root.zig`.

## Switches

| Env | Default | Effect |
| --- | --- | --- |
| `TF_INKLING2_STRAY_CALLS` | on | `0` restores the old bytes exactly |
| `TF_INKLING2_IMPLICIT_CODE_TOOL` | off | `1` adds one generic `python` tool to the prompt of requests that declare no tools |

Turn the rescue off with `TF_INKLING2_STRAY_CALLS=0 ./start.sh restart`.

### Why the implicit tool stays off

The implicit tool almost eliminates dead turns, but it rewrites the prompt of every no-tools request, so it changed 22 of 30 ordinary replies in my check and it steers plain prompts toward fences. On the `api` prompt variant it did worse than the rescue alone (p = 0.036). It is opt-in for people who want it.

## What it does not do

It rescues the output; it does not cure the habit in the weights. The model still picks the tool-call channel, and a rescued call may still be wrong code. A reply that hits `max_tokens` inside a tool-call block comes back with **empty content**.

## Results

Measured on one DGX Spark (GB10) with recipe v3 defaults, the official checkpoint, no tools declared, patch off vs on. Where the arms are compared across rounds, the order was off, on, on, off, so slow drift cancels.

### The author's own numbers (a different workload, not repeated by me)

| | off | on |
| --- | ---: | ---: |
| First agent replies with no code block (834) | 385 (46.2%) | 18 (2.2%) |
| Code that ran with no error | 445 / 449 | 802 / 816 |
| 40 AppWorld tasks, 1 seed | 27 pass | 29 pass (not significant) |
| Median reply time | 6.66 s | 6.57 s |

### Short agent tasks (15 tasks, sampled)

| Prompt variant | off | on |
| --- | ---: | ---: |
| A | 76% | 95% |
| B | 91% | 99% |

Dead turns roughly halved. Ordinary chat, tools-declared requests, streaming, greedy outputs and speed showed no change in my checks.

### Long sessions (the strongest test)

Eight sessions per round, 24 checkpoints each, up to about 47k tokens of history, temperature 0.85, top-p 0.95. Each checkpoint applies 14 new orders plus status, stock, price and tier changes to a small inventory and orders system through a Python REPL, then answers a question. It is graded on exact system state **and** the submitted answer. Replies come from the model through a REPL object, with up to three replies per checkpoint.

| Round | Patch | Checkpoints passed (of 192) | Late half (of 96) | Replies with no runnable code |
| --- | --- | ---: | ---: | ---: |
| 1 | off | 3 | 3 | 74% (422 of 571) |
| 2 | on | 66 | 47 | 17% (94 of 556) |
| 3 | on | 64 | 33 | 16% (86 of 542) |
| 4 | off | 0 | 0 | 95% (547 of 576) |

Pooled: **3 of 384** checkpoints passed with the patch off against **130 of 384** with it on. No session did worse with the patch than its counterpart without it, apart from ties at zero. There were no aborts and no API errors in any round.

## Pros and cons

**Pros**

- Large, repeatable gain wherever a client reads code fences and sends no tools.
- Reader-side only: the model and its tokens are unchanged, and requests that declare tools are untouched.
- One switch (`TF_INKLING2_STRAY_CALLS=0`) restores the old behaviour exactly.
- No speed change and no regressions found in chat, tools-declared requests, streaming or greedy outputs.

**Cons**

- It does not fix the habit: even with the patch, only about a third of long-session checkpoints pass.
- Some rescued calls are still wrong code or never run.
- A reply cut off inside a tool-call block comes back empty.
- The long-session "off" arm sits near a floor and varied a lot between rounds (74% vs 95% dead replies), so quote the size of the gap loosely; the direction is not in doubt.
- The author's 1,467 Zig unit tests were not re-run here, because the runtime image has no Zig compiler. The behaviour above was measured on the running server.

The test harness for the long-session check is not part of this repository.
