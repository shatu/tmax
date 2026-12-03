# Running Evals

This document is the end-to-end guide to running agentic terminal/coding-task
evaluations in `tmax`. It covers the mental model, the launch paths
(Beaker and local/direct), the available datasets and agents, how models are
served and selected, where results land, and how to analyze them.

If you only want the Beaker-against-vLLM recipe, see
[`scripts/beaker/README.md`](../scripts/beaker/README.md). This document is the
superset.

---

## 1. Mental model

Every eval in this repo is the same shape, regardless of how it is launched:

```
            ┌─────────────────────────────────────────────────────┐
            │                   harbor run                         │
            │                                                      │
  dataset ──┼─▶ for each task:                                     │
  (tasks)   │     1. spin up an isolated SANDBOX (the --env)       │
            │     2. an AGENT drives a MODEL, issuing shell        │
            │        commands inside the sandbox                   │
            │     3. a VERIFIER runs the task's tests → REWARD     │
            │                                                      │
            └───────────────────────────┬─────────────────────────┘
                                         │
                                   jobs/<job-name>/   (per-trial results)
```

**harbor** is the test harness (the runner behind Terminal-Bench). `tmax`
depends on it as a package
([`pyproject.toml`](../pyproject.toml)) and adds custom **agents**, **launch
scripts**, and **analysis tooling** on top. We never modify harbor's source in
git — instead we patch its installed package at runtime where needed (see
[§8 Troubleshooting](#8-resuming-cleaning-and-troubleshooting)).

### Vocabulary

| Term | Meaning |
|---|---|
| **task** | One benchmark problem: a Dockerfile/environment + instruction + verifier tests. |
| **trial** | One `(task, attempt)` pair. Lives at `jobs/<job>/<trial_name>/`. |
| **attempt / `-k`** | How many independent trials to run per task (for pass@k). |
| **agent** | The scaffold that turns a model into a tool-using loop (e.g. `Vanillux2Agent`). |
| **environment / sandbox** | Where the agent's shell commands actually execute (`--env docker` or `--env daytona`). |
| **model** | The LLM being graded. Served either by a self-hosted vLLM or a hosted API. |
| **verifier** | Task-supplied tests that produce a `reward` (typically 0.0 / 1.0). |
| **job** | One full run over a dataset, named with `--job-name`, written to `jobs/<job-name>/`. |

### The two independent axes

The single most important thing to understand is that **"where the agent runs"**
and **"where the model runs"** are *independent* choices. Almost all confusion
about these scripts comes from conflating them.

1. **Sandbox backend** — harbor's `--env` flag:
   - `--env docker`: containers via `docker compose` on the local machine.
     In our Beaker jobs this is **podman** masquerading as Docker (see below).
   - `--env daytona`: each task runs in a fresh, fully-managed **cloud
     sandbox** from [Daytona](https://www.daytona.io/). Requires
     `DAYTONA_API_KEY`. No local container runtime needed.

2. **Model serving** — chosen by the `--model` string (a
   [litellm](https://docs.litellm.ai/) identifier):
   - **Self-hosted vLLM**: `--model hosted_vllm/<served-name>` plus
     `--agent-kwarg api_base=http://host:port/v1`. Used to grade your own
     trained checkpoints.
   - **Hosted API**: `--model anthropic/claude-sonnet-4-...`,
     `--model openai/gpt-4o`, `--model gemini/gemini-3-flash-preview`, etc.
     Requires the matching `*_API_KEY`.

Any sandbox can be paired with any model source. The launch scripts just bundle
common combinations.

---

## 2. Choosing a launch path

There are two ways to launch a run. Pick based on **where you are** and **what
you're evaluating**.

| Path | Script(s) | Sandbox | Typical model | Use when |
|---|---|---|---|---|
| **Beaker** | [`beaker_configs/launch_eval.sh`](../beaker_configs/launch_eval.sh) | podman (in-job) | self-hosted vLLM (your checkpoint) | Iterating on a checkpoint at AI2; you want model + sandboxes in one GPU job. |
| **Local / direct** | [`beaker_configs/run_eval_local.sh`](../beaker_configs/run_eval_local.sh) or `uv run harbor run ...` | local Docker (default) **or** Daytona | API or vLLM | Quick smoke tests on a dev VM with a real Docker daemon, or any direct harbor run. |

A useful rule of thumb that mirrors how this repo is actually used day to day:

- **Dev loop on Beaker** → Beaker + podman + in-job vLLM. Fast, self-contained,
  but the podman path carries a stack of compatibility patches and is therefore
  somewhat brittle.
- **Dev loop on a VM** → `run_eval_local.sh` against a real Docker daemon, or a
  direct `uv run harbor run`. Good for quickly smoke-testing an agent + model
  before committing to a full Beaker job.
- **Daytona** → clean, isolated cloud sandboxes (harbor `--env daytona`), useful
  when you have no local container runtime; requires a `DAYTONA_API_KEY`.

---

## 3. Path A — Beaker against a local vLLM

This is the canonical way to evaluate **your own trained checkpoint**: a single
Beaker task allocates N GPUs, serves the model with vLLM on `localhost`, brings
up podman + harbor, and runs a dataset against it. Results land on weka.

### Quickstart

```bash
./beaker_configs/launch_eval.sh allenai/open_instruct_dev \
    --revision sft_qwen3_4b_tmax_4node \
    --name sft-4b \
    --dataset terminal-bench@2.0
```

This submits an 8-GPU Gantry job that runs
[`scripts/beaker/run_eval_in_job.sh`](../scripts/beaker/run_eval_in_job.sh)
inside the container. Results end up at:

```
/weka/oe-adapt-default/$USER/tmax-eval/<job-name>/jobs/<job-name>/
```

> The quickstart uses the **default `Vanillux2Agent`** (see [§6](#6-agents)). A
> verified small-scale run on Qwen3.5-4B — the sample dataset on one GPU — looks
> like:
>
> ```bash
> DOCKER_PAT_SECRET=<user>_DOCKER_PAT ./beaker_configs/launch_eval.sh Qwen/Qwen3.5-4B \
>     --name qwen35-4b-vanillux2 \
>     --agent Vanillux2Agent:Vanillux2Agent \
>     --tool-call-parser qwen3_xml \
>     --model-provider openai \
>     --gpus 1 --dataset terminal-bench-sample@2.0 --max-model-len 32768 \
>     --workspace ai2/oe-agents
> ```
>
> `launch_eval.sh` references an `HF_TOKEN` and a `*_DOCKER_PAT` secret in the
> target workspace; set `DOCKER_PAT_SECRET` to your own (e.g.
> `<user>_DOCKER_PAT`). Keep a run small with `--n-tasks N` (first N tasks)
> and/or the `terminal-bench-sample@2.0` dataset. Verify the launched spec
> with `beaker experiment spec <EXP_ID> --format json`.

### What the in-job script does (in order)

From [`run_eval_in_job.sh`](../scripts/beaker/run_eval_in_job.sh):

1. Optionally `git clone` the tmax repo at a SHA (or use the Gantry-provided
   checkout).
2. `apt-get install` podman + helpers; install the Docker Compose v2 CLI plugin
   (harbor shells out to `docker compose`, which talks to podman's socket).
3. Write `/etc/containers/containers.conf` (host netns/ipc/uts, `userns=auto:size=65536`, crun, cgroups disabled).
4. `uv sync`, then **patch harbor's installed package** for podman compat
   (host networking in the compose file, world-writable bind-mount dirs, drop
   `--rmi all` from compose-down to avoid Docker Hub rate limits).
5. `source scripts/setup_podman_harbor.sh`: `mknod /dev/net/tun`, create the
   aardvark-dns dir, start `podman system service` on `/tmp/podman.sock`, export
   `DOCKER_HOST`.
6. Authenticate to Docker Hub for task-image pulls (from the `DOCKER_PAT` beaker
   secret): both `docker login` **and `podman login`**. The podman login is
   essential — harbor pulls via the podman socket, and podman reads creds from
   `containers/auth.json`, *not* `~/.docker/config.json`, so a `docker login`
   alone leaves pulls anonymous → the shared-IP unauthenticated rate cap
   (`toomanyrequests`) once jobs co-locate. If `--mirror-url` is set,
   `setup_dockerio_mirror` also points podman at a docker.io pull-through cache
   (co-located jobs then pull over the local network; authenticated docker.io is
   the fallback if the mirror is down).
7. Launch vLLM in the background (`uvx vllm==$VLLM_VERSION serve ...`) and poll
   `/v1/models` for up to 30 min.
8. `uv run harbor run --env docker --model hosted_vllm/$SERVED_MODEL_NAME --agent-kwarg api_base=...`.
9. `scripts/compute_stats.py` → `stats.txt` + `metrics.json`.
10. Copy `jobs/$JOB_NAME/` to `$RESULTS_DIR` on weka.

### Key flags

`./beaker_configs/launch_eval.sh <model_path> [options]` — full list with
`--help`. Most-used:

| Flag | Default | Notes |
|---|---|---|
| `<model_path>` | (required) | HF id or a weka path the image can read. |
| `--revision REV` | `main` | vLLM `--revision` + `--tokenizer-revision`. |
| `--name NAME` | `basename(model_path)` | vLLM `--served-model-name`; drives `JOB_NAME`. |
| `--gpus N` / `--tp N` / `--dp N` | `8` / gpus / `1` | GPU + parallelism. |
| `--dataset DS` | `terminal-bench@2.0` | See [§5 Datasets](#5-datasets). |
| `--dataset-path DIR` | unset | Run a local dataset dir via harbor `--path` (overrides `--dataset`). For off-registry sets like [TerminalBench 2.1](#off-registry-datasets-eg-terminalbench-21); dir must be under a mounted weka fs. |
| `--mirror-url HOST:PORT` | unset | docker.io pull-through mirror(s) for task-image pulls; avoids Docker Hub rate limits under co-located jobs. Falls back to authenticated docker.io if down. |
| `--agent IMPORT_PATH` | `Vanillux2Agent:Vanillux2Agent` | `module:Class` (e.g. `Vanillux2Agent:Vanillux2Agent`) **or** a harbor built-in name (`mini-swe-agent`, `swe-agent`, `terminus-2`, `oracle`). See [§6](#6-agents). |
| `--model-provider PROV` | per agent type | litellm provider prefix: `hosted_vllm` for `swe-agent`, `openai` otherwise. Use `openai` for Vanillux2Agent / built-ins. |
| `--n-concurrent N` | `8` | Parallel trials. |
| `--n-attempts N` | `1` | harbor `-k`. |
| `--n-tasks N` | all | Run only the first N tasks of the dataset (harbor `--n-tasks`). |
| `--harbor-env ENV` | `docker` | Harbor backend; `daytona` installs `harbor[daytona]` and wires `DAYTONA_API_KEY`. |
| `--gateway URL` | unset | Run task containers on a LiteRegistry Podman fleet (`--harbor-env literegistry`). See [LiteRegistry fleet](#task-containers-on-a-literegistry-fleet---gateway). |
| `--override-cpus/-gpus/-memory-mb/-storage-mb`, `--*-timeout-multiplier` | unset | Pass-through Harbor resource/timeout overrides (`HARBOR_OVERRIDE_*` / `HARBOR_*_TIMEOUT_MULTIPLIER`). |
| `--docker-image IMG` / `--image IMG` | `shashankg/tmax-vllm-eval_latest` | Public Docker image vs. a Beaker image/ID (each clears the other). A Beaker image name is resolved to its ID at launch, and `eval_meta.json` records name, ID and description. The default is built from [`scripts/beaker/Dockerfile.vllm_eval`](../scripts/beaker/Dockerfile.vllm_eval) by [`build_vllm_eval_image.sh`](../scripts/beaker/build_vllm_eval_image.sh), which also pushes a permanent `tmax-vllm-eval_<commit>`; both descriptions name the build commit. It replaced `hamishivi/tmax-eval-interactive` (2026-11-06), which still works with `--image`. |
| `--max-model-len LEN` | unset | vLLM context length. Pass `32768` for Qwen3.5 so the 262k default KV cache fits one GPU and vLLM actually starts. |
| `--hf-config-path DIR` | unset | vLLM `--hf-config-path`: `config.json` from DIR, weights from the model repo. Text-only Qwen3.5 exports (`Qwen3_5ForCausalLM`, e.g. `TMaxxx/tmax-9b-v1.1`) don't load on vLLM 0.19.1 (registered from 0.27); their weights are named like the multimodal checkpoints', so a `Qwen3_5ForConditionalGeneration` config (e.g. `allenai/tmax-9b`'s) plus `--language-model-only` serves them. See [Text-only Qwen3.5 checkpoints](#text-only-qwen35-checkpoints-on-vllm-0191). |
| `--tool-call-parser P` | `hermes` | vLLM tool parser. **Use `qwen3_xml` for Qwen3.5 with structured-tool agents** (Vanillux2Agent); `hermes` silently drops its tool-calls. |
| `--reasoning-parser P` | none | vLLM reasoning parser. Use `qwen3` for Qwen3 reasoning models so `<think>…</think>` is split out of the visible response. |
| `--cluster` / `--workspace` / `--priority` / `--budget` | see script | Beaker placement. |
| `--results-dir DIR` | `/results` (Gantry → weka) | Where to copy `jobs/`. |
| `--repo-ref REF` | current HEAD SHA | **Must be pushed** to the remote. |

> ⚠️ Gantry submits a git SHA, not your working tree. Commit and push first, or
> pass `--repo-ref`. The script warns if the SHA isn't on a remote branch.

### Throughput: what sets an eval's wall clock

An eval is bound by how many trials run at once, not by the model. Measured on
tmax-4b, k=5, 2 H100s (vLLM tp1 dp2), `--n-concurrent 16` (01M8TW5P TB Lite,
01M8TW5Z TB2.1):

| | TB Lite | TB2.1 |
|---|---|---|
| trial-minutes in the whole eval | 1,942 | 2,219 |
| wall clock, first trial to last | 2.41 h | 2.77 h |
| ÷16 / ÷64 / ÷128 concurrency | 121 / 30 / 15 min | 139 / 35 / 17 min |
| longest single trial | 29 min | 68 min |
| model call p50 / p90 | 3.3 s / 14.6 s | 3.0 s / 14.2 s |
| share of agent time: model / bash | 63% / 37% | 67% / 33% |

Environment setup is 3-4% of trial time and the verifier 6-20%, so a faster
sandbox backend barely moves a trial; running more of them at once does. With
the queue drained, the wall clock approaches the longest trial.

Vanillux2Agent supports high concurrency in two ways, adapted from
shatu/miles#12 (which pins a trial to a gateway-routed engine with
`X-Session-ID`; we have no inference gateway, so the agent picks the rank):

* **Native async model calls** (`litellm.acompletion`). The agent used to wrap
  `litellm.completion` in `asyncio.to_thread`, and the default executor has
  `min(32, cpus + 4)` threads, so beyond ~32 calls in flight the rest waited
  for a thread.
* **One DP engine per trial.** Each turn resends the whole conversation. A
  server with `--dp > 1` balances requests by queue length, so a trial's
  turns land on different engines and the prefix cached by the previous turn
  is on the wrong one. `run_eval_in_job.sh` exports `EVAL_DP_SIZE=$DP_SIZE`;
  the agent pins each trial to the least-loaded rank when it starts and sends
  `X-Data-Parallel-Rank` on every call. vLLM (0.19.1) and SGLang (0.5.21) both
  route on that header. Not an agent kwarg, so `config.json` and resume are
  unchanged.

  Replaying recorded tmax-4b TB Lite trajectories (12 turns each, recorded
  bash times between calls) against vLLM 0.19.1 tp1 dp2 on 2 L40S, old agent
  vs new, same trials, prefix cache reset between runs:

  | concurrent trials | prefix-cache hit | model call p50 / p90 | replay wall | prompt tokens per engine |
  |---|---|---|---|---|
  | 16, old | 67% | 6.0 / 10.6 s | 882 s | 3.3M / 3.2M |
  | 16, new | 81% | 5.6 / 9.7 s | 875 s | 3.4M / 2.9M |
  | 64, old | 31% | 18.9 / 43.1 s | 902 s | 7.0M / 14.4M |
  | 64, new | 78% | 11.3 / 22.3 s | 730 s | 6.9M / 6.5M |

  At 64 the old path's cache hits collapse and one engine gets twice the
  work; pinning keeps both near the 16-trial level.

### Task containers on a LiteRegistry fleet (`--gateway`)

`--gateway URL` runs each trial's container on a LiteRegistry Podman fleet
instead of podman inside the eval job
([`scripts/beaker/literegistry_env.py`](../scripts/beaker/literegistry_env.py),
adapted from shatu/miles#12). The job then runs only vLLM and harbor, so
`--n-concurrent` is no longer bounded by the node's CPUs, disk and podman, and
the job skips podman, compose, the registry mirror and the Docker Hub login.

```bash
./beaker_configs/launch_eval.sh allenai/tmax-4b --gpus 2 --tp 1 --dp 2 \
    --gateway http://jupiter-cs-aus-483.reviz.ai2.in:29689 \
    --dataset-path /weka/oe-adapt-default/shashankg/datasets/openthoughts-tblite-2.0-prebuilt \
    --n-concurrent 64 --n-attempts 5 ...
```

The gateway above was live on 2026-12-02 (literegistry 1.0.61, ~384 `podman`
replicas × 8 sessions, per-container 16g memory / 2048 pids, pasta network);
fleets move, so check `curl $GW/v1/models` first. Both `launch_eval.sh` and
the job check that the gateway has replicas of `--literegistry-service`
(default `podman`).

Requirements: tasks with a prebuilt `[environment] docker_image` (TB2.1, the
prebuilt TB Lite copy; the fleet cannot build Dockerfiles), and an agent that
runs in the harbor process (`Vanillux2Agent`, `oracle`). Built-in agents run
inside the task container and call the model at the job's localhost, which a
fleet container can't reach; the job refuses them.

How a trial differs from the docker path:

| | docker (podman in the job) | `--gateway` |
|---|---|---|
| network | host netns (or `--network-mode pasta`) | own netns per container (pasta) |
| memory / pids | unlimited (`cgroups="disabled"`) | fleet's per-container limit (16g / 2048) |
| task cpus/memory | not applied | not applied |
| commands > 128 KiB | fail with E2BIG | work (sent on stdin) |
| exec timeout | raises; command keeps running in the container | raises; command killed |
| image entrypoint | runs | runs |

The fleet worker runs commands in a login shell, whose `/etc/profile` resets
`PATH` on Debian/Ubuntu images, and its sessions see the worker's `/proc`, so
`/proc/1` is not the task container. The environment handles both: each exec
re-applies podman exec's environment (the image's `ENV`), and the image
WORKDIR comes from the session's own PID 1, found by pid namespace.
Commands with no timeout (harbor runs the tests that way) or one over 280 s
run detached in the container, under job control: a plain background job would
start with SIGINT and SIGQUIT ignored, which made TB2.1 cancel-async-tasks
fail for every solution (its tests SIGINT a subprocess) before 2026-12-03.
`scripts/beaker/test_literegistry_env.py` checks these against a live gateway.

Validated 2026-12-02 with harbor's oracle on the fleet: TB Lite
acl-permissions-inheritance, auth_token_race_condition,
build-system-task-ordering (`-wd` image), hydra-debug-slurm-mode (WORKDIR
/app/src), sales-data-csv-analysis (/home/model) all 1.0; TB2.1 fix-git,
configure-git-webserver, git-multibranch and mailman 1.0 (the last three are
impossible under host networking), build-cython-ext 0 (0 on our podman paths
too). Environment setup 2-35 s per trial.

### Running the podman path locally

If you're on a node that already has podman, you can skip Beaker:

```bash
source scripts/setup_podman_harbor.sh    # runtime fixes + DOCKER_HOST
uv run harbor run --dataset terminal-bench@2.0 --agent oracle --env docker
```

Note: the sourced script does **not** apply the harbor source patches — those
must be reapplied after every `uv sync` (see
[`scripts/beaker/README.md`](../scripts/beaker/README.md#harbor-source-patches)).

### Mirroring the Beaker pipeline locally with real Docker (`run_eval_local.sh`)

[`beaker_configs/run_eval_local.sh`](../beaker_configs/run_eval_local.sh) is a
local smoke-test mirror of `run_eval_in_job.sh` for a dev VM that has a **real
Docker daemon** (not podman, not Daytona). It serves vLLM on one GPU, applies
the `network_mode: host` patch, and runs harbor `--env docker`. Defaults to
`mini-swe-agent` + `Qwen/Qwen3.5-4B`, 2 tasks.

```bash
./beaker_configs/run_eval_local.sh Qwen/Qwen3.5-4B --n-concurrent 1 --task fix-git
```

Two realities differ from Beaker (where podman runs *inside* the job container,
so `localhost` and the verifier writes both just work):

- **Sibling-container networking.** With the host Docker daemon, harbor's task
  containers are *siblings* of your dev-VM container; `network_mode: host` puts
  them on the **real host** netns, so `localhost:$VLLM_PORT` does **not** reach a
  vLLM running inside your container. For SWE-style **in-container** agents, point
  the agent at your container's docker-bridge IP (`hostname -i`, e.g.
  `172.17.0.4`) — `run_eval_local.sh` does this automatically. `Vanillux2Agent`
  runs host-side, so `localhost` works for it.
- **Verifier patches → rewards.** Producing `reward.txt` needs harbor's
  verifier/oracle/paths chmod patches (which `run_eval_in_job.sh` applies but
  `run_eval_local.sh` does not by default). Without them the agent still runs to
  completion but the trial ends in `RewardFileNotFoundError` (empty `verifier/`
  dir). Apply those three patches manually to confirm rewards locally, or just
  run on Beaker.

Prereqs: a running Docker daemon **and** the `docker compose` v2 CLI plugin
(harbor shells out to `docker compose`; on AI2 dev VMs
[`beaker-utils/interactive/set_dev_vm.sh`](https://github.com/shatu/beaker-utils)
installs it). `run_eval_local.sh` installs the plugin if it's missing.

**Docker Hub auth (local).** Task images come from Docker Hub, so the script
authenticates the same way as the Beaker path: it resolves a PAT from
`$DOCKER_PAT` (else reads the `DOCKER_PAT_SECRET` beaker secret via the beaker
CLI, default `shashankg_DOCKER_PAT`), runs `docker login -u $DOCKERHUB_USERNAME`
(default `shashankg209`), and **hard-aborts on failure — no anonymous fallback**.
It also neutralizes a broken `credsStore` (e.g. the VS Code dev-containers
helper, which otherwise makes `docker login` fail to persist and turns every
pull into `unauthorized`). To use a different account, set `DOCKERHUB_USERNAME`
+ `DOCKER_PAT` (or `DOCKER_PAT_SECRET`).

---

## 4. Local / direct harbor runs

Beyond the `run_eval_local.sh` mirror documented in [§3](#3-path-a--beaker-against-a-local-vllm),
you can invoke `uv run harbor run` directly from any machine with the relevant
sandbox backend. This is the path used for ad-hoc smoke tests and for evaluating
locally-generated RL datasets.

A direct invocation looks like:

```bash
# API model against Daytona cloud sandboxes
export DAYTONA_API_KEY=... ANTHROPIC_API_KEY=...
uv run harbor run \
    --dataset terminal-bench@2.0 \
    --agent mini-swe-agent \
    --model anthropic/claude-sonnet-4-5 \
    --env daytona --n-concurrent 8

# Self-hosted vLLM checkpoint against a local Docker daemon
source scripts/setup_podman_harbor.sh    # if using podman; skip for real Docker
uv run harbor run \
    --dataset terminal-bench-sample@2.0 \
    --agent Vanillux2Agent:Vanillux2Agent \
    --model openai/my-checkpoint \
    --agent-kwarg api_base=http://localhost:8008/v1 \
    --env docker
```

The `--env` flag selects the sandbox backend (`docker` / `daytona`) and the
`--model` prefix selects the model source (see [§7 Models](#7-models-outputs-and-result-analysis)).
To restart only the trials that failed with a transient Daytona error, use
`harbor jobs resume --job-path jobs/<job-name> --filter-error-type DaytonaError`.

### Evaluating on a generated RL dataset

[`scripts/run_rldata_claude.sh`](../scripts/run_rldata_claude.sh) (and
`run_rldata_claude_test.sh` for a 10-task subset) run the `terminus-2` agent
over a locally-generated task set. Convert tasks to harbor format first:

```bash
uv run python rl_data/scripts/analyze/convert_to_harbor.py \
    --src rl_data/output/tasks_skill_tax_20260401_10k \
    --dst rl_data/output/tasks_skill_tax_20260401_10k_harbor
```

then `bash scripts/run_rldata_claude.sh` (or `_test.sh` for a 10-task subset;
the test script supports `ENV=docker` if you have a local daemon). Note these
use harbor's `--path <dir>` (a local dataset) rather than `--dataset <name>`.

---

## 5. Datasets

Selected with `--dataset <name>@<version>` (downloaded/cached by harbor) or
`--path <dir>` (a local harbor-format dataset).

| Dataset | What it is |
|---|---|
| `terminal-bench@2.0` | Terminal-Bench 2.0 — the primary terminal-task suite (~89+ tasks). |
| `terminal-bench-sample@2.0` | Tiny sample slice for smoke tests. |
| `terminal-bench-pro@1.0` | Harder Terminal-Bench Pro tasks. |
| `openthoughts-tblite@2.0` | OpenThoughts "TB-lite" lightweight terminal tasks. |
| `swebench-verified@1.0` | SWE-Bench Verified — 500 real GitHub issue fixes. **Verified working 2026-08-14**; launch it with [`launch_swebench_eval.sh`](#swe-bench-verified), not by hand. |
| `terminal-bench-2-1` (via `--dataset-path`) | TerminalBench 2.1 — 89 revised tasks; off the pinned registry, run from a local dir (see [Off-registry datasets](#off-registry-datasets-eg-terminalbench-21)). |
| local `--path` | Your own converted task set (e.g. generated RL data). |

Restrict to specific tasks with repeated `--task-name <task>` (e.g. to pin a
fixed subset like the seeds in
[`scripts/swebench100_tasks.txt`](../scripts/swebench100_tasks.txt)).

> **Where dataset names come from.** Slugs aren't hardcoded in harbor — they
> resolve against a remote registry
> (`https://raw.githubusercontent.com/laude-institute/harbor/main/registry.json`,
> see `harbor/models/registry.py`). The catalog is much larger than the table
> above (aider-polyglot, livecodebench, gaia, swebenchpro, …); browse it at
> [hub.harborframework.com](https://hub.harborframework.com) or by reading
> `registry.json`. The table only lists the datasets `tmax`'s scripts actually
> use; all five were confirmed present in the registry. Because the set is
> registry-driven it can change upstream — the `@version` pin guards against
> content drift but not against a dataset being renamed or removed.
>
> **The registry is fetched LIVE, not pinned.** harbor 0.6.6 reads
> `raw.githubusercontent.com/laude-institute/harbor/main/registry.json` at run
> time, so it resolves whatever is on `main` today — including
> `swebench-verified@1.0` (500 tasks, downloads in ~25 s). Do not assume a slug
> is unavailable just because the harbor pin is old; check the registry.
>
> To list every `name version` in the live registry yourself:
>
> ```bash
> curl -fsSL "https://raw.githubusercontent.com/laude-institute/harbor/main/registry.json" \
>   | python3 -c "import sys, json; [print(x['name'], x.get('version')) for x in json.load(sys.stdin)['datasets']]"
> ```
>
> Confirm the registry URL harbor actually uses (in case it changes):
>
> ```bash
> uv run python -c "from harbor import constants; print(constants.DEFAULT_REGISTRY_URL)"
> ```

### Off-registry datasets (e.g. TerminalBench 2.1)

The harbor 0.6.6 registry exposes only `terminal-bench@2.0` *of the TB family*
(it resolves plenty of other slugs — see the note above; the registry is fetched
live from `main`, not pinned).
**TerminalBench 2.1** (`terminal-bench/terminal-bench-2-1`, 89 revised tasks)
exists only on the *current* hub ([hub.harborframework.com](https://hub.harborframework.com)),
which the pinned harbor can't resolve — but its tasks use the same
`task.toml`+`environment/` format and prebuilt `alexgshaw/*` images as 2.0, so our
harbor runs them unchanged from a **local directory**. No harbor upgrade required.

1. **Download once** with a newer harbor as the resolver (the ref is namespaced;
   a bare `terminal-bench-2-1` 404s). Put it on a weka fs the Beaker jobs mount —
   `oe-adapt-default` is mounted by default:

   ```bash
   uvx harbor==0.18.0 datasets download terminal-bench/terminal-bench-2-1 \
     -o /weka/oe-adapt-default/shashankg/datasets --export
   # -> /weka/oe-adapt-default/shashankg/datasets/terminal-bench-2-1/<task>/  (89 dirs)
   ```

2. **Run it** with `--dataset-path <dir>` — a launcher flag on `launch_eval.sh`,
   `run_eval_in_job.sh`, and `run_eval_local.sh` that makes harbor use `--path`
   instead of `--dataset`. Everything else (agent, parser, provider,
   `--language-model-only`, mirror, k, context) is identical to a 2.0 run:

   ```bash
   ./beaker_configs/launch_eval.sh allenai/tmax-4b \
     --dataset-path /weka/oe-adapt-default/shashankg/datasets/terminal-bench-2-1 \
     --agent Vanillux2Agent:Vanillux2Agent --model-provider openai \
     --tool-call-parser qwen3_xml --language-model-only \
     --gpus 1 --max-model-len 65536 --n-attempts 5 --cluster ai2/jupiter \
     --workspace ai2/oe-agents
   ```

   The directory must live under a weka mount the job has (`launch_eval.sh`
   mounts `oe-adapt-default`). To move any existing eval onto 2.1, just swap
   `--dataset terminal-bench@2.0` for the `--dataset-path` above.

### Text-only Qwen3.5 checkpoints on vLLM 0.19.1

Qwen3.5 checkpoints come packaged two ways with the same weights
(`model.language_model.*` + `lm_head`, no vision tensors):

| Packaging | Example | vLLM 0.19.1 |
|---|---|---|
| `Qwen3_5ForConditionalGeneration` wrapping a `qwen3_5_text` config | `allenai/tmax-9b` | Loads; `--language-model-only` skips the (absent) vision tower |
| Bare `qwen3_5_text` config as `Qwen3_5ForCausalLM` | `TMaxxx/tmax-9b-v1.1` | Fails: `Invalid type of HuggingFace config ... Qwen3_5TextConfig` (the class is registered from vLLM 0.27, which needs CUDA 13 torch) |

Serve the second kind with a wrapper config via `--hf-config-path` (weights still
come from the HF repo, so `eval_meta.json` records its commit). A ready one for
the 9B lives at `/weka/oe-adapt-default/shashankg/models/hf-configs/tmax-9b-v1.1-vllm0.19` (tmax-9b's `config.json`):

```bash
./beaker_configs/launch_eval.sh TMaxxx/tmax-9b-v1.1 \
  --hf-config-path /weka/oe-adapt-default/shashankg/models/hf-configs/tmax-9b-v1.1-vllm0.19 --language-model-only \
  --tool-call-parser qwen3_xml ...
```

SGLang (`--engine sglang`) has the opposite problem: it serves the bare text
config but tries to load an image processor for the wrapper, which these repos
don't ship.

### SWE-bench Verified

Runs on the stock harness with **no code changes**. Use the dedicated wrapper —
it pins the flag combination and preflights the mirror:

```bash
# full 500-task run, k=5
./beaker_configs/launch_swebench_eval.sh allenai/tmax-9b --mirror-url auto

# 5-task smoke
./beaker_configs/launch_swebench_eval.sh allenai/tmax-4b --mirror-url auto \
    --n-tasks 5 --gpus 1 --n-attempts 1
```

`--mirror-url auto` derives the *current* mirror node from the Beaker registry
workload and aborts unless it serves a real swebench manifest. Never hardcode a
mirror host — they move constantly.

**How it differs from terminal-bench, and why that matters:**

| | terminal-bench 2.0 | swebench-verified 1.0 |
|---|---|---|
| Tasks | 89 | 500 |
| Unique images | 89 (~9 GB total) | **500 (1:1, no sharing)** — ~618 GiB compressed, **~1.5 TB on disk** |
| Image source | `alexgshaw/*` | `docker.io/swebench/sweb.eval.x86_64.<instance>:latest`, all prebuilt & public — nothing is built locally |
| Image retention | fine to keep | **must** delete per trial (harbor stock `--rmi all`) or the node fills and wedges |

Consequences baked into the tooling:

* `run_eval_in_job.sh` keeps harbor's stock `compose down --rmi all` by default.
  The old always-drop behaviour is now opt-in via `HARBOR_KEEP_TASK_IMAGES=1`,
  and is only sane for small image sets like tb2's 89.
* Because every trial therefore re-pulls, a **live `MIRROR_URL` matters far more
  here than on tb2**. podman's fallback to Docker Hub is silent, so a dead mirror
  shows up as a slow run and a quietly LOW pass@k, not an error.
* **`--n-concurrent 12`** is validated. At 32, per-node podman/disk contention
  made ~45% of trials error out. To go faster, shard across jobs rather than
  raising concurrency on one node.
* Verification is real SWE-bench grading: the task's `tests/test.sh` writes
  `/logs/verifier/reward.txt` and a `report.json` with `FAIL_TO_PASS` /
  `PASS_TO_PASS` / `resolved`.

Reference points: tmax-4b scored pass@1 **0.60** on a 5-task smoke (0 errored
trials); a tmax-9b k=5 full run tracked ~**0.55** mean solve rate at ~1.4% error
rate. `scripts/compute_stats.py` is dataset-agnostic and works on the job dir,
but `scripts/beaker/combined_evals.py` has hardcoded tb21/tblite columns and does
**not** track swebench yet.

---

## 6. Agents

Agents live in top-level packages and are selected either by harbor's built-in
name (`--agent <name>`) or by import path (`--agent-import-path module:Class`).
Custom agents take `--agent-kwarg key=value` flags. For a deeper per-harness
breakdown (prompts, tool surfaces, the works-on-0.6.6 × provider × parser compat
matrix), see [Agent harnesses](agent_harnesses.md).

| Agent | Selector | Summary |
|---|---|---|
| **Vanillux2Agent** (default) | `Vanillux2Agent:Vanillux2Agent` | The `launch_eval.sh` default. Direct-LiteLLM port of the `rl_data` vanillux solver: same prompts/tool schema/truncation as the RL-data generator, but driven through harbor's environment. Uses **structured** litellm tool-calls → needs the right `--tool-call-parser` for the model and the `openai/` provider (see below). Runs **host-side** (only bash execs enter the sandbox). |
| **mini-swe-agent** | `mini-swe-agent` (built-in) | Harbor's lightweight SWE agent, installed inside the sandbox. Parses `bash` code blocks from plain text, so it is **independent of the tool-call parser**. Use the `openai/` provider. |
| **swe-agent** | `swe-agent` (built-in) | Upstream SWE-agent (Yang et al. 2024) inside the sandbox: bash + view/edit/submit tools. Uses `hosted_vllm/` + `hermes`. |
| **terminus-2** | `terminus-2` (built-in) | Harbor's built-in agent, used by the RL-data scripts. Uses the `openai/` provider; `qwen3_xml` is a safe parser default. |
| **oracle** | `oracle` (built-in) | Runs the task's reference solution; for sanity-checking infra (should score ~1.0). |

> **Tool-call parser & provider must match the agent.**
>
> | Agent kind | `--model-provider` | `--tool-call-parser` (Qwen3.5) |
> |---|---|---|
> | **Vanillux2Agent** (repo custom litellm agent, structured tool-calls) | `openai` | **`qwen3_xml`** |
> | `mini-swe-agent` (text bash blocks) | `openai` | any (`hermes` fine — parser-independent) |
> | `terminus-2` (built-in) | `openai` | `qwen3_xml` (safe default) |
> | `swe-agent` (SWE-agent in sandbox) | `hosted_vllm` | `hermes` |
>
> Qwen3.5 emits `<function=name><parameter=…>` XML; with the default `hermes`
> parser those tool-calls are **silently dropped**, so a structured-tool agent
> like **Vanillux2Agent** loops on "Format error" and gives up with ~0 useful
> steps. `qwen_xml` is **not** a valid parser name — use `qwen3_xml` (valid
> names include `hermes, qwen3_coder, qwen3_xml, …`). For provider: built-in
> agents and `Vanillux2Agent` use `openai/<served-name>` (+ `OPENAI_API_BASE` /
> `OPENAI_API_KEY=dummy`) on the Beaker vLLM path — that's the verified combo
> and what `launch_eval.sh` defaults via `--model-provider`. `swe-agent`
> instead addresses the vLLM as `hosted_vllm/<name>`. **Do not set
> `MSWEA_API_KEY`** for built-in agents — harbor's mini-swe-agent then forwards
> only that, skips `OPENAI_API_KEY`, and litellm reports "Missing credentials".

> The choice of agent matters for fairness — keep the harness fixed when
> comparing models, since different agents use different step/call limits and
> tool surfaces.

---

## 7. Models, outputs, and result analysis

### How `--model` is interpreted

`--model` is a litellm identifier. The prefix selects the provider and the
required key:

| `--model` prefix | Provider | Required env |
|---|---|---|
| `hosted_vllm/<name>` | self-hosted vLLM (also pass `--agent-kwarg api_base=...`) | — (or `OPENAI_API_KEY=dummy`) |
| `anthropic/...` | Anthropic API | `ANTHROPIC_API_KEY` |
| `openai/...` | OpenAI API | `OPENAI_API_KEY` |
| `gemini/...` | Google AI Studio | `GEMINI_API_KEY` |

For self-hosted vLLM, harbor's SWE-agent adapter also needs `OPENAI_BASE_URL`
set (litellm convention) — the in-job script exports both `OPENAI_API_BASE`
and `OPENAI_BASE_URL`.

> A self-hosted vLLM can be addressed two ways, and which one depends on the
> **agent**, not the server: SWE-agent agents use `hosted_vllm/<served-name>`,
> while built-in agents and `Vanillux2Agent` use `openai/<served-name>` (the
> installed harbor's litellm has no usable `hosted_vllm` path). `launch_eval.sh`
> picks the prefix from the agent type; override with `--model-provider`. See
> the parser/provider table in [§6](#6-agents).

### Output layout

A finished job writes `jobs/<job-name>/`. On the Beaker path it lives at
`/results/<job-name>/` in the result dataset of the job that finished the
eval.

```
jobs/<job-name>/
├── eval_meta.json              # WHAT eval this is (Beaker path; see below)
├── result.json                 # job-level: trial count, reward dist, errors
├── config.json                 # the resolved harbor config (presence = resumable)
├── lock.json                   # harbor's resolved trial list + task digests
├── stats.txt                   # compute_stats.py human summary  (Beaker path)
├── metrics.json                # compute_stats.py structured metrics (Beaker path)
├── vllm.log / vllm.tail.txt    # final segment's vLLM log
├── resume_log.txt              # one line per resume after a preemption
└── <task>__<rand>/             # one dir per trial
    ├── result.json             # task_name, verifier_result.rewards.reward, exception_info
    ├── agent/trajectory.json   # full rollout: messages, tool_calls, tool outputs (Vanillux2Agent)
    ├── agent/timing.json, agent/usage.json
    ├── verifier/test-stdout.txt
    ├── verifier/reward.txt
    ├── verifier/detailed_scores.json   # sub-scores + grader feedback (when the task emits it)
    ├── exception.txt
    └── trial.log
```

For the model, harbor's `config.json` records only `openai/<served-name>`, a
free-form alias. `eval_meta.json` (written by `scripts/beaker/eval_meta.py`)
fills that gap so a batch-downloaded job dir identifies itself:

- `model`: path, revision, and the HF commit SHA that revision resolved to
  when the eval started.
- `eval_env`: every `launch_eval.sh` setting, including vLLM version and
  parsers, max-model-len, TP/DP, dataset, agent, k, overrides and mirror.
- `vllm_cmd`, `harbor_cmd`: the exact commands that ran.
- `code`: the tmax commit and harbor version.
- `beaker`: workload/task/dataset ids.
- `segments`: one entry per Beaker job that worked on the eval (node, GPU
  model, start and finish time, harbor exit code, finished trials at start
  and end). Resumes after preemptions show up here.
- `image`: the job image as `launch_eval.sh` resolved it: name (e.g.
  `beaker:shashankg/tmax-vllm-eval_latest`), Beaker image ID, and description,
  which for our images names the commit it was built from.
- `gpu_types`: every GPU model across segments. It matters: on the same 8
  tblite tasks, tmax-9b on A100 (ai2/saturn) matched H100 mean reward but had
  11/40 `AgentTimeoutError`s vs 2/40, because trials run about 2x slower and
  hit time-tight agent limits.

Secret-looking agent env values are redacted.

### `compute_stats.py` — aggregate reward + pass@k

```bash
uv run python scripts/compute_stats.py jobs/<job-name>
uv run python scripts/compute_stats.py jobs/<job-name> --per-task
uv run python scripts/compute_stats.py jobs/<job-name> --json-output metrics.json
```

Reports mean reward ± std/SEM (treating each attempt index as an independent
run over the task set) and an unbiased **pass@k** for `k ∈ {1, min, max}`
attempts. See [`scripts/compute_stats.py`](../scripts/compute_stats.py).

### `compare_smoke_harnesses.py` — bash vs vanillux

Compares two harnesses on the same task set (intersection only), reporting
pass@1/pass@k, per-task wins/losses, exit-reason breakdowns, context-size
proxies, and token usage. See
[`scripts/analysis/compare_smoke_harnesses.py`](../scripts/analysis/compare_smoke_harnesses.py).

---

## 8. Resuming, cleaning, and troubleshooting

### Resume

If `jobs/$JOB_NAME/` exists with a `config.json`, you can resume with
`harbor jobs resume --job-path jobs/$JOB_NAME --filter-error-type DaytonaError`
(re-running only trials that failed with a transient Daytona error). The
`run_rldata_*.sh` wrappers do this automatically. To start fresh, change
`JOB_NAME` or delete the dir.

### Surviving Beaker preemption (automatic on the Beaker path)

Beaker gives eval jobs an 8h `min_runtime`. After that a job can be preempted
(SIGTERM, ~10s grace), and `auto_resume` starts a **new job** in the same task,
copying the preempted job's `/results` into it. That carry-over needs
auto-resume left on, so don't pass gantry's `--not-preemptible`. Long runs
(TB2.1/tblite at k=5, SWE-bench Verified at ~30h) used to lose everything at a
preemption, because harbor's state lived on local disk until the end.

`run_eval_in_job.sh` now does this by default (`EVAL_RESUMABLE=1`):

1. Harbor writes its job dir straight into `/results/$JOB_NAME` (symlinked
   from `jobs/$JOB_NAME`), so Beaker carries it into the replacement job.
2. Before `harbor run`, `scripts/beaker/eval_resume.py prepare` drops trials
   that were killed mid-write, cancelled, or failed with the agent's
   "Connection error" (the server was gone). It also rewrites the old job's
   random vLLM port (`api_base`, which is baked into `config.json`,
   `lock.json` and every trial config) to the new one.
3. The identical `harbor run` then keeps the finished trials and runs only
   the rest. Harbor refuses to resume if any other config field differs.

Verified on exp `01M6F95K86AXSSBJ6JB3ESWMFY` (12 tblite tasks, preempted 3
times). All 12 tasks finished once each, and the trials inherited from the
first job were byte-identical in the final result.

Each segment costs queue time plus ~10-20 min of setup, and reruns only the
trials that were in flight. `resume_log.txt` in the job dir records each
resume. `--no-resume` restores the old behaviour: harbor writes to local
disk, and the dir is copied to `/results` at the end.

### When the inference server dies mid-run

`run_eval_in_job.sh` watches the vLLM process while harbor runs. If it exits
(e.g. a crash), the remaining trials could only fail with "Connection error",
so the script prints the tail of the server log, stops harbor with SIGTERM
(as a preemption does) and exits 3, so the job fails instead of reporting a
low score. Only an exited process counts; a slow or stalled server is left
alone. The job dir keeps the finished trials, and a resume drops the ones
that hit the dead server.

Beaker then retries a failed job (`--retries`, default 2). A retry, like a
preemption, starts with the failed job's `/results`, so the eval resumes from
there (checked on exp `01M6FMCW4RD00RWSZ5F9QKGBTZ`: each of 5 retries saw the
previous jobs' files). A failure that repeats every time costs each retry's
queue and setup time; `--retries 0` turns retries off.

### Clean errored trials

To re-run errored trials selectively, delete them so harbor re-creates them:

```bash
./scripts/clean_errors.sh jobs/<job-name>                  # all errored trials
./scripts/clean_errors.sh jobs/<job-name> AgentTimeoutError # only this type
```

### Troubleshooting (podman/Beaker path)

The full failure-mode table lives in
[`scripts/beaker/README.md`](../scripts/beaker/README.md#where-to-look-when-something-goes-wrong).
Highlights:

| Symptom | Look at |
|---|---|
| `unknown shorthand flag: 'p' in -p` on `docker compose down` | Image lacks the compose plugin; the script auto-installs it — check network reachability. |
| `mknod` permission denied | Cluster doesn't grant `CAP_MKNOD`; use an image with `/dev/net/tun` pre-created. |
| vLLM never ready | `/tmp/vllm.log` (the in-job script tails it on failure). |
| All trials `RewardFileNotFoundError` | Harbor patches didn't apply — confirm the chmod patch in `harbor/agents/oracle.py`. |
| `setgroups 65534` | userns too small — confirm `auto:size=65536` in `containers.conf`. |
| Reward 0 across the board | Likely a real model/agent issue; inspect one trial's `agent/oracle.txt` + `verifier/test-stdout.txt`. |
| `toomanyrequests` from Docker Hub | Set the `DOCKER_PAT` secret (authenticated pull cap); `--rmi all` is already dropped. |
| Agent loops on "Format error", ~0 progress | Wrong tool parser for the model — pass `--tool-call-parser qwen3_xml` for Qwen3.5 + structured-tool agents (e.g. Vanillux2Agent) ([§6](#6-agents)). |
| litellm `Missing credentials` / `set OPENAI_API_KEY` | `MSWEA_API_KEY` is set (skips `OPENAI_API_KEY`), or wrong provider — use `--model-provider openai`, `OPENAI_API_KEY=dummy`, and unset `MSWEA_API_KEY`. |
| litellm `Connection error` (local real-Docker) | Agent used `localhost` but is a sibling container — use the dev-VM container's bridge IP (`run_eval_local.sh` handles it). |
| `'compose' is not a docker command` / `unknown flag: --project-name` (local) | Docker Compose v2 plugin missing — install it (`set_dev_vm.sh` / `run_eval_local.sh` do). |

### Common Daytona-path gotchas

- **Missing key**: `--env daytona` needs `DAYTONA_API_KEY`; the model needs its
  own `*_API_KEY`. Validate these up front.
- **Home-quota blowups**: harbor caches tasks under `~/.cache/harbor`; on
  quota-constrained machines symlink it to scratch (set `HARBOR_CACHE_TARGET`
  if your scratch path differs).

---

## 9. Prerequisites summary

| Path | Needs |
|---|---|
| Beaker | Beaker access + workspace; `HF_TOKEN` secret; `DOCKER_PAT` secret (recommended); weka mount; a **pushed** git SHA. |
| Local | A Daytona account/key (for `--env daytona`) **or** a local Docker/podman daemon + the `docker compose` v2 CLI plugin (for `--env docker` / `run_eval_local.sh`); the relevant model `*_API_KEY` (or `OPENAI_API_KEY=dummy` for self-hosted vLLM). |

All paths run through `uv` (`uv sync` / `uv run`), Python ≥ 3.12.
