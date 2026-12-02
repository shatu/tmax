#!/usr/bin/env bash
#
# Launch a single beaker task that:
#   1. spins up a vLLM server (or SGLang, --engine sglang) on the local GPUs
#      (8 by default)
#   2. configures podman + harbor (incl. the patches discovered while bringing
#      up harbor on the podman socket — see scripts/setup_podman_harbor.sh and
#      scripts/beaker/run_eval_in_job.sh)
#   3. runs `harbor run` on the chosen dataset against the local server
#   4. copies the resulting jobs/<name>/ tree to a /weka path you can fetch.
#
# Usage:
#   ./beaker_configs/launch_eval.sh <model_path> [options]
#
# Example:
#   ./beaker_configs/launch_eval.sh allenai/open_instruct_dev \
#       --revision sft_qwen3_4b_tmax_4node \
#       --name sft-4b-tb2 \
#       --gpus 8 \
#       --dataset terminal-bench@2.0
#
# Outputs (set via --results-dir, default below) end up on weka:
#   /weka/oe-adapt-default/${USER}/tmax-eval/<job-name>/jobs/<job-name>/
#
# Uses Beaker Gantry to submit the current git HEAD. The SHA must be pushed to
# the remote; local dirty changes are not included in the remote job.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

# --- defaults ----------------------------------------------------------------
REVISION="main"
SERVED_MODEL_NAME=""
HARBOR_MODEL_NAME=""
GPU_COUNT=8
CPU_COUNT=""                        # optional Beaker CPU request (gantry --cpus)
MEMORY=""                           # optional Beaker memory request (gantry --memory)
TP_SIZE=""
DP_SIZE=""
ENGINE="vllm"
VLLM_PORT=8008
VLLM_VERSION="0.19.1"
SGLANG_VERSION="0.5.21"
# The Beaker image --engine sglang runs in unless --image/--docker-image is given:
# the Miles image the TMax RL runs trained with (the exact sglang-miles build the
# rollout engines used) plus the vLLM eval image's podman stack
# (scripts/beaker/Dockerfile.sglang_eval).
SGLANG_BEAKER_IMAGE="${SGLANG_BEAKER_IMAGE:-shashankg/tmax-miles-sglang-eval-20261031}"  # hand-built (Dockerfile.sglang_eval @ 47a5342a); the next build via
                                    # build_sglang_eval_image.sh -> shashankg/tmax-sglang-eval_latest
IMAGE_SET=0
TOOL_CALL_PARSER=""                 # engine default: vllm hermes, sglang qwen3_coder
REASONING_PARSER=""                 # engine default: vllm none, sglang qwen3; "none" disables
MIRROR_URL="${MIRROR_URL:-}"
MODEL_PROVIDER=""
VLLM_LANGUAGE_MODEL_ONLY=0
VLLM_HF_CONFIG_PATH=""              # optional: vLLM --hf-config-path (a dir with config.json)
SERVER_CHAT_TEMPLATE=""             # optional: --chat-template file for the server (both engines)
SERVER_ENV=""                       # optional: newline-separated KEY=VALUE set for the server only
SERVER_EXTRA_ARGS=""                # optional: space-separated extra flags for the server (both engines)
VLLM_BIN=""                         # optional: a vllm executable in the image instead of uvx vllm==VERSION
SERVER_SETUP=""                     # optional: setup script (in scripts/beaker) run before the server starts
MAX_MODEL_LEN=""
DATASET="terminal-bench@2.0"
DATASET_PATH=""
HARBOR_ENV="docker"
NETWORK_MODE="host"                 # trial container network: host (shared job netns) or pasta (own netns per trial)
AGENT_IMPORT_PATH="Vanillux2Agent:Vanillux2Agent"
N_CONCURRENT=8
N_ATTEMPTS=1
N_TASKS=""
JOB_NAME=""
RESULTS_DIR=""
CLUSTER="ai2/saturn"
BUDGET=""
PRIORITY="urgent"
BEAKER_WORKSPACE="${BEAKER_WORKSPACE:-ai2/oe-agents}"
BEAKER_IMAGE="${BEAKER_IMAGE:-shashankg/tmax-vllm-eval_latest}"  # scripts/beaker/build_vllm_eval_image.sh
BEAKER_DOCKER_IMAGE="${BEAKER_DOCKER_IMAGE:-}"
REPO_GIT_URL=""
REPO_GIT_REF=""
BEAKER_SCRIPTS_DATASET=""
EXTRA_UV_PIP_INSTALLS=""
EXTRA_AGENT_KWARGS=""
EXTRA_AGENT_ENVS=""
HOSTED_VLLM_MODEL_INFO=""
HARBOR_OVERRIDE_CPUS=""
HARBOR_OVERRIDE_MEMORY_MB=""
HARBOR_OVERRIDE_STORAGE_MB=""
HARBOR_OVERRIDE_GPUS=""
MIN_RUNTIME=""
RETRIES=2                           # Beaker retries of a failed job; each resumes from its /results
EVAL_RESUMABLE=1                    # resume from the previous job's /results after a Beaker preemption
HOSTNAME_CONSTRAINT=""              # optional: pin to a specific beaker node hostname (gantry --hostname)
EXTRA_WEKA_MOUNTS=()                # optional: more gantry --weka BUCKET:PATH mounts (oe-adapt-default is always mounted)
HARBOR_TIMEOUT_MULTIPLIER=""
HARBOR_AGENT_TIMEOUT_MULTIPLIER=""
HARBOR_VERIFIER_TIMEOUT_MULTIPLIER=""
HARBOR_AGENT_SETUP_TIMEOUT_MULTIPLIER=""
HARBOR_ENVIRONMENT_BUILD_TIMEOUT_MULTIPLIER=""
HARBOR_AGENT_TIMEOUT_SEC=""

usage() {
    cat <<EOF
Usage: $0 <model_path> [options]

Required:
  <model_path>           HF model path (e.g. allenai/Llama-3.1-Tulu-3-8B)
                         or a weka path the beaker image can read.

Options:
  --revision REV         HF revision/branch (default: main)
  --name NAME            served-model-name (default: basename of model_path)
  --harbor-model-name NAME
                        model name passed to harbor (default: hosted_vllm/<served-name>)
  --gpus N               GPUs (default: 8)
  --tp N                 tensor-parallel-size (default: GPU_COUNT)
  --dp N                 data-parallel-size (default: 1)
  --port PORT            vllm port (default: 8008)
  --engine ENGINE        inference server: vllm (default) or sglang. sglang
                         serves like the Miles trainer's rollout engines
                         (qwen3_coder + qwen3 parsers) and defaults to the
                         Miles eval image ($SGLANG_BEAKER_IMAGE).
                         Keep --tp 1 for Qwen3.5 (sgl-project/sglang#21039);
                         use --dp for more GPUs.
                         none: no server, for model-free agents (--agent oracle
                         validates a dataset); pair with --gpus 0 --cpus N --memory M.
  --cpus N               Beaker CPU request (default: Beaker's share for the GPUs)
  --memory MEM           Beaker memory request, e.g. 128GiB
  --vllm-version VER     vLLM package version for uvx (default: 0.19.1)
  --sglang-version VER   SGLang release to install when the image has no SGLang
                         (default: 0.5.21; the Miles image brings its own)
  --tool-call-parser P   tool call parser (default: hermes for vllm, use qwen3_xml
                         for Qwen3.5 with tool-calling agents like Vanillux2Agent;
                         qwen3_coder for sglang, as Miles trains)
  --reasoning-parser P   reasoning parser (default: none for vllm, use qwen3 for
                         Qwen3 so <think> blocks are split out of tool-calls;
                         qwen3 for sglang, as Miles trains; "none" disables)
  --mirror-url HOST:PORT docker.io pull-through mirror(s) for podman task-image
                         pulls (comma-sep; e.g. jupiter-cs-aus-137.reviz.ai2.in:5000).
                         Avoids Docker Hub rate limits under co-located jobs.
  --model-provider PROV  litellm provider prefix for --model (default: hosted_vllm
                         for import-path agents, openai otherwise). Use openai for
                         Vanillux2Agent.
  --language-model-only  load the language model only (vLLM
                         --language_model_only, SGLang --language-model-only)
  --hf-config-path DIR   vLLM --hf-config-path: read config.json from DIR (a path the job
                         can read, e.g. under /weka/oe-adapt-default) and the weights from
                         the model repo. For checkpoints vLLM can't load as packaged, e.g.
                         text-only Qwen3.5 exports (Qwen3_5ForCausalLM) on vLLM < 0.27.
                         vLLM only.
  --chat-template FILE   chat template the server renders with (--chat-template, both
                         engines) instead of the model's own; a path the job can read,
                         e.g. under /weka/oe-adapt-default
  --server-setup SCRIPT  run this script (a file in scripts/beaker, or a path in the image)
                         before the server starts, e.g. setup_olmoe3_vllm.sh: vLLM 0.19.1 +
                         the olmoe3 plugin for Olmo 3.5 MoE (with --vllm-bin /opt/vllm-venv/bin/vllm,
                         an image built on olmo-eval's, 1 GPU: the plugin supports TP=1 only)
  --vllm-bin PATH        vLLM only: run this vllm executable from the image instead of
                         uvx vllm==VERSION, e.g. /opt/vllm-venv/bin/vllm in an image built on
                         olmo-eval's, whose vLLM serves Olmo 3.5 MoE (no PyPI release does)
  --server-extra-args "FLAGS"
                         extra flags appended to the server command (space-separated, both
                         engines), e.g. for Olmo 3.5 hybrid (KDA) models on SGLang:
                         "--attention-backend triton --mamba-radix-cache-strategy extra_buffer"
  --server-env KEY=VAL   environment variable for the inference server process only
                         (repeatable), e.g. SGLANG_EXTERNAL_MODEL_PACKAGE=olmo_sglang.models
                         for Olmo 3.5 models served by an image with olmo-sglang
  --max-model-len LEN    context length (vLLM --max-model-len, SGLang
                         --context-length)
  --dataset DS           harbor dataset (default: terminal-bench@2.0; also
                         valid: openthoughts-tblite@2.0)
  --harbor-env ENV       harbor environment backend (default: docker)
  --network-mode MODE    trial container network (default: host): host = all trials share the
                         job netns (fixed-port tasks need portmap); pasta = each trial gets its
                         own netns via pasta (no port collisions; portmap off)
  --agent AGENT          harbor agent import path or named agent (default: Vanillux2Agent:Vanillux2Agent)
  --n-concurrent N       harbor --n-concurrent (default: 8)
  --n-attempts N         harbor -k (default: 1)
  --n-tasks N            harbor --n-tasks limit
  --job-name NAME        harbor --job-name (default: <served-name>-<dataset>)
  --results-dir DIR      where to copy the harbor jobs/ output
                         (default: /results; persisted by Gantry)
  --cluster CLUSTER      beaker cluster(s), comma-separated for multiple
                         (default: ai2/saturn; e.g. ai2/jupiter,ai2/saturn,ai2/ceres)
  --budget BUDGET        beaker budget (default: omitted; uses workspace default)
  --priority PRI         beaker priority (default: urgent)
  --workspace WS         beaker workspace (default: \$BEAKER_WORKSPACE or ai2/oe-agents)
  --image IMAGE          beaker image name or ID (clears default --docker-image)
  --docker-image IMAGE   public Docker image (default: $BEAKER_DOCKER_IMAGE)
  --beaker-scripts-dataset DS
                         existing Beaker dataset to mount at /uploaded-beaker-scripts
                         (default: upload local scripts/beaker)
  --repo-url URL         git URL of tmax (default: current 'origin' remote)
  --repo-ref REF         git SHA/branch of tmax (default: current HEAD SHA)
  --extra-uv-pip-install SPEC
                        extra package spec(s) to uv pip install in the job
  --agent-kwarg KV       extra harbor --agent-kwarg value (can be repeated)
  --agent-env KV         extra harbor --agent-env value (can be repeated)
  --hosted-vllm-model-info JSON
                        Harbor model_info JSON for hosted_vllm agents
  --override-cpus N      harbor per-task environment CPU override
  --override-memory-mb N harbor per-task environment memory override in MB
  --override-storage-mb N
                        harbor per-task environment storage override in MB
  --override-gpus N      harbor per-task environment GPU override
  --min-runtime DUR      gantry --min-runtime (e.g. 8h): guaranteed runtime before preemption
  --retries N            Beaker retries of a failed job (default: 2; 0 = none). A retry gets the
                         failed job's /results, so a resumable eval picks up where it stopped
  --no-resume            disable preemption-resume (harbor writes to local disk, copied at end)
  --hostname HOST        pin the job to one beaker node (gantry --hostname; repeatable via comma list)
  --weka BUCKET:PATH     mount another weka bucket (repeatable), e.g.
                         olmo-3p5-post-checkpoints:/weka/olmo-3p5-post-checkpoints for a model there;
                         oe-adapt-default is always mounted at /weka/oe-adapt-default
  --timeout-multiplier X harbor task timeout multiplier
  --agent-timeout-multiplier X
                        harbor agent timeout multiplier
  --verifier-timeout-multiplier X
                        harbor verifier timeout multiplier
  --agent-setup-timeout-multiplier X
                        harbor agent setup timeout multiplier
  --environment-build-timeout-multiplier X
                        harbor environment build timeout multiplier
  --agent-timeout-sec SEC
                        exact harbor agent timeout override in seconds
EOF
    exit 1
}

[ $# -lt 1 ] && usage
MODEL_PATH="$1"; shift

while [ $# -gt 0 ]; do
    case "$1" in
        --revision)        REVISION="$2"; shift 2 ;;
        --name)            SERVED_MODEL_NAME="$2"; shift 2 ;;
        --harbor-model-name) HARBOR_MODEL_NAME="$2"; shift 2 ;;
        --gpus)            GPU_COUNT="$2"; shift 2 ;;
        --tp)              TP_SIZE="$2"; shift 2 ;;
        --dp)              DP_SIZE="$2"; shift 2 ;;
        --port)            VLLM_PORT="$2"; shift 2 ;;
        --engine)          ENGINE="$2"; shift 2 ;;
        --cpus)            CPU_COUNT="$2"; shift 2 ;;
        --memory)          MEMORY="$2"; shift 2 ;;
        --vllm-version)    VLLM_VERSION="$2"; shift 2 ;;
        --sglang-version)  SGLANG_VERSION="$2"; shift 2 ;;
        --tool-call-parser) TOOL_CALL_PARSER="$2"; shift 2 ;;
        --reasoning-parser) REASONING_PARSER="$2"; shift 2 ;;
        --mirror-url)      MIRROR_URL="$2"; shift 2 ;;
        --model-provider)  MODEL_PROVIDER="$2"; shift 2 ;;
        --language-model-only|--language_model_only) VLLM_LANGUAGE_MODEL_ONLY=1; shift ;;
        --hf-config-path)  VLLM_HF_CONFIG_PATH="$2"; shift 2 ;;
        --chat-template)   SERVER_CHAT_TEMPLATE="$2"; shift 2 ;;
        --server-extra-args) SERVER_EXTRA_ARGS="$2"; shift 2 ;;
        --vllm-bin)        VLLM_BIN="$2"; shift 2 ;;
        --server-setup)    SERVER_SETUP="$2"; shift 2 ;;
        --server-env)      SERVER_ENV="${SERVER_ENV:+$SERVER_ENV$'\n'}$2"; shift 2 ;;
        --max-model-len)   MAX_MODEL_LEN="$2"; shift 2 ;;
        --dataset)         DATASET="$2"; shift 2 ;;
        --dataset-path)    DATASET_PATH="$2"; shift 2 ;;
        --harbor-env)      HARBOR_ENV="$2"; shift 2 ;;
        --network-mode)    NETWORK_MODE="$2"; shift 2 ;;
        --agent)           AGENT_IMPORT_PATH="$2"; shift 2 ;;
        --n-concurrent)    N_CONCURRENT="$2"; shift 2 ;;
        --n-attempts)      N_ATTEMPTS="$2"; shift 2 ;;
        --n-tasks)         N_TASKS="$2"; shift 2 ;;
        --job-name)        JOB_NAME="$2"; shift 2 ;;
        --results-dir)     RESULTS_DIR="$2"; shift 2 ;;
        --cluster)         CLUSTER="$2"; shift 2 ;;
        --budget)          BUDGET="$2"; shift 2 ;;
        --priority)        PRIORITY="$2"; shift 2 ;;
        --workspace)       BEAKER_WORKSPACE="$2"; shift 2 ;;
        --image)           BEAKER_IMAGE="$2"; BEAKER_DOCKER_IMAGE=""; IMAGE_SET=1; shift 2 ;;
        --docker-image)    BEAKER_DOCKER_IMAGE="$2"; BEAKER_IMAGE=""; IMAGE_SET=1; shift 2 ;;
        --beaker-scripts-dataset) BEAKER_SCRIPTS_DATASET="$2"; shift 2 ;;
        --repo-url)        REPO_GIT_URL="$2"; shift 2 ;;
        --repo-ref)        REPO_GIT_REF="$2"; shift 2 ;;
        --extra-uv-pip-install) EXTRA_UV_PIP_INSTALLS="$2"; shift 2 ;;
        --agent-kwarg)     EXTRA_AGENT_KWARGS+="${EXTRA_AGENT_KWARGS:+$'\n'}$2"; shift 2 ;;
        --agent-env)       EXTRA_AGENT_ENVS+="${EXTRA_AGENT_ENVS:+$'\n'}$2"; shift 2 ;;
        --hosted-vllm-model-info) HOSTED_VLLM_MODEL_INFO="$2"; shift 2 ;;
        --override-cpus)   HARBOR_OVERRIDE_CPUS="$2"; shift 2 ;;
        --override-memory-mb) HARBOR_OVERRIDE_MEMORY_MB="$2"; shift 2 ;;
        --override-storage-mb) HARBOR_OVERRIDE_STORAGE_MB="$2"; shift 2 ;;
        --override-gpus)   HARBOR_OVERRIDE_GPUS="$2"; shift 2 ;;
        --min-runtime)     MIN_RUNTIME="$2"; shift 2 ;;
        --retries)         RETRIES="$2"; shift 2 ;;
        --no-resume)       EVAL_RESUMABLE=0; shift ;;
        --hostname)        HOSTNAME_CONSTRAINT="$2"; shift 2 ;;
        --weka)            EXTRA_WEKA_MOUNTS+=("$2"); shift 2 ;;
        --timeout-multiplier) HARBOR_TIMEOUT_MULTIPLIER="$2"; shift 2 ;;
        --agent-timeout-multiplier) HARBOR_AGENT_TIMEOUT_MULTIPLIER="$2"; shift 2 ;;
        --verifier-timeout-multiplier) HARBOR_VERIFIER_TIMEOUT_MULTIPLIER="$2"; shift 2 ;;
        --agent-setup-timeout-multiplier) HARBOR_AGENT_SETUP_TIMEOUT_MULTIPLIER="$2"; shift 2 ;;
        --environment-build-timeout-multiplier) HARBOR_ENVIRONMENT_BUILD_TIMEOUT_MULTIPLIER="$2"; shift 2 ;;
        --agent-timeout-sec) HARBOR_AGENT_TIMEOUT_SEC="$2"; shift 2 ;;
        -h|--help)         usage ;;
        *) echo "unknown option: $1"; usage ;;
    esac
done

# --- derive defaults ---------------------------------------------------------
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-$(basename "$MODEL_PATH")}"
TP_SIZE="${TP_SIZE:-$GPU_COUNT}"
DP_SIZE="${DP_SIZE:-1}"

case "$NETWORK_MODE" in
    host|pasta) ;;
    *) echo "Error: --network-mode must be host or pasta, got '$NETWORK_MODE'" >&2; exit 1 ;;
esac

case "$ENGINE" in
    vllm)
        ENGINE_VERSION="$VLLM_VERSION"
        TOOL_CALL_PARSER="${TOOL_CALL_PARSER:-hermes}"
        ;;
    sglang)
        ENGINE_VERSION="image's own, else ${SGLANG_VERSION}"
        TOOL_CALL_PARSER="${TOOL_CALL_PARSER:-qwen3_coder}"
        REASONING_PARSER="${REASONING_PARSER:-qwen3}"
        if [ "$IMAGE_SET" = 0 ]; then
            BEAKER_IMAGE="$SGLANG_BEAKER_IMAGE"
            BEAKER_DOCKER_IMAGE=""
        fi
        if [ -n "$VLLM_HF_CONFIG_PATH" ]; then
            echo "error: --hf-config-path is vLLM-only. For a Qwen3.5 export SGLang can't load as" >&2
            echo "       packaged, serve a copy with renamed tensors (docs/running_evals.md, SGLang section)." >&2
            exit 1
        fi
        if [ -n "$BEAKER_SCRIPTS_DATASET" ]; then
            echo "warning: --beaker-scripts-dataset $BEAKER_SCRIPTS_DATASET must hold an SGLang-aware" >&2
            echo "         run_eval_in_job.sh; an older upload ignores ENGINE and serves with vLLM." >&2
        fi
        if [ "$TP_SIZE" -gt 1 ]; then
            echo "warning: --engine sglang with TP=$TP_SIZE: SGLang TP>1 produces garbage for Qwen3.5" >&2
            echo "         (sgl-project/sglang#21039; Miles trains with one GPU per engine). Use --tp 1 --dp N." >&2
        fi
        ;;
    none)
        ENGINE_VERSION="no inference server"
        if [ "$GPU_COUNT" -gt 0 ]; then
            echo "warning: --engine none with --gpus $GPU_COUNT: no server uses them; --gpus 0 --cpus N --memory M frees them" >&2
        fi
        ;;
    *) echo "error: --engine must be vllm, sglang or none, got '$ENGINE'" >&2; exit 1 ;;
esac
[ "$REASONING_PARSER" = none ] && REASONING_PARSER=""

DATASET_SLUG="${DATASET//[^A-Za-z0-9]/-}"
JOB_NAME="${JOB_NAME:-${SERVED_MODEL_NAME}-${DATASET_SLUG}}"
RESULTS_DIR="${RESULTS_DIR:-/results}"

if [ -z "$REPO_GIT_REF" ]; then
    REPO_GIT_REF="$(git -C "$REPO_ROOT" rev-parse HEAD)"
fi

BEAKER_NAME="eval-${JOB_NAME}"

# Resolve a Beaker image name to its ID now and submit the ID: a moving name like
# tmax-vllm-eval_latest may point at a newer build by the time a queued job (or a
# resume after preemption) starts. The job records name, ID and description
# (which carries the build commit) in eval_meta.json.
EVAL_IMAGE="${BEAKER_IMAGE:+beaker:${BEAKER_IMAGE}}${BEAKER_DOCKER_IMAGE:+docker:${BEAKER_DOCKER_IMAGE}}"
EVAL_IMAGE_ID=""
EVAL_IMAGE_DESCRIPTION=""
if [ -n "$BEAKER_IMAGE" ]; then
    if IMAGE_INFO="$(beaker image get "$BEAKER_IMAGE" --format json 2>/dev/null \
            | python3 -c 'import json,sys; d=json.load(sys.stdin); d=d[0] if isinstance(d,list) else d; print(d["id"]); print((d.get("description") or "").replace("\n"," "))')"; then
        EVAL_IMAGE_ID="$(sed -n 1p <<<"$IMAGE_INFO")"
        EVAL_IMAGE_DESCRIPTION="$(sed -n 2p <<<"$IMAGE_INFO")"
    else
        echo "error: beaker image '$BEAKER_IMAGE' not found" >&2
        exit 1
    fi
fi

cat <<EOF
=== Launching tmax eval on Beaker ===
  Model:        ${MODEL_PATH}@${REVISION}
  Served name:  ${SERVED_MODEL_NAME}
  Harbor model: ${HARBOR_MODEL_NAME:-${MODEL_PROVIDER:-hosted_vllm}/${SERVED_MODEL_NAME}}
  Engine:       ${ENGINE} (${ENGINE_VERSION})
  Tool parser:  ${TOOL_CALL_PARSER}
  Reason parser: ${REASONING_PARSER:-<none>}
  LM only:      ${VLLM_LANGUAGE_MODEL_ONLY}
  HF config:    ${VLLM_HF_CONFIG_PATH:-<model repo>}
  Chat template: ${SERVER_CHAT_TEMPLATE:-<from the model>}
  Server env:   ${SERVER_ENV:-<none>}
  Server args:  ${SERVER_EXTRA_ARGS:-<none>}
  vLLM binary:  ${VLLM_BIN:-<uvx>}
  Server setup: ${SERVER_SETUP:-<none>}
  GPUs:         ${GPU_COUNT} (TP=${TP_SIZE}, DP=${DP_SIZE})
  Dataset:      ${DATASET}
  Harbor env:   ${HARBOR_ENV}
  Trial net:    ${NETWORK_MODE}
  Agent:        ${AGENT_IMPORT_PATH}
  Agent kwargs: ${EXTRA_AGENT_KWARGS:-<none>}
  Agent envs:   ${EXTRA_AGENT_ENVS:-<none>}
  Extra pip:    ${EXTRA_UV_PIP_INSTALLS:-<none>}
  N tasks:      ${N_TASKS:-<all>}
  Task resources: cpus=${HARBOR_OVERRIDE_CPUS:-<task default>} memory_mb=${HARBOR_OVERRIDE_MEMORY_MB:-<task default>} storage_mb=${HARBOR_OVERRIDE_STORAGE_MB:-<task default>} gpus=${HARBOR_OVERRIDE_GPUS:-<task default>}
  Timeouts:     agent_sec=${HARBOR_AGENT_TIMEOUT_SEC:-<task default>} timeout_mult=${HARBOR_TIMEOUT_MULTIPLIER:-<default>} agent_mult=${HARBOR_AGENT_TIMEOUT_MULTIPLIER:-<default>} verifier_mult=${HARBOR_VERIFIER_TIMEOUT_MULTIPLIER:-<default>}
  Model info:   ${HOSTED_VLLM_MODEL_INFO:-<auto>}
  Job name:     ${JOB_NAME}
  Results dir:  ${RESULTS_DIR}
  Resumable:    ${EVAL_RESUMABLE}
  Retries:      ${RETRIES}
  Image:        ${EVAL_IMAGE}${EVAL_IMAGE_ID:+ = ${EVAL_IMAGE_ID} (${EVAL_IMAGE_DESCRIPTION:-no description})}
  Repo ref:     ${REPO_GIT_REF}
  Gantry:       ${BEAKER_NAME}  cluster=${CLUSTER}  workspace=${BEAKER_WORKSPACE}
EOF

# Sanity check: the SHA must be reachable on the remote.
if ! git -C "$REPO_ROOT" branch -r --contains "$REPO_GIT_REF" 2>/dev/null | grep -q .; then
    echo
    echo "warning: $REPO_GIT_REF doesn't appear to be on any remote branch."
    echo "         the beaker job will fail to clone it. push first or pass --repo-ref."
fi

# --- launch via Gantry --------------------------------------------------------
GANTRY_CMD=(
    uvx --from beaker-gantry gantry --quiet run
    --yes
    --allow-dirty
    --workspace "$BEAKER_WORKSPACE"
    --name "$BEAKER_NAME"
    --description "Harbor eval (${DATASET}) of ${SERVED_MODEL_NAME} (${MODEL_PATH}@${REVISION}) via ${ENGINE}"
    --ref "$REPO_GIT_REF"
    --gpus "$GPU_COUNT"
    --priority "$PRIORITY"
    --weka "oe-adapt-default:/weka/oe-adapt-default"
    --env-secret HF_TOKEN
    --env-secret "DOCKER_PAT=${DOCKER_PAT_SECRET:-shashankg_DOCKER_PAT}"
    --env "MODEL_PATH=${MODEL_PATH}"
    --env "MODEL_REVISION=${REVISION}"
    --env "SERVED_MODEL_NAME=${SERVED_MODEL_NAME}"
    --env "HARBOR_MODEL_NAME=${HARBOR_MODEL_NAME}"
    --env "ENGINE=${ENGINE}"
    --env "VLLM_VERSION=${VLLM_VERSION}"
    --env "SGLANG_VERSION=${SGLANG_VERSION}"
    # Parser env names are per engine: vLLM keeps the names older uploads of
    # run_eval_in_job.sh read (e.g. a reused --beaker-scripts-dataset).
    --env "${ENGINE^^}_TOOL_CALL_PARSER=${TOOL_CALL_PARSER}"
    --env "${ENGINE^^}_REASONING_PARSER=${REASONING_PARSER}"
    --env "MIRROR_URL=${MIRROR_URL}"
    --env "MODEL_PROVIDER=${MODEL_PROVIDER}"
    --env "VLLM_LANGUAGE_MODEL_ONLY=${VLLM_LANGUAGE_MODEL_ONLY}"
    --env "VLLM_HF_CONFIG_PATH=${VLLM_HF_CONFIG_PATH}"
    --env "SERVER_CHAT_TEMPLATE=${SERVER_CHAT_TEMPLATE}"
    --env "SERVER_ENV=${SERVER_ENV}"
    --env "SERVER_EXTRA_ARGS=${SERVER_EXTRA_ARGS}"
    --env "VLLM_BIN=${VLLM_BIN}"
    --env "SERVER_SETUP=${SERVER_SETUP}"
    --env "VLLM_PORT=${VLLM_PORT}"
    --env "TP_SIZE=${TP_SIZE}"
    --env "DP_SIZE=${DP_SIZE}"
    --env "MAX_MODEL_LEN=${MAX_MODEL_LEN}"
    --env "DATASET=${DATASET}"
    --env "DATASET_PATH=${DATASET_PATH}"
    --env "HARBOR_ENV=${HARBOR_ENV}"
    --env "HARBOR_NETWORK_MODE=${NETWORK_MODE}"
    --env "AGENT_IMPORT_PATH=${AGENT_IMPORT_PATH}"
    --env "EXTRA_AGENT_KWARGS=${EXTRA_AGENT_KWARGS}"
    --env "EXTRA_AGENT_ENVS=${EXTRA_AGENT_ENVS}"
    --env "EXTRA_UV_PIP_INSTALLS=${EXTRA_UV_PIP_INSTALLS}"
    --env "HOSTED_VLLM_MODEL_INFO=${HOSTED_VLLM_MODEL_INFO}"
    --env "N_CONCURRENT=${N_CONCURRENT}"
    --env "N_ATTEMPTS=${N_ATTEMPTS}"
    --env "N_TASKS=${N_TASKS}"
    --env "HARBOR_OVERRIDE_CPUS=${HARBOR_OVERRIDE_CPUS}"
    --env "HARBOR_OVERRIDE_MEMORY_MB=${HARBOR_OVERRIDE_MEMORY_MB}"
    --env "HARBOR_OVERRIDE_STORAGE_MB=${HARBOR_OVERRIDE_STORAGE_MB}"
    --env "HARBOR_OVERRIDE_GPUS=${HARBOR_OVERRIDE_GPUS}"
    --env "HARBOR_TIMEOUT_MULTIPLIER=${HARBOR_TIMEOUT_MULTIPLIER}"
    --env "HARBOR_AGENT_TIMEOUT_MULTIPLIER=${HARBOR_AGENT_TIMEOUT_MULTIPLIER}"
    --env "HARBOR_VERIFIER_TIMEOUT_MULTIPLIER=${HARBOR_VERIFIER_TIMEOUT_MULTIPLIER}"
    --env "HARBOR_AGENT_SETUP_TIMEOUT_MULTIPLIER=${HARBOR_AGENT_SETUP_TIMEOUT_MULTIPLIER}"
    --env "HARBOR_ENVIRONMENT_BUILD_TIMEOUT_MULTIPLIER=${HARBOR_ENVIRONMENT_BUILD_TIMEOUT_MULTIPLIER}"
    --env "HARBOR_AGENT_TIMEOUT_SEC=${HARBOR_AGENT_TIMEOUT_SEC}"
    --env "JOB_NAME=${JOB_NAME}"
    --env "EVAL_IMAGE=${EVAL_IMAGE}"
    --env "EVAL_IMAGE_ID=${EVAL_IMAGE_ID}"
    --env "EVAL_IMAGE_DESCRIPTION=${EVAL_IMAGE_DESCRIPTION}"
    --env "EVAL_RESUMABLE=${EVAL_RESUMABLE}"
    --env BEAKER_ALLOW_SUBCONTAINERS=1
    --env BEAKER_SKIP_DOCKER_SOCKET=1
    --host-networking
    --propagate-failure
    --no-python
)

if [ -n "$MIN_RUNTIME" ]; then
    GANTRY_CMD+=(--min-runtime "$MIN_RUNTIME")
fi
if [ -n "$CPU_COUNT" ]; then
    GANTRY_CMD+=(--cpus "$CPU_COUNT")
fi
if [ -n "$MEMORY" ]; then
    GANTRY_CMD+=(--memory "$MEMORY")
fi
if [ "$RETRIES" -gt 0 ]; then
    GANTRY_CMD+=(--retries "$RETRIES")
fi
if [ -n "$HOSTNAME_CONSTRAINT" ]; then
    for h in ${HOSTNAME_CONSTRAINT//,/ }; do GANTRY_CMD+=(--hostname "$h"); done
fi
for m in "${EXTRA_WEKA_MOUNTS[@]}"; do GANTRY_CMD+=(--weka "$m"); done

# Gantry accepts repeated --cluster flags; CLUSTER may be comma-separated.
if [ -z "$HOSTNAME_CONSTRAINT" ]; then   # gantry forbids --cluster together with --hostname
    for cluster in ${CLUSTER//,/ }; do
        GANTRY_CMD+=(--cluster "$cluster")
    done
fi

# The daytona backend needs an API key; only register the secret then, so the
# default docker path doesn't require a DAYTONA_API_KEY secret in the workspace.
if [ "$HARBOR_ENV" = "daytona" ]; then
    GANTRY_CMD+=(--env-secret "DAYTONA_API_KEY=${DAYTONA_API_KEY_SECRET:-hamishivi_DAYTONA_API_KEY}")
fi

if [ -n "$BEAKER_IMAGE" ]; then
    GANTRY_CMD+=(--beaker-image "$EVAL_IMAGE_ID")
elif [ -n "$BEAKER_DOCKER_IMAGE" ]; then
    GANTRY_CMD+=(--docker-image "$BEAKER_DOCKER_IMAGE")
else
    echo "error: either --image or --docker-image must be set" >&2
    exit 1
fi

if [ -n "$BEAKER_SCRIPTS_DATASET" ]; then
    GANTRY_CMD+=(--dataset "${BEAKER_SCRIPTS_DATASET}:/uploaded-beaker-scripts")
else
    GANTRY_CMD+=(--upload "$REPO_ROOT/scripts/beaker:/uploaded-beaker-scripts")
fi

if [ -n "$BUDGET" ]; then
    GANTRY_CMD+=(--budget "$BUDGET")
fi

if [ "$RESULTS_DIR" = "/results" ]; then
    GANTRY_CMD+=(-- bash /uploaded-beaker-scripts/run_eval_in_job.sh)
else
    GANTRY_CMD+=(-- env "RESULTS_DIR=${RESULTS_DIR}" bash /uploaded-beaker-scripts/run_eval_in_job.sh)
fi

echo
printf 'Launching with:'
printf ' %q' "${GANTRY_CMD[@]}"
printf '\n\n'

"${GANTRY_CMD[@]}"
