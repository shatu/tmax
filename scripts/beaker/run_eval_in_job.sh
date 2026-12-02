#!/usr/bin/env bash
#
# Inner script invoked inside a beaker task. Sets up podman + harbor, spins up
# a vLLM or SGLang server on the local GPUs, then runs harbor against it.
#
# Driven entirely by env vars (set by beaker_configs/launch_eval.sh):
#   MODEL_PATH               HF model path or weka path (required)
#   MODEL_REVISION           HF revision/branch (default: main)
#   SERVED_MODEL_NAME        --served-model-name for vLLM (required)
#   HARBOR_MODEL_NAME        optional model name passed to harbor
#   ENGINE                   vllm (default) or sglang
#   VLLM_VERSION             vLLM package version for uvx (default: 0.19.1)
#   SERVER_SETUP             optional setup script run before the server starts: a file name in
#                            this script's directory (e.g. setup_olmoe3_vllm.sh) or a path
#   VLLM_BIN                 optional vllm executable already in the image (e.g. olmo-eval's
#                            /opt/vllm-venv/bin/vllm, which serves Olmo 3.5 MoE) instead of uvx
#   VLLM_TOOL_CALL_PARSER    vLLM tool parser (default: hermes)
#   VLLM_REASONING_PARSER    optional vLLM reasoning parser
#   SGLANG_VERSION           SGLang release to install when the image has none
#                            (default: 0.5.21)
#   SGLANG_TOOL_CALL_PARSER  SGLang tool parser (default: qwen3_coder)
#   SGLANG_REASONING_PARSER  SGLang reasoning parser (default when unset: qwen3; empty
#                            disables it, as launch_eval.sh --reasoning-parser none)
#   SGLANG_WATCHDOG_TIMEOUT  seconds without a finished batch before SGLang
#                            stops itself (default: 3600)
#   VLLM_LANGUAGE_MODEL_ONLY load the language model only when set to 1 (vLLM
#                            --language_model_only, SGLang --language-model-only)
#   VLLM_HF_CONFIG_PATH      optional vLLM --hf-config-path (dir with config.json)
#   SERVER_CHAT_TEMPLATE     optional chat template file the server renders with
#                            (--chat-template, vLLM and SGLang) instead of the model's
#   SERVER_EXTRA_ARGS        optional space-separated extra server flags (both engines),
#                            e.g. SGLang's KDA settings for Olmo 3.5 hybrid models
#   SERVER_ENV               optional newline-separated KEY=VALUE pairs set for the
#                            server process only (e.g. SGLANG_EXTERNAL_MODEL_PACKAGE)
#   VLLM_PORT                port for vLLM (default: 8008)
#   TP_SIZE                  --tensor-parallel-size (required)
#   DP_SIZE                  --data-parallel-size (default: 1)
#   MAX_MODEL_LEN            optional --max-model-len
#   DATASET                  harbor dataset, e.g. terminal-bench@2.0
#   HARBOR_ENV               harbor environment backend (default: docker)
#   HARBOR_NETWORK_MODE      trial container network (default: host). host: every trial
#                            container runs in the job's netns, so fixed-port tasks collide
#                            across trials (portmap remaps the known ones). pasta: each trial
#                            container gets its own netns through pasta (user-mode networking;
#                            Beaker blocks bridges), so ports never collide and a trial cannot
#                            reach other trials' or the inference server's sockets.
#   HARBOR_PORTMAP           0 disables portmap (default: 1 with host networking, 0 with pasta)
#   AGENT_IMPORT_PATH        e.g. Vanillux2Agent:Vanillux2Agent
#   EXTRA_UV_PIP_INSTALLS    optional space-separated packages to uv pip install
#   EXTRA_AGENT_KWARGS       optional newline-separated harbor --agent-kwarg values
#   EXTRA_AGENT_ENVS         optional newline-separated harbor --agent-env values
#   HOSTED_VLLM_MODEL_INFO   optional JSON model_info for Harbor agents
#   N_CONCURRENT             default 8
#   N_ATTEMPTS               default 1
#   N_TASKS                  optional harbor --n-tasks limit
#   HARBOR_OVERRIDE_CPUS     optional per-task environment CPU override
#   HARBOR_OVERRIDE_MEMORY_MB
#                            optional per-task environment memory override
#   HARBOR_OVERRIDE_STORAGE_MB
#                            optional per-task environment storage override
#   HARBOR_OVERRIDE_GPUS     optional per-task environment GPU override
#   HARBOR_*_TIMEOUT_MULTIPLIER
#                            optional Harbor timeout multiplier flags
#   HARBOR_AGENT_TIMEOUT_SEC optional exact per-task agent timeout override
#   JOB_NAME                 harbor job name
#   RESULTS_DIR              /weka path to copy jobs/$JOB_NAME into
#   EVAL_RESUMABLE           default 1: harbor writes jobs/$JOB_NAME straight into
#                            /results/$JOB_NAME. Beaker carries /results into the
#                            job it auto-resumes after a preemption, and harbor
#                            resumes from it (see eval_resume.py). Set 0 for the
#                            old local-disk path.
#   REPO_GIT_URL, REPO_GIT_REF
#                            optional — if set, this script self-clones into a
#                            workdir; otherwise it assumes pwd is the repo.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

log() { printf '\n=== [%s] %s ===\n' "$(date -u +%H:%M:%S)" "$*"; }

HARBOR_NETWORK_MODE="${HARBOR_NETWORK_MODE:-host}"
case "$HARBOR_NETWORK_MODE" in
    host) ;;
    # Each trial has its own ports, so portmap has nothing to fix.
    pasta) HARBOR_PORTMAP="${HARBOR_PORTMAP:-0}" ;;
    *) log "FATAL: HARBOR_NETWORK_MODE must be host or pasta, got '$HARBOR_NETWORK_MODE'"; exit 1 ;;
esac
export HARBOR_NETWORK_MODE
[ -n "${HARBOR_PORTMAP:-}" ] && export HARBOR_PORTMAP

# --- 0. Workdir: clone repo if URL given, else use cwd ----------------------
if [ -n "${REPO_GIT_URL:-}" ]; then
    WORKDIR="${WORKDIR:-/workspace/tmax}"
    if [ ! -d "$WORKDIR/.git" ]; then
        log "cloning $REPO_GIT_URL @ ${REPO_GIT_REF:-HEAD} -> $WORKDIR"
        mkdir -p "$(dirname "$WORKDIR")"
        git clone "$REPO_GIT_URL" "$WORKDIR"
        if [ -n "${REPO_GIT_REF:-}" ]; then
            git -C "$WORKDIR" checkout "$REPO_GIT_REF"
        fi
    fi
    cd "$WORKDIR"
fi

# --- 1. Install podman + deps -----------------------------------------------
if ! command -v podman >/dev/null 2>&1; then
    log "installing podman + helpers"
    export DEBIAN_FRONTEND=noninteractive
    apt-get update -qq
    apt-get install -y -qq podman crun uidmap fuse-overlayfs slirp4netns \
        curl git ca-certificates
fi

# The eval images (Dockerfile.vllm_eval, Dockerfile.sglang_eval) bake in the
# sandbox stack: podman 5.6.2 + crun, `docker` -> podman, root subuid range and
# setup_dockerio_mirror. Harbor and the Docker Hub login below shell out to
# `docker`. Patching a Docker CLI into an image without that stack (tried: apt
# podman 4.9 + the static Docker CLI) failed every sandbox, so refuse instead.
SANDBOX_STACK_HINT="this image lacks the eval sandbox stack; use an image built from scripts/beaker/Dockerfile.vllm_eval or scripts/beaker/Dockerfile.sglang_eval"
if ! command -v docker >/dev/null 2>&1; then
    log "FATAL: no \`docker\` command: ${SANDBOX_STACK_HINT}. Aborting."
    exit 1
fi

# --- 2. Write containers.conf -----------------------------------------------
log "writing /etc/containers/containers.conf"
mkdir -p /etc/containers
cat > /etc/containers/containers.conf <<'CONF'
[containers]
netns="host"
userns="auto:size=65536"
ipcns="host"
utsns="host"
cgroupns="host"
cgroups="disabled"
keyring=false
log_driver = "k8s-file"
volumes = [
        "/proc:/proc",
]
default_sysctls = []
[engine]
cgroup_manager = "cgroupfs"
events_logger="file"
runtime="crun"
compose_warning_logs=false
CONF

# Ensure root has a subuid/subgid range big enough for the userns size above.
grep -q '^root:' /etc/subuid 2>/dev/null || echo 'root:10000:65536' >> /etc/subuid
grep -q '^root:' /etc/subgid 2>/dev/null || echo 'root:10000:65536' >> /etc/subgid

# Docker Hub mirror + podman config, before any podman call. open-instruct's
# setup_dockerio_mirror writes registries.conf (when MIRROR_URL is set) and also
# sets num_locks (default 8192) in containers.conf and the storage driver in
# storage.conf. Podman sizes its lock memory (/dev/shm/libpod_lock) and records
# the storage driver on first use, and every later podman process must agree:
# run after the podman service had started, it made `docker login` fail with
# "failed to open 8192 locks in /libpod_lock".
if [ ! -x /usr/local/bin/setup_dockerio_mirror ]; then
    log "FATAL: no /usr/local/bin/setup_dockerio_mirror: ${SANDBOX_STACK_HINT}. Aborting."
    exit 1
fi
/usr/local/bin/setup_dockerio_mirror || log "setup_dockerio_mirror failed (continuing)"

# The compose check below is the first podman call, so it also has to come after
# containers.conf is final: an image whose own containers.conf sets a different
# num_locks would otherwise leave a lock file the service can't open
# ("failed to open 2048 locks in /libpod_lock").
#
# Some images (e.g. AI2's cuda gantry images) ship a real Docker CLI without
# the compose plugin. Harbor shells out to `docker compose ...`, so without
# the plugin every up/down errors with "unknown shorthand flag: 'p' in -p"
# (Docker CLI rejects `compose` as a subcommand and then mis-parses `-p`).
# Drop in the official compose static binary as a user-level CLI plugin —
# it talks the Docker API, which podman serves on /tmp/podman.sock. The default
# is the release Dockerfile.vllm_eval bakes in, so an image that lacks the plugin
# (the SGLang image) builds and tears down sandboxes with the same compose.
if ! docker compose version >/dev/null 2>&1; then
    DOCKER_COMPOSE_VERSION="${DOCKER_COMPOSE_VERSION:-v5.1.4}"
    log "installing docker compose plugin ${DOCKER_COMPOSE_VERSION}"
    DOCKER_COMPOSE_ARCH="$(uname -m)"
    mkdir -p /root/.docker/cli-plugins
    curl -fsSL \
        "https://github.com/docker/compose/releases/download/${DOCKER_COMPOSE_VERSION}/docker-compose-linux-${DOCKER_COMPOSE_ARCH}" \
        -o /root/.docker/cli-plugins/docker-compose
    chmod +x /root/.docker/cli-plugins/docker-compose
fi

log "running uv sync"
if ! command -v uv >/dev/null 2>&1; then
    # Same uv as Dockerfile.vllm_eval bakes in, not whatever is latest today.
    UV_VERSION="${UV_VERSION:-0.13.7}"
    log "installing uv ${UV_VERSION}"
    curl -LsSf "https://astral.sh/uv/${UV_VERSION}/install.sh" | sh
    export PATH="$HOME/.local/bin:$PATH"
fi
uv sync
if [ "${HARBOR_ENV:-docker}" = "daytona" ]; then
    log "installing harbor daytona extra"
    uv pip install 'harbor[daytona]'
fi
if [ -n "${EXTRA_UV_PIP_INSTALLS:-}" ]; then
    log "installing extra packages: ${EXTRA_UV_PIP_INSTALLS}"
    # shellcheck disable=SC2086
    uv pip install ${EXTRA_UV_PIP_INSTALLS}
fi

log "patching harbor for podman compat"
PORTMAP_DIR="$SCRIPT_DIR/portmap" uv run python - <<'PY'
import os, pathlib, harbor
hdir = pathlib.Path(harbor.__file__).parent

compose = hdir / "environments/docker/docker-compose-base.yaml"
text = compose.read_text()
network_mode = os.environ.get("HARBOR_NETWORK_MODE", "host")
if "network_mode:" not in text:
    text = text.replace(
        "  main:\n    volumes:",
        f"  main:\n    network_mode: {network_mode}\n    volumes:",
    )
    if f"network_mode: {network_mode}" not in text:
        raise SystemExit(f"FATAL: could not set network_mode: {network_mode} in {compose}")
    for host, env in (
        ("HOST_VERIFIER_LOGS_PATH", "ENV_VERIFIER_LOGS_PATH"),
        ("HOST_AGENT_LOGS_PATH", "ENV_AGENT_LOGS_PATH"),
        ("HOST_ARTIFACTS_PATH", "ENV_ARTIFACTS_PATH"),
    ):
        text = text.replace(
            f"${{{host}}}:${{{env}}}",
            f"${{{host}}}:${{{env}}}:U",
        )
    compose.write_text(text)
    print(f"patched docker-compose-base.yaml (network_mode: {network_mode})")

oracle = hdir / "agents/oracle.py"
text = oracle.read_text()
if "host_oracle_path.chmod(0o666)" not in text:
    # Older harbor: `environment.is_mounted` at 8/12 spaces; harbor 0.6.6:
    # `environment.capabilities.mounted` inside a try at 12/16 spaces. Without
    # the chmod, the host-root 0644 oracle.txt can't be opened by the userns
    # container for `(solve.sh) > oracle.txt`, so every oracle trial exits 1
    # without running solve.sh and scores 0.
    for cond, ind in (("environment.is_mounted", " " * 8),
                      ("environment.capabilities.mounted", " " * 12)):
        old = f"{ind}if {cond}:\n{ind}    host_oracle_path.touch()"
        if old in text:
            text = text.replace(
                old,
                old + f"\n{ind}    host_oracle_path.chmod(0o666)"
                      f"\n{ind}    host_oracle_path.parent.chmod(0o777)",
            )
            oracle.write_text(text)
            print("patched oracle.py")
            break
    else:
        print("WARNING: oracle.py patch target not found; --agent oracle trials will fail to write oracle.txt")

verifier = hdir / "verifier/verifier.py"
text = verifier.read_text()
if "test_stdout_path.chmod(0o666)" not in text:
    text = text.replace(
        "self._trial_paths.test_stdout_path.touch()",
        "self._trial_paths.test_stdout_path.touch()\n"
        "        self._trial_paths.test_stdout_path.chmod(0o666)\n"
        "        self._trial_paths.test_stdout_path.parent.chmod(0o777)",
    )
    verifier.write_text(text)
    print("patched verifier.py")

# Make agent_dir / verifier_dir / artifacts_dir world-writable on the host so
# user-namespaced container writes (anything that doesn't go through a
# pre-touched harbor file: SWE-agent's *.traj, swe-agent.txt, etc.) don't
# silently fail with permission-denied on the bind mount.
paths_py = hdir / "models/trial/paths.py"
text = paths_py.read_text()
if "agent_dir.chmod(0o777)" not in text:
    text = text.replace(
        "self.agent_dir.mkdir(parents=True, exist_ok=True)\n"
        "        self.verifier_dir.mkdir(parents=True, exist_ok=True)\n"
        "        self.artifacts_dir.mkdir(parents=True, exist_ok=True)",
        "self.agent_dir.mkdir(parents=True, exist_ok=True)\n"
        "        self.verifier_dir.mkdir(parents=True, exist_ok=True)\n"
        "        self.artifacts_dir.mkdir(parents=True, exist_ok=True)\n"
        "        self.agent_dir.chmod(0o777)\n"
        "        self.verifier_dir.chmod(0o777)\n"
        "        self.artifacts_dir.chmod(0o777)",
    )
    paths_py.write_text(text)
    print("patched paths.py")

# Image retention after each trial (harbor stock = `compose down --rmi all`,
# i.e. DELETE the task image after every trial).
#
# DEFAULT (HARBOR_KEEP_TASK_IMAGES unset/0): keep harbor's stock `--rmi all`.
#   Required for large per-task-image datasets: swebench-verified is 500 UNIQUE
#   images averaging ~3 GB uncompressed (~1.5 TB if retained), which fills the
#   node disk and manifests as podman sandbox resets timing out while Beaker
#   still reports "running". Re-pulling is cheap now that MIRROR_URL points at a
#   live intra-cluster pull-through cache, so retention buys little.
#
# HARBOR_KEEP_TASK_IMAGES=1: drop `--rmi all` so images persist on podman
#   storage. This was the old unconditional behaviour, added when there was no
#   mirror and per-trial re-pulls blew past Docker Hub's unauthenticated cap.
#   Only sensible for SMALL image sets (tb2 = 89 images / ~9 GB total).
if os.environ.get("HARBOR_KEEP_TASK_IMAGES", "0") == "1":
    docker_py = hdir / "environments/docker/docker.py"
    text = docker_py.read_text()
    if '["down", "--rmi", "all", "--volumes", "--remove-orphans"]' in text:
        text = text.replace(
            '["down", "--rmi", "all", "--volumes", "--remove-orphans"]',
            '["down", "--volumes", "--remove-orphans"]',
        )
        docker_py.write_text(text)
        print("patched docker.py: dropped --rmi all (HARBOR_KEEP_TASK_IMAGES=1)")
else:
    print("docker.py: keeping harbor stock --rmi all (images deleted per trial)")

# Per-trial ports for tasks whose servers listen on fixed ports. All trial
# containers share the job's host netns, so concurrent trials of such a task
# collide (the second server cannot bind, or one trial's grader reaches
# another trial's server). For tasks in scripts/beaker/portmap/tasks.json,
# harbor_portmap.py mounts portmap.so as /etc/ld.so.preload with this trial's
# own ports; processes inside still see the task's port numbers.
# HARBOR_PORTMAP=0 disables.
portmap_src = pathlib.Path(os.environ.get("PORTMAP_DIR", "")) / "harbor_portmap.py"
if os.environ.get("HARBOR_PORTMAP", "1") == "0":
    print("docker.py: portmap disabled (HARBOR_PORTMAP=0)")
elif not portmap_src.is_file():
    print(f"WARNING: {portmap_src} missing (old scripts upload?); fixed-port tasks share ports across trials")
else:
    import shutil
    shutil.copy(portmap_src, hdir / "portmap.py")
    docker_py = hdir / "environments/docker/docker.py"
    text = docker_py.read_text()
    old = ("        if self._mounts_compose_path:\n"
           "            paths.append(self._mounts_compose_path)\n")
    if "harbor.portmap" not in text:
        if old in text:
            text = text.replace(old, old + (
                "\n"
                "        from harbor.portmap import compose_override as _portmap_override\n"
                "        _portmap = _portmap_override(self)\n"
                "        if _portmap is not None:\n"
                "            paths.append(_portmap)\n"))
            docker_py.write_text(text)
            print("patched docker.py: per-trial ports for fixed-port tasks (portmap)")
        else:
            print("WARNING: docker.py portmap patch target not found; fixed-port tasks share ports across trials")

# Harbor's CLI exposes timeout multipliers but not the exact
# AgentConfig.override_timeout_sec field. Let launch_eval set
# HARBOR_AGENT_TIMEOUT_SEC for evals that need a uniform wall-clock cap.
jobs_py = hdir / "cli/jobs.py"
text = jobs_py.read_text()
if "HARBOR_AGENT_TIMEOUT_SEC" not in text:
    text = text.replace(
        "    if environment_type is not None:\n",
        "    harbor_agent_timeout_sec = __import__(\"os\").environ.get(\"HARBOR_AGENT_TIMEOUT_SEC\")\n"
        "    if harbor_agent_timeout_sec:\n"
        "        for agent in config.agents:\n"
        "            agent.override_timeout_sec = float(harbor_agent_timeout_sec)\n\n"
        "    if environment_type is not None:\n",
    )
    jobs_py.write_text(text)
    print("patched jobs.py: added HARBOR_AGENT_TIMEOUT_SEC override")

# Let launch_eval pass Mini SWE config overrides without replacing the entire
# mini-swe-agent YAML. Passing a bare config_file with only agent.step_limit
# replaces required templates, so use the CLI's dotted override form instead.
mini_swe_py = hdir / "agents/installed/mini_swe_agent.py"
text = mini_swe_py.read_text()
if "self._step_limit = step_limit" not in text:
    text = text.replace(
        "        config_file: str | None = None,\n"
        "        *args,\n",
        "        config_file: str | None = None,\n"
        "        step_limit: int | None = None,\n"
        "        *args,\n",
    )
    text = text.replace(
        "        self._reasoning_effort = reasoning_effort\n"
        "        self._config_yaml: str | None = None\n",
        "        self._reasoning_effort = reasoning_effort\n"
        "        self._step_limit = step_limit\n"
        "        self._config_yaml: str | None = None\n",
    )
    text = text.replace(
        "        if self._reasoning_effort:\n"
        "            config_flags += f\"-c model.model_kwargs.extra_body.reasoning_effort={shlex.quote(self._reasoning_effort)} \"\n",
        "        if self._reasoning_effort:\n"
        "            config_flags += f\"-c model.model_kwargs.extra_body.reasoning_effort={shlex.quote(self._reasoning_effort)} \"\n"
        "        if self._step_limit is not None:\n"
        "            config_flags += f\"-c agent.step_limit={int(self._step_limit)} \"\n",
    )
    mini_swe_py.write_text(text)
    print("patched mini_swe_agent.py: added step_limit override")

# The mini-swe-agent CLI treats any `-c ...` as the complete config spec list;
# a dotted-only override like `-c agent.step_limit=64` does not layer on top of
# the packaged `mini.yaml`. Build a full config from the installed `mini.yaml`
# inside the task container whenever step_limit is requested.
text = mini_swe_py.read_text()
if "MSWEA_FULL_CONFIG_EOF_" not in text:
    text = text.replace(
        "        if self._reasoning_effort:\n"
        "            config_flags += f\"-c model.model_kwargs.extra_body.reasoning_effort={shlex.quote(self._reasoning_effort)} \"\n"
        "        if self._step_limit is not None:\n"
        "            config_flags += f\"-c agent.step_limit={int(self._step_limit)} \"\n",
        "        if self._reasoning_effort:\n"
        "            config_flags += f\"-c model.model_kwargs.extra_body.reasoning_effort={shlex.quote(self._reasoning_effort)} \"\n"
        "        if self._step_limit is not None:\n"
        "            config_path = \"/tmp/mswea-config/step-limit.yaml\"\n"
        "            write_config_cmd = (\n"
        "                \"mkdir -p /tmp/mswea-config\\n\"\n"
        "                \". \\\"$HOME/.local/bin/env\\\"\\n\"\n"
        "                \"MSWEA_BIN=$(readlink -f $(command -v mini-swe-agent))\\n\"\n"
        "                \"MSWEA_PY=$(dirname \\\"$MSWEA_BIN\\\")/python\\n\"\n"
        "                \"\\\"$MSWEA_PY\\\" - <<'MSWEA_FULL_CONFIG_EOF'\\n\"\n"
        "                \"import importlib.util, pathlib, yaml\\n\"\n"
        "                \"spec = importlib.util.find_spec('minisweagent')\\n\"\n"
        "                \"base = pathlib.Path(spec.origin).parent / 'config' / 'mini.yaml'\\n\"\n"
        "                \"cfg = yaml.safe_load(base.read_text())\\n\"\n"
        "                f\"cfg.setdefault('agent', {{}})['step_limit'] = {int(self._step_limit)}\\n\"\n"
        "                \"pathlib.Path('/tmp/mswea-config/step-limit.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False))\\n\"\n"
        "                \"MSWEA_FULL_CONFIG_EOF\\n\"\n"
        "            )\n"
        "            await self.exec_as_agent(environment, command=write_config_cmd, env=env)\n"
        "            config_flags += f\"-c {config_path} \"\n",
    )
    mini_swe_py.write_text(text)
    print("patched mini_swe_agent.py: materialize full step_limit config")

# OpenHands' setup currently chains package installation with
# `python -m openhands.core.main --version`. The latter can fail independently
# of installation and Harbor truncates the useful tail, so do a lightweight
# import/version probe instead and let the actual run command surface runtime
# issues.
openhands_py = hdir / "agents/installed/openhands.py"
text = openhands_py.read_text()
old = 'f"{install_cmd} && "\n                "/opt/openhands-venv/bin/python -m openhands.core.main --version"'
new = 'f"{install_cmd} && "\n                "/opt/openhands-venv/bin/python -c \\"import openhands; print(getattr(openhands, \\\\\\"__version__\\\\\\", \\\\\\"openhands-installed\\\\\\"))\\""'
if old in text and "openhands-installed" not in text:
    text = text.replace(old, new)
    openhands_py.write_text(text)
    print("patched openhands.py: use import-based install check")

text = openhands_py.read_text()
if "uv pip install openhands " not in text:
    text = text.replace(
        'install_cmd = "uv pip install openhands-ai"',
        'install_cmd = "uv pip install openhands "',
    )
    openhands_py.write_text(text)
    print("patched openhands.py: install openhands CLI package")

text = openhands_py.read_text()
if '"--headless",' not in text:
    text = text.replace(
        '"/opt/openhands-venv/bin/python -m openhands.core.main",',
        '"/opt/openhands-venv/bin/openhands",',
    )
    text = text.replace(
        '            f"--task={escaped_instruction}",',
        '            "--headless",\n'
        '            f"-t={escaped_instruction}",',
    )
    openhands_py.write_text(text)
    print("patched openhands.py: use headless CLI entrypoint")

text = openhands_py.read_text()
if '"--override-with-envs",' not in text:
    text = text.replace(
        '            "--headless",\n'
        '            f"-t={escaped_instruction}",',
        '            "--headless",\n'
        '            "--override-with-envs",\n'
        '            f"-t={escaped_instruction}",',
    )
    openhands_py.write_text(text)
    print("patched openhands.py: apply env settings in headless mode")
PY

# portmap.so and its task list (see the docker.py portmap patch above), copied
# off the read-only scripts mount so podman can bind-mount them into trials.
if [ "${HARBOR_PORTMAP:-1}" != "0" ] && [ -f "$SCRIPT_DIR/portmap/portmap.so" ]; then
    mkdir -p /tmp/harbor-portmap
    cp "$SCRIPT_DIR/portmap/portmap.so" "$SCRIPT_DIR/portmap/tasks.json" /tmp/harbor-portmap/
    chmod 0755 /tmp/harbor-portmap
    chmod 0644 /tmp/harbor-portmap/portmap.so /tmp/harbor-portmap/tasks.json
    export HARBOR_PORTMAP_SO=/tmp/harbor-portmap/portmap.so
    export HARBOR_PORTMAP_TASKS=/tmp/harbor-portmap/tasks.json
    log "portmap: per-trial ports for $(grep -c '": \[[0-9]' /tmp/harbor-portmap/tasks.json) fixed-port tasks"
fi

# --- 4. Bring podman service up (uses scripts/setup_podman_harbor.sh) -------
log "starting podman service"
# shellcheck disable=SC1091
source scripts/setup_podman_harbor.sh
export DOCKER_HOST="${DOCKER_HOST:-unix:///tmp/podman.sock}"
if [ "$HARBOR_NETWORK_MODE" = pasta ]; then
    # pasta needs its binary and /dev/net/tun (setup_podman_harbor.sh creates the device);
    # without them every trial would fail at container start.
    if ! command -v pasta >/dev/null 2>&1 || [ ! -c /dev/net/tun ]; then
        log "FATAL: HARBOR_NETWORK_MODE=pasta but pasta=$(command -v pasta || echo missing), /dev/net/tun=$([ -c /dev/net/tun ] && echo ok || echo missing). Aborting."
        exit 1
    fi
    log "trial network: pasta, one netns per trial ($(command -v pasta)); portmap ${HARBOR_PORTMAP:-1}"
fi

# --- 4a. Docker Hub auth + mirror -------------------------------------------
# tb2 task images live on Docker Hub; on a 267-trial run, harbor's
# `compose down --rmi all` deletes each image after a trial, so the next
# trial re-pulls and we blow past Docker Hub's 100 pulls/6hr unauthenticated
# cap somewhere around trial 100 (whole 2nd half of the run fails with
# "toomanyrequests: You have reached your unauthenticated pull rate limit").
# Defense in depth:
#   - if the image ships an internal Docker Hub mirror, use it
#   - if DOCKER_PAT is set (beaker secret), write the auth config (200/6hr
#     authenticated cap, or unlimited on a Docker Hub paid account)
#   - image retention is controlled in step 3 by HARBOR_KEEP_TASK_IMAGES
#     (default 0 = keep harbor's stock --rmi all; set 1 to persist images,
#     only sane for small image sets like tb2's 89)
# (The mirror itself is configured right after containers.conf, in step 2.)
if [ -n "${DOCKER_PAT:-}" ]; then
    # Authenticate to Docker Hub so task-image pulls don't hit the
    # unauthenticated rate cap. We `docker login` to VERIFY the credentials and
    # HARD-ABORT on failure — no anonymous fallback — so a wrong username/PAT
    # fails fast and unambiguously here, rather than silently rate-limiting or
    # erroring on every image pull mid-run. DOCKERHUB_USERNAME must be the
    # Docker Hub account that owns the DOCKER_PAT secret.
    DOCKERHUB_USERNAME="${DOCKERHUB_USERNAME:-shashankg209}"
    log "docker login as '$DOCKERHUB_USERNAME'"
    # Keep the error (stderr only; the PAT goes in on stdin) so a failure says why.
    if DOCKER_LOGIN_ERR=$(printf '%s' "$DOCKER_PAT" | docker login -u "$DOCKERHUB_USERNAME" --password-stdin docker.io 2>&1 >/dev/null); then
        log "Docker Hub login OK ($DOCKERHUB_USERNAME)"
    else
        log "FATAL: Docker Hub login failed for '$DOCKERHUB_USERNAME': ${DOCKER_LOGIN_ERR}. Check DOCKERHUB_USERNAME and the DOCKER_PAT secret. Aborting."
        exit 1
    fi
    # Harbor pulls task images via the podman socket (DOCKER_HOST=.../podman.sock);
    # podman reads registry creds from containers/auth.json, NOT ~/.docker/config.json,
    # so a plain `docker login` leaves the podman service pulling ANONYMOUSLY (which
    # then hits the shared-IP unauthenticated rate cap under --host-networking, even
    # with a paid account). Authenticate podman's own store too.
    if command -v podman >/dev/null 2>&1; then
        if PODMAN_LOGIN_ERR=$(printf '%s' "$DOCKER_PAT" | podman login -u "$DOCKERHUB_USERNAME" --password-stdin docker.io 2>&1 >/dev/null); then
            log "podman Docker Hub login OK ($DOCKERHUB_USERNAME)"
        else
            log "FATAL: podman Docker Hub login failed for '$DOCKERHUB_USERNAME': ${PODMAN_LOGIN_ERR}. Aborting."
            exit 1
        fi
    fi
else
    log "FATAL: DOCKER_PAT not set; refusing to fall back to anonymous pulls. Provide the DOCKER_PAT secret. Aborting."
    exit 1
fi

# --- 5. Start the inference server (vLLM or SGLang) in the background -------
: "${ENGINE:=vllm}"
: "${VLLM_VERSION:=0.19.1}"
: "${VLLM_TOOL_CALL_PARSER:=hermes}"
: "${VLLM_REASONING_PARSER:=}"
: "${VLLM_PORT:=8008}"
: "${DP_SIZE:=1}"
: "${MODEL_REVISION:=main}"
# Under gantry --host-networking, co-located jobs share the host netns, so any
# FIXED port collides across jobs. Two consequences, both fixed by randomizing:
#   1. vLLM derives its INTERNAL TP-rendezvous ports from the VLLM_PORT env var
#      (VLLM_PORT+1, etc.) — a fixed value makes co-located TP>1 jobs collide and
#      die at startup ("DistNetworkError ... EADDRINUSE"). UNSET it so vLLM picks
#      random free internal ports.
#   2. The OpenAI API server port: a fixed 8008 makes a job's harbor reach a
#      *neighbor's* vLLM (a different served model), so every trial fails with
#      "model does not exist". Bind the API server to a per-job free high port.
unset VLLM_PORT
API_PORT="$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); p=s.getsockname()[1]; s.close(); print(p)')"
SERVER_LOG="/tmp/${ENGINE}.log"

# Server setup (launch_eval.sh --server-setup), e.g. a vLLM venv with a model plugin.
if [ -n "${SERVER_SETUP:-}" ]; then
    SETUP_PATH="$SERVER_SETUP"
    case "$SETUP_PATH" in /*) ;; *) SETUP_PATH="$SCRIPT_DIR/$SETUP_PATH" ;; esac
    log "server setup: $SETUP_PATH"
    if ! bash "$SETUP_PATH"; then
        log "FATAL: server setup $SETUP_PATH failed"
        exit 1
    fi
fi
VLLM_LOG_TAIL_LINES="${VLLM_LOG_TAIL_LINES:-300}"
case "$ENGINE" in
vllm)
    # Pin fastapi < 0.137: fastapi 0.137 changed the router internals and breaks
    # prometheus-fastapi-instrumentator (which vLLM mounts on every route), so the
    # API server 500s on every request including /v1/models — the readiness probe
    # below then never passes and the job is killed after 30 min.
    # See vllm-project/vllm#45596 and #45597.
    if [ -n "${VLLM_BIN:-}" ]; then
        # A vLLM build in the image (launch_eval.sh --vllm-bin): models the PyPI releases lack.
        VLLM_LAUNCH=( "$VLLM_BIN" )
        # A venv's own Triton ships the ptxas that knows the GPU (olmo-eval sets this too).
        PTXAS="$(ls "$(dirname "$VLLM_BIN")"/../lib/python*/site-packages/triton/backends/nvidia/bin/ptxas 2>/dev/null | head -1)"
        if [ -z "${TRITON_PTXAS_PATH:-}" ] && [ -n "$PTXAS" ]; then
            VLLM_LAUNCH=( env "TRITON_PTXAS_PATH=$PTXAS" "$VLLM_BIN" )
        fi
        log "vllm from the image: $VLLM_BIN ($("$VLLM_BIN" --version 2>/dev/null | tail -1))"
    else
        VLLM_LAUNCH=( uvx --with "fastapi<0.137" "vllm==${VLLM_VERSION}" )
    fi
    SERVER_CMD=( "${VLLM_LAUNCH[@]}" serve "$MODEL_PATH"
               --revision "$MODEL_REVISION"
               --tokenizer-revision "$MODEL_REVISION"
               --served-model-name "$SERVED_MODEL_NAME"
               --enable-auto-tool-choice
               --enable-prefix-caching
               --tool-call-parser "$VLLM_TOOL_CALL_PARSER"
               --port "$API_PORT"
               --gpu-memory-utilization 0.85
               --tensor-parallel-size "$TP_SIZE"
               --data-parallel-size "$DP_SIZE" )
    if [ -n "${MAX_MODEL_LEN:-}" ]; then
        SERVER_CMD+=( --max-model-len "$MAX_MODEL_LEN" )
    fi
    # Reasoning models (e.g. Qwen3) emit <think>...</think>; --reasoning-parser
    # splits that into reasoning_content so tool-calls/content parse cleanly. Leave
    # empty for non-reasoning models (e.g. Qwen3.5).
    if [ -n "${VLLM_REASONING_PARSER:-}" ]; then
        SERVER_CMD+=( --reasoning-parser "$VLLM_REASONING_PARSER" )
    fi
    if [ "${VLLM_LANGUAGE_MODEL_ONLY:-0}" = "1" ]; then
        SERVER_CMD+=( --language_model_only )
    fi
    # Config from elsewhere, weights from the model repo (see launch_eval.sh --hf-config-path).
    if [ -n "${VLLM_HF_CONFIG_PATH:-}" ]; then
        SERVER_CMD+=( --hf-config-path "$VLLM_HF_CONFIG_PATH" )
    fi
    ;;
sglang)
    # Serve as the Miles trainer's rollout engines do (miles examples/tmax
    # run_tmax_qwen3_5.py): the chat endpoint with the qwen3_coder tool parser and
    # the qwen3 reasoning parser, one GPU per engine, SGLang's other defaults.
    : "${SGLANG_VERSION:=0.5.21}"
    : "${SGLANG_TOOL_CALL_PARSER:=qwen3_coder}"
    # `=`, not `:=`: launch_eval.sh passes the resolved parser, empty for --reasoning-parser none.
    : "${SGLANG_REASONING_PARSER=qwen3}"
    # SGLang stops the whole server when no batch finishes for this long, and it
    # counts wall-clock time, so a node stall counts too: at the 300 s default a
    # stalled node killed a TBlite eval's server on resume; the longest gap
    # between batches there was 1953 s, so 3600 (the Miles TMax configs pass
    # 1800, which would not have survived it).
    : "${SGLANG_WATCHDOG_TIMEOUT:=3600}"
    # Prefer the image's own SGLang: the Miles image carries the sglang-miles build
    # the rollout engines ran. Elsewhere, install the release it is based on.
    SERVER_CMD=()
    for py in python3 python; do
        if command -v "$py" >/dev/null 2>&1 \
            && "$py" -c 'import importlib.util, sys; sys.exit(importlib.util.find_spec("sglang") is None)' 2>/dev/null; then
            SERVER_CMD=( "$py" -m sglang.launch_server )
            log "sglang from the image: $("$py" -c 'import sglang; print(sglang.__version__, sglang.__file__)' 2>/dev/null)"
            break
        fi
    done
    if [ "${#SERVER_CMD[@]}" -eq 0 ]; then
        SERVER_CMD=( uv run --no-project --python 3.12 --with "sglang==${SGLANG_VERSION}"
                     python -m sglang.launch_server )
    fi
    # CUDA forward compatibility, as Miles's tmax_beaker_entry.sh: the Miles image
    # is CUDA 13 and Beaker bypasses its entrypoint, so on CUDA 12 drivers
    # (Jupiter, Ceres) the image's compat libcuda has to come first.
    DRIVER_CUDA_MAJOR="$(nvidia-smi | sed -n 's/.*CUDA Version: *\([0-9]*\)\..*/\1/p')"
    IMAGE_CUDA_VERSION="${CUDA_VERSION:-0}"
    if [ -d /usr/local/cuda/compat ] && [ "${DRIVER_CUDA_MAJOR:-0}" -lt "${IMAGE_CUDA_VERSION%%.*}" ]; then
        log "CUDA forward compatibility: the driver supports CUDA $DRIVER_CUDA_MAJOR, the image is CUDA $IMAGE_CUDA_VERSION"
        SERVER_CMD=( env "LD_LIBRARY_PATH=/usr/local/cuda/compat${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" "${SERVER_CMD[@]}" )
    fi
    SERVER_CMD+=( --model-path "$MODEL_PATH"
                  --served-model-name "$SERVED_MODEL_NAME"
                  --trust-remote-code
                  --host 127.0.0.1
                  --port "$API_PORT"
                  --mem-fraction-static 0.85
                  --tp-size "$TP_SIZE"
                  --dp-size "$DP_SIZE"
                  --tool-call-parser "$SGLANG_TOOL_CALL_PARSER"
                  --watchdog-timeout "$SGLANG_WATCHDOG_TIMEOUT" )
    if [ "$MODEL_REVISION" != main ]; then
        SERVER_CMD+=( --revision "$MODEL_REVISION" )
    fi
    if [ -n "${MAX_MODEL_LEN:-}" ]; then
        SERVER_CMD+=( --context-length "$MAX_MODEL_LEN" )
    fi
    if [ -n "$SGLANG_REASONING_PARSER" ]; then
        SERVER_CMD+=( --reasoning-parser "$SGLANG_REASONING_PARSER" )
    fi
    if [ "${VLLM_LANGUAGE_MODEL_ONLY:-0}" = "1" ]; then
        SERVER_CMD+=( --language-model-only )
    fi
    ;;
none)
    # No inference server, for harbor agents that need no model: `--agent oracle`
    # runs each task's reference solution, which validates a dataset and its images
    # under this job's exact podman setup. A placeholder process stands in for the
    # server so the liveness watch below still works.
    SERVER_CMD=( sleep infinity )
    ;;
*)
    log "FATAL: ENGINE must be vllm, sglang or none, got '$ENGINE'"
    exit 1
    ;;
esac

# Options both engines take, from launch_eval.sh --server-extra-args / --chat-template / --server-env.
if [ -n "${SERVER_EXTRA_ARGS:-}" ]; then
    read -ra SERVER_EXTRA_ARGV <<< "$SERVER_EXTRA_ARGS"
    SERVER_CMD+=( "${SERVER_EXTRA_ARGV[@]}" )
fi
if [ -n "${SERVER_CHAT_TEMPLATE:-}" ]; then
    if [ ! -f "$SERVER_CHAT_TEMPLATE" ]; then
        log "FATAL: SERVER_CHAT_TEMPLATE=$SERVER_CHAT_TEMPLATE is not a readable file"
        exit 1
    fi
    SERVER_CMD+=( --chat-template "$SERVER_CHAT_TEMPLATE" )
fi
if [ -n "${SERVER_ENV:-}" ]; then
    SERVER_ENV_ARGS=()
    while IFS= read -r kv; do
        [ -n "$kv" ] && SERVER_ENV_ARGS+=( "$kv" )
    done <<< "$SERVER_ENV"
    SERVER_CMD=( env "${SERVER_ENV_ARGS[@]}" "${SERVER_CMD[@]}" )
fi

log "launching $ENGINE: ${SERVER_CMD[*]}"
"${SERVER_CMD[@]}" >"$SERVER_LOG" 2>&1 &
SERVER_PID=$!

cleanup() {
    log "cleanup: killing $ENGINE pid $SERVER_PID"
    kill "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
}
trap cleanup EXIT

# --- 5a. Resume state (overlaps with vLLM warmup) ----------------------------
# Beaker preempts eval jobs (e.g. once their 8h min_runtime is up) and
# auto-resumes them as a new job, copying the old job's /results into it.
# So harbor writes its job dir straight into /results/$JOB_NAME; after a
# preemption the carried-over state is already there. harbor 0.6.6 then
# resumes on its own: finished trials are kept and in-flight ones rerun.
# See eval_resume.py.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EVAL_RESUMABLE="${EVAL_RESUMABLE:-1}"
if [ "$EVAL_RESUMABLE" = "1" ] && [ ! -d /results ]; then
    log "EVAL_RESUMABLE=1 but /results doesn't exist; disabling resume"
    EVAL_RESUMABLE=0
fi
if [ "$EVAL_RESUMABLE" = "1" ]; then
    if [ -f "/results/$JOB_NAME/config.json" ]; then
        log "resuming: found carried-over state in /results/$JOB_NAME"
    fi
    mkdir -p jobs "/results/$JOB_NAME"
    if [ -e "jobs/$JOB_NAME" ] && [ ! -L "jobs/$JOB_NAME" ]; then
        log "jobs/$JOB_NAME exists locally; moving aside"
        mv "jobs/$JOB_NAME" "jobs/$JOB_NAME.local-$(date +%s)"
    fi
    ln -sfn "/results/$JOB_NAME" "jobs/$JOB_NAME"
fi

# A 200 on /v1/models can precede the engine actually being able to GENERATE
# (CUDA-graph capture etc.) — the first completion then fails with "model does
# not exist", fatal for small runs and lost trials for large ones (notably the
# 9B). So gate readiness on a real /v1/chat/completions succeeding.
server_can_generate() {
    [ "$ENGINE" = none ] && return 0
    curl -sf -X POST "http://localhost:$API_PORT/v1/chat/completions" \
        -H 'Content-Type: application/json' \
        -d "{\"model\":\"$SERVED_MODEL_NAME\",\"messages\":[{\"role\":\"user\",\"content\":\"ping\"}],\"max_tokens\":1}" \
        >/dev/null 2>&1
}
# Readiness cap: 5s * VLLM_READY_MAX_ITERS. Default 720 = 60 min (large models
# like the 27B on TP>1 need >30 min for weight-load + torch.compile before the
# API server binds). Override with VLLM_READY_MAX_ITERS.
VLLM_READY_MAX_ITERS="${VLLM_READY_MAX_ITERS:-720}"
log "waiting for $ENGINE to serve completions on :$API_PORT (up to $((VLLM_READY_MAX_ITERS*5/60)) min)"
SERVER_READY=0
for _ in $(seq 1 "$VLLM_READY_MAX_ITERS"); do
    if server_can_generate; then
        log "$ENGINE ready (completion probe ok)"
        SERVER_READY=1
        break
    fi
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
        log "$ENGINE process died — tail of $SERVER_LOG:"
        tail -"$VLLM_LOG_TAIL_LINES" "$SERVER_LOG" || true
        exit 1
    fi
    sleep 5
done

if [ "$SERVER_READY" -ne 1 ]; then
    log "$ENGINE did not become ready in $((VLLM_READY_MAX_ITERS*5/60)) min — tail of $SERVER_LOG:"
    tail -"$VLLM_LOG_TAIL_LINES" "$SERVER_LOG" || true
    exit 1
fi

# A server that answers is not necessarily serving the model: a checkpoint whose
# weight names the engine doesn't map loads with most layers left uninitialised
# (seen with TMaxxx/tmax-9b-v1.1 on SGLang: model.language_model.* under a bare
# Qwen3_5ForCausalLM config), and then every token is id 0 ("!") until max_tokens.
# Every trial times out with reward 0. Catch it here with one greedy raw completion
# (no chat template / reasoning parser in the way): fail unless it contains letters.
# SKIP_OUTPUT_SANITY_CHECK=1 disables this.
if [ "${SKIP_OUTPUT_SANITY_CHECK:-0}" != "1" ] && [ "$ENGINE" != none ]; then
    SANITY_RESP="$(curl -s -X POST "http://localhost:$API_PORT/v1/completions" \
        -H 'Content-Type: application/json' \
        -d "{\"model\":\"$SERVED_MODEL_NAME\",\"prompt\":\"The capital of France is\",\"max_tokens\":16,\"temperature\":0}" 2>&1 || true)"
    SANITY_TEXT="$(printf '%s' "$SANITY_RESP" | python3 -c 'import json,sys; print(json.load(sys.stdin)["choices"][0]["text"])' 2>/dev/null || true)"
    log "output sanity check: 'The capital of France is' -> $(printf '%q' "$SANITY_TEXT")"
    if ! printf '%s' "$SANITY_TEXT" | grep -q '[A-Za-z]'; then
        log "FATAL: $ENGINE answers but its output has no letters; the weights probably did not load. Response: ${SANITY_RESP:0:500}"
        log "weight-loading warnings in $SERVER_LOG (first 20):"
        grep -iE "not found in params_dict|not loaded|missing keys|unexpected key" "$SERVER_LOG" | head -20 || true
        log "(set SKIP_OUTPUT_SANITY_CHECK=1 to run anyway)"
        exit 1
    fi
fi

# --- 6. Run harbor ----------------------------------------------------------
: "${N_CONCURRENT:=8}"
: "${N_ATTEMPTS:=1}"
export OPENAI_API_KEY="${OPENAI_API_KEY:-dummy}"
export OPENAI_API_BASE="http://localhost:$API_PORT/v1"
# Harbor's SWE-agent adapter copies OPENAI_BASE_URL (litellm convention) —
# not OPENAI_API_BASE — into the container, and only then does it pass
# --agent.model.api_base=... to sweagent. Without this, litellm in the
# container falls back to https://api.openai.com and every trial exits
# with NotFoundError: Hosted_vllmException on step 1.
export OPENAI_BASE_URL="http://localhost:$API_PORT/v1"

if [ -z "${HOSTED_VLLM_MODEL_INFO:-}" ]; then
    MODEL_INFO_MAX_INPUT_TOKENS="${MAX_MODEL_LEN:-40960}"
    HOSTED_VLLM_MODEL_INFO="$(python3 - <<PY
import json

print(json.dumps({
    "max_input_tokens": int("$MODEL_INFO_MAX_INPUT_TOKENS"),
    "max_output_tokens": 8192,
    "input_cost_per_token": 0.0,
    "output_cost_per_token": 0.0,
}, separators=(",", ":")))
PY
)"
fi
# AGENT_IMPORT_PATH with a ":" is a module:Class import path; otherwise it's a
# harbor built-in agent name (e.g. mini-swe-agent, swe-agent, terminus).
#
# Litellm provider prefix (MODEL_PROVIDER, overridable via launch_eval.sh
# --model-provider). Defaults:
#   * import-path SWE agents (VanilluxAgent): hosted_vllm/ + an api_base kwarg.
#   * everything else (built-in agents, and the custom litellm BaseAgent
#     Vanillux2Agent): openai/ — the installed harbor's litellm has no usable
#     "hosted_vllm" path, and openai/<served-name> + OPENAI_BASE_URL works.
#   NOTE Vanillux2Agent: launch with --agent Vanillux2Agent:Vanillux2Agent
#        --model-provider openai --tool-call-parser qwen3_xml (Qwen3.5 emits
#        <function=..><parameter=..> XML that the hermes parser drops, which
#        otherwise loops the agent on format errors).
# Do NOT set MSWEA_API_KEY for built-in agents: harbor's mini-swe-agent forwards
# only that when present and skips OPENAI_API_KEY, which litellm then reports as
# "Missing credentials".
if [[ "$AGENT_IMPORT_PATH" == *:* ]]; then
    MODEL_PROVIDER="${MODEL_PROVIDER:-hosted_vllm}"
else
    MODEL_PROVIDER="${MODEL_PROVIDER:-openai}"
    unset MSWEA_API_KEY
fi
# An explicit HARBOR_MODEL_NAME wins; otherwise derive it from the provider.
: "${HARBOR_MODEL_NAME:=$MODEL_PROVIDER/$SERVED_MODEL_NAME}"

HARBOR_CMD=( uv run harbor run
             --model "$HARBOR_MODEL_NAME"
             --env "${HARBOR_ENV:-docker}"
             --n-concurrent "$N_CONCURRENT"
             --job-name "$JOB_NAME"
             -k "$N_ATTEMPTS" )
# DATASET_PATH (a local dir on a mounted weka fs, harbor --path) overrides the
# registry --dataset ref. Used for datasets not in harbor 0.6.6's registry
# (e.g. terminal-bench-2-1, downloaded via a newer harbor). The dir must be
# under a weka mount the job has (launch_eval mounts oe-adapt-default).
if [ -n "${DATASET_PATH:-}" ]; then
    HARBOR_CMD+=( --path "$DATASET_PATH" )
else
    HARBOR_CMD+=( --dataset "$DATASET" )
fi
if [ -n "${N_TASKS:-}" ]; then
    HARBOR_CMD+=( --n-tasks "$N_TASKS" )
fi
if [ -n "${HARBOR_OVERRIDE_CPUS:-}" ]; then
    HARBOR_CMD+=( --override-cpus "$HARBOR_OVERRIDE_CPUS" )
fi
if [ -n "${HARBOR_OVERRIDE_MEMORY_MB:-}" ]; then
    HARBOR_CMD+=( --override-memory-mb "$HARBOR_OVERRIDE_MEMORY_MB" )
fi
if [ -n "${HARBOR_OVERRIDE_STORAGE_MB:-}" ]; then
    HARBOR_CMD+=( --override-storage-mb "$HARBOR_OVERRIDE_STORAGE_MB" )
fi
if [ -n "${HARBOR_OVERRIDE_GPUS:-}" ]; then
    HARBOR_CMD+=( --override-gpus "$HARBOR_OVERRIDE_GPUS" )
fi
if [ -n "${HARBOR_TIMEOUT_MULTIPLIER:-}" ]; then
    HARBOR_CMD+=( --timeout-multiplier "$HARBOR_TIMEOUT_MULTIPLIER" )
fi
if [ -n "${HARBOR_AGENT_TIMEOUT_MULTIPLIER:-}" ]; then
    HARBOR_CMD+=( --agent-timeout-multiplier "$HARBOR_AGENT_TIMEOUT_MULTIPLIER" )
fi
if [ -n "${HARBOR_VERIFIER_TIMEOUT_MULTIPLIER:-}" ]; then
    HARBOR_CMD+=( --verifier-timeout-multiplier "$HARBOR_VERIFIER_TIMEOUT_MULTIPLIER" )
fi
if [ -n "${HARBOR_AGENT_SETUP_TIMEOUT_MULTIPLIER:-}" ]; then
    HARBOR_CMD+=( --agent-setup-timeout-multiplier "$HARBOR_AGENT_SETUP_TIMEOUT_MULTIPLIER" )
fi
if [ -n "${HARBOR_ENVIRONMENT_BUILD_TIMEOUT_MULTIPLIER:-}" ]; then
    HARBOR_CMD+=( --environment-build-timeout-multiplier "$HARBOR_ENVIRONMENT_BUILD_TIMEOUT_MULTIPLIER" )
fi
if [[ "$HARBOR_MODEL_NAME" == hosted_vllm/* ]]; then
    HARBOR_CMD+=( --agent-kwarg "model_info=$HOSTED_VLLM_MODEL_INFO" )
fi
if [ -n "${EXTRA_AGENT_KWARGS:-}" ]; then
    while IFS= read -r agent_kwarg; do
        [ -n "$agent_kwarg" ] || continue
        HARBOR_CMD+=( --agent-kwarg "$agent_kwarg" )
    done <<< "$EXTRA_AGENT_KWARGS"
fi
if [ -n "${EXTRA_AGENT_ENVS:-}" ]; then
    while IFS= read -r agent_env; do
        [ -n "$agent_env" ] || continue
        if [[ "$agent_env" == *=* ]]; then
            export "$agent_env"
        fi
        HARBOR_CMD+=( --agent-env "$agent_env" )
    done <<< "$EXTRA_AGENT_ENVS"
fi
if [[ "$AGENT_IMPORT_PATH" == *:* ]]; then
    HARBOR_CMD+=( --agent-import-path "$AGENT_IMPORT_PATH"
                  --agent-kwarg "api_base=http://localhost:$API_PORT/v1" )
else
    HARBOR_CMD+=( --agent "$AGENT_IMPORT_PATH" )
fi
if [ "$EVAL_RESUMABLE" = "1" ]; then
    # Drop trials killed mid-write / cancelled, and rewrite the previous
    # job's random vLLM port to ours (harbor refuses to resume on any config
    # difference, and api_base is baked into config.json/lock.json/trials).
    python3 "$SCRIPT_DIR/eval_resume.py" prepare \
        --job-dir "jobs/$JOB_NAME" \
        --api-base "http://localhost:$API_PORT/v1"
fi
# Record what this eval is (model path/revision/HF sha, vLLM flags, dataset,
# agent, k, git commit, Beaker ids) plus one entry per job segment, so a
# downloaded job dir identifies itself. Harbor's config.json only names the
# served alias. Best effort: never fails the eval.
python3 "$SCRIPT_DIR/eval_meta.py" start \
    --job-dir "jobs/$JOB_NAME" \
    --server-cmd "${SERVER_CMD[*]}" \
    --harbor-cmd "${HARBOR_CMD[*]}" \
    --api-port "$API_PORT" || log "eval_meta.py start failed (continuing)"
log "running harbor: ${HARBOR_CMD[*]}"

# Background progress reporter — harbor's built-in progress bar uses ANSI
# escapes that gantry logs flatten into noise, so we tail result.json
# ourselves and emit one human-readable line per interval.
PROGRESS_INTERVAL="${PROGRESS_INTERVAL:-60}"
RESULT_JSON="jobs/$JOB_NAME/result.json"
(
    while true; do
        sleep "$PROGRESS_INTERVAL"
        [ -f "$RESULT_JSON" ] || continue
        PASTA_PROCS=""
        if [ "$HARBOR_NETWORK_MODE" = pasta ]; then
            PASTA_PROCS="$(pgrep -c pasta 2>/dev/null || true)"
        fi
        python3 - "$RESULT_JSON" "$PASTA_PROCS" <<'PY' || true
import json, sys, datetime
try:
    d = json.load(open(sys.argv[1]))
except Exception:
    sys.exit(0)
total = d.get("n_total_trials", "?")
stats = d.get("stats", {}) or {}
done = stats.get("n_trials", stats.get("n_completed_trials", 0))
errs = stats.get("n_errors", stats.get("n_errored_trials", 0))
evals = stats.get("evals", {}) or {}
mean = 0.0
for v in evals.values():
    done = max(done, v.get("n_trials", 0))
    errs = max(errs, v.get("n_errors", 0))
    m = (v.get("metrics") or [{}])[0].get("mean")
    if m is not None:
        mean = m
        break
ts = datetime.datetime.utcnow().strftime("%H:%M:%S")
pasta = f"  pasta_procs={sys.argv[2]}" if len(sys.argv) > 2 and sys.argv[2] else ""
print(f"=== [{ts}] progress: {done}/{total} trials  errors={errs}  mean={mean:.3f}{pasta} ===",
      flush=True)
PY
    done
) &
PROGRESS_PID=$!

# Server liveness: harbor runs in the background while we watch the server
# process. If the server exits mid-run, every remaining trial would fail with
# "Connection error" and the job would still exit 0, so stop harbor the way a
# Beaker preemption does (SIGTERM: in-flight trials end as CancelledError,
# which eval_resume.py drops) and fail the job. Only an exited server process
# counts; a slow or stalled one is left alone.
set +e
"${HARBOR_CMD[@]}" &
HARBOR_PID=$!
SERVER_DIED=0
while kill -0 "$HARBOR_PID" 2>/dev/null; do
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
        SERVER_DIED=1
        break
    fi
    sleep 10
done
if [ "$SERVER_DIED" = 1 ]; then
    log "FATAL: $ENGINE (pid $SERVER_PID) exited while harbor was running — tail of $SERVER_LOG:"
    tail -"$VLLM_LOG_TAIL_LINES" "$SERVER_LOG" || true
    log "stopping harbor (SIGTERM) so no more trials run against a dead server"
    kill -TERM "$HARBOR_PID" 2>/dev/null
    for _ in $(seq 1 60); do
        kill -0 "$HARBOR_PID" 2>/dev/null || break
        sleep 5
    done
    if kill -0 "$HARBOR_PID" 2>/dev/null; then
        log "harbor still running after 5 min; SIGKILL"
        kill -KILL "$HARBOR_PID" 2>/dev/null
    fi
fi
wait "$HARBOR_PID"
HARBOR_RC=$?
set -e
if [ "$SERVER_DIED" = 1 ]; then
    log "failing the job: the $ENGINE server died mid-run (harbor exit code $HARBOR_RC)"
    HARBOR_RC=3
fi
python3 "$SCRIPT_DIR/eval_meta.py" finish --job-dir "jobs/$JOB_NAME" --harbor-rc "$HARBOR_RC" \
    || log "eval_meta.py finish failed (continuing)"

kill "$PROGRESS_PID" 2>/dev/null || true
wait "$PROGRESS_PID" 2>/dev/null || true

# --- 7. Compute aggregate stats ---------------------------------------------
JOB_DIR="jobs/$JOB_NAME"
if [ -f "$SERVER_LOG" ]; then
    log "preserving $ENGINE log in $JOB_DIR"
    mkdir -p "$JOB_DIR"
    cp "$SERVER_LOG" "$JOB_DIR/$ENGINE.log" || true
    tail -"$VLLM_LOG_TAIL_LINES" "$SERVER_LOG" >"$JOB_DIR/$ENGINE.tail.txt" 2>/dev/null || true
fi
if [ -d "$JOB_DIR" ]; then
    STATS_LOG="$JOB_DIR/stats.txt"
    METRICS_JSON="$JOB_DIR/metrics.json"
    log "computing stats: scripts/compute_stats.py $JOB_DIR"
    set +e
    uv run python scripts/compute_stats.py "$JOB_DIR" --json-output "$METRICS_JSON" 2>&1 | tee "$STATS_LOG"
    STATS_RC=${PIPESTATUS[0]}
    set -e
    if [ "$STATS_RC" -ne 0 ]; then
        log "compute_stats.py exited with $STATS_RC; preserving harbor exit code $HARBOR_RC"
    else
        log "stats written to $STATS_LOG"
        log "metrics written to $METRICS_JSON"
    fi
else
    log "job directory $JOB_DIR not found; skipping compute_stats.py"
fi

# --- 8. Persist results ------------------------------------------------------
# Always drop metrics.json into /results so Beaker surfaces it in the UI,
# even when RESULTS_DIR redirects the full copy elsewhere (e.g. weka).
if [ -f "$JOB_DIR/metrics.json" ] && [ -d /results ]; then
    cp "$JOB_DIR/metrics.json" /results/metrics.json || true
    log "metrics also available at /results/metrics.json (Beaker UI)"
fi
if [ "$EVAL_RESUMABLE" = "1" ] && [ "${RESULTS_DIR:-}" = "/results" ]; then
    log "results already live at /results/$JOB_NAME (resumable mode)"
elif [ -n "${RESULTS_DIR:-}" ]; then
    if [ -d "$JOB_DIR" ]; then
        log "copying $JOB_DIR -> $RESULTS_DIR/"
        mkdir -p "$RESULTS_DIR/$JOB_NAME"
        # "$JOB_DIR/." — JOB_DIR may be a symlink into /results; plain
        # `cp -r` would copy the symlink instead of the tree.
        cp -r "$JOB_DIR/." "$RESULTS_DIR/$JOB_NAME/"
        log "results available at $RESULTS_DIR/$JOB_NAME"
        if [ -f "$JOB_DIR/metrics.json" ]; then
            cp "$JOB_DIR/metrics.json" "$RESULTS_DIR/metrics.json"
            log "metrics available at $RESULTS_DIR/metrics.json"
        fi
    else
        log "job directory $JOB_DIR not found; skipping result copy"
    fi
fi

exit "$HARBOR_RC"
