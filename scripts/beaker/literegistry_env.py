"""Harbor environment that runs each trial's container on a LiteRegistry Podman fleet.

Adapted from shatu/miles#12 (examples/tmax/tblite_eval/gateway_env.py). The eval
job then runs only harbor and the inference server; task containers live on the
fleet's Podman workers, so --n-concurrent is no longer bounded by the eval
node's CPUs, disk and podman.

Select it with harbor ``--environment-import-path literegistry_env:LiteRegistryEnvironment``
(run_eval_in_job.sh does this for HARBOR_ENV=literegistry) and set
LITEREGISTRY_GATEWAY to the gateway root URL.

What a trial sees, against harbor's docker environment:

* Image: the task's prebuilt ``[environment] docker_image``. Tasks that only ship
  a Dockerfile are rejected; the fleet cannot build.
* Working directory: the image's WORKDIR (the cwd of the session's PID 1,
  found at start), or ``[environment] workdir`` when the task sets one.
* Environment: podman exec's (the image's ENV, HOME, ...) plus harbor's
  per-exec env, as with docker exec. The worker runs every command in a login
  shell whose /etc/profile resets PATH on Debian/Ubuntu images, so each exec
  re-applies the environment of the worker's process above that shell.
* Command: sent on stdin and run from a file, so it has no argv size limit
  (docker's ``bash -c <cmd>`` fails with E2BIG above 128 KiB).
* Timeouts: an exec that outlives ``timeout_sec`` raises
  ``RuntimeError("Command timed out after N seconds")`` like the docker
  environment, but the command is killed in the container.
* Network: the fleet gives each container its own netns (podman pasta), like
  launch_eval.sh --network-mode pasta.
* Limits: the fleet's, per container (16g memory and 2048 pids on the
  deployment this was written against); task cpus/memory are not applied.

Worker contract (literegistry 1.0.61, services/podman.py): command <= 16 KiB,
stdin <= 1 MiB, timeout <= 300 s, stdout <= 1 MiB, stderr <= 256 KiB per exec.
Longer commands (the verifier's, which harbor runs with no timeout) run
detached in the container and are awaited in slices.
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import shlex
import tarfile
import tempfile
import urllib.request
import uuid
from pathlib import Path

from harbor.environments.base import BaseEnvironment, ExecResult
from literegistry_podman_client import (
    PodmanClient,
    PodmanContainerLostError,
    PodmanGatewayError,
)

GATEWAY_ENV = "LITEREGISTRY_GATEWAY"
SERVICE_ENV = "LITEREGISTRY_SERVICE"

q = shlex.quote

# Below the worker's 300 s cap, with room for request overhead.
_SYNC_MAX_S = 280
# One in-container wait for a detached command.
_WAIT_SLICE_S = 200
# Raw bytes per upload exec: base64 is ~683 KiB of the 1 MiB stdin cap.
_UPLOAD_CHUNK = 512 * 1024
# Raw bytes per download exec: base64 is 512 KiB of the 1 MiB stdout cap.
_DOWNLOAD_CHUNK = 384 * 1024
# What a detached command's stdout/stderr files are read back up to.
_STDOUT_MAX = 1000 * 1000
_STDERR_MAX = 250 * 1000
# Gateway statuses worth retrying for idempotent internal operations.
_TRANSIENT = {None, 429, 500, 502, 503, 504}
_RETRIES = 4

# The worker runs our command as `timeout ... /bin/bash -lc CMD`, and the login
# shell's /etc/profile resets PATH. The parent (`timeout`, or the worker's
# wrapper bash) still has podman exec's environment: the image's ENV plus HOME
# etc., i.e. what docker exec gives. Sessions see the worker's /proc (outer pid
# namespace), so $PPID (an inner pid) is useless; /proc/self read by a shell
# builtin is the shell itself, and its PPid is an outer pid. Writes "$D/env"
# (NUL-separated) and sets __E to `env -i` when that worked.
_CAPTURE_ENV = (
    'while read -r __k __v; do [ "$__k" = PPid: ] && __pp=$__v; done </proc/self/status\n'
    'cat "/proc/$__pp/environ" >"$D/env" 2>/dev/null\n'
    'if [ -s "$D/env" ]; then __E="env -i"; else __E=; fi\n'
)
# Run by /bin/bash with $1 = the exec dir: applies the captured environment.
_RESTORE_ENV = (
    'if [ -s "$1/env" ]; then\n'
    '  while IFS= read -r -d "" __kv; do\n'
    '    case "$__kv" in PWD=*|OLDPWD=*|SHLVL=*|_=*) ;; *) export "$__kv" 2>/dev/null ;; esac\n'
    '  done <"$1/env"\n'
    '  unset __kv\n'
    'fi\n'
)
# The session container's PID 1 is found by pid namespace, not as /proc/1
# (the worker's init); its cwd is the image's WORKDIR.
_FIND_WORKDIR = (
    'me=$(readlink /proc/self/ns/pid)\n'
    'for p in /proc/[0-9]*; do\n'
    '  [ "$(readlink "$p/ns/pid" 2>/dev/null)" = "$me" ] || continue\n'
    '  s=$(grep "^NSpid:" "$p/status" 2>/dev/null); s=${s##*[[:space:]]}\n'
    '  if [ "$s" = 1 ]; then readlink "$p/cwd"; exit 0; fi\n'
    'done\n'
    'exit 3\n'
)


class LiteRegistryEnvironment(BaseEnvironment):
    @staticmethod
    def type() -> str:
        return "literegistry"

    @classmethod
    def preflight(cls) -> None:
        gateway = os.environ.get(GATEWAY_ENV, "").rstrip("/")
        if not gateway:
            raise SystemExit(f"{GATEWAY_ENV} must name the LiteRegistry gateway (http://host:port)")
        service = os.environ.get(SERVICE_ENV) or "podman"
        try:
            with urllib.request.urlopen(f"{gateway}/v1/models", timeout=20) as r:
                models = json.load(r).get("data") or []
        except Exception as exc:  # noqa: BLE001 - any failure means unusable
            raise SystemExit(f"LiteRegistry gateway {gateway} unreachable: {exc}") from exc
        replicas = next(
            (len(m.get("metadata") or []) for m in models if m.get("id") == service), 0
        )
        if not replicas:
            raise SystemExit(
                f"LiteRegistry gateway {gateway} has no '{service}' replicas "
                f"(services: {[m.get('id') for m in models]})"
            )

    def _validate_definition(self) -> None:
        # Never raise here: harbor builds the environment in Trial.create(),
        # outside the trial's error handling, and an exception there cancels
        # every running trial (one TaskGroup). A task without an image fails
        # in start() instead, as one errored trial.
        self._image = self.task_env_config.docker_image
        self._workdir: str | None = self.task_env_config.workdir
        self._client: PodmanClient | None = None
        self._session = None

    # --- lifecycle -----------------------------------------------------------

    async def start(self, force_build: bool) -> None:
        if not self._image:
            raise RuntimeError(
                f"{self.environment_name}: the LiteRegistry environment needs a prebuilt "
                "image ([environment] docker_image in task.toml); it cannot build Dockerfiles"
            )
        gateway = os.environ[GATEWAY_ENV].rstrip("/")
        self._client = PodmanClient(
            gateway, service=os.environ.get(SERVICE_ENV) or "podman", workdir="/"
        )
        try:
            self._session = await self._retry(
                lambda: self._client.handshake(image=self._image, client_id=self.session_id),
                "handshake",
            )
            self.logger.info(
                "LiteRegistry worker %s, image %s", self._session.instance_id, self._image
            )
            if not self._workdir:
                probe = await self._retry(
                    lambda: self._session.execute(_FIND_WORKDIR, timeout=60, workdir="/"),
                    "find workdir",
                )
                self._workdir = probe.stdout.strip() if probe.exit_code == 0 else ""
                if not self._workdir:
                    self._workdir = "/"
                    self.logger.warning(
                        "could not find %s's WORKDIR (rc=%s); using /", self._image, probe.exit_code
                    )
            paths = self.env_paths
            dirs = " ".join(
                q(str(p)) for p in (paths.agent_dir, paths.verifier_dir, paths.artifacts_dir)
            )
            await self._retry(
                lambda: self._session.execute(f"mkdir -p {dirs}", timeout=60, check=True),
                "mkdir logs",
            )
        except BaseException:
            await self.stop(delete=True)
            raise

    async def stop(self, delete: bool) -> None:
        # Always delete: a kept session holds fleet capacity until the
        # worker's idle janitor reaps it.
        try:
            if self._session is not None:
                try:
                    await self._session.close()
                except PodmanGatewayError as exc:
                    self.logger.warning("LiteRegistry close failed: %s", exc)
        finally:
            self._session = None
            if self._client is not None:
                await self._client.aclose()
                self._client = None

    # --- exec ----------------------------------------------------------------

    def _runner(self, cwd: str | None, env: dict[str, str] | None, user) -> str:
        """Bash script ($1 = exec dir) that runs $1/cmd the way docker exec would."""
        lines = [_RESTORE_ENV]
        for key, value in (self._merge_env(env) or {}).items():
            lines.append(f"export {q(f'{key}={value}')}\n")
        workdir = cwd or self._workdir or "/"
        lines.append(f"cd -- {q(workdir)} || exit 126\n")
        user = self._resolve_user(user)
        if user not in (None, "root", 0, "0"):
            lines.append('chmod 755 "$1"; chmod 644 "$1/cmd"\n')
            lines.append(f'exec runuser -u {q(str(user))} -- /bin/bash "$1/cmd"\n')
        else:
            lines.append('exec /bin/bash "$1/cmd"\n')
        return "".join(lines)

    async def exec(
        self,
        command: str,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_sec: int | None = None,
        user: str | int | None = None,
    ) -> ExecResult:
        runner = self._runner(cwd, env, user)
        data = command.encode()
        if timeout_sec and timeout_sec <= _SYNC_MAX_S and len(data) <= 1024 * 1024 - 1024:
            return await self._exec_sync(runner, command, timeout_sec)
        return await self._exec_detached(runner, data, timeout_sec)

    async def _exec_sync(self, runner: str, command: str, timeout_sec: int) -> ExecResult:
        # The worker reports exit 124/137 as timed_out, but a command can exit
        # with those itself (Vanillux2Agent wraps commands in `timeout -k`).
        # Report those exits through a marker and exit 0, so timed_out means
        # the worker's deadline killed the exec.
        marker = f"HARBOR_EXIT_{uuid.uuid4().hex}="
        launcher = (
            'D=$(mktemp -d /tmp/.harbor-exec.XXXXXX) || exit 1\n'
            'cat >"$D/cmd" || exit 1\n'
            f"{_CAPTURE_ENV}"
            f"$__E /bin/bash --noprofile --norc -c {q(runner)} harbor-exec \"$D\" </dev/null\n"
            'rc=$?; rm -rf -- "$D"\n'
            f'case "$rc" in 124|137) printf %s {q(marker)}"$rc" >&2; exit 0;; esac\n'
            'exit "$rc"\n'
        )
        try:
            result = await self._session.execute(
                launcher, stdin=command, timeout=timeout_sec, workdir="/"
            )
        except PodmanContainerLostError:
            raise
        except PodmanGatewayError as exc:
            if exc.status_code == 408:
                raise RuntimeError(f"Command timed out after {timeout_sec} seconds") from exc
            raise
        if result.timed_out:
            raise RuntimeError(f"Command timed out after {timeout_sec} seconds")
        stderr, sep, code = result.stderr.rpartition(marker)
        if sep and result.exit_code == 0 and code in ("124", "137"):
            return ExecResult(stdout=result.stdout, stderr=stderr, return_code=int(code))
        return ExecResult(stdout=result.stdout, stderr=result.stderr, return_code=result.exit_code)

    async def _exec_detached(
        self, runner: str, data: bytes, timeout_sec: int | None
    ) -> ExecResult:
        job = f"/tmp/.harbor-job-{uuid.uuid4().hex}"
        await self._put(data, f"{job}/cmd")
        limit = f"timeout -s KILL {int(timeout_sec)} " if timeout_sec else ""
        body = (
            'echo $$ >"$1/pid"\n'
            f'( {limit}/bin/bash --noprofile --norc -c {q(runner)} harbor-exec "$1" '
            '>"$1/out" 2>"$1/err" </dev/null ); echo $? >"$1/rc.tmp"; mv -f "$1/rc.tmp" "$1/rc"\n'
        )
        start = (
            f"D={q(job)}; cd \"$D\" || exit 1\n"
            f"{_CAPTURE_ENV}"
            "if command -v setsid >/dev/null 2>&1; then S=setsid; else S=; fi\n"
            # set -m: without job control bash starts a background job with
            # SIGINT and SIGQUIT ignored, and every process the command starts
            # inherits that (cancel-async-tasks' tests SIGINT a subprocess).
            f"( set -m; $S $__E /bin/bash --noprofile --norc -c {q(body)} harbor-job \"$D\" "
            "</dev/null >/dev/null 2>&1 & )\n"
        )
        # Deadline from before the start, so the in-container timeout (which
        # starts later) cannot fire before it and pass as a normal exit 137.
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout_sec if timeout_sec else None
        await self._session.execute(start, timeout=60, workdir="/", check=True)
        try:
            while True:
                slice_s = _WAIT_SLICE_S
                if deadline is not None:
                    slice_s = max(1, min(slice_s, int(deadline - loop.time()) + 1))
                wait = (
                    f"w=0; while [ ! -f {q(job)}/rc ] && [ $w -lt {slice_s} ]; do sleep 1; w=$((w+1)); done; "
                    f"cat {q(job)}/rc 2>/dev/null; true"
                )
                status = await self._retry(
                    lambda: self._session.execute(wait, timeout=slice_s + 30, workdir="/"),
                    "wait",
                )
                rc = status.stdout.strip()
                timed_out = deadline is not None and loop.time() >= deadline
                if rc and not (timed_out and rc == "137"):
                    break
                if timed_out:
                    # Includes the in-container `timeout -s KILL` firing.
                    raise RuntimeError(f"Command timed out after {timeout_sec} seconds")
            out = await self._retry(
                lambda: self._session.execute(f"head -c {_STDOUT_MAX} {q(job)}/out", timeout=60, workdir="/"),
                "read stdout",
            )
            err = await self._retry(
                lambda: self._session.execute(f"head -c {_STDERR_MAX} {q(job)}/err", timeout=60, workdir="/"),
                "read stderr",
            )
            return ExecResult(stdout=out.stdout, stderr=err.stdout, return_code=int(rc))
        finally:
            # Kills the command if we leave early (timeout, cancellation).
            cleanup = (
                f"p=$(cat {q(job)}/pid 2>/dev/null); "
                f"[ -f {q(job)}/rc ] || {{ [ -n \"$p\" ] && kill -KILL -- -\"$p\" 2>/dev/null; }}; "
                f"rm -rf -- {q(job)}"
            )
            try:
                await asyncio.wait_for(
                    asyncio.shield(self._session.execute(cleanup, timeout=30, workdir="/")), 45
                )
            except BaseException as exc:  # noqa: BLE001 - best effort
                self.logger.debug("detached-command cleanup failed: %s", exc)

    # --- files ---------------------------------------------------------------

    async def _put(self, data: bytes, target: str) -> None:
        """Writes bytes to a container path; every step is safe to retry."""
        parent = q(str(Path(target).parent))
        await self._retry(
            lambda: self._session.execute(f"mkdir -p -- {parent}", timeout=60, workdir="/", check=True),
            "mkdir",
        )
        chunks = [data[i : i + _UPLOAD_CHUNK] for i in range(0, len(data), _UPLOAD_CHUNK)] or [b""]
        if len(chunks) == 1:
            payload = base64.b64encode(chunks[0]).decode()
            await self._retry(
                lambda: self._session.execute(
                    f"base64 -d >{q(target)}", stdin=payload, timeout=120, workdir="/", check=True
                ),
                "upload",
            )
            return
        parts = [f"{target}.part{i:05d}" for i in range(len(chunks))]
        for part, chunk in zip(parts, chunks):
            payload = base64.b64encode(chunk).decode()
            await self._retry(
                lambda part=part, payload=payload: self._session.execute(
                    f"base64 -d >{q(part)}", stdin=payload, timeout=120, workdir="/", check=True
                ),
                "upload part",
            )
        listing = " ".join(q(p) for p in parts)
        assemble = (
            f"if [ -e {q(parts[0])} ]; then cat {listing} >{q(target)}.tmp && "
            f"mv -f {q(target)}.tmp {q(target)} && rm -f {listing}; fi; test -f {q(target)}"
        )
        await self._retry(
            lambda: self._session.execute(assemble, timeout=120, workdir="/", check=True),
            "assemble",
        )

    async def upload_file(self, source_path: Path | str, target_path: str) -> None:
        await self._put(Path(source_path).read_bytes(), target_path)

    async def upload_dir(self, source_dir: Path | str, target_dir: str) -> None:
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as archive:
            archive.add(str(source_dir), arcname=".")
        tmp = f"/tmp/.harbor-upload-{uuid.uuid4().hex}.tgz"
        try:
            await self._put(buf.getvalue(), tmp)
            await self._session.execute(
                f"mkdir -p -- {q(target_dir)} && tar --no-same-owner -xzf {tmp} -C {q(target_dir)}",
                timeout=120,
                workdir="/",
                check=True,
            )
        finally:
            await self._quiet(f"rm -f -- {tmp}")

    async def download_file(self, source_path: str, target_path: Path | str) -> None:
        src = q(source_path)
        stat = await self._retry(
            lambda: self._session.execute(f"wc -c <{src}", timeout=60, workdir="/", check=True),
            "size",
        )
        size = int(stat.stdout.strip())
        target = Path(target_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("wb") as out:
            for start in range(0, size, _DOWNLOAD_CHUNK):
                n = min(_DOWNLOAD_CHUNK, size - start)
                chunk = await self._retry(
                    lambda start=start, n=n: self._session.execute(
                        f"tail -c +{start + 1} {src} | head -c {n} | base64",
                        timeout=120,
                        workdir="/",
                        check=True,
                    ),
                    "download",
                )
                data = base64.b64decode(chunk.stdout)
                if len(data) != n:
                    raise OSError(f"short read of {source_path} at {start}: {len(data)} != {n}")
                out.write(data)

    async def download_dir(self, source_dir: str, target_dir: Path | str) -> None:
        tmp = f"/tmp/.harbor-download-{uuid.uuid4().hex}.tgz"
        try:
            await self._session.execute(
                f"tar -czf {tmp} -C {q(source_dir)} .", timeout=120, workdir="/", check=True
            )
            with tempfile.TemporaryDirectory() as local:
                path = Path(local) / "transfer.tgz"
                await self.download_file(tmp, path)
                Path(target_dir).mkdir(parents=True, exist_ok=True)
                with tarfile.open(path) as archive:
                    archive.extractall(target_dir, filter="data")
        finally:
            await self._quiet(f"rm -f -- {tmp}")

    # --- helpers -------------------------------------------------------------

    async def _retry(self, call, what: str):
        """Retries an idempotent call on transient gateway errors."""
        for attempt in range(_RETRIES):
            try:
                return await call()
            except PodmanContainerLostError:
                raise
            except PodmanGatewayError as exc:
                if exc.status_code not in _TRANSIENT or attempt == _RETRIES - 1:
                    raise
                self.logger.warning("LiteRegistry %s failed (%s); retrying", what, exc)
                await asyncio.sleep(2**attempt)

    async def _quiet(self, command: str) -> None:
        if self._session is None:
            return
        try:
            await self._session.execute(command, timeout=30, workdir="/")
        except PodmanGatewayError as exc:
            self.logger.debug("LiteRegistry cleanup %r failed: %s", command, exc)
