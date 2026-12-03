"""Live checks of LiteRegistryEnvironment against a real gateway (not run in CI).

LITEREGISTRY_GATEWAY=http://host:port PYTHONPATH=scripts/beaker \
    uv run python scripts/beaker/test_literegistry_env.py

Uses one fleet container (a TB Lite image with WORKDIR /workspace) and closes it.
"""

import asyncio
import hashlib
import os
import sys
import tempfile
import time
from pathlib import Path

from harbor.models.task.config import EnvironmentConfig
from harbor.models.trial.paths import TrialPaths

import literegistry_env
from literegistry_env import LiteRegistryEnvironment

IMAGE = os.environ.get(
    "LR_TEST_IMAGE", "shashankg209/openthoughts-tblite:auth_token_race_condition-f075e46"
)
failures = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}")
    if not ok:
        failures.append(name)


async def main():
    LiteRegistryEnvironment.preflight()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        paths = TrialPaths(trial_dir=tmp / "trial")
        paths.mkdir()
        env = LiteRegistryEnvironment(
            environment_dir=tmp,
            environment_name="lr-test",
            session_id=f"lr-test__{os.getpid()}",
            trial_paths=paths,
            task_env_config=EnvironmentConfig(docker_image=IMAGE),
        )
        await env.start(force_build=False)
        try:
            r = await env.exec("pwd; echo \"$PATH\"; echo \"${HOME}\"", timeout_sec=30)
            pwd, path, home = (r.stdout.splitlines() + ["", "", ""])[:3]
            check("workdir is the image WORKDIR", pwd == "/workspace", repr(pwd))
            # The worker's login shell would give /usr/local/sbin first.
            check("PATH is podman exec's, not /etc/profile's", not path.startswith("/usr/local/sbin:"), repr(path))
            check("HOME set", home == "/root", repr(home))

            r = await env.exec("pwd; echo \"$FOO\"", cwd="/tmp", env={"FOO": "bar baz"}, timeout_sec=30)
            check("cwd + env", r.stdout.split() == ["/tmp", "bar", "baz"], repr(r.stdout))

            r = await env.exec("echo out; echo err >&2; exit 124", timeout_sec=30)
            check("natural exit 124 is not a timeout", (r.return_code, r.stdout, r.stderr) == (124, "out\n", "err\n"), repr(r))

            t0 = time.monotonic()
            try:
                await env.exec("sleep 60", timeout_sec=5)
                check("sync timeout raises", False)
            except RuntimeError as exc:
                check("sync timeout raises", str(exc).startswith("Command timed out"), f"{time.monotonic() - t0:.1f}s")
            r = await env.exec("ps -eo args | grep -c '^sleep 60' || true", timeout_sec=30)
            check("sync timeout killed the command", r.stdout.strip() == "0", repr(r.stdout))

            big = "x" * (300 * 1024)
            r = await env.exec(f"cat <<'EOF' | wc -c\n{big}\nEOF", timeout_sec=60)
            check("300 KiB command (docker path: E2BIG)", r.stdout.strip() == str(len(big) + 1), repr(r.stdout))

            r = await env.exec("sleep 2; echo done; echo e >&2; exit 3")
            check("detached (no timeout)", (r.return_code, r.stdout, r.stderr) == (3, "done\n", "e\n"), repr(r))
            r = await env.exec("pwd; echo \"$FOO\"", cwd="/tmp", env={"FOO": "x"})
            check("detached cwd + env", r.stdout.split() == ["/tmp", "x"], repr(r.stdout))
            # Harbor runs the tests without a timeout. As under docker exec, the
            # command must not start with SIGINT/SIGQUIT ignored (mask 0x6).
            r = await env.exec("sed -n 's/^SigIgn:[[:space:]]*//p' /proc/self/status")
            check("detached keeps SIGINT/SIGQUIT", int(r.stdout.strip() or "6", 16) & 6 == 0, repr(r.stdout))

            literegistry_env._SYNC_MAX_S = 2  # route a short timeout through the detached path
            t0 = time.monotonic()
            try:
                await env.exec("sleep 77", timeout_sec=6)
                check("detached timeout raises", False)
            except RuntimeError as exc:
                check("detached timeout raises", str(exc).startswith("Command timed out"), f"{time.monotonic() - t0:.1f}s")
            r = await env.exec("ps -eo args | grep -c '^sleep 77' || true", timeout_sec=30)
            check("detached timeout killed the command", r.stdout.strip() == "0", repr(r.stdout))
            literegistry_env._SYNC_MAX_S = 280

            data = os.urandom(2 * 1024 * 1024 + 123)
            src = tmp / "blob"
            src.write_bytes(data)
            await env.upload_file(src, "/opt/lrtest/blob")
            await env.download_file("/opt/lrtest/blob", tmp / "back")
            check("2 MiB file round trip", hashlib.sha256((tmp / "back").read_bytes()).digest() == hashlib.sha256(data).digest())

            (tmp / "d/sub").mkdir(parents=True)
            (tmp / "d/sub/a.txt").write_text("hello")
            await env.upload_dir(tmp / "d", "/opt/lrtest/dir")
            r = await env.exec("stat -c %U /opt/lrtest/dir/sub/a.txt; cat /opt/lrtest/dir/sub/a.txt", timeout_sec=30)
            check("upload_dir (root-owned)", r.stdout.split() == ["root", "hello"], repr(r.stdout))
            await env.download_dir("/opt/lrtest/dir", tmp / "dback")
            check("download_dir", (tmp / "dback/sub/a.txt").read_text() == "hello")

            r = await env.exec("id -un", user="nobody", timeout_sec=30)
            check("user switch", r.stdout.strip() == "nobody", repr(r.stdout + r.stderr))
        finally:
            await env.stop(delete=True)
    print("FAILURES:", failures or "none")
    sys.exit(1 if failures else 0)


asyncio.run(main())
