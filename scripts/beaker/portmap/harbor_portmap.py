"""Per-trial ports for tasks whose servers listen on fixed ports (see portmap.c).

run_eval_in_job.sh copies this module into the harbor package as
``harbor/portmap.py`` and patches ``DockerEnvironment._docker_compose_paths``
to append ``compose_override(self)``. For a task listed in tasks.json, the
override bind-mounts portmap.so as /etc/ld.so.preload plus a per-trial
/etc/harbor-portmap.conf that maps each of the task's fixed ports to a port
allocated here for this trial only. Allocations are never reused within a job.

Environment:
  HARBOR_PORTMAP_SO     path to portmap.so (unset: feature off)
  HARBOR_PORTMAP_TASKS  path to tasks.json
"""

import errno
import json
import os
import random
import socket
import threading
from pathlib import Path

_SO = os.environ.get("HARBOR_PORTMAP_SO", "")
_TASKS = os.environ.get("HARBOR_PORTMAP_TASKS", "")
_LO, _HI = 20000, 32767  # below Linux's default ephemeral range (32768-60999)

_lock = threading.Lock()
_taken: set[int] = set()
_rng = random.SystemRandom()
_task_ports: dict[str, list[int]] | None = None


def _ports_for(task: str) -> list[int]:
    global _task_ports
    if _task_ports is None:
        try:
            raw = json.loads(Path(_TASKS).read_text())
            _task_ports = {k: [int(p) for p in v] for k, v in raw.items() if not k.startswith("_")}
        except (OSError, ValueError):
            _task_ports = {}
    return _task_ports.get(task, [])


def _port_range() -> tuple[int, int]:
    hi = _HI
    try:
        ephemeral_lo = int(Path("/proc/sys/net/ipv4/ip_local_port_range").read_text().split()[0])
        if ephemeral_lo - 1 - _LO >= 2000:
            hi = min(hi, ephemeral_lo - 1)
    except (OSError, ValueError, IndexError):
        pass
    return _LO, hi


def _is_free(port: int) -> bool:
    for family, addr in ((socket.AF_INET, "0.0.0.0"), (socket.AF_INET6, "::")):
        try:
            with socket.socket(family, socket.SOCK_STREAM) as s:
                if family == socket.AF_INET6:
                    s.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
                s.bind((addr, port))
        except OSError as e:
            if family == socket.AF_INET or e.errno in (errno.EADDRINUSE, errno.EACCES):
                return False
    return True


def _allocate(n: int) -> list[int]:
    lo, hi = _port_range()
    out: list[int] = []
    with _lock:
        for _ in range(20000):
            if len(out) == n:
                break
            p = _rng.randint(lo, hi)
            if p not in _taken and _is_free(p):
                _taken.add(p)
                out.append(p)
    if len(out) != n:
        raise RuntimeError(f"portmap: no free ports in {lo}-{hi}")
    return out


def compose_override(env) -> Path | None:
    """The trial's port-remap compose file, created on first call; None if the task has no fixed ports."""
    if "_portmap_compose" in env.__dict__:
        return env._portmap_compose
    env._portmap_compose = None
    ports = _ports_for(Path(env.environment_dir).parent.name)
    if not ports or not _SO or not Path(_SO).is_file():
        return None
    mapping = dict(zip(ports, _allocate(len(ports))))
    # Absolute paths: compose resolves a relative bind source against --project-directory (the task's
    # environment dir, not harbor's cwd), and podman then creates an empty directory there and mounts it.
    d = Path(env.trial_paths.trial_dir).resolve() / "portmap"
    d.mkdir(parents=True, exist_ok=True)
    conf = d / "harbor-portmap.conf"
    conf.write_text("".join(f"{task_port} {trial_port}\n" for task_port, trial_port in mapping.items()))
    preload = d / "ld.so.preload"
    preload.write_text("/usr/local/lib/harbor-portmap.so\n")
    for f in (conf, preload):
        f.chmod(0o644)
    mounts = [
        (str(Path(_SO).resolve()), "/usr/local/lib/harbor-portmap.so"),
        (str(conf), "/etc/harbor-portmap.conf"),
        (str(preload), "/etc/ld.so.preload"),
    ]
    for src, _ in mounts:
        if not (Path(src).is_absolute() and Path(src).is_file()):
            raise RuntimeError(f"portmap: bind source {src} is not an absolute path to a file")
    compose = {
        "services": {
            "main": {
                "volumes": [
                    {"type": "bind", "source": src, "target": dst, "read_only": True} for src, dst in mounts
                ]
            }
        }
    }
    path = d / "docker-compose-portmap.yaml"
    path.write_text(json.dumps(compose, indent=2) + "\n")  # JSON is valid YAML
    env.logger.info(f"portmap: task ports -> trial ports {mapping}")
    env._portmap_compose = path
    return path
