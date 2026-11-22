"""Whole-container memory sampling, opt-in for single-container serving stacks.

The root's PID/create-time, PID namespace and cgroup anchor the scope. Namespace
and cgroup enumeration also captures reparented workers and docker-exec children.
Components partition this inventory; they never independently rescan or sum a
PID twice. GPU compute PIDs are mandatory evidence of model coverage. USS is
the summable response; RSS/VMS remain diagnostics (shared mappings can repeat).
"""
from __future__ import annotations

import json
import math
import os
import re
import subprocess
import threading
from pathlib import Path

import psutil

MEMORY_FIELDS = ("uss_bytes", "rss_bytes", "vms_bytes", "pss_bytes")
SCOPE_FIELDS = ["model_scope_complete", "membership_changed", "scope_error",
                "pid_identities", "model_pids", "scope_pids", "gpu_pids",
                "n_transient_pids", "transient_uss_bytes"]


def _identity(entry: dict) -> tuple[int, float]:
    return entry["pid"], entry["create_time"]


def _cgroups(pid: int) -> dict[str, str]:
    result = {}
    for line in Path(f"/proc/{pid}/cgroup").read_text().splitlines():
        _, controllers, path = line.split(":", 2)
        result[controllers] = path
    return result


def _namespace(pid: int) -> str:
    return os.readlink(f"/proc/{pid}/ns/pid")


def _namespace_pid(pid: int) -> int:
    for line in Path(f"/proc/{pid}/status").read_text().splitlines():
        if line.startswith("NSpid:"):
            return int(line.split()[-1])
    raise ValueError("kernel does not expose NSpid for container identity")


def _within_cgroups(candidate: dict, anchor: dict) -> bool:
    # A root '/' group is shared with the host and provides no isolation.
    useful = {key: value for key, value in anchor.items() if value != "/"}
    return bool(useful) and all(
        key in candidate and (candidate[key] == value or
                              candidate[key].startswith(value.rstrip("/") + "/"))
        for key, value in useful.items())


def gpu_compute_pids(devices: list[int]) -> set[int]:
    pids = set()
    for device in devices:
        result = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits",
             "-i", str(device)], capture_output=True, text=True, timeout=10, check=True)
        lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
        if not lines or any(not line.isdigit() for line in lines):
            raise ValueError(f"GPU {device}: missing or malformed compute PID evidence")
        pids.update(int(line) for line in lines)
    if not pids:
        raise ValueError("no model-holding GPU process found")
    return pids


class ContainerSampler:
    def __init__(self, spec: dict, output_dir: Path):
        if spec.get("scope_version") != 2:
            raise ValueError("container scope requires version 2; regenerate the cell templates")
        self.spec = spec
        self.root_pid = int(spec["root_pid"])
        self.root_create_time = float(spec["root_create_time"])
        if self.root_pid <= 0 or not math.isfinite(self.root_create_time):
            raise ValueError("invalid container root identity")
        self.components = spec["components"]
        roles = [c["role"] for c in self.components]
        labels = [c["label"] for c in self.components]
        if (sorted(roles) != ["auxiliary", "engine", "orchestration"] or
                len(set(labels)) != 3 or any(c.get("group") != "engine" for c in self.components)):
            raise ValueError("container scope requires three disjoint roles in the engine aggregate")
        self.engine_pattern = re.compile(spec.get("engine_pattern", r"EngineCore"))
        self.orchestration_pattern = re.compile(spec.get(
            "orchestration_pattern", r"triton_python_backend_stub"))
        self.devices = [int(d) for d in spec["gpu_devices"]]
        if not self.devices:
            raise ValueError("model scope requires GPU devices")
        self.namespace = None
        self.cgroups = None
        self.active: dict[tuple[int, float], dict] = {}
        self.core: set[tuple[int, float]] = set()
        self.role_history: dict[tuple[int, float], str] = {}
        self.previous_layout = None
        self.lost_identity_error = ""
        self.output_dir = output_dir
        self.lock = threading.Lock()

    def inventory(self) -> list[dict]:
        try:
            root = psutil.Process(self.root_pid)
            if root.create_time() != self.root_create_time:
                self.lost_identity_error = "container root PID was reused"
                raise ValueError(self.lost_identity_error)
            if _namespace_pid(self.root_pid) != 1:
                raise ValueError("container root must be namespace PID1, not an engine child")
            namespace = _namespace(self.root_pid)
            cgroups = _cgroups(self.root_pid)
        except (FileNotFoundError, ProcessLookupError, psutil.NoSuchProcess) as exc:
            self.lost_identity_error = "container root process identity lost"
            raise ValueError(self.lost_identity_error) from exc
        if namespace == _namespace(os.getpid()) or not _within_cgroups(cgroups, cgroups):
            raise ValueError("container scope is not isolated from the host")
        if self.namespace is None:
            identity = self.output_dir / "scope_identity.json"
            identity.write_text(json.dumps({
                "scope_type": "container_tree", "scope_version": 2, "root_pid": self.root_pid,
                "root_create_time": self.root_create_time,
                "pid_namespace": namespace, "cgroups": cgroups,
                "gpu_devices": self.devices}, indent=2))
            identity.chmod(0o644)
            self.namespace, self.cgroups = namespace, cgroups
        if namespace != self.namespace or cgroups != self.cgroups:
            raise ValueError("container namespace/cgroup identity changed")
        found = []
        for proc in psutil.process_iter():
            try:
                proc = psutil.Process(proc.pid)  # Do not reuse process_iter's cached PID identity.
                in_cgroup = _within_cgroups(_cgroups(proc.pid), self.cgroups)
                if not in_cgroup:
                    if _namespace(proc.pid) == self.namespace:
                        raise ValueError(f"PID {proc.pid} shares container namespace outside its cgroup")
                    continue
                # Cgroup is authoritative for descendants that create a nested
                # PID namespace. Intersecting with the root namespace would
                # silently omit those container processes.
                if proc.status() == psutil.STATUS_ZOMBIE:
                    continue
                found.append({"proc": proc, "pid": proc.pid, "ppid": proc.ppid(),
                              "create_time": proc.create_time(), "cmdline": " ".join(proc.cmdline())})
            except (FileNotFoundError, ProcessLookupError, psutil.NoSuchProcess):
                continue  # The post-sample inventory catches membership races.
        if (self.root_pid, self.root_create_time) not in {_identity(p) for p in found}:
            self.lost_identity_error = "container PID1 missing from scope: identity lost/replaced"
            raise ValueError(self.lost_identity_error)
        return found

    def partition(self, inventory: list[dict]) -> dict[int, str]:
        by_pid = {p["pid"]: p for p in inventory}
        # A GPU context proves scope coverage, not a semantic role. In particular
        # Triton's PID1 can own a context without being the inference worker.
        engines = {p["pid"] for p in inventory if self.engine_pattern.search(p["cmdline"])}
        engines |= {p["pid"] for p in inventory
                    if self.role_history.get((p["pid"], p["create_time"])) == "engine"}
        roles = {}
        for entry in inventory:
            pid = entry["pid"]
            cursor, visited = pid, set()
            while cursor in by_pid and cursor not in visited and cursor not in engines:
                visited.add(cursor)
                cursor = by_pid[cursor]["ppid"]
            identity = (pid, entry["create_time"])
            if identity in self.role_history:
                roles[pid] = self.role_history[identity]
                if pid in engines and roles[pid] != "engine":
                    self.lost_identity_error = f"ambiguous role change for process identity {identity}"
            elif cursor in engines:
                roles[pid] = "engine"
            elif pid == self.root_pid or self.orchestration_pattern.search(entry["cmdline"]):
                roles[pid] = "orchestration"
            else:
                roles[pid] = "auxiliary"
        return roles

    def _core_pattern(self, identity: tuple[int, float], cmd: str) -> bool:
        return (identity == (self.root_pid, self.root_create_time) or
                bool(self.engine_pattern.search(cmd)) or bool(self.orchestration_pattern.search(cmd)))

    def _observe(self, inventory: list[dict], roles: dict[int, str], ts: float) -> None:
        for entry in inventory:
            identity = _identity(entry)
            # Identity is (PID, create time): a PID number seen again with a new
            # create time is a new identity. A core identity replaced this way is
            # absent from the post-sample inventory, and core loss latches.
            pid, ctime = identity
            cmd = entry["cmdline"]
            if self._core_pattern(identity, cmd):
                self.core.add(identity)
            record = self.active.setdefault(identity, {"pid": pid, "create_time": ctime,
                                                       "first_seen_ts": ts})
            record.update(cmdline=cmd, role=roles[pid], last_seen_ts=ts)

    def _bind_late_gpu_evidence(self, after: list[dict]) -> None:
        # A process born during the pass can open a GPU context after the first
        # query. Query again before any newcomer is classified as non-core, and
        # bind each GPU PID to the identity the post-sample inventory saw.
        post_gpu = gpu_compute_pids(self.devices)
        post_pids = {p["pid"] for p in after}
        for entry in after:
            if entry["pid"] not in post_gpu:
                continue
            self.core.add(_identity(entry))  # A later exit latches as core loss.
            try:
                if psutil.Process(entry["pid"]).create_time() != entry["create_time"]:
                    raise ValueError(f"GPU PID {entry['pid']} changed identity after the "
                                     "post-sample inventory")
            except psutil.NoSuchProcess:
                pass  # Already gone; the core-loss check covers it.
        if not post_gpu <= post_pids:
            raise ValueError(f"GPU PIDs outside scope after sampling: {sorted(post_gpu - post_pids)}")

    def tick(self, ts: float) -> tuple[list[dict], dict[str, dict]]:
        # Watchdog can abandon a timed-out call. Never let its replacement race
        # the original thread's membership/identity state.
        if not self.lock.acquire(blocking=False):
            raise ValueError("previous container sample still running")
        try:
            return self._tick(ts)
        finally:
            self.lock.release()

    def _tick(self, ts: float) -> tuple[list[dict], dict[str, dict]]:
        error, model_complete, changed = "", False, False
        before, after = None, None
        sampled, model_pids, gpu_pids, roles, vanished = {}, set(), set(), {}, set()
        previous = set(self.active)
        try:
            before = self.inventory()
            roles = self.partition(before)
            self._observe(before, roles, ts)
            gpu_pids = gpu_compute_pids(self.devices)
            scope_pids = {p["pid"] for p in before}
            self.core.update(_identity(p) for p in before if p["pid"] in gpu_pids)
            if not gpu_pids <= scope_pids:
                raise ValueError(f"GPU PIDs outside scope: {sorted(gpu_pids - scope_pids)}")
            if self.lost_identity_error:
                raise ValueError(self.lost_identity_error)
            ambiguous = {pid for pid in gpu_pids if roles[pid] == "auxiliary"}
            if ambiguous:
                raise ValueError(f"ambiguous inference role for unclassified GPU processes: {sorted(ambiguous)}")
            model_pids = {pid for pid in gpu_pids if roles[pid] == "engine"}
            if not model_pids:
                raise ValueError("ambiguous inference role: no GPU process belongs to a verified engine subtree")
            for entry in before:
                pid, ctime = _identity(entry)
                try:
                    if psutil.Process(pid).create_time() != ctime:
                        if (pid, ctime) in self.core:
                            self.lost_identity_error = f"PID {pid} reused before sampling"
                            raise ValueError(self.lost_identity_error)
                        raise psutil.NoSuchProcess(pid)  # Non-core: it vanished.
                    mem = entry["proc"].memory_full_info()
                except psutil.NoSuchProcess:
                    vanished.add((pid, ctime))
                    continue
                values = {f: getattr(mem, f.removesuffix("_bytes"), None) for f in MEMORY_FIELDS}
                if any(v is None or not math.isfinite(v) or v < 0 for v in values.values()):
                    raise ValueError(f"PID {pid}: USS/RSS/VMS/PSS unavailable")
                sampled[pid] = values
            after = self.inventory()
            if {_identity(p) for p in after} - {_identity(p) for p in before}:
                self._bind_late_gpu_evidence(after)
        except (OSError, psutil.Error, ValueError, subprocess.SubprocessError) as exc:
            error = str(exc)

        if before is not None:
            identities = {_identity(p) for p in before}
            post_identities = {_identity(p) for p in after} if after is not None else identities
            added_during_sample = post_identities - identities
            post_roles = roles
            if after is not None:
                post_roles = self.partition(after) if added_during_sample else roles
                self._observe(after, post_roles, ts)
            post_identities = post_identities - vanished
            lost = set(self.active) - post_identities
            core_lost = lost & self.core
            if core_lost and not self.lost_identity_error:
                self.lost_identity_error = f"sampled process identity lost/replaced: {sorted(core_lost)}"
            departed = [self.active[key] for key in sorted(lost - self.core)]
            for key in lost:
                del self.active[key]
            changed = identities != post_identities or bool(previous and identities != previous)
            layout = (tuple(sorted((p["pid"], p["create_time"], p["ppid"], roles[p["pid"]], p["cmdline"])
                                   for p in before)), tuple(sorted(gpu_pids)))
            if changed or departed or layout != self.previous_layout:
                audit = self.output_dir / "scope_membership.jsonl"
                try:
                    with audit.open("a") as stream:
                        stream.write(json.dumps({
                            "ts_unix": ts, "model_pids": sorted(model_pids), "gpu_pids": sorted(gpu_pids),
                            "processes": [{k: v for k, v in p.items() if k != "proc"} |
                                          {"role": roles[p["pid"]]} for p in before],
                            "post_identities": sorted(post_identities), "departed": departed,
                            # Post-sample newcomers: not in this tick's sums.
                            "added": [{k: v for k, v in p.items() if k != "proc"} |
                                      {"role": post_roles[p["pid"]]} for p in after or []
                                      if _identity(p) in added_during_sample],
                        }) + "\n")
                    audit.chmod(0o644)
                    self.previous_layout = layout
                except OSError as exc:
                    error = str(exc)
            dropped = (identities - post_identities) - self.core
            before = [p for p in before if _identity(p) not in dropped]
            for pid, _ in dropped:
                sampled.pop(pid, None)
            # A non-core birth during the pass is registered by _observe and
            # sampled from the next tick; it is not part of this tick's sums.
            core_born = {key for key in added_during_sample
                         if key in self.core or key[0] in gpu_pids}
            if core_born and not error:
                error = f"membership changed during sampling: core {sorted(core_born)}"
        else:
            before = []

        error = self.lost_identity_error or error
        if not error:
            model_complete = bool(model_pids) and model_pids <= sampled.keys()
            if model_complete:
                self.role_history.update({_identity(p): roles[p["pid"]] for p in before})

        complete = not error and model_complete
        transient = [sampled[p["pid"]] for p in before
                     if p["pid"] in sampled and _identity(p) not in self.core]
        rows = []
        for comp in self.components:
            members = [p for p in before if roles.get(p["pid"]) == comp["role"]]
            pids = {p["pid"] for p in members}
            values = {f: sum(sampled[pid][f] for pid in pids if pid in sampled) for f in MEMORY_FIELDS}
            rows.append({"ts_unix": ts, "label": comp["label"], "group": "engine",
                         "n_pids_matched": len(pids), "n_pids_sampled": len(pids & sampled.keys()),
                         "n_pgids_alive": None, "n_pids_unexpected": 0,
                         "membership_complete": complete,
                         "pids": ";".join(map(str, sorted(pids & sampled.keys()))),
                         "pid_identities": ";".join(sorted(f"{p['pid']}@{p['create_time']}" for p in members)),
                         **values})
        # Semicolons keep all evidence fields safe for the streaming awk health
        # checker, which deliberately uses comma as its field separator.
        aggregate = {
            "n_components_expected": 3, "n_components_complete": 3 if complete else 0,
            "n_pids_sampled": len(sampled), "n_pids_unexpected": 0,
            "model_scope_complete": model_complete, "membership_changed": changed,
            "scope_error": error.replace(",", ";").replace("\n", " ").replace('"', "'"),
            "pid_identities": ";".join(f"{p['pid']}@{p['create_time']}" for p in before),
            "scope_pids": ";".join(str(p["pid"]) for p in before),
            "model_pids": ";".join(map(str, sorted(model_pids))),
            "gpu_pids": ";".join(map(str, sorted(gpu_pids))),
            "n_transient_pids": len(transient),
            "transient_uss_bytes": sum(s["uss_bytes"] for s in transient),
            **{f: sum(s[f] for s in sampled.values()) if complete else None for f in MEMORY_FIELDS},
        }
        return rows, {"engine": aggregate}
