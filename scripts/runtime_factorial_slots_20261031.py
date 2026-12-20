"""Transport-only model/slot binding for the October 31 campaign.

The scientific config, worker, queue and policy stay unchanged. The launcher's
existing --gpu override records the actual request in launcher_manifest.json.
T4 BF16 is a hardware-emulated stratum, not a native-BF16 hardware claim.
"""

from __future__ import annotations

import json
import re
import subprocess
from copy import deepcopy
from datetime import UTC, datetime
from pathlib import Path

SLOT_MODELS = {
    "jfactor1031-a": "Qwen/Qwen3.5-35B-A3B",
    "jfactor1031-b": "Qwen/Qwen3.5-9B",
    "jfactor1031-c": "Qwen/Qwen3.5-27B",
    "jfactor1031-d": "Qwen/Qwen3.5-2B",
}
SLOT_GPU = {name: "T4" if name.endswith("-d") else "G4" for name in SLOT_MODELS}
MODEL_SLOT = {model: session for session, model in SLOT_MODELS.items()}
AMBIGUOUS_ALLOCATIONS = {
    "request_inflight_requires_review", "allocation_ambiguous_requires_review",
    "authentication_wait", "allocation_succeeded_awaiting_kernel",
}


def cached_session_metadata(session, *, command=None):
    """Read only one local cached hardware label, without URLs or credentials."""
    from experiments.runners.artifact_transport import _kernel_health_command

    if session not in SLOT_MODELS:
        raise ValueError("session_outside_factorial_model_slot_allowlist")
    args = _kernel_health_command(session, 10)
    args[-1] = (
        "import json;from colab_cli.state import StateStore;"
        f"name={session!r};row=StateStore().get(name);"
        "result={'session':name,'cached':row is not None};"
        "result.update(gpu=str(getattr(row.accelerator,'value',row.accelerator)).upper(),"
        "local_running=bool(row.running))if row is not None and row.name==name else None;"
        "print(json.dumps(result))"
    )
    try:
        if command is None:
            result = subprocess.run(args, capture_output=True, text=True, check=False, timeout=15)
        else:
            result = command(args, timeout=15)
        if result.returncode != 0 or len(result.stdout or "") > 2048:
            raise ValueError("cached_hardware_probe_failed")
        value = json.loads(result.stdout or "")
        if (not isinstance(value, dict) or value.get("session") != session
                or type(value.get("cached")) is not bool):
            raise ValueError("cached_hardware_reply_invalid")
        expected = {"session", "cached", "gpu", "local_running"} if value["cached"] else {
            "session", "cached"
        }
        if (set(value) != expected or value["cached"] and (
                type(value.get("local_running")) is not bool
                or value.get("gpu") not in {"G4", "T4", "L4", "A100", "H100", "NONE", "CPU"})):
            raise ValueError("cached_hardware_reply_fields_invalid")
        return value
    except Exception as error:
        return {"session": session, "status": "metadata_unavailable",
                "error_class": type(error).__name__}


def allocation_wait_kind(result, gpu):
    """Classify captured private CLI output; never return server text or URLs."""
    output = ((result.stdout or "") + (result.stderr or ""))[:1048576]
    if re.search(r"Backend rejected accelerator ['\"]" + re.escape(gpu) + r"['\"]", output):
        return "accelerator_denied_or_unavailable"
    if re.search(r"TooManyAssignmentsError|Allocation refused \(precondition failed\)|"
                 r"too many (?:active )?sessions|quota or entitlement for this accelerator",
                 output, re.IGNORECASE):
        return "allocation_capacity_wait"
    if re.search(r"RefreshError|invalid_grant|unauthorized|authorization required|"
                 r"authentication (?:failed|required)|\bHTTP(?:Error)?[: ]+40[13]\b",
                 output, re.IGNORECASE):
        return "authentication_wait"
    return "allocation_ambiguous_requires_review"


def assert_slot_job(session, job):
    if session not in SLOT_MODELS or job.get("model_id") != SLOT_MODELS[session]:
        raise ValueError("exact_factorial_model_slot_binding_required")


def launch_gpu_override(argv, *, root, session, job, phase):
    """Append a hardware flag only to an exact normal launch, never collection."""
    assert_slot_job(session, job)
    result = list(argv)
    if phase != "launch":
        return result
    script = str(Path(root) / "experiments/runners/launch_colab.py")
    config = str(Path(root) / job["config"])
    if (len(result) < 5 or result[1:3] != [script, config]
            or "--collect-only" in result or result.count("--session") != 1):
        raise ValueError("gpu_override_requires_exact_normal_launch_argv")
    position = result.index("--session")
    if position + 1 >= len(result) or result[position + 1] != session:
        raise ValueError("gpu_override_session_argument_mismatch")
    if "-g" in result or any(item.startswith("--gpu=") for item in result):
        raise ValueError("ambiguous_existing_gpu_flag_refused")
    if result.count("--gpu") > 1:
        raise ValueError("duplicate_gpu_override_refused")
    if "--gpu" in result:
        position = result.index("--gpu")
        if position + 1 >= len(result) or result[position + 1] != SLOT_GPU[session]:
            raise ValueError("existing_gpu_override_conflicts_with_bound_slot")
    else:
        result += ["--gpu", SLOT_GPU[session]]
    return result


class FactorialModelSlotMixin:
    """Place before IdleRuntimeRecoveryMixin in the new controller's MRO.

    The legacy dispatch loop keeps a single mutable ready list, then calls
    session_dispatchable before pop(0). We retain that exact list and move only
    the matching model to its front *after* its own slot passes health checks.
    A blocked G4 model therefore cannot block the ready 2B job in the T4 slot.
    """

    def ready_jobs(self):
        ready = super().ready_jobs()
        if not isinstance(ready, list):
            raise ValueError("mutable_ready_job_list_required_for_model_slot_binding")
        if any(job.get("model_id") not in MODEL_SLOT for job in ready):
            raise ValueError("ready_job_model_outside_factorial_slot_allowlist")
        self._factorial_slot_ready_jobs = ready
        return ready

    def session_dispatchable(self, session):
        if session not in SLOT_MODELS or session not in self.plan["sessions"]:
            raise ValueError("session_outside_factorial_model_slot_allowlist")
        ready = getattr(self, "_factorial_slot_ready_jobs", None)
        if not isinstance(ready, list):
            return False
        matches = [index for index, job in enumerate(ready)
                   if job.get("model_id") == SLOT_MODELS[session]]
        if not matches:
            return False
        if not super().session_dispatchable(session):
            return False
        if not self.ensure_bound_transport(session, ready[matches[0]]):
            return False
        # Preserve the list identity used by the dispatch loop. No queue job,
        # dependency, persisted config or scientific input is edited here.
        ready.insert(0, ready.pop(matches[0]))
        return True

    def transport_wait(self, session, job, status, *, returncode=None, error_class=None):
        item = self.state.setdefault("transport_preallocations", {}).setdefault(session, {})
        item.update(status=status, updated_at=datetime.now(UTC).isoformat())
        detail = {"session": session, "requested_gpu": SLOT_GPU[session], "status": status}
        if type(returncode) is int:
            detail["returncode"] = returncode
        if (isinstance(error_class, str)
                and re.fullmatch("[A-Za-z_][A-Za-z0-9_]{0,79}", error_class)):
            detail["error_class"] = error_class
        if status != "verified_idle":
            row = self.state["jobs"][job["id"]]
            row["preallocation_failures"] = int(row.get("preallocation_failures", 0)) + 1
            history = row.setdefault("preallocation_history", [])
            history.append({**detail, "at": item["updated_at"]})
            del history[:-64]
        if self.save() is False:
            return False
        self.event("transport_preallocation_wait", job=job["id"], **detail,
                   experiment_attempt_consumed=False, scientific_status_changed=False)
        self.session_backoff(session, "preallocation_" + status)
        return False

    def ensure_bound_transport(self, session, job):
        """Allocate before source packing, once, only for a proven missing name.

        Unknown outcomes persist an in-flight journal. Without a verified local
        idle kernel they do not trigger another allocation: a timed-out POST
        may already have allocated an otherwise unregistered remote runtime.
        """
        from experiments.runners.artifact_transport import probe_existing_kernel

        assert_slot_job(session, job)
        if (session in self.active or session in self.analysis_waiting
                or session in self.state.get("protected_sessions", {})):
            return False
        health = probe_existing_kernel(session, timeout=15)
        code = health.get("health_code")
        item = self.state.setdefault("transport_preallocations", {}).setdefault(session, {})
        if code == "remote_idle":
            cached = cached_session_metadata(session, command=self.command)
            if (session in self.state.get("owned_sessions", []) and cached.get("cached") is True
                    and cached.get("local_running") is False
                    and cached.get("gpu") == SLOT_GPU[session]):
                item.update(status="verified_idle", requested_gpu=SLOT_GPU[session],
                            updated_at=datetime.now(UTC).isoformat())
                return self.save() is not False
            return self.transport_wait(session, job, "owned_idle_hardware_unverified_preserved")
        if code != "local_session_missing":
            return self.transport_wait(session, job, "busy_or_unknown_kernel_preserved")
        if item.get("status") in AMBIGUOUS_ALLOCATIONS:
            self.session_backoff(session, "preallocation_ambiguous_outcome_preserved")
            return False
        try:
            # reserve() independently confirms missing registration and durably
            # records exact ownership before any external allocation request.
            self.reserve(session)
            if self.save() is False:
                return False
        except Exception as error:
            return self.transport_wait(session, job, "ownership_reservation_unverified",
                                       error_class=type(error).__name__)
        if (session not in self.state.get("owned_sessions", [])
                or probe_existing_kernel(session, timeout=15).get("health_code")
                != "local_session_missing"):
            return self.transport_wait(session, job, "registration_changed_before_allocation")
        before_request = deepcopy(item)
        item.update(status="request_inflight_requires_review", requested_gpu=SLOT_GPU[session],
                    request_count=int(item.get("request_count", 0)) + 1,
                    requested_at=datetime.now(UTC).isoformat())
        if self.save() is False:
            # No request was sent. Do not leave an in-memory ambiguous journal
            # that would prevent retry after persistence becomes healthy again.
            item.clear()
            item.update(before_request)
            return False
        try:
            result = self.command(
                ["colab", "new", "-s", session, "--gpu", SLOT_GPU[session]], timeout=55
            )
        except Exception as error:
            return self.transport_wait(session, job, "allocation_ambiguous_requires_review",
                                       error_class=type(error).__name__)
        if result.returncode != 0:
            kind = allocation_wait_kind(result, SLOT_GPU[session])
            return self.transport_wait(session, job, kind, returncode=result.returncode)
        health = probe_existing_kernel(session, timeout=15)
        cached = cached_session_metadata(session, command=self.command)
        if (health.get("health_code") != "remote_idle" or cached.get("cached") is not True
                or cached.get("local_running") is not False
                or cached.get("gpu") != SLOT_GPU[session]):
            return self.transport_wait(session, job, "allocation_succeeded_awaiting_kernel")
        item.update(status="verified_idle", requested_gpu=SLOT_GPU[session],
                    updated_at=datetime.now(UTC).isoformat())
        if self.save() is False:
            return False
        self.event("transport_preallocated_before_source_packing", session=session,
                   job=job["id"], requested_gpu=SLOT_GPU[session],
                   experiment_attempt_consumed=False, scientific_config_modified=False)
        return True

    def launch(self, session, job):
        assert_slot_job(session, job)
        return super().launch(session, job)

    def spawn(self, session, job, argv, phase, timeout, **kwargs):
        actual = launch_gpu_override(argv, root=self.root, session=session, job=job, phase=phase)
        if phase == "launch":
            self.event(
                "bound_model_transport_gpu_override", session=session, job=job["id"],
                model_id=job["model_id"], requested_gpu=SLOT_GPU[session],
                scientific_config_modified=False,
                hardware_stratum=("T4_hardware_emulated_BF16_not_native_BF16_hardware"
                                  if SLOT_GPU[session] == "T4" else "G4_native_BF16_hardware"),
            )
        return super().spawn(session, job, actual, phase, timeout, **kwargs)
