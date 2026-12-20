"""Refresh credentials for exact existing Colab VMs without assigning or pruning.

Default: verify fresh credentials, but leave the session cache untouched.
--apply: merge only token/url under the CLI's shared cache lock after verifying
the same endpoint and kernel. A bounded watch mode can renew before expiration.
No kernels are started, interrupted, restarted, or executed by this helper.
"""

from __future__ import annotations

import argparse
import base64
import copy
import dataclasses
import datetime as dt
import json
import logging
import math
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Mapping


@dataclasses.dataclass(frozen=True)
class RefreshCandidate:
    name: str
    endpoint: str
    kernel_id: str
    old_token: str = dataclasses.field(repr=False)
    old_url: str = dataclasses.field(repr=False)
    fresh_token: str = dataclasses.field(repr=False)
    fresh_url: str = dataclasses.field(repr=False)


def value(record, key, default=None):
    if isinstance(record, Mapping):
        return record.get(key, default)
    return getattr(record, key, default)


def token_expiry(token: str) -> float | None:
    """Read only an expiration timestamp; never return the JWT payload."""
    try:
        if not isinstance(token, str) or len(token) > 65536:
            return None
        parts = token.split(".")
        if len(parts) != 3:
            return None
        body = base64.urlsafe_b64decode(parts[1] + "=" * (-len(parts[1]) % 4))
        payload = json.loads(body)
        if not isinstance(payload, dict):
            return None
        result = payload.get("exp")
        if isinstance(result, bool) or not isinstance(result, (int, float)):
            return None
        if not math.isfinite(result):
            return None
        dt.datetime.fromtimestamp(result, dt.UTC)
        return float(result)
    except (ValueError, TypeError, OverflowError):
        return None


def safe_expiry_metadata(token: str, now: float) -> dict:
    expiry = token_expiry(token)
    if expiry is None:
        return {"expiry_known": False}
    return {"expiry_known": True, "expiry_utc": dt.datetime.fromtimestamp(
        expiry, dt.UTC
    ).isoformat(), "expires_in_seconds": expiry - now, "expired": expiry <= now}


def merge_latest_records(records: dict, candidate: RefreshCandidate) -> dict:
    """Compare-and-merge two fields; preserve even unknown fields and other VMs."""
    current = records.get(candidate.name)
    if not isinstance(current, dict) or any(
        current.get(key) != expected for key, expected in (
            ("name", candidate.name), ("endpoint", candidate.endpoint),
            ("kernel_id", candidate.kernel_id), ("token", candidate.old_token),
            ("url", candidate.old_url),
        )
    ):
        raise ValueError("exact cached connection changed during credential verification")
    if not candidate.fresh_token or not candidate.fresh_url:
        raise ValueError("fresh connection metadata is incomplete")
    updated = copy.deepcopy(records)
    updated[candidate.name]["token"] = candidate.fresh_token
    updated[candidate.name]["url"] = candidate.fresh_url
    return updated


def update_exact_connection(store, candidate: RefreshCandidate) -> None:
    # The CLI uses this same stable ReadWriteLock. Re-read after acquiring it:
    # never StateStore.add(stale_snapshot), which would clobber active running/PIDs.
    with store._lock_exclusive() as stream:
        stream.seek(0)
        records = json.loads(stream.read())
        if not isinstance(records, dict):
            raise ValueError("session cache is not a dictionary")
        updated = merge_latest_records(records, candidate)
        store._write_data(stream, json.dumps(updated, ensure_ascii=False, indent=2))


def fetch_existing_assignments():
    """One bounded GET, bypassing status/sync_sessions and their prune behavior."""
    from colab_cli.client import TUN_ENDPOINT, ListedAssignments
    from colab_cli.common import state

    client = state.client
    response = client._issue_request(
        urllib.parse.urljoin(client.colab_domain, TUN_ENDPOINT + "/assignments"),
        schema=ListedAssignments, timeout=10,
    )
    return response.assignments


def probe_fresh_connection(candidate: RefreshCandidate) -> dict:
    """Exact read-only GET: no list mutation, cell execution, or kernel creation."""
    address = urllib.parse.urlsplit(candidate.fresh_url)
    if address.scheme != "https" or not address.netloc:
        return {"health_code": "invalid_fresh_connection"}
    path = candidate.fresh_url.rstrip("/") + "/api/kernels/" + candidate.kernel_id
    request = urllib.request.Request(
        path + "?" + urllib.parse.urlencode({
            "authuser": "0", "colab-runtime-proxy-token": candidate.fresh_token,
        }),
        headers={"Authorization": "token " + candidate.fresh_token,
                 "X-Colab-Runtime-Proxy-Token": candidate.fresh_token,
                 "X-Colab-Client-Agent": "colab-cli"},
        method="GET",
    )
    try:
        with urllib.request.urlopen(request, timeout=8) as response:
            raw = response.read(65537)
            status = response.status
        if len(raw) > 65536:
            return {"health_code": "oversized_health_response"}
        model = json.loads(raw)
        matches = isinstance(model, dict) and model.get("id") == candidate.kernel_id
        execution = model.get("execution_state") if isinstance(model, dict) else None
        return {"http_status": status, "kernel_matches": matches,
                "execution_state": execution,
                "health_code": "remote_" + execution if execution in ("idle", "busy")
                else "remote_state_unknown"}
    except urllib.error.HTTPError as error:
        return {"http_status": error.code, "health_code": "fresh_probe_http_error"}
    except Exception as error:
        return {"health_code": "fresh_probe_unavailable", "error_class": type(error).__name__}


def refresh_once(sessions, *, apply=False, expiry_margin_seconds=600, now=None, force=False,
                 store=None, fetch_assignments=None, probe=None):
    """Refresh only allowlisted, expiring connections after fresh identity checks."""
    if (not 1 <= len(sessions) <= 3 or len(set(sessions)) != len(sessions)
            or any(not isinstance(name, str) or not name for name in sessions)):
        raise ValueError("one to three distinct exact session names are required")
    if not 0 <= expiry_margin_seconds <= 1800:
        raise ValueError("expiry margin must be 0..1800 seconds")
    if type(force) is not bool:
        raise ValueError("force must be an explicit boolean")
    now = time.time() if now is None else float(now)
    if store is None:
        from colab_cli.state import StateStore

        store = StateStore()
    fetch_assignments = fetch_assignments or fetch_existing_assignments
    probe = probe or probe_fresh_connection
    results, pending = [], []
    for name in sessions:
        item = {"name": name}
        results.append(item)
        try:
            cached = store.get(name)
            if cached is None or value(cached, "name") != name:
                item["status"] = "local_session_missing"
                continue
            if not all(value(cached, key) for key in ("endpoint", "kernel_id", "token", "url")):
                item["status"] = "preserved"
                item["health_code"] = "incomplete_local_connection"
                continue
            metadata = safe_expiry_metadata(value(cached, "token"), now)
            item.update(metadata)
            if not force and metadata.get("expires_in_seconds", -1) > expiry_margin_seconds:
                item["status"] = "fresh_enough"
                continue
            pending.append((cached, item))
        except Exception as error:
            item.update(status="preserved", error_class=type(error).__name__)
    if not pending:
        return results
    try:
        assignments = list(fetch_assignments())
    except Exception as error:
        for _, item in pending:
            item.update(status="preserved", health_code="assignment_get_failed",
                        error_class=type(error).__name__)
        return results
    for cached, item in pending:
        try:
            matches = [a for a in assignments if value(a, "endpoint") == value(cached, "endpoint")]
            if len(matches) != 1:
                item.update(status="preserved", health_code="exact_assignment_not_unique")
                continue
            proxy = value(matches[0], "runtime_proxy_info")
            fresh_token, fresh_url = value(proxy, "token"), value(proxy, "url")
            ttl = value(proxy, "token_expires_in_seconds")
            expiry = token_expiry(fresh_token)
            if (not isinstance(ttl, (int, float)) or ttl <= 0
                    or not fresh_token or not fresh_url or (expiry is not None and expiry <= now)):
                item.update(status="preserved", health_code="fresh_credential_invalid")
                continue
            candidate = RefreshCandidate(
                item["name"], value(cached, "endpoint"), value(cached, "kernel_id"),
                value(cached, "token"), value(cached, "url"), fresh_token, fresh_url,
            )
            health = probe(candidate)
            if (health.get("http_status") != 200 or health.get("kernel_matches") is not True
                    or health.get("execution_state") not in ("idle", "busy")):
                item.update(status="preserved", health_code="fresh_kernel_identity_unverified")
                continue
            if apply:
                update_exact_connection(store, candidate)
            item.update(status="refreshed" if apply else "verified_no_write",
                        health_code="remote_" + health["execution_state"],
                        **safe_expiry_metadata(fresh_token, now))
        except Exception as error:
            item.update(status="preserved", error_class=type(error).__name__)
    return results


def parse_deadline(value: str) -> dt.datetime:
    result = dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
    if result.tzinfo is None or result.utcoffset() is None:
        raise ValueError("watch deadline must include a timezone")
    return result.astimezone(dt.UTC)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sessions", nargs="+", required=True)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--force", action="store_true",
                        help="One-shot identity-verified refresh despite a nonexpired token")
    parser.add_argument("--expiry-margin-seconds", type=float, default=600)
    parser.add_argument("--watch-until", help="timezone-aware hard deadline")
    parser.add_argument("--interval-seconds", type=float, default=300)
    args = parser.parse_args()
    if args.force and args.watch_until:
        parser.error("Forced refresh is one-shot only, not a periodic refresh policy")
    if not 30 <= args.interval_seconds <= 600:
        parser.error("interval must be 30..600 seconds")
    deadline = parse_deadline(args.watch_until) if args.watch_until else None
    if deadline and not 0 < (deadline - dt.datetime.now(dt.UTC)).total_seconds() <= 172800:
        parser.error("watch deadline must be in the next 48 hours")
    # This standalone process has no reason to emit SDK credential debug logs.
    logging.disable(logging.CRITICAL)
    while deadline is None or dt.datetime.now(dt.UTC) < deadline:
        start = time.monotonic()
        result = refresh_once(args.sessions, apply=args.apply,
                              expiry_margin_seconds=args.expiry_margin_seconds, force=args.force)
        print(json.dumps({"utc": dt.datetime.now(dt.UTC).isoformat(),
                          "apply": args.apply, "sessions": result}, ensure_ascii=False), flush=True)
        if deadline is None:
            return
        next_check = start + args.interval_seconds
        while time.monotonic() < next_check and dt.datetime.now(dt.UTC) < deadline:
            remaining = min(next_check - time.monotonic(),
                            (deadline - dt.datetime.now(dt.UTC)).total_seconds())
            if remaining > 0:
                time.sleep(min(60, remaining))


if __name__ == "__main__":
    main()
