"""Credential refresh tests use fake tokens, fake state, and no network calls."""

from __future__ import annotations

import base64
import copy
import io
import json
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from scripts.refresh_colab_proxy_tokens import (
    RefreshCandidate,
    merge_latest_records,
    refresh_once,
    safe_expiry_metadata,
    token_expiry,
)

NOW = 1800000000.0
NAME = "fixture-session"
ENDPOINT = "https://runtime.example.test"
KERNEL = "fixture-kernel"
OLD_URL = "https://old-proxy.example.test"
NEW_URL = "https://new-proxy.example.test"


def jwt(expiry):
    def encode(value):
        return base64.urlsafe_b64encode(json.dumps(value).encode()).rstrip(b"=").decode()
    return encode({"alg": "fixture"}) + "." + encode({"exp": expiry}) + ".fixture"


def records(token=None):
    return {
        NAME: {"name": NAME, "endpoint": ENDPOINT, "kernel_id": KERNEL,
               "token": token or jwt(NOW - 1), "url": OLD_URL, "running": False,
               "keep_alive_pid": 123, "unknown": {"retained": True}},
        "unrelated": {"running": True, "token": "fixture-other", "unknown": [1, 2]},
    }


def candidate(token=None):
    return RefreshCandidate(
        name=NAME, endpoint=ENDPOINT, kernel_id=KERNEL,
        old_token=token or jwt(NOW - 1), old_url=OLD_URL,
        fresh_token=jwt(NOW + 3600), fresh_url=NEW_URL,
    )


class FakeStore:
    def __init__(self, content=None, *, namespace=False):
        self.records = copy.deepcopy(records() if content is None else content)
        self.namespace = namespace
        self.writes = 0
        self.locks = 0

    def get(self, name):
        row = copy.deepcopy(self.records.get(name))
        return SimpleNamespace(**row) if row is not None and self.namespace else row

    @contextmanager
    def _lock_exclusive(self):
        self.locks += 1
        stream = io.StringIO(json.dumps(self.records))
        yield stream

    def _write_data(self, stream, content):
        self.writes += 1
        self.records = json.loads(content)
        stream.seek(0)
        stream.write(content)
        stream.truncate()
        stream.flush()


def assignments():
    return [{"endpoint": ENDPOINT, "runtime_proxy_info": {
        "token": jwt(NOW + 3600), "url": NEW_URL, "token_expires_in_seconds": 3600,
    }}]


def healthy_probe(_candidate):
    return {"http_status": 200, "kernel_matches": True, "execution_state": "busy"}


@pytest.mark.parametrize("expiry", [NOW - 1, NOW, NOW + 3600, NOW + 0.5])
def test_fake_jwt_expiry_and_safe_metadata_do_not_expose_credentials(expiry):
    token = jwt(expiry)
    assert token_expiry(token) == expiry
    metadata = safe_expiry_metadata(token, NOW)
    assert metadata["expires_in_seconds"] == pytest.approx(expiry - NOW)
    assert metadata["expired"] is (expiry <= NOW)
    assert isinstance(metadata["expiry_utc"], str)
    assert token not in json.dumps(metadata)
    assert "token" not in metadata and "url" not in metadata


@pytest.mark.parametrize("token", ["", "fixture-opaque", "a.b.c", "..", jwt(None)])
def test_invalid_or_opaque_token_has_no_invented_expiry(token):
    assert token_expiry(token) is None
    metadata = safe_expiry_metadata(token, NOW)
    assert metadata.get("expires_in_seconds") is None
    assert metadata.get("expiry_utc") is None


def test_candidate_repr_hides_all_credential_bearing_fields_and_is_frozen():
    value = candidate()
    rendered = repr(value)
    assert value.old_token not in rendered and value.fresh_token not in rendered
    assert value.old_url not in rendered and value.fresh_url not in rendered
    with pytest.raises(AttributeError):
        value.fresh_token = "fixture-change"


def test_merge_is_two_field_cas_and_preserves_latest_running_and_unknown_records():
    original = records()
    original[NAME]["running"] = True
    original[NAME]["keep_alive_pid"] = 999
    before = copy.deepcopy(original)
    value = candidate()
    merged = merge_latest_records(original, value)
    assert original == before
    expected = copy.deepcopy(before)
    expected[NAME].update(token=value.fresh_token, url=value.fresh_url)
    assert merged == expected


@pytest.mark.parametrize("field", ["name", "endpoint", "kernel_id", "token", "url"])
def test_merge_rejects_identity_or_credential_cas_mismatch_without_mutation(field):
    original = records()
    original[NAME][field] = "fixture-changed"
    before = copy.deepcopy(original)
    with pytest.raises(ValueError):
        merge_latest_records(original, candidate())
    assert original == before


def test_nonexpired_session_skips_fetch_probe_and_writes():
    store = FakeStore(records(jwt(NOW + 3600)))
    def forbidden(*_args):
        pytest.fail("Fresh-enough credentials must not trigger external checks")
    result = refresh_once([NAME], now=NOW, store=store,
                          fetch_assignments=forbidden, probe=forbidden)
    assert result[0]["status"] == "fresh_enough"
    assert store.writes == store.locks == 0


def test_force_nonexpired_token_still_requires_exact_healthy_kernel_identity():
    store = FakeStore(records(jwt(NOW + 3600)))
    result = refresh_once([NAME], now=NOW, store=store, force=True, apply=True,
                          fetch_assignments=assignments, probe=healthy_probe)
    assert result[0]["status"] == "refreshed" and store.writes == 1
    rejected = FakeStore(records(jwt(NOW + 3600)))
    before = copy.deepcopy(rejected.records)
    result = refresh_once([NAME], now=NOW, store=rejected, force=True, apply=True,
                          fetch_assignments=assignments,
                          probe=lambda _: {"http_status": 404, "kernel_matches": False})
    assert result[0]["status"] == "preserved" and rejected.records == before
    assert rejected.writes == 0


@pytest.mark.parametrize("namespace", [False, True])
def test_default_is_read_only_even_when_the_kernel_is_healthy_and_busy(namespace):
    store = FakeStore(namespace=namespace)
    before = copy.deepcopy(store.records)
    probed = []
    def probe(value):
        probed.append(value)
        return healthy_probe(value)
    result = refresh_once([NAME], now=NOW, store=store,
                          fetch_assignments=assignments, probe=probe)
    assert result[0]["status"] == "verified_no_write"
    assert len(probed) == 1
    assert store.records == before and store.writes == store.locks == 0
    assert probed[0].kernel_id == KERNEL
    assert probed[0].fresh_token not in json.dumps(result)


def test_apply_refreshes_busy_kernel_preserving_late_status_pid_and_other_records():
    store = FakeStore()
    def probe(value):
        store.records[NAME]["running"] = True
        store.records[NAME]["keep_alive_pid"] = 777
        store.records[NAME]["late_field"] = "retained"
        return healthy_probe(value)
    result = refresh_once([NAME], apply=True, now=NOW, store=store,
                          fetch_assignments=assignments, probe=probe)
    assert result[0]["status"] == "refreshed"
    assert store.writes == store.locks == 1
    assert store.records[NAME]["token"] == jwt(NOW + 3600)
    assert store.records[NAME]["url"] == NEW_URL
    assert store.records[NAME]["running"] is True
    assert store.records[NAME]["keep_alive_pid"] == 777
    assert store.records[NAME]["late_field"] == "retained"
    assert store.records["unrelated"] == records()["unrelated"]


@pytest.mark.parametrize("problem", ["kernel", "http", "duplicate_endpoint", "cas", "exception"])
def test_failed_verification_or_late_cas_preserves_credentials_without_error_text(problem):
    store = FakeStore()
    original_token = store.records[NAME]["token"]
    def fetch():
        found = assignments()
        return found + copy.deepcopy(found) if problem == "duplicate_endpoint" else found
    def probe(value):
        if problem == "exception":
            raise RuntimeError("fixture-confidential-message-not-for-output")
        if problem == "cas":
            store.records[NAME]["token"] = "fixture-someone-else-refreshed"
        result = healthy_probe(value)
        if problem == "kernel":
            result["kernel_matches"] = False
        if problem == "http":
            result["http_status"] = 403
        return result
    result = refresh_once([NAME], apply=True, now=NOW, store=store,
                          fetch_assignments=fetch, probe=probe)
    assert result[0]["status"] == "preserved"
    assert store.writes == 0
    assert store.records[NAME]["url"] == OLD_URL
    expected_token = "fixture-someone-else-refreshed" if problem == "cas" else original_token
    assert store.records[NAME]["token"] == expected_token
    assert "fixture-confidential-message-not-for-output" not in json.dumps(result)


def test_missing_local_session_never_fetches_assignments_or_probes():
    store = FakeStore({})
    def forbidden(*_args):
        pytest.fail("Missing local sessions must remain read-only")
    result = refresh_once([NAME], now=NOW, store=store,
                          fetch_assignments=forbidden, probe=forbidden)
    assert result[0]["status"] == "local_session_missing"
    assert store.writes == store.locks == 0


def test_periodic_refresh_repairs_stale_cli_finally_writer_without_claiming_cas_prevents_it():
    store = FakeStore()
    old_cli_snapshot = copy.deepcopy(store.records[NAME])
    first = refresh_once([NAME], apply=True, now=NOW, store=store,
                         fetch_assignments=assignments, probe=healthy_probe)
    assert first[0]['status'] == 'refreshed'
    assert store.records[NAME]['token'] == jwt(NOW + 3600)
    # Existing CLI exec's finally block StateStore.add(s) writes its stale s.
    # Our CAS protects our own merge, not a different writer's later snapshot.
    old_cli_snapshot['running'] = None
    store.records[NAME] = old_cli_snapshot
    assert token_expiry(store.records[NAME]['token']) < NOW
    second = refresh_once([NAME], apply=True, now=NOW + 30, store=store,
                          fetch_assignments=assignments, probe=healthy_probe)
    assert second[0]['status'] == 'refreshed'
    assert store.records[NAME]['token'] == jwt(NOW + 3600)
    assert store.records[NAME]['running'] is None
    assert store.records['unrelated'] == records()['unrelated']
    assert store.writes == 2


def test_non_object_jwt_payload_is_unknown_and_never_exposed():
    payload = base64.urlsafe_b64encode(b'["private-payload"]')
    token = 'head.' + payload.rstrip(b'=').decode() + '.signature'
    assert token_expiry(token) is None
    metadata = safe_expiry_metadata(token, NOW)
    assert metadata == {'expiry_known': False}
    assert 'private-payload' not in json.dumps(metadata)
