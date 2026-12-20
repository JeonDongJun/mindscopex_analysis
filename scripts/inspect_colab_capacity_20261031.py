"""Read-only, credential-safe account capacity inspection using official endpoints.

Uses the existing CLI/authentication environment; never allocates, prunes,
executes, stops a runtime, or changes a subscription or the CLI installation.
"""

from __future__ import annotations

import json
import logging
import math
from collections import Counter
from datetime import UTC, datetime
from urllib.parse import urljoin


def finite_number(value):
    return type(value) in (int, float) and math.isfinite(value)


def inspect_capacity():
    from colab_cli.client import TUN_ENDPOINT, ListedAssignments
    from colab_cli.common import state

    result = {
        "observed_at_utc": datetime.now(UTC).isoformat(),
        "method": "authenticated_GET_only",
        "remote_runtime_mutated": False,
        "subscription_changed": False,
    }
    client = state.client
    for name, suffix, schema in (
        ("compute_units", "/ccu-info", dict),
        ("assignments", "/assignments", ListedAssignments),
    ):
        try:
            reply = client._issue_request(
                urljoin(client.colab_domain, TUN_ENDPOINT + suffix),
                schema=schema,
                timeout=12,
            )
            if name == "compute_units":
                result[name] = {
                    key: reply[key]
                    for key in ("currentBalance", "consumptionRateHourly", "assignmentsCount")
                    if isinstance(reply, dict) and finite_number(reply.get(key))
                }
                result[name]["status"] = (
                    "verified_fields" if len(result[name]) == 3 else "fields_unavailable"
                )
            else:
                counts = Counter(row.accelerator.value for row in reply.assignments)
                result[name] = {"status": "verified", "accelerator_counts": dict(counts),
                                "count": len(reply.assignments)}
        except Exception as error:
            status = getattr(getattr(error, "response", None), "status_code", None)
            result[name] = {"status": "unavailable", "error_class": type(error).__name__,
                            "http_status": status if type(status) is int else None}
    return result


def main():
    logging.disable(logging.CRITICAL)
    print(json.dumps(inspect_capacity(), ensure_ascii=False))


if __name__ == "__main__":
    main()
