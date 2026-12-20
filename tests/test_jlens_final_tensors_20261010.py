"""CPU-only regression tests for the supplemental final-state tensor auditor."""

import copy
import unittest
from unittest.mock import patch

import torch

from experiments.jobs.sae_precision_bridge import tensor_digest
from scripts import audit_jlens_final_tensors_20261010 as audit


def fixture(nonidentity=False):
    states, rows, checks = {}, [], []
    case_ids = [f"fixture_{i}" for i in range(34)]
    chosen = {"candidate_id": "fixture", "layer": 2} if nonidentity else None
    policy = {"chosen": chosen}
    candidate = dict(chosen) if nonidentity else None
    for index, case_id in enumerate(case_ids):
        h = torch.tensor([index, 1, 2, 3], dtype=torch.bfloat16)
        states[case_id] = {"prefill": h}
        digest = tensor_digest(h)
        rows.append({"case_id": case_id, "arm": "baseline"})
        identity = {
            "case_id": case_id,
            "arm": "identity",
            "status": "available",
            "actual_pre_sha256": digest,
            "requested_post_sha256": digest,
            "observed_post_sha256": digest,
            "actual_BF16_edit_l2": 0.0,
            "edit_noop": True,
            "actual_BF16_replacement_verified": True,
            "hooks_restored": True,
        }
        rows.append(identity)
        checks.append({**identity, "passed": True})
        if nonidentity:
            post = h.clone()
            post[0] += 1
            states[case_id]["frozen_policy"] = post
            rows.append(
                {
                    **identity,
                    "arm": "frozen_policy",
                    "requested_post_sha256": tensor_digest(post),
                    "observed_post_sha256": tensor_digest(post),
                    "actual_BF16_edit_l2": 1.0,
                    "edit_noop": False,
                }
            )
    return states, rows, case_ids, 4, {"checks": checks}, candidate, policy


class FinalTensorAuditTests(unittest.TestCase):
    def test_identity_cpu_digest_matches_frozen_gpu_algorithm(self):
        args = fixture()
        result = audit.check_tensor_ledger(*args)
        self.assertTrue(result["fresh_tensor_audit_passed"])
        self.assertTrue(result["candidate_payload_is_None"])
        self.assertEqual(result["physical_edit_rows_checked"], 34)
        self.assertFalse(result["steering_finding"])
        h = args[0][args[2][0]]["prefill"]
        self.assertEqual(audit.independent_tensor_digest(h), tensor_digest(h))

    def test_saved_identity_tampering_is_detected(self):
        args = fixture()
        args[0][args[2][0]]["prefill"][0] += 1
        with self.assertRaisesRegex(ValueError, "saved_tensor_SHA"):
            audit.check_tensor_ledger(*args)

    def test_nonfinite_or_wrong_width_rejected(self):
        args = fixture()
        args[0][args[2][0]]["prefill"][0] = torch.nan
        with self.assertRaisesRegex(ValueError, "Finite_native_BF16"):
            audit.check_tensor_ledger(*args)
        args = list(fixture())
        args[3] = 8
        with self.assertRaisesRegex(ValueError, "Finite_native_BF16"):
            audit.check_tensor_ledger(*args)

    def test_candidate_payload_mismatch_rejected(self):
        args = list(fixture())
        args[5] = {"candidate_id": "not_identity"}
        with self.assertRaisesRegex(ValueError, "candidate_payload"):
            audit.check_tensor_ledger(*args)

    def test_nonidentity_saved_post_and_delta_norm_checked(self):
        args = fixture(nonidentity=True)
        result = audit.check_tensor_ledger(*args)
        self.assertEqual(result["finite_BF16_vectors_checked"], 68)
        changed = copy.deepcopy(args)
        changed[1][2]["actual_BF16_edit_l2"] = 3.0
        with self.assertRaisesRegex(ValueError, "CPU_delta_norm"):
            audit.check_tensor_ledger(*changed)

    def test_full_guard_precedes_any_tensor_load(self):
        with (
            patch.object(audit, "audit_job", return_value={"FULL_verified": False}),
            patch.object(torch, "load") as load,
        ):
            with self.assertRaisesRegex(ValueError, "before_tensor_load"):
                audit.audit_run("fixture", {}, {})
            load.assert_not_called()


if __name__ == "__main__":
    unittest.main()
