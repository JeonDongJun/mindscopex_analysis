"""CPU tests: genuine saved vectors versus receipt-only observer evidence."""

import copy
import unittest
from unittest.mock import patch

import torch

from experiments.jobs.sae_precision_bridge import tensor_digest
from scripts import audit_jlens_followup_tensors_20261010 as audit


def fixture():
    cases = [{"case_id": "t"}, {"case_id": "c"}]
    behavior = [{"case_id": c["case_id"], "prompt_token_ids": [1, 2, 3]} for c in cases]
    positions = {
        c["case_id"]: {
            "decisive_premise": 0,
            "salient_cue": 1,
            "question_target": 2,
            "last_prefill": 2,
        }
        for c in cases
    }
    states = {}
    for index, case in enumerate(cases):
        h = torch.tensor([1 + index, 2, 3, 4], dtype=torch.bfloat16)
        states[case["case_id"]] = {
            layer: {region: h.clone() for region in positions[case["case_id"]]} for layer in [0, 1]
        }
    return states, positions, cases, behavior, [0, 1], 4, 2


def receipt(h, post, arm, slot="slot"):
    return {
        "slot_id": slot,
        "case_id": "t",
        "layer": 0,
        "region": "last_prefill",
        "arm": arm,
        "actual_pre_sha256": tensor_digest(h),
        "requested_post_sha256": tensor_digest(post),
        "observed_post_sha256": tensor_digest(post),
        "actual_BF16_edit_l2": float((post.float() - h.float()).norm()),
        "edit_noop": torch.equal(h, post),
        "actual_BF16_replacement_verified": True,
        "hooks_restored": True,
        "generation_calls": 1,
    }


class FollowupTensorAuditTests(unittest.TestCase):
    def test_saved_BF16_sites_all_checked_and_digest_matches_original(self):
        args = fixture()
        digests, result = audit.inspect_saved_states(*args)
        self.assertEqual(result["finite_BF16_vectors_checked"], 16)
        self.assertEqual(
            digests[("t", 0, "last_prefill")], tensor_digest(args[0]["t"][0]["last_prefill"])
        )
        self.assertFalse(result["semantic_offset_alignment_independently_retokenized"])

    def test_width_dtype_nan_and_missing_region_are_rejected(self):
        for transform in (lambda h: h.float(), lambda h: h[:-1], lambda h: h.fill_(float("nan"))):
            args = fixture()
            args[0]["t"][0]["last_prefill"] = transform(args[0]["t"][0]["last_prefill"])
            with self.assertRaisesRegex(ValueError, "native_BF16"):
                audit.inspect_saved_states(*args)
        args = fixture()
        del args[0]["t"][0]["last_prefill"]
        with self.assertRaisesRegex(ValueError, "region_set"):
            audit.inspect_saved_states(*args)

    def test_identity_and_donor_saved_expected_posts_match_receipts_not_unsaved_post_claim(self):
        args = fixture()
        digests, _ = audit.inspect_saved_states(*args)
        h, donor = args[0]["t"][0]["last_prefill"], args[0]["c"][0]["last_prefill"]
        identity = receipt(h, h, "identity", "identity")
        patch_row = {**receipt(h, donor, "clean_to_trap_donor", "donor"), "donor_case_id": "c"}
        result = audit.inspect_edit_receipts(args[0], digests, [identity], [patch_row], [], 4)
        self.assertEqual(
            result["expected_post_vectors_crosschecked_against_observer_receipt_hashes"], 2
        )
        self.assertFalse(result["observed_post_tensor_reaudit_performed"])
        self.assertFalse(result["independent_head_input_tensor_audit_performed"])
        tampered = copy.deepcopy(patch_row)
        tampered["actual_pre_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "saved_pre_tensor_SHA"):
            audit.inspect_edit_receipts(args[0], digests, [], [tampered], [], 4)

    def test_direction_and_seed_amplitude_posts_independently_reconstructed(self):
        args = fixture()
        digests, _ = audit.inspect_saved_states(*args)
        h = args[0]["t"][0]["last_prefill"]
        vector = torch.tensor([1.0, 0, 0, 0])
        post = (h.float() + 0.5 * vector).to(torch.bfloat16)
        candidate = {"candidate_id": "bank", "kind": "shared_paired_direction", "direction": vector}
        fixed = {
            **receipt(h, post, "fixed_candidate", "fixed"),
            "candidate_id": "bank",
            "alpha": 0.5,
        }
        seed, amplitude = 19101, 0.5
        unit = torch.randn(h.shape, generator=torch.Generator(device="cpu").manual_seed(seed))
        unit /= unit.norm()
        rdpost = (h.float() + amplitude * unit).to(torch.bfloat16)
        norm = float((rdpost.float() - h.float()).norm())
        random_row = {
            **receipt(h, rdpost, "random_direction", "random"),
            "random_direction_seed": seed,
            "norm_match": {"amplitude": amplitude, "target_actual_BF16_edit_l2": norm},
        }
        result = audit.inspect_edit_receipts(
            args[0], digests, [], [fixed, random_row], [candidate], 4
        )
        self.assertEqual(
            result["expected_post_vectors_crosschecked_against_observer_receipt_hashes"], 2
        )
        self.assertEqual(result["maximum_expected_CPU_vs_receipt_norm_absolute_error"], 0)

    def test_SAE_post_unavailable_is_not_claimed_as_vector_reaudit(self):
        args = fixture()
        digests, _ = audit.inspect_saved_states(*args)
        h = args[0]["t"][0]["last_prefill"]
        candidate = {"candidate_id": "SAE", "kind": "shared_SAE_positive_suppression"}
        row = {**receipt(h, h, "fixed_candidate"), "candidate_id": "SAE", "alpha": 0.5}
        result = audit.inspect_edit_receipts(args[0], digests, [], [row], [candidate], 4)
        self.assertEqual(result["expected_post_reconstruction_unmeasured_slots"], 1)
        self.assertEqual(
            result["expected_post_vectors_crosschecked_against_observer_receipt_hashes"], 0
        )

    def test_fresh_FULL_guard_precedes_any_torch_load(self):
        with (
            patch.object(audit.reports, "audit_run", return_value={"FULL_verified": False}),
            patch.object(torch, "load") as load,
        ):
            with self.assertRaisesRegex(ValueError, "before_tensor_load"):
                audit.audit_run("results/runs/pending")
            load.assert_not_called()


if __name__ == "__main__":
    unittest.main()
