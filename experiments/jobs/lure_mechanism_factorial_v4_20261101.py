"""Explicit official-encoder correction; never rewrites a historical worker.

The v3 factorial curriculum, native model checks and physical interventions are
retained in a private copy. Only the SAE encoder and its protocol identity change.
Old signed/absolute-TopK policies cannot enter the corrected confirmation path.
This file is a new experiment version, not a reinterpretation of old results.
"""

from __future__ import annotations

import hashlib
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from mindscopex_analysis.qwen_scope_official import (  # noqa: E402
    ENCODING_ID,
    official_qwen_scope_encoding_metadata,
    qwen_scope_official_sparse_activations,
)

JOB = "lure_mechanism_factorial_v4_20261101"
FROZEN_V3 = ROOT / "experiments/jobs/lure_mechanism_factorial_v3_20261031.py"
FROZEN_V3_SHA256 = "90dea373cfb2bb33c269d88a5775cf94d248e3cccffceb2ea97a914428c4de0d"
OFFICIAL_HELPER = "src/mindscopex_analysis/qwen_scope_official.py"
CONTROL_ALGORITHM = "recipient_official_relu_active_other_features_BF16_normmatch_v2"


def load_private_factorial():
    raw = FROZEN_V3.read_bytes()
    if hashlib.sha256(raw).hexdigest() != FROZEN_V3_SHA256:
        raise ValueError("Frozen_factorial_v3_source_changed")
    source = raw.decode("utf-8")
    anchor = 'JOB = "lure_mechanism_factorial_v3_20261031"'
    if source.count(anchor) != 1:
        raise ValueError("Exact_v3_JOB_adaptation_required")
    source = source.replace(anchor, f'JOB = "{JOB}"')
    module = types.ModuleType("_official_factorial_v3_private")
    # Inherited source checks must pin this new entry point, not the old worker.
    module.__file__ = __file__
    exec(compile(source, str(FROZEN_V3), "exec"), module.__dict__)
    return module


factorial = load_private_factorial()
private = factorial.private
private.CONTROL_ALGORITHM = CONTROL_ALGORITHM


def sparse_encoding(sae, h):
    """Official demo/report math: no b_dec subtraction, ReLU, value TopK50."""
    private.require(sae.top_k == 50, "Pinned_official_TopK50_required")
    return qwen_scope_official_sparse_activations(h, sae)


private.sparse_encoding = sparse_encoding
_candidate_variants = private.candidate_variants


def candidate_variants(*args, **kwargs):
    candidates = _candidate_variants(*args, **kwargs)
    for candidate in candidates:
        candidate["sae_encoding_id"] = ENCODING_ID
        if candidate["kind"] == "sae_group":
            candidate["signed_suppression"] = False
            candidate["nonnegative_activation_suppression"] = True
    return candidates


private.candidate_variants = candidate_variants
_base_publish = private.LureFeatures.publish


def publish_with_encoding(self, status="running", failure=None):
    metadata = official_qwen_scope_encoding_metadata()
    self.phase_details["sae_encoding"] = metadata
    self.proof["sae_encoding_id"] = ENCODING_ID
    self.proof["official_encoder_math_declared_not_GPU_equivalence_proof"] = True
    return _base_publish(self, status, failure)


private.LureFeatures.publish = publish_with_encoding
_MechanismSearch = private.MechanismSearch


def validate_encoder_contract(config):
    """Fail before output creation/model loading on old or unpinned configs."""
    private.require(config["run"].get("job") == JOB, "Corrected_v4_job_required")
    private.require(
        config["probe"].get("sae_encoding_id") == ENCODING_ID,
        "Explicit_official_encoder_protocol_required",
    )
    contract = config["provenance"].get("worker_contract_sources", {})
    for relative in (OFFICIAL_HELPER, FROZEN_V3.relative_to(ROOT).as_posix()):
        private.require(
            contract.get(relative) == private.science.sha(ROOT / relative),
            "Corrected_encoder_and_adapter_sources_must_be_pinned",
        )


class MechanismSearch(_MechanismSearch):
    def __init__(self, config_path, output_root):
        validate_encoder_contract(private.load_toml(config_path))
        super().__init__(config_path, output_root)
        if self.fixed_policy:
            private.require(
                all(c.get("sae_encoding_id") == ENCODING_ID
                    for c in self.fixed_policy["candidates"]),
                "Never_reuse_a_legacy_encoder_policy_as_corrected_confirmation",
            )

    def load_sae(self, layer):
        sae, receipt = super().load_sae(layer)
        hidden = self.manifest["hidden_size"]
        width = hidden * 16
        shapes = {
            "W_enc": (width, hidden), "W_dec": (hidden, width),
            "b_enc": (width,), "b_dec": (hidden,),
        }
        for name, shape in shapes.items():
            tensor = getattr(sae, name)
            private.require(
                tuple(tensor.shape) == shape
                and tensor.dtype == private.torch.float32
                and bool(private.torch.isfinite(tensor).all()),
                "Pinned_official_SAE_tensor_shape_FP32_finite_required",
            )
        self.proof["SAE_loaded"] = True
        receipt.update(
            sae_encoding_id=ENCODING_ID,
            encoder_source_sha256=private.science.sha(ROOT / OFFICIAL_HELPER),
            tensor_shapes={name: list(shape) for name, shape in shapes.items()},
        )
        return sae, receipt


private.MechanismSearch = MechanismSearch
# Keep all inherited functions bound to this isolated worker's globals.
for _key, _value in vars(private).copy().items():
    if not _key.startswith("_") and _key not in {"ROOT", "JOB", "CONTROL_ALGORITHM"}:
        globals()[_key] = _value


if __name__ == "__main__":
    private.main()
