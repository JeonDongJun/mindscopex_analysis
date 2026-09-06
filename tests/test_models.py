from __future__ import annotations

import sys
import types
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from mindscopex_analysis.models import (
    DEFAULT_ANALYSIS_PROFILE_KEY,
    DEFAULT_BLOCK_PATH_TEMPLATE,
    DEFAULT_MODEL_ID,
    DEFAULT_QWEN_CHAT_MODEL_IDS,
    DEFAULT_QWEN_SCOPE_REPO_ID,
    QWEN35_ANALYSIS_PROFILES,
    get_qwen35_analysis_profile,
    load_qwen_language_model,
    load_qwen_text_generation_model,
    use_fp32_output_head,
)


class _LoadedModel:
    def __init__(self) -> None:
        self.eval_called = False

    def eval(self) -> None:
        self.eval_called = True


class _AutoConfig:
    model_type = "qwen3_5"

    @classmethod
    def from_pretrained(cls, _model_id, **_kwargs):
        return SimpleNamespace(model_type=cls.model_type)


class _AutoProcessor:
    loaded_model_id = None

    @classmethod
    def from_pretrained(cls, model_id, **_kwargs):
        cls.loaded_model_id = model_id
        return SimpleNamespace(name="processor")


class _AutoModelForMultimodalLM:
    loaded_model_id = None
    loaded_kwargs = None

    @classmethod
    def from_pretrained(cls, model_id, **kwargs):
        cls.loaded_model_id = model_id
        cls.loaded_kwargs = kwargs
        return _LoadedModel()


class Qwen35LoadingTests(unittest.TestCase):
    def setUp(self) -> None:
        _AutoConfig.model_type = "qwen3_5"
        _AutoProcessor.loaded_model_id = None
        _AutoModelForMultimodalLM.loaded_model_id = None
        _AutoModelForMultimodalLM.loaded_kwargs = None

    def test_profiles_cover_requested_qwen35_family(self) -> None:
        self.assertEqual(DEFAULT_ANALYSIS_PROFILE_KEY, "27b")
        self.assertEqual(
            DEFAULT_QWEN_CHAT_MODEL_IDS,
            (
                "Qwen/Qwen3.5-2B",
                "Qwen/Qwen3.5-9B",
                "Qwen/Qwen3.5-27B",
                "Qwen/Qwen3.5-35B-A3B",
            ),
        )
        self.assertEqual(
            {
                key: (profile.num_layers, profile.hidden_size)
                for key, profile in QWEN35_ANALYSIS_PROFILES.items()
            },
            {
                "2b": (24, 2048),
                "9b": (32, 4096),
                "27b": (64, 5120),
                "35b-a3b": (40, 2048),
            },
        )
        self.assertEqual(DEFAULT_MODEL_ID, "Qwen/Qwen3.5-27B")
        self.assertEqual(DEFAULT_QWEN_SCOPE_REPO_ID, "Qwen/SAE-Res-Qwen3.5-27B-W80K-L0_50")
        self.assertEqual(DEFAULT_BLOCK_PATH_TEMPLATE, "model.language_model.layers.{layer}")
        self.assertTrue(get_qwen35_analysis_profile().sae_matches_behavior_model)
        self.assertEqual(get_qwen35_analysis_profile("35B").key, "35b-a3b")
        with self.assertRaises(ValueError):
            get_qwen35_analysis_profile("4b")

    def test_dispatches_qwen35_to_multimodal_auto_class(self) -> None:
        fake_transformers = types.ModuleType("transformers")
        fake_transformers.AutoConfig = _AutoConfig
        fake_transformers.AutoModelForCausalLM = object
        fake_transformers.AutoModelForMultimodalLM = _AutoModelForMultimodalLM
        fake_transformers.AutoProcessor = _AutoProcessor
        fake_transformers.AutoTokenizer = object

        with patch.dict(sys.modules, {"transformers": fake_transformers}):
            model, processor = load_qwen_text_generation_model(
                "Qwen/Qwen3.5-27B",
                dtype=None,
            )

        self.assertEqual(processor.name, "processor")
        self.assertTrue(model.eval_called)
        self.assertEqual(_AutoProcessor.loaded_model_id, "Qwen/Qwen3.5-27B")
        self.assertEqual(_AutoModelForMultimodalLM.loaded_model_id, "Qwen/Qwen3.5-27B")
        self.assertEqual(_AutoModelForMultimodalLM.loaded_kwargs["device_map"], "auto")

    def test_dispatches_qwen35_moe_to_multimodal_auto_class(self) -> None:
        _AutoConfig.model_type = "qwen3_5_moe"
        fake_transformers = types.ModuleType("transformers")
        fake_transformers.AutoConfig = _AutoConfig
        fake_transformers.AutoModelForCausalLM = object
        fake_transformers.AutoModelForMultimodalLM = _AutoModelForMultimodalLM
        fake_transformers.AutoProcessor = _AutoProcessor
        fake_transformers.AutoTokenizer = object

        with patch.dict(sys.modules, {"transformers": fake_transformers}):
            model, _ = load_qwen_text_generation_model(
                "Qwen/Qwen3.5-35B-A3B",
                dtype=None,
            )

        self.assertTrue(model.eval_called)
        self.assertEqual(_AutoModelForMultimodalLM.loaded_model_id, "Qwen/Qwen3.5-35B-A3B")

    def test_nnsight_loader_uses_multimodal_auto_class(self) -> None:
        calls = []

        class _LanguageModel:
            def __init__(self, model_id, **kwargs):
                calls.append((model_id, kwargs))

        fake_nnsight = types.ModuleType("nnsight")
        fake_nnsight.LanguageModel = _LanguageModel
        fake_transformers = types.ModuleType("transformers")
        fake_transformers.AutoModelForMultimodalLM = _AutoModelForMultimodalLM

        with patch.dict(
            sys.modules,
            {"nnsight": fake_nnsight, "transformers": fake_transformers},
        ):
            load_qwen_language_model("Qwen/Qwen3.5-2B-Base", dtype=None, fp32_output_head=False)

        self.assertEqual(calls[0][0], "Qwen/Qwen3.5-2B-Base")
        self.assertIs(calls[0][1]["automodel"], _AutoModelForMultimodalLM)
        self.assertEqual(calls[0][1]["dispatch"], True)


class _ToyCausalLM(torch.nn.Module):
    """Minimal causal-LM shape: an embedding, a trunk, and an output head."""

    def __init__(self, *, hidden: int, vocab: int, tied: bool, dtype: torch.dtype) -> None:
        super().__init__()
        self.embed = torch.nn.Embedding(vocab, hidden, dtype=dtype)
        # Named `model` on purpose: a real causal LM's trunk is reachable that
        # way and does not own the head, so the resolver must not follow it.
        self.model = torch.nn.Linear(hidden, hidden, bias=False, dtype=dtype)
        self.lm_head = torch.nn.Linear(hidden, vocab, bias=False, dtype=dtype)
        if tied:
            self.lm_head.weight = self.embed.weight

    def get_input_embeddings(self):
        return self.embed

    def get_output_embeddings(self):
        return self.lm_head


def _margin(logits: torch.Tensor, correct: int, lure: int) -> float:
    with torch.no_grad():
        logprobs = torch.log_softmax(logits.float(), dim=-1)
        return float(logprobs[lure] - logprobs[correct])


class Fp32OutputHeadTests(unittest.TestCase):
    def _model(self, *, tied: bool) -> _ToyCausalLM:
        torch.manual_seed(0)
        model = _ToyCausalLM(hidden=64, vocab=512, tied=tied, dtype=torch.bfloat16)
        with torch.no_grad():
            # Scale so logits land near 16, where a bfloat16 ulp is 0.0625 --
            # the resolution the canonical-trap deltas were measured at.
            model.lm_head.weight.mul_(4.0)
        return model

    def test_casts_untied_head_and_reports_cost(self) -> None:
        model = self._model(tied=False)
        report = use_fp32_output_head(model)

        self.assertTrue(report["applied"])
        self.assertEqual(report["head_path"], "lm_head")
        self.assertFalse(report["untied_from_embedding"])
        self.assertEqual(model.lm_head.weight.dtype, torch.float32)
        self.assertEqual(model.embed.weight.dtype, torch.bfloat16)
        self.assertEqual(model.model.weight.dtype, torch.bfloat16)
        self.assertEqual(report["extra_bytes"], 512 * 64 * 2)

    def test_unties_a_shared_head_without_touching_the_embedding(self) -> None:
        model = self._model(tied=True)
        embedding_ptr = model.embed.weight.data_ptr()
        report = use_fp32_output_head(model)

        self.assertTrue(report["untied_from_embedding"])
        self.assertEqual(model.lm_head.weight.dtype, torch.float32)
        self.assertEqual(model.embed.weight.dtype, torch.bfloat16)
        self.assertEqual(model.embed.weight.data_ptr(), embedding_ptr)
        self.assertNotEqual(model.lm_head.weight.data_ptr(), embedding_ptr)
        self.assertEqual(report["extra_bytes"], 512 * 64 * 4)

    def test_is_idempotent(self) -> None:
        model = self._model(tied=False)
        use_fp32_output_head(model)
        again = use_fp32_output_head(model)

        self.assertFalse(again["applied"])
        self.assertEqual(again["reason"], "already_in_dtype")

    def test_head_accepts_the_stack_dtype_after_the_cast(self) -> None:
        model = self._model(tied=False)
        use_fp32_output_head(model)
        hidden = torch.randn(1, 64, dtype=torch.bfloat16)

        logits = model.lm_head(hidden)

        self.assertEqual(logits.dtype, torch.float32)

    def test_removes_the_bfloat16_resolution_floor(self) -> None:
        torch.manual_seed(1)
        hidden = torch.randn(64, dtype=torch.bfloat16)
        correct, lure = 3, 7

        model = self._model(tied=False)
        exact_weight = model.lm_head.weight.double()
        exact = _margin(exact_weight @ hidden.double(), correct, lure)
        before = _margin(model.lm_head(hidden), correct, lure)

        use_fp32_output_head(model)
        after = _margin(model.lm_head(hidden), correct, lure)

        self.assertGreater(abs(before - exact), 10 * abs(after - exact))
        self.assertLess(abs(after - exact), 1e-4)

    def test_resolves_the_head_through_a_real_nnsight_wrapper(self) -> None:
        # The mock below fixes the shape; this fixes the attribute NAME against
        # the installed NNsight. 0.6 keeps the wrapped module on Envoy._module,
        # not _model, and guessing wrong makes every margin job die at load.
        try:
            from nnsight import LanguageModel
        except ImportError:
            self.skipTest("nnsight is not installed")

        model = self._model(tied=False)
        report = use_fp32_output_head(LanguageModel(model))

        self.assertTrue(report["applied"])
        self.assertEqual(model.lm_head.weight.dtype, torch.float32)

    def test_resolves_the_head_through_an_nnsight_style_wrapper(self) -> None:
        model = self._model(tied=False)
        wrapper = SimpleNamespace(_module=model)

        report = use_fp32_output_head(wrapper)

        self.assertTrue(report["applied"])
        self.assertEqual(model.lm_head.weight.dtype, torch.float32)

    def test_rejects_an_object_with_no_module(self) -> None:
        with self.assertRaises(TypeError):
            use_fp32_output_head(SimpleNamespace())


if __name__ == "__main__":
    unittest.main()
