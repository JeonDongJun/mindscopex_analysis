"""Protect native-OFF scope, single-item prompts and honest output-cap grading."""

import importlib.util
import unittest
from pathlib import Path

from scripts import score_cognitive_traps_open_response_20261103 as scorer

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "ct_or_worker", ROOT / "experiments/jobs/cognitive_traps_open_response_behavior_20261103.py"
)
worker = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(worker)


def config():
    base = ROOT / "experiments/assets/cognitive_traps_open_response_v2_30_20261103/en"
    return {
        "model_key": "2b",
        "model_id": worker.MODELS["2b"][0],
        "model_revision": worker.MODELS["2b"][1],
        "generation_policy": worker.POLICY,
        "enable_thinking": False,
        "do_sample": False,
        "batch_size": 1,
        "max_new_tokens": 64,
        "model_dtype": "bfloat16",
        "seed": 42,
        "attn_implementation": "sdpa",
        "language": "en",
        "expected_cases": 1440,
        "dataset_path": str(base / "core.json"),
        "dataset_sha256": worker.file_sha(base / "core.json"),
        "public_inputs_path": str(base / "core_inputs.jsonl"),
        "public_inputs_sha256": worker.file_sha(base / "core_inputs.jsonl"),
    }


class BehaviorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = config()
        cls.cases, cls.prompts = worker.load_inputs(cls.config)

    def test_scope_rejects_mode_precision_and_token_budget_changes(self):
        worker.validate_config(self.config)
        for key, value in (
            ("enable_thinking", True),
            ("model_dtype", "float16"),
            ("max_new_tokens", 65),
            ("do_sample", True),
            ("batch_size", 4),
            ("seed", True),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                worker.validate_config(self.config | {key: value})
        worker.validate_config(
            self.config
            | {
                "model_key": "9b",
                "model_id": worker.MODELS["9b"][0],
                "model_revision": worker.MODELS["9b"][1],
            }
        )

    def test_full_scope_and_first_pass_cover_all_types(self):
        self.assertEqual(len(self.cases), 1440)
        self.assertEqual(len({x["scenario_id"] for x in self.cases}), 360)
        self.assertEqual(len({x["family"] for x in self.cases[:48]}), 12)
        self.assertTrue(
            all(
                x["analysis_design"]["analysis_split"] == "feature_discovery"
                for x in self.cases[:48]
            )
        )
        for case in self.cases:
            messages = self.prompts[case["case_id"]]
            self.assertEqual(
                messages,
                [
                    {"role": "system", "content": worker.SYSTEM},
                    {"role": "user", "content": case["question"]},
                ],
            )

    def test_correct_text_at_unfinished_cap_is_truncated(self):
        case = self.cases[0]
        text = case["answer_spec"]["gold"]["canonical"]
        result = worker.grade_generation(case, text, [1] * 64, [99], scorer)
        self.assertEqual(result["source_grade"]["outcome"], "correct")
        self.assertEqual(result["outcome"], "truncated")
        self.assertFalse(result["eos_terminated"])

    def test_eos_on_cap_is_complete_and_unfamiliar_prose_is_preserved(self):
        case = self.cases[0]
        text = case["answer_spec"]["gold"]["canonical"]
        result = worker.grade_generation(case, text, [1] * 63 + [99], [99], scorer)
        self.assertEqual(result["outcome"], "correct")
        self.assertFalse(result["truncated"])
        prose = text + ". This is the computed price."
        result = worker.grade_generation(case, prose, [1, 99], [99], scorer)
        self.assertEqual(result["outcome"], "manual_review")
        self.assertEqual(result["source_grade"]["response"], prose)

    def test_no_silent_thinking_or_mcq_answer_extraction(self):
        case = self.cases[0]
        thought = "<think>calculation</think> " + case["answer_spec"]["gold"]["canonical"]
        result = worker.grade_generation(case, thought, [1, 99], [99], scorer)
        self.assertEqual(result["outcome"], "manual_review")
        result = worker.grade_generation(case, "A", [1, 99], [99], scorer)
        self.assertEqual(result["outcome"], "invalid_format")

    def test_native_batch_encoding_is_compared_by_ids_not_mapping_keys(self):
        class Tokenizer:
            def apply_chat_template(self, messages, tokenize, **kwargs):
                self.asserted_off = kwargs["enable_thinking"] is False
                return (
                    {"input_ids": [7, 8], "attention_mask": [1, 1]}
                    if tokenize
                    else "<think>\n\n</think>\n\n"
                )

            def __call__(self, text, **kwargs):
                return {"input_ids": [7, 8], "offset_mapping": [(0, 2), (2, 4)]}

        tokenizer = Tokenizer()
        prompt = worker.make_prompt(tokenizer, self.prompts[self.cases[0]["case_id"]])
        self.assertEqual(prompt["input_ids"], [7, 8])
        self.assertTrue(tokenizer.asserted_off)
        self.assertEqual(worker.as_ids({"input_ids": [[7, 8]]}), [7, 8])
        with self.assertRaises(ValueError):
            worker.as_ids({"input_ids": [[7, 8], [9, 10]]})


if __name__ == "__main__":
    unittest.main()
