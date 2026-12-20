import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import render_overnight_report as report


class VerifiedReportRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.run = Path(self.tmp.name) / "source_run"
        self.run.mkdir()
        self.analysis = {"run_name": "source", "job": "sae_type_intervention", "summary": {}}
        p = self.run / "analysis.json"
        p.write_text(json.dumps(self.analysis), encoding="utf-8")
        self.registry = Path(self.tmp.name) / "registry.json"
        self.registry.write_text(json.dumps({"runs": [{
            "run_dir": str(self.run), "analysis_sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
        }]}), encoding="utf-8")
        self.verified = {
            "run_name": "source", "job": "sae_type_intervention",
            "original_cli_returncode": -15, "remote_job_returncode": 0,
            "normal_cli_success": False,
        }

    def merge(self, index=None, *, rejected=False):
        with patch.object(report, "local_run_dir", return_value=self.run), patch(
            "scripts.verify_recovered_remote_completion.verify_recovered_remote_completion",
            side_effect=ValueError("evidence_changed") if rejected else None,
            return_value=self.verified,
        ) as verify:
            result = report.merge_verified_recoveries(index or {"runs": []}, self.registry)
        return result, verify

    def test_verified_remote_result_keeps_transport_failure(self):
        original = {"runs": []}
        result, verify = self.merge(original)
        verify.assert_called_once_with(self.run, allow_transport_disconnect=True)
        self.assertEqual(original, {"runs": []})
        self.assertEqual(len(result["runs"]), 1)
        self.assertFalse(result["runs"][0]["transport_recovery"]["normal_cli_success"])
        output = report.render(result, {"jobs": {"source": {"status": "failed"}}})
        self.assertIn("원격 완료 · 연결 회수", output)
        self.assertIn("로컬 연결 종료 코드 -15", output)
        self.assertIn("실패 기록 그대로 보존", output)

    def test_failed_validation_never_adds_result(self):
        result, _ = self.merge(rejected=True)
        self.assertEqual(result, {"runs": []})

    def test_changed_derived_analysis_never_adds_result(self):
        (self.run / "analysis.json").write_text("{}", encoding="utf-8")
        result, _ = self.merge()
        self.assertEqual(result, {"runs": []})

    def test_existing_result_is_not_counted_twice(self):
        result, _ = self.merge({"runs": [self.analysis]})
        self.assertEqual(result, {"runs": [self.analysis]})

    def test_missing_registry_is_noop(self):
        original = {"runs": [self.analysis]}
        result = report.merge_verified_recoveries(original, Path(self.tmp.name) / "absent.json")
        self.assertEqual(result, original)


if __name__ == "__main__":
    unittest.main()
