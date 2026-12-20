"""Offline tests for the actual code shipped to an inference machine."""
import contextlib
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import zipfile

ROOT = Path(__file__).resolve().parents[1]


class PortableCampaign(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        spec = importlib.util.spec_from_file_location(
            'bundle', ROOT / 'scripts/prepare_ct_or_unified_campaign.py'
        )
        self.builder = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.builder)
        self.builder.WORK = self.root / 'full'

    def bundle(self, pilot):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            self.builder.run(pilot)
        receipt = json.loads(output.getvalue())
        folder = self.root / ('ct_or_unified_9b_pilot_20261128' if pilot else 'full')
        archive = folder / 'source.zip'
        self.assertEqual(hashlib.sha256(archive.read_bytes()).hexdigest(), receipt['archive_sha256'])
        with zipfile.ZipFile(archive) as z:
            manifest = json.loads(z.read('manifest.json'))
            self.assertEqual(manifest, receipt['members'])
            for name, digest in manifest.items():
                self.assertEqual(hashlib.sha256(z.read(name)).hexdigest(), digest)
            plan = json.loads(z.read('plan.json'))
            z.extractall(folder)
        self.assertEqual(len(plan['worlds']), 8 if pilot else 759)
        self.assertEqual(sum(len(w['cases']) for w in plan['worlds']), 24 if pilot else 2033)
        self.assertEqual(set(plan['models']), {'9b'} if pilot else {'2b', '9b', '27b', '35b'})
        for model in plan['models'].values():
            self.assertEqual(model['sae']['layer'], model['layer'])
        return folder

    def test_portable_plans(self):
        self.bundle(False)
        self.bundle(True)

    def test_mismatched_dataset(self):
        data = self.root / 'dataset.json'
        data.write_bytes(b'{}')
        data.with_name('audit.json').write_bytes(b'{"dataset_sha256":"bad"}')
        self.builder.SOURCE = data
        with self.assertRaisesRegex(ValueError, 'SHA256'):
            self.builder.run()

    def test_resume_identity_in_isolated_runner(self):
        folder = self.bundle(True)
        subprocess.run([sys.executable, '-c', """
from pathlib import Path
from ct_or_unified_campaign import check_run
out = Path('output')
out.mkdir()
def rejects(model, manifest):
    try:
        check_run(out, model, manifest)
    except ValueError:
        return
    raise AssertionError('unexpected resume')
journal = out / 'off.jsonl'
journal.touch()
rejects('9b', 'one')
journal.unlink()
check_run(out, '9b', 'one')
journal.touch()
check_run(out, '9b', 'one')
rejects('2b', 'one')
rejects('9b', 'two')
"""], cwd=folder, check=True)
