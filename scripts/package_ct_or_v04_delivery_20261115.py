"""Split a frozen evidence archive into two ordinary, verified delivery ZIPs."""
import hashlib
import json
import zipfile
from pathlib import Path

root = Path(__file__).resolve().parents[1]
source = root / 'results/ct_or_clear_adaptive_20261115_evidence.zip'
source_sha = hashlib.sha256(source.read_bytes()).hexdigest()
assert source_sha == 'e64e1f6b63b55ffdd2f8d7257638e7ccf22dd25bec1719094e0812bd53dd487c'
with zipfile.ZipFile(source) as original:
    manifest = json.loads(original.read('SOURCE_SHA256_MANIFEST.json'))
    bins, sizes = [[], []], [0, 0]
    for name in sorted(manifest, key=lambda n: original.getinfo(n).compress_size, reverse=True):
        slot = sizes.index(min(sizes))
        bins[slot].append(name)
        sizes[slot] += original.getinfo(name).compress_size
    receipt = {'original_archive_sha256': source_sha, 'source_files': len(manifest), 'parts': []}
    seen = set()
    for index, names in enumerate(bins, 1):
        path = root / f'results/CT_OR_Clear_v04_evidence_part{index}_20261115.zip'
        part = {'part': index, 'total_parts': 2, 'original_archive_sha256': source_sha,
                'instructions': 'Extract both parts into the same directory. Shared full manifest is identical.',
                'files': sorted(names)}
        with zipfile.ZipFile(path, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=9) as out:
            for name in sorted(names):
                data = original.read(name)
                assert hashlib.sha256(data).hexdigest() == manifest[name]
                assert name not in seen
                seen.add(name)
                out.writestr(name, data)
            out.writestr('SOURCE_SHA256_MANIFEST.json', json.dumps(manifest, ensure_ascii=True, indent=2))
            out.writestr(f'DELIVERY_PART_{index}.json', json.dumps(part, indent=2))
        with zipfile.ZipFile(path) as check:
            assert check.testzip() is None
            for name in names:
                assert hashlib.sha256(check.read(name)).hexdigest() == manifest[name]
        assert path.stat().st_size < 5_000_000
        receipt['parts'].append({'path': path.relative_to(root).as_posix(),
                                 'bytes': path.stat().st_size,
                                 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                                 'source_files': len(names)})
    assert seen == set(manifest)
(root / 'results/ct_or_clear_v04_delivery_parts_20261115.json').write_text(json.dumps(receipt, indent=2)+'\n', encoding='utf-8')
print(json.dumps(receipt))
