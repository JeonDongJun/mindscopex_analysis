"""Bounded source uploads; original archive bytes are SHA-verified before execution."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import time
from pathlib import Path, PurePosixPath

CHUNK_BYTES = 4 * 1024 * 1024
MAX_BYTES = 512 * 1024 * 1024


def validate_target(remote):
    target = PurePosixPath(remote)
    if (str(target) != remote or target.parent != PurePosixPath("/content")
            or not re.fullmatch(r"[A-Za-z0-9_-]+_source\.zip", target.name)):
        raise ValueError("Exact_content_source_archive_target_required")
    return target


def split_source(source, remote, directory, *, chunk_bytes=CHUNK_BYTES):
    source, directory = Path(source), Path(directory)
    target = validate_target(remote)
    if (type(chunk_bytes) is not int or not 1 <= chunk_bytes <= CHUNK_BYTES
            or not source.is_file() or source.is_symlink()
            or not 1 <= source.stat().st_size <= MAX_BYTES):
        raise ValueError("Bounded_regular_source_archive_required")
    directory.mkdir(parents=True, exist_ok=True)
    total, digest, pieces = 0, hashlib.sha256(), []
    with source.open("rb") as stream:
        for index in range(MAX_BYTES // chunk_bytes + 1):
            raw = stream.read(chunk_bytes)
            if not raw:
                break
            total += len(raw)
            if total > MAX_BYTES:
                raise ValueError("Source_archive_exceeds_bound")
            digest.update(raw)
            sha = hashlib.sha256(raw).hexdigest()
            part = directory / f"part_{index:04d}_{sha[:12]}.bin"
            if part.exists():
                if part.is_symlink() or part.read_bytes() != raw:
                    raise ValueError("Existing_source_part_changed")
            else:
                with part.open("xb") as handle:
                    handle.write(raw)
            remote_part = "/content/" + target.stem + f"_part_{index:04d}_{sha[:12]}.bin"
            pieces.append({"local": str(part), "size": len(raw), "sha256": sha,
                           "remote": remote_part})
    return {"remote": str(target), "size": total, "sha256": digest.hexdigest(), "pieces": pieces}


def assembly_script(recipe):
    validate_target(recipe["remote"])
    payload = {k: v for k, v in recipe.items() if k != "pieces"}
    payload["pieces"] = [{k: v for k, v in p.items() if k != "local"} for p in recipe["pieces"]]
    return """import hashlib,json,os
from pathlib import Path
r=json.loads(@PAYLOAD@)
t=Path(r['remote']);tmp=t.with_name(t.name+'.verified_upload_tmp')
assert t.parent==Path('/content') and not t.is_symlink()
assert not tmp.is_symlink()
h=hashlib.sha256();count=0
with tmp.open('wb') as out:
 for p in r['pieces']:
  f=Path(p['remote'])
  assert f.parent==Path('/content') and f.is_file() and not f.is_symlink()
  b=f.read_bytes()
  assert len(b)==p['size'] and hashlib.sha256(b).hexdigest()==p['sha256']
  h.update(b);count+=len(b);out.write(b)
 out.flush();os.fsync(out.fileno())
assert count==r['size'] and h.hexdigest()==r['sha256']
os.replace(tmp,t)
print('SOURCE_UPLOAD_VERIFIED sha256='+h.hexdigest()+' size='+str(count),flush=True)
""".replace("@PAYLOAD@", repr(json.dumps(payload, sort_keys=True)))


def upload_source_archive(source, remote, *, session, run_dir, timeout=480, runner=None):
    """Only run during this launch's idle, owned session; no model call or restart."""
    if not re.fullmatch(r"[A-Za-z0-9_-]+", session):
        raise ValueError("Exact_session_name_required")
    recipe = split_source(source, remote, Path(run_dir) / "source_upload_parts")
    execute = runner or subprocess.run
    deadline = time.monotonic() + timeout

    def call(argv, limit):
        for attempt in range(3):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Bounded_source_upload_deadline")
            try:
                result = execute(argv, capture_output=True, text=True,
                                 timeout=min(limit, remaining))
            except subprocess.TimeoutExpired:
                result = None
            if result is not None and result.returncode == 0:
                return result
            if attempt < 2:
                time.sleep(min(1.0, max(0, deadline - time.monotonic())))
        # Never echo CLI errors containing authenticated proxy URLs or JWTs.
        raise RuntimeError("Source_upload_command_failed_without_model_execution")

    for index, part in enumerate(recipe["pieces"]):
        call(["colab", "upload", "-s", session, part["local"], part["remote"]], 45)
        print(f"SOURCE_UPLOAD_PART {index + 1}/{len(recipe['pieces'])}", flush=True)
    helper = Path(run_dir) / "source_upload_assembly.py"
    helper.write_text(assembly_script(recipe), encoding="utf8")
    result = call(["colab", "exec", "-s", session, "--timeout", "60", "-f", str(helper)], 90)
    marker = f"SOURCE_UPLOAD_VERIFIED sha256={recipe['sha256']} size={recipe['size']}"
    if marker not in (result.stdout or "").splitlines():
        raise RuntimeError("Exact_remote_source_archive_SHA_marker_required")
    receipt = {
        "status": "verified_complete_source_upload", "session": session,
        "remote": recipe["remote"], "source_sha256": recipe["sha256"],
        "source_size_bytes": recipe["size"], "part_count": len(recipe["pieces"]),
        "part_size_limit_bytes": CHUNK_BYTES, "original_source_bytes_changed": False,
        "scientific_model_executed": False,
    }
    (Path(run_dir) / "source_upload_receipt.json").write_text(
        json.dumps(receipt, indent=2) + "\n", encoding="utf8"
    )
    print(marker, flush=True)
    return receipt
