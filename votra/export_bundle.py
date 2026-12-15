"""Atomic local evidence bundles, with a verifiable manifest."""
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
import shutil
import tempfile
from uuid import uuid4


def digest(path):
    h = sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def entries(folder):
    result = {}
    for path in sorted(folder.iterdir()):
        if path.name == "manifesto.json":
            continue
        if path.is_symlink() or not path.is_file():
            raise ValueError("Unexpected evidence entry: " + path.name)
        result[path.name] = {"bytes": path.stat().st_size, "sha256": digest(path)}
    return result


@contextmanager
def export_directory(root):
    """Publish a new folder only when all writers and the manifest succeed."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    bundle_id = uuid4().hex
    final = root / bundle_id
    staging = Path(tempfile.mkdtemp(prefix=".votra-incomplete-", dir=root))
    try:
        yield staging, final
        files = entries(staging)
        if not {"antes.png", "depois.png", "cena.json"}.issubset(files):
            raise ValueError("Incomplete evidence bundle")
        if any(item["bytes"] == 0 for item in files.values()):
            raise ValueError("Empty evidence file")
        manifest = {"schema": "votra-evidence-v1", "bundle_id": bundle_id, "files": files}
        (staging / "manifesto.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        if final.exists():
            raise FileExistsError(str(final))
        staging.rename(final)
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def verify_bundle(folder):
    """Check local integrity, not provenance, accuracy or digital signature."""
    folder = Path(folder)
    manifest_path = folder / "manifesto.json"
    if manifest_path.is_symlink() or not manifest_path.is_file():
        return False
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        files = entries(folder)
        return (manifest["schema"] == "votra-evidence-v1"
                and manifest["bundle_id"] == folder.name
                and {"antes.png", "depois.png", "cena.json"}.issubset(files)
                and all(item["bytes"] > 0 for item in files.values())
                and files == manifest["files"])
    except (OSError, ValueError, KeyError, TypeError):
        return False


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder")
    a = p.parse_args()
    ok = verify_bundle(a.folder)
    print("Integridade confirmada" if ok else "Pacote invalido ou incompleto")
    raise SystemExit(0 if ok else 1)
