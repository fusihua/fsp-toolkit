"""Compare all uncompressed distribution files against the reviewed release."""
from pathlib import Path
import hashlib
import json
import tarfile
import zipfile

root = Path(__file__).resolve().parent
dist = root / "dist"
expected = json.loads((root / "release-files.json").read_text("utf-8"))
assert {p.name for p in dist.iterdir()} == set(expected)
for filename, content in expected.items():
    path = dist / filename
    if filename.endswith(".whl"):
        with zipfile.ZipFile(path) as z:
            assert not z.testzip() and len(z.namelist()) == len(content)
            actual = {k: hashlib.sha256(z.read(k)).hexdigest() for k in z.namelist()}
    else:
        with tarfile.open(path, "r:gz") as tar:
            members = tar.getmembers()
            assert len(members) == len(content) and all(m.isfile() for m in members)
            actual = {m.name: hashlib.sha256(tar.extractfile(m).read()).hexdigest()
                      for m in members}
    assert actual == content, f"Distribution mismatch in {filename}"
    print(filename, len(content), "verified files")
