"""Minimal offline PEP 517/660 backend for this pure-Python distribution.

Using only the standard library keeps isolated builds usable on machines that
already have NumPy and SciPy but cannot fetch additional build requirements.
"""
import gzip
import base64
import csv
import hashlib
import io
from pathlib import Path
import tarfile
import tomllib
import zipfile

ROOT = Path(__file__).resolve().parent
PROJECT = tomllib.loads((ROOT/"pyproject.toml").read_text("utf-8"))["project"]
MODULE = PROJECT["name"].replace("-", "_")
BASE = f"{MODULE}-{PROJECT['version']}"
INFO = BASE+".dist-info/"
FILES = ("CITATION.cff", "README.md", "LICENSE", "pyproject.toml", "build_package.py")


def metadata():
    p = PROJECT
    lines = [
        "Metadata-Version: 2.1",
        f"Name: {p['name']}",
        f"Version: {p['version']}",
        f"Summary: {p['description']}",
        f"Requires-Python: {p['requires-python']}",
        "License: MIT",
        "Description-Content-Type: text/markdown",
    ]
    lines += ["Author: "+", ".join(a["name"] for a in p["authors"])]
    lines += ["Keywords: "+",".join(p["keywords"])]
    lines += ["Classifier: "+value for value in p["classifiers"]]
    lines += [f"Project-URL: {key}, {url}" for key, url in p["urls"].items()]
    lines += ["Requires-Dist: "+s for s in p["dependencies"]]
    for extra, requirements in p["optional-dependencies"].items():
        lines += ["Provides-Extra: "+extra]
        lines += [f'Requires-Dist: {s}; extra == "{extra}"' for s in requirements]
    lines += ["", (ROOT/p["readme"]).read_text("utf-8")]
    return "\n".join(lines).encode()


def _wheel(folder, editable):
    data = {
        INFO+"METADATA": metadata(),
        INFO+"WHEEL": b"Wheel-Version: 1.0\nGenerator: fsp-toolkit\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
        INFO+"LICENSE": (ROOT/"LICENSE").read_bytes(),
    }
    if editable:
        data[MODULE+".pth"] = (str(ROOT)+"\n").encode()
    else:
        for f in sorted((ROOT/MODULE).glob("*.py")):
            data[MODULE+"/"+f.name] = f.read_bytes()
    record = io.StringIO(newline="")
    rows = csv.writer(record)
    for name, content in data.items():
        digest = base64.urlsafe_b64encode(hashlib.sha256(content).digest())
        rows.writerow((name, "sha256="+digest.rstrip(b"=").decode(), len(content)))
    rows.writerow((INFO+"RECORD", "", ""))
    data[INFO+"RECORD"] = record.getvalue().encode()
    filename = BASE+"-py3-none-any.whl"
    with zipfile.ZipFile(Path(folder)/filename,"w") as z:
        for name, content in data.items():
            z.writestr(zipfile.ZipInfo(name),content,compress_type=zipfile.ZIP_DEFLATED)
    return filename


def build_wheel(wheel_directory, config_settings=None, metadata_directory=None):
    return _wheel(wheel_directory, False)


def build_editable(wheel_directory, config_settings=None, metadata_directory=None):
    return _wheel(wheel_directory, True)


def build_sdist(sdist_directory, config_settings=None):
    filename = BASE+".tar.gz"
    with (Path(sdist_directory)/filename).open("wb") as fobj, \
         gzip.GzipFile(fileobj=fobj, mode="wb", mtime=0) as gz, \
         tarfile.open(fileobj=gz, mode="w", format=tarfile.PAX_FORMAT) as t:
        meta = tarfile.TarInfo(BASE+"/PKG-INFO")
        body = metadata()
        meta.size = len(body)
        t.addfile(meta, io.BytesIO(body))
        for f in [*(ROOT/name for name in FILES), *sorted((ROOT/MODULE).glob("*.py")),
                  *sorted((ROOT/"tests").glob("*.py")),
                  *sorted((ROOT/"examples").glob("*.py")), ROOT/"src/native.py",
                  ROOT/"src/smoltok.py", ROOT/"support/neox.py"]:
            data = f.read_bytes()
            info = tarfile.TarInfo(BASE+"/"+f.relative_to(ROOT).as_posix())
            info.size = len(data)
            t.addfile(info, io.BytesIO(data))
    return filename
