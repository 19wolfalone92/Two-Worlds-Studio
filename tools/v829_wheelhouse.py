"""Owner-operated, offline-replayable CPU dependency acquisition.
No model loading, inference, remote dispatch, or authority issuance.
Run in a dedicated CPython 3.12/3.13 Linux x86_64 environment on an
approved networked host. Exact Wan model/runtime contract is unchanged.
"""
from __future__ import annotations

import argparse
import email.parser
import hashlib
import fcntl
from html.parser import HTMLParser
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import tarfile
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

from pip._vendor.packaging.tags import sys_tags
from pip._vendor.packaging.requirements import Requirement
from pip._vendor.packaging.utils import canonicalize_name, parse_wheel_filename
from pip._vendor.packaging.version import Version

EXACT = {"torch": "2.11.0+cpu", "torchvision": "0.26.0+cpu", "numpy": "2.4.6", "safetensors": "0.8.0"}
COMFY_TREE = "fe63fd478b9c6919e994bd4684043fa38c44d00f"
COMFY_SHA = "92583050820e7e2b6244eee991c01eecc6d60f0e2e749a23ea829511364cf38c"
PYPI = "https://pypi.org/simple/"
TORCH_LINKS = ["https://download.pytorch.org/whl/cpu/torch/", "https://download.pytorch.org/whl/cpu/torchvision/"]
TORCH_HOSTS = {"download.pytorch.org", "download-r2.pytorch.org"}
PYPI_HOSTS = {"files.pythonhosted.org"}
SHA = re.compile(r"[0-9a-f]{64}\Z")


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def profile_requirements(profile, comfy_requirements=None):
    roots = [f"{name}=={version}" for name, version in EXACT.items()]
    if profile == "wan-exact-cpu":
        if comfy_requirements is None or digest(comfy_requirements) != COMFY_SHA:
            raise ValueError("Pinned ComfyUI requirements bytes required")
        return roots + [line.strip() for line in Path(comfy_requirements).read_text().splitlines() if line.strip() and not line.startswith("#")]
    if profile == "flux-vae-cpu":
        # Candidate separate profile, not a claim of validated compatibility.
        return roots + ["diffusers==0.37.0", "Pillow", "scikit-image", "accelerate", "transformers", "psutil"]
    raise ValueError("Unknown profile")


def validate_url(url, name):
    p = urllib.parse.urlsplit(url)
    if p.scheme != "https" or p.username or p.password or p.port not in (None, 443):
        raise ValueError("Noncanonical HTTPS source")
    allowed = TORCH_HOSTS if name in ("torch", "torchvision") else PYPI_HOSTS
    if p.hostname not in allowed:
        raise ValueError(f"Unexpected source for {name}: {p.hostname}")
    return p


def validate_report(report, profile, requirements=None):
    rows = []
    seen = set()
    tags = set(sys_tags())
    for item in report["install"]:
        meta = item["metadata"]
        name = canonicalize_name(meta["name"])
        version = Version(meta["version"])
        dl = item["download_info"]
        url = dl["url"]
        p = validate_url(url, name)
        filename = urllib.parse.unquote(p.path.rsplit("/", 1)[-1])
        if Path(filename).name != filename or "\\" in filename:
            raise ValueError("Unsafe wheel basename")
        wheel_name, wheel_version, _, wheel_tags = parse_wheel_filename(filename)
        if wheel_name != name or wheel_version != version or not (tags & wheel_tags):
            raise ValueError(f"Wrong wheel metadata/ABI: {filename}")
        sha = dl["archive_info"].get("hashes", {}).get("sha256", "")
        if not SHA.fullmatch(sha) or name in seen or item.get("is_yanked"):
            raise ValueError("Missing SHA, duplicate package, or yanked release")
        seen.add(name)
        if name in EXACT and version != Version(EXACT[name]):
            raise ValueError("Frozen version substitution")
        rows.append(dict(name=name, version=str(version), filename=filename, url=url, sha256=sha, tags=sorted(map(str, wheel_tags))))
    required = dict(EXACT)
    if profile == "wan-exact-cpu":
        required.update({"comfy-aimdo": "0.6.0", "comfy-kitchen": "0.2.42", "comfyui-frontend-package": "1.61.13", "comfyui-workflow-templates": "0.11.125", "comfyui-embedded-docs": "0.5.18"})
    elif profile == "flux-vae-cpu":
        required["diffusers"] = "0.37.0"
    else:
        raise ValueError("Unknown profile")
    versions = {r["name"]: Version(r["version"]) for r in rows}
    if any(versions.get(n) != Version(v) for n, v in required.items()):
        raise ValueError("Mandatory package/version absent")
    if requirements is not None:
        for raw in requirements:
            req = Requirement(raw)
            name = canonicalize_name(req.name)
            if name not in versions or not req.specifier.contains(versions[name], prereleases=True):
                raise ValueError(f"Direct requirement absent or incompatible: {raw}")
    return sorted(rows, key=lambda x: x["name"])


class SourceRedirect(urllib.request.HTTPRedirectHandler):
    def __init__(self, name):
        self.name = name

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        validate_url(newurl, self.name)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


class IndexLinks(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            href = dict(attrs).get("href")
            if href:
                self.links.append(href)


def verify_published_digest(row):
    """Independent publisher index lookup (not just the resolver report)."""
    name = row["name"]
    if name in ("torch", "torchvision"):
        url = TORCH_LINKS[0 if name == "torch" else 1]
        opener = urllib.request.build_opener(SourceRedirect(name))
        with opener.open(url, timeout=30) as resp:
            validate_url(resp.geturl(), name)
            parser = IndexLinks()
            parser.feed(resp.read(8 * 1024**2).decode("utf-8"))
        hashes = set()
        for link in parser.links:
            resolved = urllib.parse.urljoin(url, link)
            p = urllib.parse.urlsplit(resolved)
            if urllib.parse.unquote(p.path.rsplit("/", 1)[-1]) == row["filename"]:
                validate_url(resolved, name)
                hashes.update(urllib.parse.parse_qs(p.fragment).get("sha256", []))
        if hashes != {row["sha256"]}:
            raise ValueError(f"Official CPU index hash mismatch or absent: {name}")
        return {"index": url, "sha256": row["sha256"], "size_bytes": None}
    url = f"https://pypi.org/pypi/{name}/{row['version']}/json"
    # PyPI JSON endpoint has no dependency on arbitrary package URLs.
    with urllib.request.urlopen(url, timeout=30) as resp:
        if urllib.parse.urlsplit(resp.geturl()).hostname != "pypi.org":
            raise ValueError("Unexpected PyPI metadata redirect")
        data = json.load(resp)
    matches = [f for f in data["urls"] if f["filename"] == row["filename"] and not f.get("yanked")]
    if len(matches) != 1 or matches[0]["digests"]["sha256"] != row["sha256"]:
        raise ValueError(f"Official PyPI hash mismatch or absent: {name}")
    validate_url(matches[0]["url"], name)
    if matches[0]["url"] != row["url"]:
        raise ValueError(f"Official PyPI URL mismatch: {name}")
    return {"index": url, "sha256": row["sha256"], "size_bytes": matches[0]["size"]}


def wheel_metadata(path, row):
    if path.is_symlink() or not path.is_file() or digest(path) != row["sha256"]:
        raise ValueError(f"Physical wheel integrity failure: {path.name}")
    with zipfile.ZipFile(path) as z:
        names = [n for n in z.namelist() if n.endswith(".dist-info/METADATA")]
        if len(names) != 1:
            raise ValueError("Invalid wheel metadata entries")
        meta = email.parser.BytesParser().parsebytes(z.read(names[0]))
        if canonicalize_name(meta["Name"]) != row["name"] or Version(meta["Version"]) != Version(row["version"]):
            raise ValueError("Wheel internal metadata mismatch")
    return {**row, "size_bytes": path.stat().st_size, "requires_dist": meta.get_all("Requires-Dist", []), "requires_python": meta.get("Requires-Python")}


def fetch(row, directory, max_bytes=None):
    path = directory / row["filename"]
    if path.exists() or path.is_symlink():
        return wheel_metadata(path, row)  # preserve corrupt originals; do not overwrite
    opener = urllib.request.build_opener(SourceRedirect(row["name"]))
    fd, temp_name = tempfile.mkstemp(prefix=".wheel-", dir=directory)
    temp = Path(temp_name)
    try:
        with os.fdopen(fd, "wb") as f, opener.open(row["url"], timeout=60) as resp:
            validate_url(resp.geturl(), row["name"])
            count = 0
            while chunk := resp.read(1024 * 1024):
                count += len(chunk)
                if max_bytes is not None and count > max_bytes:
                    raise ValueError("Wheel storage budget exceeded")
                f.write(chunk)
            f.flush()
            os.fsync(f.fileno())
        result = wheel_metadata(temp, row)
        # Exclusive publication: another process cannot replace existing bytes.
        try:
            os.link(temp, path)
        except FileExistsError:
            result = wheel_metadata(path, row)
        return result
    finally:
        temp.unlink(missing_ok=True)


def pip_env():
    env = {k: v for k, v in os.environ.items() if not k.startswith("PIP_") and k not in {"PYTHONPATH", "PYTHONHOME"}}
    env.update(PIP_CONFIG_FILE=os.devnull, PIP_DISABLE_PIP_VERSION_CHECK="1", PIP_NO_INPUT="1", PIP_NO_CACHE_DIR="1")
    return env


def check_platform():
    if sys.implementation.name != "cpython" or sys.version_info[:2] not in {(3, 12), (3, 13)} or platform.system() != "Linux" or platform.machine() != "x86_64":
        raise ValueError("Use dedicated CPython 3.12/3.13 Linux x86_64 host")
    libc, version = platform.libc_ver()
    if libc != "glibc" or Version(version) < Version("2.28"):
        raise ValueError("glibc >= 2.28 required")


def run_pip(python, args):
    subprocess.run([str(python), "-m", "pip", *args], env=pip_env(), check=True)


def lock_text(rows):
    return "".join(f"{r['name']}=={r['version']} --hash=sha256:{r['sha256']}\n" for r in rows)


def verify(directory, profile):
    report = json.loads((directory / "resolver.json").read_text())
    requirements = profile_requirements(profile, directory / "comfy_requirements.txt")
    rows = validate_report(report, profile, requirements)
    published = json.loads((directory / "published_hashes.json").read_text())
    if set(published) != {r["name"] for r in rows} or any(published[r["name"]]["sha256"] != r["sha256"] for r in rows):
        raise ValueError("Publisher digest receipt mismatch")
    physical = [wheel_metadata(directory / "wheels" / r["filename"], r) for r in rows]
    for r in physical:
        size = published[r["name"]]["size_bytes"]
        if size is not None and size != r["size_bytes"]:
            raise ValueError("Published wheel size mismatch")
    if (directory / "requirements.lock").read_text() != lock_text(rows):
        raise ValueError("Lock mismatch")
    if json.loads((directory / "inventory.json").read_text()) != physical:
        raise ValueError("Inventory mismatch")
    if {p.name for p in (directory / "wheels").iterdir()} != {r["filename"] for r in rows}:
        raise ValueError("Unexpected files in wheelhouse")
    return physical


def atomic_write(path, text):
    fd, temp_name = tempfile.mkstemp(prefix=".manifest-", dir=path.parent)
    temp = Path(temp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def import_probe(python, profile, comfy_root=None):
    # Runtime imports only: never instantiate a model or call encoder/decoder.
    env = pip_env()
    env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1")
    code = "import torch, torchvision, numpy, safetensors, json; assert torch.version.cuda is None; assert not torch.cuda.is_available(); "
    code += "actual={'torch':torch.__version__, 'torchvision':torchvision.__version__, 'numpy':numpy.__version__, 'safetensors':safetensors.__version__}; assert actual==" + repr(EXACT) + "; print('STUDIO_RUNTIME_VERSIONS='+json.dumps(actual,sort_keys=True)); "
    if profile == "flux-vae-cpu":
        code += "from diffusers import AutoencoderKLFlux2; print(AutoencoderKLFlux2.__name__)"
        return subprocess.check_output([str(python), "-I", "-c", code], env=env, text=True, timeout=120)
    if comfy_root is None:
        raise ValueError("Wan import verification requires --comfy-root with exact original Git Tree")
    tree = subprocess.check_output(["git", "-C", str(comfy_root), "rev-parse", "HEAD^{tree}"], text=True).strip()
    if tree != COMFY_TREE:
        raise ValueError("Original ComfyUI Git Tree mismatch")
    with tempfile.TemporaryDirectory(prefix="comfy-import-") as temp:
        archive = Path(temp) / "source.tar"
        subprocess.run(["git", "-C", str(comfy_root), "archive", "--format=tar", "-o", str(archive), COMFY_TREE], check=True)
        source = Path(temp) / "source"
        source.mkdir()
        with tarfile.open(archive) as tar:
            tar.extractall(source, filter="data")
        code += "import comfy.options; comfy.options.enable_args_parsing(); import comfy.model_management; assert comfy.model_management.cpu_mode(); import comfy.ops; import comfy.ldm.wan.vae2_2; import comfy.sd; print('FOUR_COMFY_IMPORTS_PASS')"
        return subprocess.check_output([str(python), "-I", "-c", "import sys; sys.path.insert(0," + repr(str(source)) + "); " + code, "--cpu", "--disable-dynamic-vram"], cwd=source, env=env, text=True, timeout=120)


def offline_install_check(root, physical, profile=None, comfy_root=None):
    # No-deps avoids even a direct URL declared in wheel metadata triggering
    # a network request. All dependency wheels are already hash-locked.
    installed, imports = [], []
    for i in range(2):
        with tempfile.TemporaryDirectory(dir=root, prefix=f"verify-env-{i}-") as tmp:
            subprocess.run([sys.executable, "-m", "venv", tmp], env=pip_env(), check=True)
            python = Path(tmp) / "bin/python"
            run_pip(python, ["install", "--no-index", "--no-deps", "--no-cache-dir", "--only-binary=:all:", "--require-hashes", "--find-links", str(root / "wheels"), "-r", str(root / "requirements.lock")])
            run_pip(python, ["check"])
            raw = subprocess.check_output([str(python), "-m", "pip", "list", "--format=json"], env=pip_env(), text=True)
            actual = {canonicalize_name(x["name"]): Version(x["version"]) for x in json.loads(raw)}
            expected = {r["name"]: Version(r["version"]) for r in physical}
            if any(actual.get(n) != v for n, v in expected.items()):
                raise ValueError("Offline installed versions differ")
            installed.append(sorted((n, str(v)) for n, v in actual.items()))
            if profile is not None:
                imports.append(import_probe(python, profile, comfy_root))
    if installed[0] != installed[1]:
        raise ValueError("Offline replay differs")
    if imports:
        def stable(out):
            return [line for line in out.splitlines() if line.startswith("STUDIO_RUNTIME_VERSIONS=") or line in ("FOUR_COMFY_IMPORTS_PASS", "AutoencoderKLFlux2")]
        expected_marker = "FOUR_COMFY_IMPORTS_PASS" if profile == "wan-exact-cpu" else "AutoencoderKLFlux2"
        if stable(imports[0]) != stable(imports[1]) or expected_marker not in stable(imports[0]) or len(stable(imports[0])) != 2:
            raise ValueError("Offline import replay differs or required marker missing")
    return {"status": "TWO_OFFLINE_INSTALLS_MATCH", "packages": installed[0], "import_probes": imports, "model_execution": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["acquire", "verify", "offline-check"])
    parser.add_argument("profile", choices=["wan-exact-cpu", "flux-vae-cpu"])
    parser.add_argument("directory", type=Path)
    parser.add_argument("--comfy-requirements", type=Path)
    parser.add_argument("--max-wheel-bytes", type=int, help="Required maximum stored wheel bytes (excludes resolver temporary files and installation)")
    parser.add_argument("--comfy-root", type=Path, help="Required for Wan offline import checks; exact original source Git checkout")
    args = parser.parse_args()
    check_platform()
    root = args.directory.resolve()
    if args.action == "acquire":
        root.mkdir(parents=True, exist_ok=True)
    if not root.is_dir():
        raise ValueError("Missing wheelhouse directory")
    # Keep one writer/replayer per profile directory. Never use as admission.
    with (root / ".wheelhouse.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        execute(args, root, parser)


def execute(args, root, parser):
    if args.action == "acquire":
        if not args.max_wheel_bytes or args.max_wheel_bytes < 1:
            parser.error("acquire requires a positive --max-wheel-bytes")
        root.mkdir(parents=True, exist_ok=True)
        wheels = root / "wheels"
        wheels.mkdir(exist_ok=True)
        if wheels.is_symlink():
            raise ValueError("Symlink wheelhouse")
        requirements = profile_requirements(args.profile, args.comfy_requirements)
        if args.profile == "wan-exact-cpu":
            copy = root / "comfy_requirements.txt"
            if not copy.exists():
                with copy.open("xb") as f:
                    f.write(args.comfy_requirements.read_bytes())
            if digest(copy) != COMFY_SHA:
                raise ValueError("Stored original requirements mismatch")
        report_path = root / "resolver.json"
        # Resume the saved resolver plan rather than silently selecting new versions.
        if not report_path.exists():
            with tempfile.TemporaryDirectory(dir=root) as tmp:
                report_temp = Path(tmp) / "resolver.json"
                run_pip(sys.executable, ["install", "--dry-run", "--ignore-installed", "--only-binary=:all:", "--no-cache-dir", "--index-url", PYPI, *[x for link in TORCH_LINKS for x in ("--find-links", link)], "--report", str(report_temp), *requirements])
                validate_report(json.loads(report_temp.read_text()), args.profile, requirements)
                os.link(report_temp, report_path)
        rows = validate_report(json.loads(report_path.read_text()), args.profile, requirements)
        published_path = root / "published_hashes.json"
        published = json.loads(published_path.read_text()) if published_path.exists() else {}
        for r in rows:
            if r["name"] not in published:
                published[r["name"]] = verify_published_digest(r)
            if published[r["name"]]["sha256"] != r["sha256"]:
                raise ValueError("Saved publisher digest receipt mismatch")
        atomic_write(published_path, json.dumps(published, indent=2, sort_keys=True) + "\n")
        physical = []
        used = sum(p.stat().st_size for p in wheels.iterdir())
        if used > args.max_wheel_bytes:
            raise ValueError("Existing wheelhouse exceeds explicit budget")
        for r in rows:
            path = wheels / r["filename"]
            remaining = min(args.max_wheel_bytes - used, max(0, shutil.disk_usage(root).free - 1024**3))
            expected_size = published[r["name"]]["size_bytes"]
            if not path.exists() and expected_size is not None and expected_size > remaining:
                raise ValueError("Insufficient budget for published wheel")
            existed = path.exists()
            physical.append(fetch(r, wheels, remaining))
            if not existed:
                used += physical[-1]["size_bytes"]
        atomic_write(root / "requirements.lock", lock_text(rows))
        atomic_write(root / "inventory.json", json.dumps(physical, indent=2, sort_keys=True) + "\n")
    physical = verify(root, args.profile)
    if args.action == "offline-check":
        receipt = offline_install_check(root, physical, args.profile, args.comfy_root)
        atomic_write(root / "offline_install_receipt.json", json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({"physical_wheels": len(physical), "bytes": sum(r["size_bytes"] for r in physical), "profile": args.profile, "action": args.action, "model_execution": False}))


if __name__ == "__main__":
    main()
