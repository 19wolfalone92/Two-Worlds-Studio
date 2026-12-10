"""Explicit, legally gated installer for official local neural video model weights.

Weights live *only* in the operator's ComfyUI model directory, never in the
public TWO WORLDS Git repository. Default is offline inventory; the download
flag performs a real HF transfer after separate licence acknowledgement.
"""
from __future__ import annotations

import argparse
import errno
import hashlib
import json
import os
import re
import shutil
from pathlib import Path

from studio.v823_weight_manifest import WAN
from studio.v822_tensor_stream import verify_weight_file

WAN_PINS = {(pin.repo, pin.path): pin for pin in WAN}

# (official HF repository, remote repo-relative path, local ComfyUI model subdir)
COMPONENTS = {
    "wan22-5b": [
        ("Comfy-Org/Wan_2.2_ComfyUI_Repackaged",
         "split_files/diffusion_models/wan2.2_ti2v_5B_fp16.safetensors", "diffusion_models"),
        ("Comfy-Org/Wan_2.2_ComfyUI_Repackaged",
         "split_files/vae/wan2.2_vae.safetensors", "vae"),
        ("Comfy-Org/Wan_2.1_ComfyUI_repackaged",
         "split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors", "text_encoders"),
    ],
    "ltx25-dfr": [
        ("Lightricks/LTX-2.5",
         "diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors", "diffusion_models"),
        ("Lightricks/LTX-2.5",
         "text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors", "text_encoders"),
        ("Lightricks/LTX-2.5",
         "vae/ltx-2.5-video-vae-bf16.safetensors", "vae"),
        ("Lightricks/LTX-2.5",
         "vae/ltx-2.5-audio-vae-bf16.safetensors", "vae"),
        ("Lightricks/LTX-2.5",
         "latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors",
         "latent_upscale_models"),
        ("Lightricks/LTX-2.5-22b-IC-LoRA-Pixel-Spatial-Upscaler",
         "ltx-2.5-22b-ic-lora-pixel-spatial-upscaler-x2-1.0.safetensors", "loras"),
    ],
}
# C1/C2 requires only the independently pinned VAE; never download the
# transformer or UMT5 merely to qualify the frozen decoder experiment.
COMPONENTS["wan-vae-c1c2"] = [entry for entry in COMPONENTS["wan22-5b"] if entry[2] == "vae"]
LICENSES = {
    "wan-vae-c1c2": "Wan VAE / check original model-specific weights terms",
    "wan22-5b": "Wan2.2 / Apache-2.0; independently check model-specific weights terms",
    "ltx25-dfr": "LTX-2.x Community License; accept HF gated terms and verify commercial eligibility",
}


def _safe_root(comfy: Path) -> Path:
    root = Path(comfy).expanduser().resolve()
    if not (root / "models").is_dir():
        raise ValueError("Supply an installed private ComfyUI directory containing models/")
    source = Path(__file__).resolve().parent.parent
    if root == source or source in root.parents:
        raise ValueError("Public Studio source tree cannot contain giant private checkpoint weights")
    if (root / "models").is_symlink():
        raise ValueError("Private model root must not be a symlink")
    return root


def inventory(model: str, root: Path) -> dict:
    if model not in COMPONENTS:
        raise ValueError("Unknown reviewed checkpoint family")
    root = _safe_root(root)
    files = []
    for repository, path, kind in COMPONENTS[model]:
        target = root / "models" / kind / Path(path).name
        if target.parent.is_symlink() or target.is_symlink():
            raise ValueError("Model target is a symlink; refuse unsafe checkpoint storage")
        pin = WAN_PINS.get((repository, path))
        present = target.is_file()
        entry = {"repo": repository, "remote_path": path, "target": str(target),
                 "present": present, "installed": False, "size_bytes": target.stat().st_size if present else None,
                 "integrity": "MISSING" if not present else "UNPINNED"}
        if pin is not None:
            entry.update(revision=pin.revision, expected_bytes=pin.size, expected_sha256=pin.sha256)
            if present:
                try:
                    if target.stat().st_size != pin.size:
                        raise ValueError("WEIGHT_SIZE_MISMATCH")
                    result = verify_weight_file(target, pin.sha256)
                    entry["installed"] = result["status"] == "CHECKPOINT_BYTES_VERIFIED"
                    entry["integrity"] = result["status"]
                except (ValueError, RuntimeError, OSError) as exc:
                    entry["integrity"] = "INVALID"
                    entry["reason"] = str(exc)
        files.append(entry)
    return {"model": model, "license": LICENSES[model], "files": files,
            "download_performed": False, "gpu_inference": False, "published": False,
            "required_bytes": sum(e.get("expected_bytes", 0) for e in files) if all("expected_bytes" in e for e in files) else None,
            "disk_reserve_bytes": (20 if model == "wan-vae-c1c2" else 2) * 1024**3}


def _verify_checkpoint(path: Path, expected_size: int, sha256: str | None) -> None:
    """Never accept corrupt same-size checkpoint files as healthy."""
    if path.is_symlink() or not path.is_file():
        raise ValueError("The staged checkpoint must be a regular file, not a symlink")
    if path.stat().st_size != expected_size:
        raise RuntimeError("Checkpoint byte count disagrees with pinned Hugging Face metadata")
    if sha256 is not None:
        if not isinstance(sha256, str) or not re.fullmatch(r"[a-f0-9]{64}", sha256):
            raise RuntimeError("Invalid upstream LFS SHA-256 checksum")
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(4 * 1024**2), b""):
                digest.update(chunk)
        if digest.hexdigest() != sha256:
            raise RuntimeError("Checkpoint SHA-256 disagrees with pinned upstream checksum")


def install(model: str, root: Path, *, accept_license: bool, execute: bool) -> dict:
    report = inventory(model, root)
    if not execute:
        return {"status": "OFFLINE_INVENTORY", **report}
    if not accept_license:
        raise PermissionError("Accept official weight licence before staging real checkpoint files")
    from studio.v823_admission import require_authoritative_execution
    require_authoritative_execution(PermissionError)
    if model not in ("wan22-5b", "wan-vae-c1c2"):
        raise PermissionError("BLOCKED_EXACT_MODEL_PINS_REQUIRED")
    if any(e["present"] and not e["installed"] for e in report["files"]):
        raise ValueError("Existing checkpoint failed pinned verification; preserve and investigate it")
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise RuntimeError("Install a qualified huggingface_hub runtime") from exc
    root = _safe_root(root)
    missing = [e for e in report["files"] if not e["installed"]]
    total = sum(e["expected_bytes"] for e in missing)
    if shutil.disk_usage(root).free < total + report["disk_reserve_bytes"]:
        raise OSError(errno.ENOSPC, "Not enough private disk space for this model set")
    cache = root / "models" / ".two_worlds_hf_cache"
    if cache.is_symlink():
        raise ValueError("Unsafe model cache symlink")
    staged = []
    for entry in missing:
        # Never ask Hub for a moving revision; the registry is the authority for bytes.
        require_authoritative_execution(PermissionError)
        repo, revision = entry["repo"], entry["revision"]
        local = cache / repo.replace("/", "__") / revision
        if local.is_symlink() or local.parent.is_symlink():
            raise ValueError("Unsafe revision cache symlink")
        raw = Path(hf_hub_download(repo_id=repo, filename=entry["remote_path"],
                                   revision=revision, local_dir=local))
        if raw.resolve() != (local / entry["remote_path"]).absolute():
            raise ValueError("Unexpected or redirected cache path")
        if raw.is_symlink() or not raw.is_file() or raw.stat().st_size != entry["expected_bytes"]:
            raise ValueError("Pinned checkpoint size or file type mismatch")
        verified = verify_weight_file(raw, entry["expected_sha256"])
        if verified["status"] != "CHECKPOINT_BYTES_VERIFIED":
            raise RuntimeError("Checkpoint tensor integrity failed")
        target = Path(entry["target"])
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.parent.is_symlink():
            raise ValueError("Unsafe checkpoint target directory")
        os.link(raw, target)  # Atomic no-overwrite, no duplicate payload.
        staged.append(str(target))
    return {"status": "WEIGHTS_STAGED_PRIVATELY_GPU_NOT_RUN", "model": model,
            "pinned_revisions": {e["repo"]: e["revision"] for e in report["files"]},
            "installed_files": staged, "license": LICENSES[model],
            "download_performed": bool(staged), "available_weights_sha_checked": True,
            "gpu_inference": False, "published": False}


def accept_model_return(cache_root, repository, revision, remote_path, source_dir,
                        volumes=None, *, accept_license, cache_budget_bytes, disk_reserve_bytes,
                        composite=None):
    """Import a physically returned original into private CAS, not ComfyUI.

    This acquisition-only path does not install or activate a model and cannot
    grant inference permission. Existing install() remains fail-closed.
    Either ordered legacy volumes or a pinned composite receipt index and CAS roots.
    """
    if accept_license is not True:
        raise PermissionError("Accept original model-specific license before custody")
    if composite is not None:
        if volumes is not None:
            raise ValueError("ACQUISITION_AMBIGUOUS_SOURCE")
        from studio.model_acquisition import accept_composite
        return accept_composite(cache_root, repository, revision, remote_path, source_dir,
                                composite, cache_budget_bytes=cache_budget_bytes,
                                disk_reserve_bytes=disk_reserve_bytes)
    from studio.model_acquisition import accept_volumes
    return accept_volumes(cache_root, repository, revision, remote_path, source_dir,
                          volumes, cache_budget_bytes=cache_budget_bytes,
                          disk_reserve_bytes=disk_reserve_bytes)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Stage official legal checkpoints outside the public repository")
    p.add_argument("--model", choices=tuple(COMPONENTS), required=True)
    p.add_argument("--comfy-root", type=Path, required=True)
    p.add_argument("--execute-download", action="store_true")
    p.add_argument("--accept-model-license", action="store_true")
    args = p.parse_args(argv)
    try:
        result = install(args.model, args.comfy_root,
                         accept_license=args.accept_model_license, execute=args.execute_download)
    except (OSError, ValueError, RuntimeError, PermissionError) as exc:
        result = {"status": "BLOCKED", "reason": str(exc),
                  "download_performed": False, "gpu_inference": False, "published": False}
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 2 if result["status"] == "BLOCKED" else 0


if __name__ == "__main__":
    raise SystemExit(main())
