# RELEASE FIRST — local integration candidate (not V1.0 release)

Base: restored TWS10/TWS14 Git commit `182476d4c3fd8b5b5d82855b3c4a7a53157f0539`, tree `4fc038fb1bfa4a30a2a1d29d8f58c503f0c1c1e6`. This is the preserved local reconstructed history, not proven Git ancestry of the live GitHub main or PR #79. No remote writes.

## Corrected existing export

The existing Landscape720 → Full HD master previously required a separate WAV for every scene. An explicitly soundtrack-free scene can now use `--no-audio`, without inventing a silent track or silently dropping requested audio. Omitting both modes is rejected. Audio mode retains pinned 10-second PCM WAV, AAC, loudness and A/V checks. Both modes retain the exact 241 native input → 240 delivered frame mapping, 24 FPS, BT.709, 1920×1080, full decode, digest checks and no-overwrite publication to a private path. Technical media acceptance does not prove neural source provenance.

## Installation and existing entry points

Use a private working directory; do not publish reference assets or use a directory under the source tree for media output. Restore the source using `git clone -b release-first-v1-local release-first-local.bundle studio-source`. Use a qualified Python >=3.11 environment with existing offline runtime dependencies, FFmpeg and ffprobe. The included wheel is the Studio Python package (version 0.4.0, unchanged); it is not the full runtime, vendor models or a V1.0 installer. Install the already prepared qualified dependencies separately, then `python -m pip install --no-index --no-deps /absolute/path/two_worlds_studio-0.4.0-py3-none-any.whl`. The wheel was built and installed with the existing local environment, without fetching dependencies. Use the restored source tree for the existing project templates and source-relative resources.

`python -m studio.cli doctor` is inventory only. `python -m studio.landscape_master --help` exposes the corrected export. For an existing correctly pinned 1280×704, 241-frame, 24 FPS video-only source, `python -m studio.landscape_master --source /private/native.mp4 --source-sha256 <actual-source-sha256> --no-audio --output /private/master.mp4`. For a scene requiring audio, replace `--no-audio` with `--audio /private/mix.wav --audio-sha256 <actual-wav-sha256>`. The export is not a generator. Existing project template: `projects/ELIZABETH_BONES_E01_V6_PRIVATE_TEMPLATE.json` (requires its approved resources; not a new qualified project).

## Acceptance limits

The production inference admission is still fail-closed in `studio/v823_admission.py`. Do not bypass it. Existing local restored source, previously verified VAE files/parts, archived dependencies and the complete durable TI2V/UMT5 receipt coverage are retained. The multi-gigabyte weights were not materialized in this new sandbox: the approved full inference environment is not available. Current process memory limit is 4 GiB; no CUDA. Current global runtime lacks Diffusers, Transformers and Accelerate. Portable runtime had previously been imported in a different environment, not reinstalled here. Restore only saved original components required for a qualified worker. The historical >=12 GiB effective RAM threshold is a preflight for the bounded diagnostic, NOT sufficient proof that full 241-frame inference will fit. Establish actual RAM/VRAM, disk, model/runtime compatibility, private return path, zero-cost quota and authorized production execution before generating. No remote/GPU jobs, no protected branch changes, no new neural frames, no first master.

The 10-second master tests use synthetic FFmpeg fixtures solely to test export; no fixture is a cinematic deliverable. The product-level acceptance matrix and actual test logs are in the private evidence package.
