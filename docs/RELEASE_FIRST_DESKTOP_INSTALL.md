# Release First — desktop / offline installation candidate

The graphical interface is a local editor of the existing authored scene and
identity JSON contracts, not an automatic screenplay writer or a new provider.
It preserves the existing immutable revision/save/reopen, first-image pin,
voice-route, soundtrack and media-export backends. It cannot grant a lease,
submit models, or assert artistic quality. Generation remains HOLD until the
server-authoritative provider route is integrated and independently qualified.

## Install on Linux x86_64

Requirements: a local Python 3.12+ bootstrap, a private destination parent
(mode 0700), at least 3 GiB free disk for the CPU package, FFmpeg/ffprobe and
an available Tk graphical session. Keep all five original runtime parts in
one directory. They are the unchanged parts from the preceding candidate.
Unpack this release ZIP into a private directory. Verify `SHA256SUMS` and the
published full ZIP SHA-256 before running its installer. Use the install
manifest SHA-256 shown in the accompanying release receipt:

```
python3 tools/install_release_first.py --bundle /private/release \
  --parts /private/runtime-parts --destination /private/installed-studio \
  --manifest-sha256 MANIFEST_SHA256
/private/installed-studio/python/bin/python3.12 -m studio.release_gui
```

The installer checks each of the five parts, the whole companion SHA-256,
exact four originals, wheel digest and hash-locked offline dependencies. It
installs to a new directory and never overwrites an existing installation.
It preserves the ComfyUI source and FLUX dependency delta without pretending
they are a qualified GPU closure. `INSTALL_RECEIPT.json` is written only
after the local checks. Existing installation or partial external state is
not a compute permit. The original model segments remain private and must be
assembled by `model_acquisition.accept_volumes` on a suitable host under the
actual admission policy; missing FLUX files are not included.

## Desktop workflow

1. Open **Проект и сцены**, select an existing authored episode JSON, identity
   registry JSON, and a private assets folder. Load and edit the existing
   contracts in the text editors; validate to see the scene/clock summary.
   Save to a new revision JSON. Reopen using the expected SHA-256; the editor
   checks all reference bytes again. Incomplete contracts fail explicitly.
2. In **Первый фильм / модели**, select the recovered exact fox PNG; its
   preview is shown only after the original size, hash and full decode pass.
   The plan preserves 241 samples at 24 FPS and the exact native prompt,
   seed and step count. The compute status is **NOT ISSUED**; the guard
   button intentionally refuses protected computation.
3. **Голос и звук**: plan an existing registered voice; no synthesis claim.
   Process a separately pinned ten-second PCM WAV through the audio master.
4. **Монтаж / экспорт**: choose a separately accepted native video and
   soundtrack with their SHA-256 pins, choose the explicit composition,
   then preview or export a new output. The technical master uses frames
   0..239 at 24 FPS, preserves portrait pixels in a 1920x1080 canvas, and
   checks full decoding. Its receipt does not establish neural provenance.
   The same tab also accepts a pinned hybrid montage manifest. It uses the
   existing Hybrid Master to return a multi-scene technical preview with SRT
   and a source-pinned receipt. A silent or out-of-range audio mix fails the
   existing QA gate; provide real accepted sound stems.

This is not yet a full visual scene builder, automatic identity generator,
GPU editor or multi-scene neural film. Editing the existing JSON contracts
remains an engineering workflow. No Windows, GPU or real neural output
acceptance is claimed by this installation.
