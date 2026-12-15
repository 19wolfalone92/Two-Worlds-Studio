# RELEASE FIRST V1.0 — local product integration candidate

**Not a released V1.0 and not an inference result.** This candidate extends
`4773cc82044ba413cdc3915b900d12ade41be407`; its existing Execution Guard Wan
intent pins that exact earlier source and must be reviewed/re-pinned for any
new dispatch. `require_authoritative_execution` still unconditionally denies
legacy inference. No provider or lease implementation is replaced by local
metadata, flags, a user-supplied receipt or a fabricated result.

## Installed local interface

Install the supplied wheel offline after installing the separately preserved
CPython 3.12.16 and exact CPU wheelhouse lock. FFmpeg and ffprobe must already
be installed. The CPU wheelhouse is not a GPU runtime. Keep model assets,
reference images, authored projects and rendered media in private directories
outside source checkout, mode 0700. Commands (replace paths and the saved hash):

```
two-worlds doctor
two-worlds voice-plan --speaker Mira --language en --text 'A quiet room.'
python -m studio.release_project save --episode /private/episode.json --registry /private/identities.json --assets /private/assets --output /private/project/rev1.json
python -m studio.release_project reopen --project /private/project/rev1.json --assets /private/assets --sha256 SAVED_SHA256
python -m studio.release_project first-video --request-id release-first-wan01 --account primary --reference /private/v8_fox_reference.png
python -m studio.release_project soundtrack --source /private/rain-original-stem.wav --sha256 STEM_SHA256 --output /private/rain-draft.wav
```

The save/reopen command requires the complete existing V8.34 authored neural
shot contract and physical approved reference files; it re-compiles all scenes
and refuses stale/missing assets or an overwritten revision. It uses existing
Visual Director, SceneLedger, Camera Plan, motion, identity, graph and factory
DAG. No Work editorial approval is inferred. The first-video command is a
separate exact historical single-image plan: no substitute image or invented
multi-view identity set. If `--reference` is omitted it emits a draft with
`physically_verified=false`; no transfer or dispatch. A valid original still
needs provider safety qualification, an actual lease, source re-pinning and
artistic review. The only approved historical input is 576x1024 portrait;
therefore `portrait-in-fhd` explicitly pads the original composition to a
1920x1080 canvas (image 576x1024, x=672, y=28). This is not a full-width
landscape shot. The legacy native 1280x704 landscape export is unchanged.
Full-screen landscape requires separately reviewed composition/reference.

For actual *returned, independently accepted* native video only, the local
export takes a pinned 241-frame BT.709 input and a pinned 10-second PCM WAV,
uses source frames 0..239, and verifies output 240 frames/24 FPS/10 s. No
interpolation or duplicated frames. Do not accept source footage solely
because this technical exporter returns success. The draft rain audio is
procedurally original and requires listening review. No speech in source
prompt; no voice generation or artistic audio approval is claimed.

```
python -m studio.landscape_master --profile portrait-in-fhd --source /private/native.mp4 --source-sha256 NATIVE_SHA256 --audio /private/rain-draft.wav --audio-sha256 AUDIO_SHA256 --output /private/master.mp4 --require-unique-adjacent-frames
```

## Models and runtime

Use existing `model_acquisition.accept_volumes` (or `accept_composite`) with
the verified source manifest. Original source segments are not expendable
working copies. Staging must occur only in suitable private admitted storage;
no multi-gigabyte assemblies in this local environment. The original source
parts for Wan TI2V, UMT5 and VAE were streamed and compared to every retained
range digest and whole publisher pin. This is bytes/custody only, not loaded
model/VRAM qualification. Source parts and the small recovered gaps are
mapped in the delivery manifest. FLUX VAE is a complete verified file;
Transformer and both text-encoder shards remain absent. The intended staging
sequence is FLUX image stage (when complete) then Wan conditioning/text/denoise/
VAE, retaining private verified returns between stages. Existing approved I2V
reference can skip FLUX generation; no T2V production qualification. Do not
assume layer offload works without measurement. CPU-only dependency archive,
ComfyUI original source and FLUX import delta are separately preserved;
full GPU runtime and full FLUX/Comfy runtime closure are not certified.

## Acceptance boundaries

Actual FFmpeg fixtures, local project contracts, saved CPU runtime and voice
routing were tested. The tests do not establish native neural inference,
identity fidelity, visible camera motion, provider capacity or real speech.
The original exact fox reference is not present in the current local/Library/
Drive search; original private Kaggle locator remains in prior receipt.
No protected source or remote main changes, no paid resources, no publication.
