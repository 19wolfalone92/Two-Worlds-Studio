# V8.34 cinematic planning and local reservation integration

**Research candidate only. No model execution, GPU dispatch, provider permit,
production approval, visual identity or cinematic qualification.**

V8.33 transport, model inventory, admission, frozen Wan C1/C2 contracts and
Full HD master remain unchanged. V8.34 adds a connected authored-shot control
plane; it is not a competing neural engine.

## Existing integration boundaries

- `identity_qc.identity_contract`: extends the existing registry and original
  reference verifier. Requires physically present, SHA-pinned, approved
  front/profile/three-quarter/full-body reference set and authored appearance
  fields. An anchor is not an embedding or face match. Approval metadata is
  not authenticated. Actual reference files must remain private.
- `motion_plan.validate_motion`: author-supplied 24 FPS joint positions,
  rooted tree, bone length tolerance, sampled speed/acceleration, ground
  penetration and declared ground-contact drift. No skeletal inference,
  joint-angle/IK solver, general collision detection, or natural-motion claim.
- `camera_plan.audit_plan`: sampled finite-difference speed/acceleration/jerk,
  swept straight-segment intersection with declared expanded AABBs and point
  frustum/line-of-sight diagnostics. No continuous curved-path guarantee or
  actual image occlusion, lens/DOF rendering or 180-degree rule certification.
- `conditioning.compile_shot`: checks the external expected scene digest,
  existing continuity ledger, exact cast/identity reference, world root
  entry/exit, motion/camera clock and point agreement, shot composition,
  private reference geometry, and RGB staging budget. Uses existing
  `comfy_neural.wan22_workflow`; does not add unsupported graph inputs.
- `visual_director.planned_shots(..., identity_registry=..., reference_assets=...)`:
  optional per-scene `production_continuity` + `neural_camera_plan` +
  `neural_shot_contract`. Audits the complete scene chain and same body/age
  anchor. It does not write or approve story content. The new metadata is not
  covered by the historical Work script fingerprint; a production approval
  must bind the full compiler/production-plan hash separately.
- `comfy_neural.generate(..., compiled_shot=...)`: verifies exact local graph
  and reference binding using existing graph builder. `execute=True` still
  calls the original authoritative denial before inspecting input or provider.
  Local digest is integrity, not origin/authentication; no execution path
  qualified. Other historical call sites are unchanged.
- `v822_resource_governor.PlanningReservations`: local SQLite logical caps,
  serialized compare-and-set, stable duplicate identity, measured RAM/disk/CPU
  preflight, no VRAM reservation without witness, UNKNOWN held indefinitely.
  `reserve_compiled_shot` binds a plan to a local reservation. Logical release
  for an unstarted plan only. No OS enforcement or distributed fencing, no
  authenticated machine receipt, no actual worker-use measurement. All
  processes must share the same private ledger; other writers/quotas not
  controlled. Never use as a machine permit.
- `autonomous_factory.plan_neural_factory`: immutable per-shot dependency plan
  with stable IDs for unaffected shots; edit depends on all shot quality nodes.
  Does not enqueue, accept artifacts, or run the old offline renderer. The
  older production queue and its retry rules are untouched and must not be
  used to infer resolution of UNKNOWN native jobs.
- `quality_hub.paired_rgb_metrics`: pixel-aligned RGB pair only, normalized MAE,
  MSE, PSNR (null + infinite marker for exact match), channel-averaged valid
  11x11 Gaussian population SSIM; not a perceptual/identity metric.
- `quality_hub.plan_targeted_retake`: bounded single-shot seed/prompt proposal
  only; pins source artifact/defect/contract and immutable geometry, identity,
  motion, camera, scene and budget; rejects unknown terminal history. No
  independent authentication of caller's terminal metadata and no dispatch.

## Pinned Wan capability

ComfyUI original source snapshot is the preserved upstream revision
`66c6fd4c0416e0db7b2d86df626ee7fb5b6b0d68`. In
`comfy_extras/nodes_wan.py`, `Wan22ImageToVideoLatent.define_schema` exposes
VAE, width, height, length, batch size, optional start image; the original
Studio graph connects one LoadImage to this node, text encoders and sampler.
Thus this compiler supports the existing I2V graph only. Camera kind and
appearance/shot descriptions are soft prompt guidance. Dense camera, skeleton,
IP-Adapter, LoRA, embeddings, multi-view and other structured bindings are
rejected, not silently approximated. T2V and full FLUX adaptation remain
unqualified. Do not equate 241 samples with generated or delivered frames.

## Verification

`python -m unittest discover -s tests -p test_v834_cinematic_contracts.py -v`
uses synthetic colored PNGs and authored motion; no private image, network or
neural model. The saved diagnostic two-shot plan covers portrait 576x1024 and
landscape 1280x704, 241 samples at 24 FPS. No generated frames. Original V8.28
master still handles the 241-to-240 delivery when appropriate real sources
exist. Full historical regression and independent bundle readback recorded
in Evidence. Frozen contract, original source and model pins preserved.
