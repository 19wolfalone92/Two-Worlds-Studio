# V95 local qualification candidate

Parent: V835 `6055aeae23a7fef0e04755b3ea996d23873be22d`, tree `e8c83f888dad1e24eae1a0531674952ef84ca8b1`.

This change is local and research-only. No model bytes, model inference, GPU, CI, queue, external writes, Frozen C1/C2 changes, or protected branch changes. It adds:

- `studio.v95_transport_index`: immutable receipt-only interval index, explicit evidence tiers and owner/parent validation for new Drive ranges. `ops.v95_receipt_audit` consumes the exact V92–V94 receiver receipts. It never interprets cursor, quota, or sender digest as whole-model physical proof. Dry run has no file writes; private single writer is an external prerequisite.
- `studio.v95_synthetic_stage`: 12 KiB fixed synthetic fixture only; fsync journal and recovery after process termination, recheck committed chunks, rollback uncommitted tail, no overwrite, atomic link after final SHA, fail closed on hole. Not a generic large model staging implementation, not power-loss or hostile multi-writer qualification.
- `studio.v95_temporal_diagnostics`: separate phase translation/local forward-backward flow, global luma change and compensated residual. Declared seams compared with nearby non-seam transitions; light annotations do not prove intent. Motion confidence filter is not a cinematic release threshold. No identity claim; no threshold tuning on historical clip.
- `ops.v95_temporal_experiment`: deterministic 32 procedural controls with labels withheld during initial measurement and then revealed; optional pinned historical clip at 144×256 analysis resolution. Raw per-frame/transition evidence is separate from master QA.
- `ops.v95_preflight`: read-only source blob/license and dependency archive inventory, actual host resource snapshot. No protected weight scan, environment install, or compute admission.

Run targeted and adjacent regressions with `PYTHONPATH=tests:. python -m unittest -v test_v95_qualification test_v823_weight_manifest test_v822_tensor_governor test_v821_segments test_v835_physical_audit`. Use synthetic controls only unless an existing private clip is explicitly authorized. Keep release blocked until an actual admitted candidate and independently defined visual bounds are available.
