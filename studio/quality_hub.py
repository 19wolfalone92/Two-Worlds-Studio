"""Single read-only release QC summary across existing technical validators.

Never claims visual/acting/rights approval from offline tests. Does not write
source episodes or publish; optional ASR input requires a real transcript.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path


def assess_cinematic(video: Path, srt: Path, plan: dict) -> dict:
    """Inspect the rendered film, including its decoded frame count and AAC."""
    from studio.release_gate import inspect_subtitles
    from studio.delivery_qc import dialogue_clock
    from studio.shorts_factory import qa

    shots = plan["shots"]
    entries = [{"seconds": shot["duration"], "camera": shot["camera"],
                "camera_strength": shot["strength"],
                "motion_video": shot["kind"] != "image"} for shot in shots]
    try:
        report = qa(video, plan["width"], plan["height"], plan["fps"], entries=entries)
        if report["av_delivery"]["decoded_frames"] != plan["frames"]:
            raise RuntimeError("Decoded frame count differs from the approved timeline")
        if srt.stat().st_size:
            report["subtitles"] = inspect_subtitles(
                srt, report["duration_s"], require_russian=plan["language"] == "ru",
            )
        elif any(shot["voice"] for shot in shots):
            raise ValueError("Spoken shots need subtitles")
        timing = dialogue_clock(video, shots, plan["fps"])
        if timing:
            report["dialogue_clock"] = timing
        for row in timing:
            if row["status"] == "BLOCKED":
                raise ValueError(f"Shot {row['shot']}: encoded dialogue is {row['offset_ms']:+.1f} ms off")
        if plan.get("visual_profile"):
            from studio.video_qc import inspect_cinematic_picture

            report["picture_diagnostics"] = inspect_cinematic_picture(video, shots, plan["fps"])
    except (RuntimeError, ValueError, OSError) as exc:
        return {"technical_status": "BLOCKED", "status": "BLOCKED", "reason": str(exc),
                "published": False}
    review = ["acting", "identity", "speech", "lip_sync", "story_clues"]
    if any(row["status"] == "REVIEW REQUIRED" for row in timing):
        review.append("dialogue_waveform")
    if report.get("picture_diagnostics", {}).get("status") == "REVIEW REQUIRED":
        review.append("picture_levels")
    if report.get("unexplained_holds_require_review"):
        review.append("unexplained_holds")
    return {"technical_status": "PASS", "status": "REVIEW REQUIRED", "delivery": report,
            "review_required": review,
            "published": False}


def assess(video: Path, srt: Path, cover: Path, *,
           episode: Path | None = None, assets: Path | None = None,
           original_transcript: Path | None = None,
           recognized_transcript: Path | None = None,
           full_decode: bool = False, master: bool = False,
           measure_loudness: bool = False,
           language: str = "ru") -> dict:
    """Run fail-closed checks; report safe categories without leaking private media."""
    if language not in {"ru", "en"}:
        raise ValueError("Only ru/en language settings are supported")
    if (original_transcript is None) != (recognized_transcript is None):
        raise ValueError("Voice comparison requires BOTH real source and recognized transcripts")
    if master and episode is None:
        raise ValueError("Master check requires the source episode for identity review")
    checks: dict[str, dict] = {}
    blocked = False
    human_review = True  # no software-only release approval

    def run_check(name, fn, *, status="technical_pass"):
        nonlocal blocked
        try:
            checks[name] = {"status": status, "details": fn()}
        except (ValueError, RuntimeError, OSError, subprocess.SubprocessError) as exc:
            blocked = True
            # Never publish untrusted private file paths, content or remote errors.
            checks[name] = {"status": "blocked", "error_type": type(exc).__name__}

    from studio.release_gate import check_video
    run_check("video_subtitles_cover", lambda: check_video(
        Path(video), Path(srt), Path(cover),
        require_russian=language == "ru", full_decode=full_decode,
    ))

    if measure_loudness:
        from studio.delivery_qc import loudness
        run_check("delivery_audio_loudness", lambda: loudness(Path(video)),
                  status="measured_review_required")

    if episode is not None:
        from studio.identity_qc import verify_episode_characters
        def verify_identities():
            path = Path(episode)
            source = json.loads(path.read_text(encoding="utf-8"))
            return verify_episode_characters(
                source, Path(assets) if assets else path.parent / "assets",
                strict=master,
            )
        run_check("physical_character_identity", verify_identities)

    if original_transcript is not None:
        from studio.voice_audit import audit_transcript
        def verify_words():
            nonlocal human_review
            report = audit_transcript(
                Path(original_transcript).read_text(encoding="utf-8"),
                Path(recognized_transcript).read_text(encoding="utf-8"),
            )
            if report["requires_review"]:
                human_review = True
            # Never print source sentences, observed sentences or individual edits.
            return {"word_error_rate": report["word_error_rate"],
                    "critical_differences": len(report["critical_differences"]),
                    "human_listening_performed": False}
        run_check("independent_transcript_comparison", verify_words)

    return {
        "schema": 1,
        "status": "blocked" if blocked else "technical_pass_human_review_required",
        "checks": checks,
        "human_review_required": human_review,
        "rights_approved": False,
        "visual_continuity_approved": False,
        "voice_acting_approved": False,
        "publication_authorized": False,
        "published": False,
    }


def paired_rgb_metrics(original: Path, reconstructed: Path) -> dict:
    """Pixel-aligned RGB pair only. No resizing or perceptual/identity claims.
    Population SSIM with normalized 11x11 Gaussian window, sigma=1.5,
    valid interior pixels and channel-wise mean. PSNR is null for exact match.
    """
    import hashlib,math,io
    import numpy as np
    import cv2
    from PIL import Image
    def load(path):
        path=Path(path)
        if path.is_symlink() or not path.is_file() or path.stat().st_size>64*1024**2:raise ValueError('PAIR_FILE')
        with path.open('rb') as f:raw=f.read(64*1024**2+1)
        if len(raw)>64*1024**2:raise ValueError('PAIR_FILE')
        with Image.open(io.BytesIO(raw)) as im:
            if im.mode!='RGB' or min(im.size)<11 or im.width*im.height>2048**2 or getattr(im,'n_frames',1)!=1:raise ValueError('PAIR_RGB_GEOMETRY')
            a=np.asarray(im,dtype=np.float64)/255.
        return a,hashlib.sha256(raw).hexdigest()
    a,ha=load(original);b,hb=load(reconstructed)
    if a.shape!=b.shape:raise ValueError('PAIR_ALIGNMENT_REQUIRED')
    d=a-b;mse=float(np.mean(d*d));mae=float(np.mean(np.abs(d)))
    blur=lambda x:cv2.GaussianBlur(x,(11,11),1.5)
    mu1,mu2=blur(a),blur(b);v1=np.maximum(0,blur(a*a)-mu1*mu1);v2=np.maximum(0,blur(b*b)-mu2*mu2);cov=blur(a*b)-mu1*mu2
    c1,c2=.01**2,.03**2
    s=((2*mu1*mu2+c1)*(2*cov+c2))/((mu1**2+mu2**2+c1)*(v1+v2+c2))
    ssim=float(np.mean(s[5:-5,5:-5,:]))
    if not math.isfinite(ssim) or not -1.000001<=ssim<=1.000001:raise ValueError('PAIR_NUMERIC')
    return {'scope':'PIXEL_ALIGNED_RGB_PAIR_ONLY','original_sha256':ha,'reconstruction_sha256':hb,'shape':list(a.shape),'mae_0_1':mae,'mse_0_1':mse,
            'psnr_db':None if mse==0 else -10*math.log10(mse),'psnr_infinite':mse==0,'ssim':max(-1.,min(1.,ssim)),
            'visual_quality_approved':False,'identity_verified':False}


def plan_targeted_retake(previous, candidate, defect, history, *, max_attempts):
    """Plan-only retake for a single verified contract pair; never dispatches.
    Terminal state is a declared upstream record, not independently authenticated.
    UNKNOWN always blocks; a proposal cannot release a lease or grant permission.
    """
    from .scene_state import state_digest
    from .continuity_ledger import _hash
    from .conditioning import CAPABILITY_SCOPE, verify_graph_binding
    if type(max_attempts) is not int or not 1<=max_attempts<=3 or type(history) is not list:raise ValueError('RETAKE_BUDGET')
    def validate(c):
        if type(c) is not dict or c.get('scope')!=CAPABILITY_SCOPE or c.get('dispatch_allowed') is not False:raise ValueError('RETAKE_CONTRACT')
        g=c['geometry'];verify_graph_binding(c,reference_sha256=c['reference_sha256'],prompt=c['graph']['6']['inputs']['text'],seed=g['seed'],width=g['width'],height=g['height'],frames=g['frames'],steps=g['steps'],profile=g['profile'])
    validate(previous);validate(candidate)
    fields={'shot_id','artifact_sha256','evidence_sha256','source_contract_sha256','terminal_state','category','review_status'}
    if type(defect) is not dict or set(defect)!=fields:raise ValueError('RETAKE_DEFECT')
    for key in ('artifact_sha256','evidence_sha256','source_contract_sha256'):_hash(defect[key],key)
    if defect['terminal_state']!='COMPLETED_VERIFIED' or defect['review_status']!='REJECTED':raise ValueError('RETAKE_UNKNOWN_OR_UNREJECTED')
    if defect['shot_id']!=previous['shot_id'] or defect['source_contract_sha256']!=previous['contract_sha256']:raise ValueError('RETAKE_WRONG_SHOT')
    if defect['category'] not in {'technical','identity','motion','scene','composition','prompt_alignment'}:raise ValueError('RETAKE_CATEGORY')
    immutable={'shot_id','scene_sha256','model','comfy_revision','reference_sha256','identities','camera_sha256','camera_diagnostics','motion_diagnostics','resource_request','native_inputs','unsupported_native_inputs'}
    if any(previous[k]!=candidate[k] for k in immutable):raise ValueError('RETAKE_IMMUTABLE_BINDING')
    a,b=previous['geometry'],candidate['geometry']
    if any(a[k]!=b[k] for k in a if k!='seed'):raise ValueError('RETAKE_GEOMETRY')
    old_prompt,new_prompt=previous['graph']['6']['inputs']['text'],candidate['graph']['6']['inputs']['text']
    if old_prompt==new_prompt and a['seed']==b['seed']:raise ValueError('RETAKE_NO_CHANGE')
    # Only a single-shot bounded prompt/seed retake here, not arbitrary geometry,
    # identity, pose or unqualified native-control modification.
    seen=set()
    for i,r in enumerate(history,1):
        if type(r) is not dict or set(r)!={'shot_id','attempt','contract_sha256','terminal_state','evidence_sha256'} or r['shot_id']!=previous['shot_id'] or type(r['attempt']) is not int or r['attempt']!=i or r['terminal_state']!='COMPLETED_VERIFIED':raise ValueError('RETAKE_HISTORY_UNKNOWN')
        sha=_hash(r['contract_sha256'],'retake history');_hash(r['evidence_sha256'],'retake evidence')
        if sha in seen:raise ValueError('RETAKE_DUPLICATE')
        seen.add(sha)
    if len(history)>=max_attempts or candidate['contract_sha256'] in seen:raise ValueError('RETAKE_BUDGET_OR_DUPLICATE')
    payload={'shot_id':previous['shot_id'],'source_contract_sha256':previous['contract_sha256'],'candidate_contract_sha256':candidate['contract_sha256'],
        'defect_sha256':state_digest(defect),'attempt':len(history)+1,'max_attempts':max_attempts,'history_sha256':state_digest(history),
        'changes':{'seed_changed':a['seed']!=b['seed'],'prompt_changed':old_prompt!=new_prompt},'resource_request':candidate['resource_request'],
        'status':'RETAKE_PROPOSAL_ONLY','independent_terminal_verified':False,'quality_improvement_measured':False,'dispatch_allowed':False}
    return {**payload,'proposal_sha256':state_digest(payload)}
