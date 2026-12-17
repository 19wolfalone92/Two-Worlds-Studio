"""Local 241->240-frame Wan landscape export. No inference or publication.

A supplied digest pins each existing input; this is a media contract, not an
inference receipt. Square-pixel BT.709 video and a locked 10-second WAV are
required when soundtrack is requested. An explicitly silent scene can omit
the audio stream. No interpolation, time stretch, automatic crop or invented audio.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import wave
from fractions import Fraction
from pathlib import Path

from studio.delivery_qc import inspect_av
from studio.media_output import staged_media
from studio.production_queue import private_path
from studio.release_gate import sha256

SOURCE_SIZE = (1280, 704)
PORTRAIT_SOURCE_SIZE = (576, 1024)
# Explicit alternative: preserve every pixel of the approved portrait frame.
# No crop, stretch, inpaint or claimed landscape generation.
EXPORT_PROFILES = {
    "landscape720": (SOURCE_SIZE, "scale=1920:1056:flags=lanczos,pad=1920:1080:0:12:color=black",
                     "uniform 1.5x Lanczos; 12 pixels black top and bottom; no crop"),
    "portrait-in-fhd": (PORTRAIT_SOURCE_SIZE, "pad=1920:1080:672:28:color=black",
                        "unaltered 576x1024 centered in 1920x1080; black matte; no crop or stretch"),
}
OUTPUT_SIZE = (1920, 1080)
FPS = 24
SOURCE_FRAMES = 241
OUTPUT_FRAMES = 240


def _run(args, timeout=180):
    p = subprocess.run(args, capture_output=True, text=True, timeout=timeout)
    if p.returncode or p.stderr:
        raise ValueError(f"Media check failed: {Path(args[0]).name} ({p.returncode})")
    return p.stdout


def _probe(path):
    return json.loads(_run(["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)]))


def _video_clock(path, info, *, size, frames, transfer="bt709"):
    streams = info.get("streams", [])
    video, = [s for s in streams if s.get("codec_type") == "video"]
    if (video.get("width"), video.get("height")) != size or Fraction(video.get("avg_frame_rate", "0")) != FPS:
        raise ValueError("Wrong native geometry or FPS")
    if video.get("sample_aspect_ratio") != "1:1" or any(float(s.get("rotation", 0)) % 360 for s in video.get("side_data_list", [])):
        raise ValueError("Square-pixel unrotated source required")
    if any(video.get(k) != "bt709" for k in ("color_space", "color_primaries")) or video.get("color_transfer") != transfer or video.get("color_range") != "tv":
        raise ValueError("Declared limited-range BT.709 matrix/primaries and expected transfer required; do not guess color metadata")
    if video.get("pix_fmt") != "yuv420p":
        raise ValueError("Expected yuv420p video profile")
    rows = json.loads(_run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_frames", "-show_entries", "frame=best_effort_timestamp_time", "-of", "json", str(path)]))["frames"]
    times = [float(r["best_effort_timestamp_time"]) for r in rows]
    if len(times) != frames or any(not math.isfinite(t) or abs(t-i/FPS) > .001 for i,t in enumerate(times)):
        raise ValueError("Decoded frame clock mismatch")
    if video.get("nb_frames") is not None and int(video["nb_frames"]) != frames:
        raise ValueError("Declared versus decoded frame count mismatch")
    if abs(float(video.get("duration", "nan"))-frames/FPS) > .001 or not math.isfinite(float(video.get("duration", "nan"))):
        raise ValueError("Declared duration mismatch")
    return {"width":size[0], "height":size[1], "fps":FPS, "frames":frames,
            "duration_s":frames/FPS, "pixel_format":video["pix_fmt"], "color_space":"bt709", "color_range":"tv"}


def _pin(path, digest):
    if not re.fullmatch(r"[a-f0-9]{64}", digest) or path.is_symlink() or not path.is_file() or sha256(path) != digest:
        raise ValueError("Input artifact digest or custody mismatch")


def export(source: Path, audio: Path | None, output: Path, *, source_sha256: str, audio_sha256: str | None = None,
           require_unique_adjacent_frames: bool = False, no_audio: bool = False, profile: str = "landscape720", source_transfer: str = "bt709") -> dict:
    if type(profile) is not str or profile not in EXPORT_PROFILES:
        raise ValueError("Invalid export profile")
    if source_transfer not in ("bt709", "iec61966-2-1"):
        raise ValueError("Unsupported source transfer")
    native_size, geometry_filter, geometry_note = EXPORT_PROFILES[profile]
    color_filter = ("zscale=transferin=iec61966-2-1:transfer=709:primariesin=709:primaries=709:matrixin=709:matrix=709:rangein=limited:range=limited,format=yuv420p,"
                    if source_transfer == "iec61966-2-1" else "")
    if type(require_unique_adjacent_frames) is not bool:
        raise ValueError("Invalid duplicate frame policy")
    from studio.quality_hub import decoded_frame_audit
    if type(no_audio) is not bool:
        raise ValueError("Invalid audio policy")
    if no_audio:
        if audio is not None or audio_sha256 is not None:
            raise ValueError("Explicit no-audio mode cannot accept a soundtrack or digest")
    elif audio is None or audio_sha256 is None:
        raise ValueError("Locked soundtrack required unless explicit no-audio mode is selected")
    source, output = map(Path, (source, output))
    audio = Path(audio) if audio is not None else None
    output = private_path(output)
    if output.suffix.lower() != '.mp4' or source.suffix.lower() != '.mp4' or (audio is not None and audio.suffix.lower() != '.wav'):
        raise ValueError("Require MP4 source/output and PCM WAV soundtrack")
    _pin(source, source_sha256)
    if audio is not None: _pin(audio, audio_sha256)
    source_info = _probe(source)
    if len(source_info.get("streams", [])) != 1:
        raise ValueError("Source must be video-only; separate locked soundtrack required")
    native = _video_clock(source, source_info, size=native_size, frames=SOURCE_FRAMES, transfer=source_transfer)
    source_frames = decoded_frame_audit(source, expected_sha256=source_sha256,
        width=native_size[0], height=native_size[1], frames=SOURCE_FRAMES,
        reject_adjacent_duplicates=require_unique_adjacent_frames)
    if audio is not None:
        with wave.open(str(audio), 'rb') as wav:
            if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth(), wav.getnframes(), wav.getcomptype()) != (48000, 2, 2, 480000, 'NONE'):
                raise ValueError("Require 10 seconds of 48kHz stereo 16-bit PCM, no automatic padding")
            if len(wav.readframes(480000)) != 480000 * 4:
                raise ValueError("Truncated WAV")
    audio_inputs = ["-i", str(audio)] if audio is not None else []
    audio_map = ["-map", "1:a:0"] if audio is not None else []
    audio_options = ["-af", "asetpts=PTS-STARTPTS", "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2"] if audio is not None else ["-an"]
    with staged_media(output, receipt=True) as staged:
        progress = _run(["ffmpeg", "-hide_banner", "-nostdin", "-v", "error", "-xerror", "-n", "-nostats", "-progress", "pipe:1",
              "-threads", "2", "-i", str(source), *audio_inputs, "-map", "0:v:0", *audio_map,
              "-filter_threads", "1", "-vf", f"trim=end_frame=240,setpts=PTS-STARTPTS,{color_filter}{geometry_filter},setsar=1,setparams=range=limited:color_primaries=bt709:color_trc=bt709:colorspace=bt709",
              "-r", "24", "-fps_mode", "cfr", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-threads", "3",
              "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
              *audio_options, "-x264-params", "colorprim=bt709:transfer=bt709:colormatrix=bt709:fullrange=off", "-movflags", "+faststart+write_colr", str(staged)], timeout=240)
        counts = dict(line.split("=", 1) for line in progress.splitlines() if "=" in line)
        if counts.get("progress") != "end" or counts.get("dup_frames") != "0" or counts.get("drop_frames") != "0" or counts.get("frame", "").strip() != "240":
            raise ValueError("Encoder changed the requested frame sequence")
        info = _probe(staged)
        delivered = _video_clock(staged, info, size=OUTPUT_SIZE, frames=OUTPUT_FRAMES)
        streams = info['streams']
        if len(streams) != (1 if no_audio else 2) or next(s for s in streams if s['codec_type']=='video').get('codec_name') != 'h264' or (not no_audio and next((s for s in streams if s['codec_type']=='audio'), {}).get('codec_name') != 'aac'):
            raise ValueError('Wrong delivery stream/codec contract')
        # Full decode including audio: a nominal header is not sufficient.
        _run(["ffmpeg", "-hide_banner", "-nostdin", "-v", "error", "-xerror", "-threads", "2", "-i", str(staged), "-map", "0:v:0", *([] if no_audio else ["-map", "0:a:0"]), "-f", "null", "-"], timeout=240)
        av = {"audio_present": False, "audio_policy": "EXPLICIT_NO_AUDIO", "decoded_frames": OUTPUT_FRAMES, "constant_frame_rate_verified": True} if no_audio else inspect_av(staged, info, FPS)
        _pin(source, source_sha256)
        if audio is not None: _pin(audio, audio_sha256)
        output_digest = sha256(staged)
        delivered_frames = decoded_frame_audit(staged, expected_sha256=output_digest,
            width=OUTPUT_SIZE[0], height=OUTPUT_SIZE[1], frames=OUTPUT_FRAMES,
            reject_adjacent_duplicates=require_unique_adjacent_frames)
        receipt = {"status":"LOCAL_LANDSCAPE_MASTER_TECHNICAL_PASS_REVIEW_REQUIRED", "source_sha256":source_sha256,
                   "audio_sha256":audio_sha256, "output_sha256":output_digest, "native_input_geometry":native,
                   "output_geometry":delivered, "frame_mapping":"input indices 0..239; omit index 240; no interpolation",
                   "geometry":geometry_note, "export_profile":profile,
                   "source_transfer":source_transfer, "output_transfer":"bt709",
                   "color_conversion":"zscale_srgb_to_bt709" if color_filter else "none",
                   "encoder_duplicate_frames":int(counts["dup_frames"]), "encoder_dropped_frames":int(counts["drop_frames"]),
                   "decoded_frame_audit":{"source":source_frames,"output":delivered_frames},
                   "strict_adjacent_duplicate_policy":require_unique_adjacent_frames,
                   "av":av, "inference_performed":False, "source_neural_provenance":"NOT_ESTABLISHED_BY_EXPORT",
                   "human_review_required":True, "published":False}
        staged.with_suffix('.receipt.json').write_text(json.dumps(receipt, indent=2)+'\n')
    return receipt


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', required=True, type=Path)
    audio_group = p.add_mutually_exclusive_group(required=True)
    audio_group.add_argument('--audio', type=Path); audio_group.add_argument('--no-audio', action='store_true')
    p.add_argument('--output', required=True, type=Path); p.add_argument('--source-sha256', required=True); p.add_argument('--audio-sha256')
    p.add_argument('--require-unique-adjacent-frames', action='store_true')
    p.add_argument("--profile", choices=tuple(EXPORT_PROFILES), default="landscape720")
    p.add_argument("--source-transfer", choices=("bt709", "iec61966-2-1"), default="bt709")
    a=p.parse_args(argv)
    print(json.dumps(export(a.source,a.audio,a.output,source_sha256=a.source_sha256,audio_sha256=a.audio_sha256,require_unique_adjacent_frames=a.require_unique_adjacent_frames,no_audio=a.no_audio,profile=a.profile,source_transfer=a.source_transfer),indent=2))
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
