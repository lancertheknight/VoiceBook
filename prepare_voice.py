"""
Phase 1: Voice Sample Preparation

This module wraps ffmpeg to extract and clean voice clips from a movie file.

WHY this exists as its own file:
  Real codebases separate concerns into modules. If you ever swap ffmpeg for
  a different tool, you only change this file — not synthesize.py or main.py.
  That's the Single Responsibility Principle, which interviewers ask about.

INTERVIEW CONNECTION:
  subprocess.run() is how Python talks to the OS. You'll use it in backend
  jobs to call CLI tools, run shell scripts, or trigger system commands.
  Understanding it also helps you reason about shell injection vulnerabilities
  — a common security interview topic.
"""

import subprocess
import sys
from pathlib import Path


def _run(cmd: list[str]) -> None:
    """Run a shell command, print it first so you can see what's happening."""
    print("Running:", " ".join(cmd))
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print("ERROR:", result.stderr)
        sys.exit(1)


def extract_clip(input_path: str, start: str, end: str, out_path: str) -> None:
    """
    Extract a time range from a video/audio file.

    Args:
        input_path: path to the source movie file (e.g. divergent.mp4)
        start:      start timestamp in HH:MM:SS format
        end:        end timestamp in HH:MM:SS format
        out_path:   where to save the extracted WAV clip

    WHY -q:a 0: tells ffmpeg to use the best audio quality (no compression loss).
    WHY -map a: tells ffmpeg to keep only the audio track, drop video.
    """
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    _run([
        "ffmpeg", "-y",
        "-i", input_path,
        "-ss", start,
        "-to", end,
        "-q:a", "0",
        "-map", "a",
        out_path,
    ])


def merge_clips(clip_paths: list[str], out_path: str) -> None:
    """
    Concatenate multiple WAV clips into one file.

    WHY filter_complex concat: ffmpeg's built-in way to stitch audio streams.
    The [0:a][1:a]... notation names each input stream; concat joins them.
    """
    if len(clip_paths) == 1:
        # Nothing to merge — just copy
        _run(["ffmpeg", "-y", "-i", clip_paths[0], out_path])
        return

    inputs = []
    for p in clip_paths:
        inputs += ["-i", p]

    stream_labels = "".join(f"[{i}:a]" for i in range(len(clip_paths)))
    filter_str = f"{stream_labels}concat=n={len(clip_paths)}:v=0:a=1"

    _run(["ffmpeg", "-y"] + inputs + ["-filter_complex", filter_str, out_path])


def clean_audio(in_path: str, out_path: str) -> None:
    """
    Apply audio filters to improve voice clone quality:
      - highpass=f=80  : removes low rumble / bass noise below 80 Hz
      - lowpass=f=8000 : removes high-frequency hiss above 8 kHz
      - dynaudnorm      : normalizes volume so no single clip is much louder

    WHY this matters for ML: XTTS v2 uses the reference audio to learn timbre
    and speaking style. Noise in the reference = noise in the clone.
    """
    _run([
        "ffmpeg", "-y",
        "-i", in_path,
        "-af", "highpass=f=80,lowpass=f=8000,dynaudnorm",
        out_path,
    ])


def prepare_voice_sample(
    input_path: str,
    clips: list[tuple[str, str]],
    output_path: str = "samples/voice_sample.wav",
) -> None:
    """
    Full pipeline: extract multiple clips → merge → clean → save.

    Args:
        input_path:  source movie file
        clips:       list of (start, end) timestamp pairs, e.g. [("00:12:34", "00:12:55")]
        output_path: final cleaned voice sample destination
    """
    temp_clips = []
    for i, (start, end) in enumerate(clips):
        clip_path = f"temp/voice_clip_{i}.wav"
        extract_clip(input_path, start, end, clip_path)
        temp_clips.append(clip_path)

    merged_path = "temp/voice_merged.wav"
    merge_clips(temp_clips, merged_path)
    clean_audio(merged_path, output_path)
    print(f"\nVoice sample saved to: {output_path}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Extract and prepare a voice sample from a movie file.")
    parser.add_argument("--input", required=True, help="Path to source movie file (e.g. divergent.mp4)")
    parser.add_argument(
        "--clips",
        required=True,
        help='Comma-separated list of start-end pairs: "00:12:34-00:12:55,00:18:10-00:18:40"',
    )
    parser.add_argument("--output", default="samples/voice_sample.wav", help="Output WAV path")
    args = parser.parse_args()

    clip_pairs = []
    for segment in args.clips.split(","):
        start, end = segment.strip().split("-")
        clip_pairs.append((start.strip(), end.strip()))

    prepare_voice_sample(args.input, clip_pairs, args.output)
