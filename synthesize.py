"""
Phase 4: TTS Synthesis Pipeline

Ties everything together: takes chapter text, synthesizes it chunk by chunk
using XTTS v2, concatenates the audio, and exports one MP3 per chapter.

KEY ENGINEERING CONCEPTS IN THIS FILE:

1. Idempotency
   If synthesis crashes on chapter 5, rerunning should skip chapters 1–4.
   We achieve this by checking if the output file already exists before
   re-synthesizing. This is the same pattern used in database migrations
   and ETL pipelines: "if the output already exists, skip."

2. Temp files for intermediate state
   Each chunk is saved to temp/ before concatenation. This lets us debug
   individual chunks and avoids holding the entire chapter in memory.

3. Observable progress
   Every print statement is intentional. In production, you'd replace these
   with a logging framework, but the mindset is the same: make your pipeline
   debuggable by emitting state at each step.

INTERVIEW CONNECTION:
   Designing a pipeline that's crash-safe and resumable is a system design
   question. The answer always involves: checkpoints, idempotent operations,
   and observable state. This file demonstrates all three.
"""

import os
import shutil
from pathlib import Path
from pydub import AudioSegment
from ingest import chunk_text


def load_tts(gpu: bool = True):
    """
    Load the XTTS v2 model. This is slow (~30s) and downloads ~3.5 GB
    on first run, so we do it once at startup and pass the object around.

    WHY pass tts as a parameter instead of a global:
      Global mutable state makes code hard to test and reason about.
      Passing it explicitly is the "dependency injection" pattern —
      a common topic in interviews about clean code and testability.
    """
    from TTS.api import TTS
    print("Loading XTTS v2 model (first run downloads ~3.5 GB)...")
    return TTS("tts_models/multilingual/multi-dataset/xtts_v2", gpu=gpu)


def synthesize_chapter(
    chapter_text: str,
    chapter_num: int,
    tts,
    voice_sample: str,
    output_dir: str = "output",
    temp_dir: str = "temp",
    pause_ms: int = 400,
) -> str:
    """
    Synthesize one chapter and export it as an MP3.

    Returns the path to the output MP3.

    Args:
        chapter_text:  full text of the chapter
        chapter_num:   chapter index (used for file naming)
        tts:           loaded TTS model object
        voice_sample:  path to the reference voice WAV
        output_dir:    where to write the final MP3
        temp_dir:      where to write intermediate chunk WAVs
        pause_ms:      silence gap between chunks (natural reading pace)
    """
    out_path = os.path.join(output_dir, f"chapter_{chapter_num:02d}.mp3")

    # Idempotency check: skip if already done
    if os.path.exists(out_path):
        print(f"Chapter {chapter_num} already exists, skipping.")
        return out_path

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    Path(temp_dir).mkdir(parents=True, exist_ok=True)

    chunks = chunk_text(chapter_text)
    print(f"Chapter {chapter_num}: {len(chunks)} chunks to synthesize...")

    chunk_paths = []
    for i, chunk in enumerate(chunks):
        chunk_path = os.path.join(temp_dir, f"ch{chapter_num}_chunk{i:04d}.wav")

        # Skip chunk if it already exists (crash recovery within a chapter)
        if not os.path.exists(chunk_path):
            tts.tts_to_file(
                text=chunk,
                speaker_wav=voice_sample,
                language="en",
                file_path=chunk_path,
            )
            print(f"  chunk {i+1}/{len(chunks)} done")

        chunk_paths.append(chunk_path)

    # Concatenate all chunks into one chapter file
    combined = AudioSegment.empty()
    for path in chunk_paths:
        combined += AudioSegment.from_wav(path)
        combined += AudioSegment.silent(duration=pause_ms)

    combined.export(out_path, format="mp3")
    print(f"Chapter {chapter_num} exported to {out_path}")

    # Clean up temp files for this chapter
    for path in chunk_paths:
        os.remove(path)

    return out_path


def test_voice(voice_sample: str, tts=None) -> None:
    """
    Synthesize a short test sentence to verify voice quality before
    committing to a full chapter run.

    This is a smoke test — the fastest way to catch a bad voice sample
    before wasting hours on synthesis.
    """
    if tts is None:
        tts = load_tts()

    out_path = "temp/voice_test.wav"
    Path("temp").mkdir(exist_ok=True)

    tts.tts_to_file(
        text="I am Four. Fear doesn't shut you down — it wakes you up.",
        speaker_wav=voice_sample,
        language="en",
        file_path=out_path,
    )
    print(f"\nTest audio saved to: {out_path}")
    print("Listen to it carefully. If the voice doesn't sound right,")
    print("collect more/cleaner voice samples (aim for 2-4 minutes total).")
