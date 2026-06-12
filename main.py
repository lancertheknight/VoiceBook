"""
Phase 5: CLI Entry Point

This is the "front door" of the application. It parses command-line arguments
and calls the right functions from ingest.py and synthesize.py.

WHY a CLI instead of a Jupyter notebook or hardcoded script:
  Real tools are parameterized. A CLI lets you change inputs without editing
  code. This is also how you'd expose a tool to teammates or your future self.

INTERVIEW CONNECTION:
  CLI tool design is about interface design — the same thinking that goes into
  API design. The flags here (--book, --voice, --chapter, --resume) are like
  API endpoints: each does one thing, has a clear name, and optional defaults.
  Interviewers sometimes ask: "how would you design the interface for X?"
  This file is a worked example of that answer for a pipeline tool.

USAGE EXAMPLES:
  # Test voice quality before running the full book
  python main.py --test-voice --voice samples/voice_sample.wav

  # Synthesize only chapter 1 (good for sanity-checking)
  python main.py --book books/divergent.epub --voice samples/voice_sample.wav --chapter 1

  # Full run (resumes from where it left off if you've run it before)
  python main.py --book books/divergent.epub --voice samples/voice_sample.wav --resume
"""

import argparse
import os
import sys
from ingest import load_book
from synthesize import load_tts, synthesize_chapter, test_voice


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate an audiobook in Four's voice.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--book", help="Path to EPUB or PDF book file")
    parser.add_argument("--voice", default="samples/voice_sample.wav", help="Path to reference voice WAV")
    parser.add_argument("--output", default="output", help="Output directory for MP3 files")
    parser.add_argument("--chapter", type=int, help="Synthesize only this chapter number (1-indexed)")
    parser.add_argument("--resume", action="store_true", help="Skip chapters whose MP3 already exists")
    parser.add_argument("--test-voice", action="store_true", dest="test_voice", help="Synthesize a short test sentence and exit")
    parser.add_argument("--no-gpu", action="store_true", dest="no_gpu", help="Disable GPU (run on CPU — much slower)")
    return parser.parse_args()


def main():
    args = parse_args()

    # Validate voice sample exists
    if not os.path.exists(args.voice):
        print(f"ERROR: Voice sample not found at '{args.voice}'")
        print("Run prepare_voice.py first to extract a voice sample from your movie file.")
        sys.exit(1)

    gpu = not args.no_gpu

    # --test-voice: quick sanity check, then exit
    if args.test_voice:
        tts = load_tts(gpu=gpu)
        test_voice(args.voice, tts)
        return

    # All other modes require a book
    if not args.book:
        print("ERROR: --book is required unless using --test-voice")
        sys.exit(1)

    if not os.path.exists(args.book):
        print(f"ERROR: Book file not found at '{args.book}'")
        sys.exit(1)

    print(f"Loading book: {args.book}")
    chapters = load_book(args.book)
    print(f"Found {len(chapters)} chapters.")

    tts = load_tts(gpu=gpu)

    if args.chapter:
        # Single-chapter mode — great for testing before a full run
        idx = args.chapter - 1
        if idx < 0 or idx >= len(chapters):
            print(f"ERROR: --chapter must be between 1 and {len(chapters)}")
            sys.exit(1)
        synthesize_chapter(chapters[idx], args.chapter, tts, args.voice, output_dir=args.output)
    else:
        # Full book mode
        for i, chapter_text in enumerate(chapters, start=1):
            out_path = os.path.join(args.output, f"chapter_{i:02d}.mp3")

            # --resume: skip if already done
            if args.resume and os.path.exists(out_path):
                print(f"Chapter {i} already exists, skipping (--resume).")
                continue

            synthesize_chapter(chapter_text, i, tts, args.voice, output_dir=args.output)

    print("\nDone! Files are in:", args.output)
    print("Optional: merge all chapters into a single M4B with:")
    print("  ls output/*.mp3 | sort > filelist.txt")
    print("  ffmpeg -f concat -safe 0 -i filelist.txt -c:a aac -b:a 64k audiobook.m4b")


if __name__ == "__main__":
    main()
