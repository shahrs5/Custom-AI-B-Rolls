#!/usr/bin/env python3
"""
MVP B-Roll Matching Pipeline

Single entry point that:
  1. Loads captions (auto-detects .srt / .ass)
  2. Loads B-roll library + embedding index
  3. Runs RAG matching pipeline (embed -> retrieve -> Gemini re-rank)
  4. Outputs Submagic JSON

Usage:
  python script.py --video-url "https://..." --captions transcript.srt
  python script.py --video-url "https://..." --captions transcript.ass --coverage 50
"""

import argparse
import sys
import os

from dotenv import load_dotenv

load_dotenv()


def main():
    parser = argparse.ArgumentParser(
        description="B-Roll Matching Pipeline (RAG approach)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python script.py --video-url "https://example.com/video.mp4" --captions transcript.srt
  python script.py --video-url "https://example.com/video.mp4" --captions transcript.ass --coverage 50
  python script.py --video-url "https://example.com/video.mp4" --captions transcript.srt --output result.json
        """,
    )
    parser.add_argument(
        "--video-url",
        type=str,
        required=True,
        help="URL of the main video (passed to Submagic output)",
    )
    parser.add_argument(
        "--captions",
        type=str,
        required=True,
        help="Path to captions file (.srt or .ass)",
    )
    parser.add_argument(
        "--coverage",
        type=float,
        default=40.0,
        help="Target B-roll coverage percentage (default: 40)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="output_submagic.json",
        help="Output JSON file path (default: output_submagic.json)",
    )
    parser.add_argument(
        "--library",
        type=str,
        default="broll_library.json",
        help="Path to B-roll library JSON (default: broll_library.json)",
    )

    args = parser.parse_args()

    # Validate inputs
    if not os.path.exists(args.captions):
        print(f"Error: Captions file not found: {args.captions}")
        sys.exit(1)

    if not os.path.exists(args.library):
        print(f"Error: B-roll library not found: {args.library}")
        sys.exit(1)

    gemini_key = os.getenv("GEMINI_API_KEY")
    if not gemini_key:
        print("Error: GEMINI_API_KEY not set in .env file")
        sys.exit(1)

    # Read captions
    with open(args.captions, 'r', encoding='utf-8') as f:
        captions_text = f.read()

    # Import and run pipeline
    from process_video import process_video

    process_video(
        video_url=args.video_url,
        captions_text=captions_text,
        captions_path=args.captions,
        coverage_percent=args.coverage,
        output_path=args.output,
        library_path=args.library,
    )


if __name__ == "__main__":
    main()
