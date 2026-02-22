#!/usr/bin/env python3
"""
Fix Annotations Script
Re-analyzes videos that have bad/missing annotations without re-uploading to Submagic.
Updates the broll_library.json file in place.
"""

import os
import json
import time
from pathlib import Path
from typing import Dict, List
from google import genai
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

# Configure Gemini client
gemini_client = genai.Client(api_key=GEMINI_API_KEY)


def analyze_video_with_gemini(video_path: str) -> str:
    """
    Analyze video content using Gemini Vision API and generate semantic annotation.

    Args:
        video_path: Path to the video file

    Returns:
        Semantic annotation string
    """
    print(f"🤖 Analyzing video with Gemini...")

    try:
        # Upload video to Gemini using correct syntax
        print(f"   Uploading to Gemini...")
        uploaded_file = gemini_client.files.upload(file=video_path)

        print(f"   File uploaded: {uploaded_file.name}")

        # Wait for processing
        while uploaded_file.state == "PROCESSING":
            print("   ⏳ Waiting for processing...")
            time.sleep(7)
            uploaded_file = gemini_client.files.get(name=uploaded_file.name)

        if uploaded_file.state == "FAILED":
            print(f"   ❌ Gemini processing failed")
            return "Failed to analyze video"

        # Extra wait to ensure file is ready
        print("   ⏳ Ensuring file is ready...")
        time.sleep(7)

        # Create prompt for analysis
        prompt = """Analyze this video clip and provide a structured annotation for B-roll matching. Return EXACTLY this format with no preamble:

VISUAL: [1-2 sentence description of what's shown — subjects, actions, setting]
TOPICS: [comma-separated abstract topic keywords, e.g. finance, productivity, health, technology, travel]
USE-CASES: [comma-separated example narration phrases this clip would complement, e.g. "saving money", "working from home", "staying healthy"]

Be specific. The TOPICS and USE-CASES should reflect what someone might be TALKING ABOUT when this clip is shown as B-roll, not just what's visually present."""
        
        # Generate annotation
        print(f"   Generating annotation...")
        print(f"   File state: {uploaded_file.state}, URI: {uploaded_file.uri if hasattr(uploaded_file, 'uri') else 'N/A'}")

        # Try Gemini 3 Flash first, fall back to 2.5 Flash if it fails
        try:
            response = gemini_client.models.generate_content(
                model='models/gemini-3-flash-preview',
                contents=[uploaded_file, prompt]
            )
        except Exception as e:
            error_str = str(e)
            if '404' in error_str or '429' in error_str:
                reason = "not available" if '404' in error_str else "rate limited"
                print(f"   ⚠️  Gemini 3 {reason}, falling back to 2.5 Flash...")
                response = gemini_client.models.generate_content(
                    model='models/gemini-2.5-flash',
                    contents=[uploaded_file, prompt]
                )
            else:
                raise

        annotation = response.text.strip()
        print(f"   ✅ Analysis complete!")

        # Clean up
        gemini_client.files.delete(name=uploaded_file.name)

        return annotation

    except Exception as e:
        print(f"   ⚠️  Gemini error: {e}")
        return f"Error analyzing video: {str(e)}"


def fix_annotations(
    library_json: str = "broll_library.json",
    video_folder: str = "./videos",
    force_reanalyze: bool = False
):
    """
    Fix annotations in the B-roll library.

    Args:
        library_json: Path to the library JSON file
        video_folder: Path to the folder containing video files
        force_reanalyze: If True, re-analyze all videos; if False, only fix errors
    """
    print("=" * 60)
    print("🔧 B-ROLL ANNOTATION FIXER")
    print("=" * 60)

    # Load library
    if not os.path.exists(library_json):
        print(f"❌ Library file not found: {library_json}")
        return

    with open(library_json, 'r', encoding='utf-8') as f:
        library = json.load(f)

    print(f"📚 Loaded {len(library)} entries from library")
    print("-" * 60)

    # Identify entries that need fixing
    to_fix = []
    for entry in library:
        annotation = entry.get('annotation', '')
        filename = entry.get('filename', 'unknown')

        needs_fix = (
            force_reanalyze or
            'Error' in annotation or
            'Failed' in annotation or
            annotation == '' or
            'unexpected keyword argument' in annotation
        )

        if needs_fix:
            to_fix.append(entry)

    if not to_fix:
        print("✅ All annotations are good! Nothing to fix.")
        return

    print(f"🔍 Found {len(to_fix)} entries to fix\n")

    # Process each entry
    fixed_count = 0
    failed_count = 0

    for idx, entry in enumerate(to_fix, 1):
        filename = entry['filename']
        video_path = os.path.join(video_folder, filename)

        print(f"[{idx}/{len(to_fix)}] Processing: {filename}")

        # Check if video file exists
        if not os.path.exists(video_path):
            print(f"   ⚠️  Video file not found: {video_path}")
            print(f"   Skipping...\n")
            failed_count += 1
            continue

        # Re-analyze
        try:
            new_annotation = analyze_video_with_gemini(video_path)

            # Update entry
            entry['annotation'] = new_annotation
            entry['annotationUpdatedAt'] = time.strftime("%Y-%m-%d %H:%M:%S")

            # Save after each successful fix (for crash recovery)
            with open(library_json, 'w', encoding='utf-8') as f:
                json.dump(library, f, indent=2, ensure_ascii=False)

            if 'Error' not in new_annotation and 'Failed' not in new_annotation:
                print(f"   ✅ Fixed!\n")
                fixed_count += 1
            else:
                print(f"   ⚠️  Still has errors\n")
                failed_count += 1

            # Rate limiting
            time.sleep(2)

        except KeyboardInterrupt:
            print("\n\n⚠️  Interrupted by user")
            break
        except Exception as e:
            print(f"   ❌ Error: {e}\n")
            failed_count += 1
            continue

    # Summary
    print("=" * 60)
    print("📊 FIXING COMPLETE")
    print("=" * 60)
    print(f"✅ Successfully fixed: {fixed_count}")
    print(f"❌ Failed: {failed_count}")
    print(f"💾 Updated library: {library_json}")
    print("=" * 60)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Fix annotations in B-roll library without re-uploading to Submagic"
    )
    parser.add_argument(
        "--library",
        type=str,
        default="broll_library.json",
        help="Path to library JSON file (default: broll_library.json)"
    )
    parser.add_argument(
        "--videos",
        type=str,
        default="./videos",
        help="Path to videos folder (default: ./videos)"
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-analyze all videos, not just errors"
    )

    args = parser.parse_args()

    # Validate API key
    if not GEMINI_API_KEY:
        print("❌ GEMINI_API_KEY not found in .env file")
        exit(1)

    # Run fixer
    fix_annotations(args.library, args.videos, args.force)
