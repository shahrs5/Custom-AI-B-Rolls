#!/usr/bin/env python3
"""
B-Roll Library Uploader
Uploads videos from a folder to Submagic, extracts metadata, and generates semantic annotations using Gemini.
"""

import os
import json
import time
from pathlib import Path
from typing import Dict, List, Optional
import cv2
import requests
from google import genai
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

SUBMAGIC_API_KEY = os.getenv("SUBMAGIC_API_KEY")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
SUBMAGIC_API_BASE = "https://api.submagic.co/api/v1"

# Configure Gemini client
gemini_client = genai.Client(api_key=GEMINI_API_KEY)

# Supported video formats
VIDEO_EXTENSIONS = {'.mp4', '.mov', '.avi', '.mkv', '.webm', '.flv', '.m4v'}


def get_video_duration(video_path: str) -> float:
    """
    Extract video duration in seconds using OpenCV.

    Args:
        video_path: Path to the video file

    Returns:
        Duration in seconds
    """
    try:
        video = cv2.VideoCapture(video_path)

        if not video.isOpened():
            print(f"⚠️  Could not open video file: {video_path}")
            return 0.0

        # Get frame rate and total frame count
        fps = video.get(cv2.CAP_PROP_FPS)
        frame_count = video.get(cv2.CAP_PROP_FRAME_COUNT)

        video.release()

        if fps == 0:
            print(f"⚠️  Invalid FPS for {video_path}")
            return 0.0

        duration = frame_count / fps
        return round(duration, 2)
    except Exception as e:
        print(f"⚠️  Error extracting duration: {e}")
        return 0.0


def upload_to_submagic(video_path: str, filename: str) -> Optional[str]:
    """
    Upload a video file to Submagic and return the userMediaId.

    Args:
        video_path: Path to the video file
        filename: Name of the file

    Returns:
        userMediaId string or None if failed
    """
    print(f"📤 Uploading {filename} to Submagic...")

    try:
        headers = {
            "x-api-key": SUBMAGIC_API_KEY
        }

        with open(video_path, 'rb') as video_file:
            files = {
                'file': video_file
            }

            response = requests.post(
                "https://api.submagic.co/v1/user-media/upload",
                headers=headers,
                files=files,
            )

        if response.status_code not in [200, 201]:
            print(f"❌ Upload failed: {response.status_code} - {response.text}")
            return None

        result = response.json()
        user_media_id = result.get("userMediaId")

        if not user_media_id:
            print(f"❌ Invalid response from Submagic: {result}")
            return None

        print(f"✅ Uploaded successfully! UserMediaId: {user_media_id}")
        return user_media_id

    except requests.exceptions.Timeout:
        print(f"❌ Upload timeout for {filename}")
        return None
    except Exception as e:
        print(f"❌ Upload error: {e}")
        return None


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
        # Upload video to Gemini (using correct parameter name)
        video_file = gemini_client.files.upload(file=video_path)

        # Wait for processing (Gemini needs time to process video)
        while video_file.state == "PROCESSING":
            print("⏳ Waiting for Gemini to process video...")
            time.sleep(2)
            video_file = gemini_client.files.get(name=video_file.name)

        if video_file.state == "FAILED":
            print(f"❌ Gemini processing failed")
            return "Failed to analyze video"

        # Create prompt for analysis
        prompt = """Analyze this video clip and provide a structured annotation for B-roll matching. Return EXACTLY this format with no preamble:

VISUAL: [1-2 sentence description of what's shown — subjects, actions, setting]
TOPICS: [comma-separated abstract topic keywords, e.g. finance, productivity, health, technology, travel]
USE-CASES: [comma-separated example narration phrases this clip would complement, e.g. "saving money", "working from home", "staying healthy"]

Be specific. The TOPICS and USE-CASES should reflect what someone might be TALKING ABOUT when this clip is shown as B-roll, not just what's visually present."""

        # Generate annotation using Gemini 3 Flash Preview (with fallback)
        try:
            response = gemini_client.models.generate_content(
                model='models/gemini-3-flash-preview',
                contents=[video_file, prompt]
            )
        except Exception as e:
            error_str = str(e)
            if '404' in error_str or '429' in error_str:
                reason = "not available" if '404' in error_str else "rate limited"
                print(f"⚠️  Gemini 3 {reason}, falling back to 2.5 Flash...")
                response = gemini_client.models.generate_content(
                    model='models/gemini-2.5-flash',
                    contents=[video_file, prompt]
                )
            else:
                raise

        annotation = response.text.strip()
        print(f"✅ Gemini analysis complete!")

        # Clean up uploaded file from Gemini
        gemini_client.files.delete(name=video_file.name)

        return annotation

    except Exception as e:
        print(f"⚠️  Gemini analysis error: {e}")
        return f"Error analyzing video: {str(e)}"


def scan_video_folder(folder_path: str) -> List[str]:
    """
    Scan folder for video files.

    Args:
        folder_path: Path to the folder containing videos

    Returns:
        List of video file paths
    """
    video_files = []
    path = Path(folder_path)

    if not path.exists():
        print(f"❌ Folder does not exist: {folder_path}")
        return []

    for file_path in path.iterdir():
        if file_path.is_file() and file_path.suffix.lower() in VIDEO_EXTENSIONS:
            video_files.append(str(file_path))

    return sorted(video_files)


def process_broll_library(video_folder: str, output_json: str = "broll_library.json"):
    """
    Main function to process entire B-roll library.

    Args:
        video_folder: Path to folder containing B-roll videos
        output_json: Path to output JSON file
    """
    print("=" * 60)
    print("🎬 B-ROLL LIBRARY PROCESSOR")
    print("=" * 60)

    # Load existing library if it exists
    existing_library = []
    if os.path.exists(output_json):
        try:
            with open(output_json, 'r', encoding='utf-8') as f:
                existing_library = json.load(f)
            print(f"📚 Loaded {len(existing_library)} existing entries from {output_json}")
        except Exception as e:
            print(f"⚠️  Could not load existing library: {e}")

    # Scan for videos
    video_files = scan_video_folder(video_folder)

    if not video_files:
        print(f"❌ No video files found in {video_folder}")
        return

    print(f"\n📹 Found {len(video_files)} video files")
    print("-" * 60)

    # Process each video
    library_entries = existing_library.copy()
    processed_count = 0
    failed_count = 0

    for idx, video_path in enumerate(video_files, 1):
        filename = os.path.basename(video_path)
        print(f"\n[{idx}/{len(video_files)}] Processing: {filename}")

        # Check if already in library
        existing_entry = next((e for e in library_entries if e['filename'] == filename), None)

        if existing_entry:
            # Check if annotation needs fixing
            annotation = existing_entry.get('annotation', '')
            needs_fix = (
                'Error' in annotation or
                'Failed' in annotation or
                annotation == '' or
                'unexpected keyword argument' in annotation
            )

            if needs_fix:
                print(f"🔧 Found in library with bad annotation - fixing...")
                try:
                    # Re-analyze only (don't re-upload to Submagic)
                    new_annotation = analyze_video_with_gemini(video_path)
                    existing_entry['annotation'] = new_annotation
                    existing_entry['annotationUpdatedAt'] = time.strftime("%Y-%m-%d %H:%M:%S")

                    # Save immediately
                    with open(output_json, 'w', encoding='utf-8') as f:
                        json.dump(library_entries, f, indent=2, ensure_ascii=False)

                    if 'Error' not in new_annotation and 'Failed' not in new_annotation:
                        print(f"✅ Annotation fixed!")
                        processed_count += 1
                    else:
                        print(f"⚠️  Still has errors")
                        failed_count += 1
                except Exception as e:
                    print(f"❌ Error fixing annotation: {e}")
                    failed_count += 1
            else:
                print(f"⏭️  Skipping (already in library with good annotation)")
            continue

        try:
            # New file - process fully
            # Step 1: Get video duration
            duration = get_video_duration(video_path)
            if duration == 0:
                print(f"⚠️  Skipping {filename} - could not extract duration")
                failed_count += 1
                continue

            print(f"⏱️  Duration: {duration}s")

            # Step 2: Upload to Submagic
            user_media_id = upload_to_submagic(video_path, filename)
            if not user_media_id:
                print(f"⚠️  Skipping {filename} - upload failed")
                failed_count += 1
                continue

            # Step 3: Analyze with Gemini
            annotation = analyze_video_with_gemini(video_path)

            # Step 4: Create library entry
            entry = {
                "userMediaId": user_media_id,
                "filename": filename,
                "duration": duration,
                "annotation": annotation,
                "uploadedAt": time.strftime("%Y-%m-%d %H:%M:%S")
            }

            library_entries.append(entry)
            processed_count += 1

            print(f"✅ Successfully processed {filename}")

            # Save after each successful processing (for crash recovery)
            with open(output_json, 'w', encoding='utf-8') as f:
                json.dump(library_entries, f, indent=2, ensure_ascii=False)

            # Rate limiting: wait 2 seconds between videos to avoid API throttling
            if idx < len(video_files):
                time.sleep(2)

        except KeyboardInterrupt:
            print("\n\n⚠️  Process interrupted by user")
            break
        except Exception as e:
            print(f"❌ Unexpected error processing {filename}: {e}")
            failed_count += 1
            continue

    # Final summary
    print("\n" + "=" * 60)
    print("📊 PROCESSING COMPLETE")
    print("=" * 60)
    print(f"✅ Successfully processed: {processed_count}")
    print(f"❌ Failed: {failed_count}")
    print(f"📚 Total library entries: {len(library_entries)}")
    print(f"💾 Saved to: {output_json}")
    print("=" * 60)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Upload B-roll videos and generate semantic annotations")
    parser.add_argument(
        "--folder",
        type=str,
        default="./videos",
        help="Path to folder containing B-roll videos (default: ./videos)"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="broll_library.json",
        help="Output JSON file path (default: broll_library.json)"
    )

    args = parser.parse_args()

    # Validate API keys
    if not SUBMAGIC_API_KEY:
        print("❌ SUBMAGIC_API_KEY not found in .env file")
        exit(1)

    if not GEMINI_API_KEY:
        print("❌ GEMINI_API_KEY not found in .env file")
        exit(1)

    # Run processor
    process_broll_library(args.folder, args.output)
