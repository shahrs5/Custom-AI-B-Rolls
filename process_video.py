#!/usr/bin/env python3
"""
Main Video Processor
Matches B-roll clips to main video based on captions and generates Submagic JSON.
"""

import os
import json
import re
from typing import List, Dict, Tuple
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
from dotenv import load_dotenv

load_dotenv()


def parse_ass_captions(caption_text: str) -> List[Dict]:
    """
    Parse ASS/SSA caption format to extract dialogue with timestamps.

    Args:
        caption_text: Raw ASS caption content

    Returns:
        List of dialogue segments with start/end times in seconds
    """
    segments = []

    # Find all Dialogue lines
    dialogue_pattern = r'Dialogue: \d+,(\d+):(\d+):(\d+\.\d+),(\d+):(\d+):(\d+\.\d+),.*?,,\d+,\d+,\d+,\d+,,(.*?)$'

    for match in re.finditer(dialogue_pattern, caption_text, re.MULTILINE):
        start_h, start_m, start_s = match.groups()[:3]
        end_h, end_m, end_s = match.groups()[3:6]
        text = match.group(7).strip()

        # Convert to seconds
        start_time = int(start_h) * 3600 + int(start_m) * 60 + float(start_s)
        end_time = int(end_h) * 3600 + int(end_m) * 60 + float(end_s)

        segments.append({
            'start': start_time,
            'end': end_time,
            'duration': end_time - start_time,
            'text': text
        })

    return segments


def load_broll_library(library_path: str = "broll_library.json") -> List[Dict]:
    """
    Load B-roll library with annotations.

    Args:
        library_path: Path to B-roll library JSON

    Returns:
        List of B-roll entries
    """
    if not os.path.exists(library_path):
        raise FileNotFoundError(f"B-roll library not found: {library_path}")

    with open(library_path, 'r', encoding='utf-8') as f:
        library = json.load(f)

    # Filter out entries with bad annotations
    valid_library = [
        entry for entry in library
        if entry.get('annotation') and
        'Error' not in entry['annotation'] and
        'Failed' not in entry['annotation']
    ]

    print(f" Loaded {len(valid_library)} valid B-roll clips (filtered from {len(library)} total)")
    return valid_library


def match_broll_to_segments(
    segments: List[Dict],
    broll_library: List[Dict],
    coverage_percent: float = 40.0,
    min_segment_duration: float = 3.0
) -> List[Dict]:
    """
    Match B-roll clips to transcript segments using semantic similarity.

    Args:
        segments: List of transcript segments
        broll_library: List of B-roll entries with annotations
        coverage_percent: Percentage of video to cover with B-roll (0-100)
        min_segment_duration: Minimum duration for B-roll placement (seconds)

    Returns:
        List of B-roll placements with timing and userMediaId
    """
    print(f"\n🔍 Matching B-roll clips...")
    print(f"   Target coverage: {coverage_percent}%")

    # Load embedding model
    print(f"   Loading embedding model...")
    model = SentenceTransformer('all-MiniLM-L6-v2')

    # Calculate total video duration
    total_duration = segments[-1]['end'] if segments else 0
    target_broll_duration = (total_duration * coverage_percent) / 100

    print(f"   Video duration: {total_duration:.2f}s")
    print(f"   Target B-roll duration: {target_broll_duration:.2f}s")

    # Combine segments into larger chunks for better context
    chunks = combine_segments_into_chunks(segments, min_duration=5.0)

    print(f"   Created {len(chunks)} semantic chunks from {len(segments)} segments")

    # Generate embeddings for chunks
    chunk_texts = [chunk['text'] for chunk in chunks]
    chunk_embeddings = model.encode(chunk_texts)

    # Generate embeddings for B-roll annotations
    broll_texts = [entry['annotation'] for entry in broll_library]
    broll_embeddings = model.encode(broll_texts)

    # Calculate similarity scores
    similarity_matrix = cosine_similarity(chunk_embeddings, broll_embeddings)

    # Select B-roll placements
    placements = []
    total_placed_duration = 0

    # Sort chunks by length to prioritize longer segments
    sorted_chunks = sorted(enumerate(chunks), key=lambda x: x[1]['duration'], reverse=True)

    for chunk_idx, chunk in sorted_chunks:
        if total_placed_duration >= target_broll_duration:
            break

        # Skip if chunk is too short
        if chunk['duration'] < min_segment_duration:
            continue

        # Get top 3 matching B-rolls
        chunk_similarities = similarity_matrix[chunk_idx]
        top_indices = np.argsort(chunk_similarities)[-3:][::-1]

        # Find best match that fits duration
        best_match = None
        best_score = 0

        for idx in top_indices:
            score = chunk_similarities[idx]
            broll = broll_library[idx]
            broll_duration = broll.get('duration', 0)

            # Check if B-roll is long enough and score is good
            if broll_duration >= min_segment_duration and score >= 0.3:
                if score > best_score:
                    best_score = score
                    best_match = broll

        if best_match:
            # Calculate placement duration (use chunk duration, capped by B-roll duration)
            placement_duration = min(chunk['duration'], best_match['duration'])

            placements.append({
                'userMediaId': best_match['userMediaId'],
                'filename': best_match['filename'],
                'startTime': chunk['start'],
                'endTime': chunk['start'] + placement_duration,
                'duration': placement_duration,
                'similarity_score': float(best_score),
                'matched_text': chunk['text'][:100] + '...' if len(chunk['text']) > 100 else chunk['text']
            })

            total_placed_duration += placement_duration

    # Sort placements by start time
    placements.sort(key=lambda x: x['startTime'])

    # Remove overlaps
    placements = remove_overlapping_placements(placements)

    actual_coverage = (total_placed_duration / total_duration * 100) if total_duration > 0 else 0
    print(f"\n Matched {len(placements)} B-roll clips")
    print(f"   Actual coverage: {actual_coverage:.1f}% ({total_placed_duration:.2f}s)")

    return placements


def combine_segments_into_chunks(segments: List[Dict], min_duration: float = 5.0) -> List[Dict]:
    """
    Combine small segments into larger semantic chunks.

    Args:
        segments: List of small transcript segments
        min_duration: Minimum duration for a chunk

    Returns:
        List of combined chunks
    """
    if not segments:
        return []

    chunks = []
    current_chunk = {
        'start': segments[0]['start'],
        'end': segments[0]['end'],
        'text': segments[0]['text']
    }

    for segment in segments[1:]:
        current_duration = current_chunk['end'] - current_chunk['start']

        # If current chunk is long enough and there's a pause, start new chunk
        if current_duration >= min_duration and (segment['start'] - current_chunk['end']) > 0.5:
            current_chunk['duration'] = current_chunk['end'] - current_chunk['start']
            chunks.append(current_chunk)

            current_chunk = {
                'start': segment['start'],
                'end': segment['end'],
                'text': segment['text']
            }
        else:
            # Extend current chunk
            current_chunk['end'] = segment['end']
            current_chunk['text'] += ' ' + segment['text']

    # Add final chunk
    current_chunk['duration'] = current_chunk['end'] - current_chunk['start']
    chunks.append(current_chunk)

    return chunks


def remove_overlapping_placements(placements: List[Dict]) -> List[Dict]:
    """
    Remove overlapping B-roll placements, keeping higher scoring ones.

    Args:
        placements: List of B-roll placements sorted by start time

    Returns:
        List of non-overlapping placements
    """
    if not placements:
        return []

    # Sort by similarity score (descending)
    sorted_placements = sorted(placements, key=lambda x: x['similarity_score'], reverse=True)

    result = []
    for placement in sorted_placements:
        # Check if it overlaps with any already selected placement
        overlaps = False
        for selected in result:
            if not (placement['endTime'] <= selected['startTime'] or
                   placement['startTime'] >= selected['endTime']):
                overlaps = True
                break

        if not overlaps:
            result.append(placement)

    # Sort by start time for output
    result.sort(key=lambda x: x['startTime'])
    return result


def generate_submagic_json(
    video_url: str,
    placements: List[Dict],
    output_path: str = "output_submagic.json"
) -> Dict:
    """
    Generate Submagic API JSON configuration.

    Args:
        video_url: URL of the main video
        placements: List of B-roll placements
        output_path: Path to save JSON output

    Returns:
        Submagic JSON configuration
    """
    print(f"\n📝 Generating Submagic JSON...")

    # Build items array for B-roll placements
    items = []
    for placement in placements:
        items.append({
            "type": "user-media",
            "startTime": round(placement['startTime'], 2),
            "endTime": round(placement['endTime'], 2),
            "userMediaId": placement['userMediaId']
        })

    # Build Submagic configuration
    config = {
        "videoUrl": video_url,
        "items": items
    }

    # Save to file
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(config, f, indent=2)

    print(f" Saved Submagic JSON to: {output_path}")
    print(f"   Video: {video_url}")
    print(f"   B-roll placements: {len(items)}")

    return config


def process_video(
    video_url: str,
    captions: str,
    coverage_percent: float = 40.0,
    output_path: str = "output_submagic.json",
    library_path: str = "broll_library.json"
):
    """
    Main function to process video and generate B-roll placements.

    Args:
        video_url: URL of the main video
        captions: ASS format captions
        coverage_percent: Target B-roll coverage percentage
        output_path: Path to save output JSON
        library_path: Path to B-roll library JSON
    """
    print("=" * 60)
    print("🎬 VIDEO B-ROLL PROCESSOR")
    print("=" * 60)

    # Parse captions
    print("\n📄 Parsing captions...")
    segments = parse_ass_captions(captions)
    print(f" Parsed {len(segments)} caption segments")

    if not segments:
        print(" No segments found in captions")
        return

    # Load B-roll library
    print(f"\n📚 Loading B-roll library from {library_path}...")
    broll_library = load_broll_library(library_path)

    if not broll_library:
        print(" No valid B-roll clips in library")
        return

    # Match B-roll to segments
    placements = match_broll_to_segments(
        segments,
        broll_library,
        coverage_percent=coverage_percent
    )

    if not placements:
        print(" No B-roll matches found")
        return

    # Generate Submagic JSON
    config = generate_submagic_json(video_url, placements, output_path)

    # Print summary
    print("\n" + "=" * 60)
    print("📊 PROCESSING COMPLETE")
    print("=" * 60)
    print(f"🎥 Main video: {video_url[:50]}...")
    print(f"📝 Caption segments: {len(segments)}")
    print(f"🎞️  B-roll placements: {len(placements)}")
    print(f"📄 Output saved to: {output_path}")
    print("=" * 60)

    # Print placement details
    print("\n🎬 B-Roll Placement Details:")
    print("-" * 60)
    for i, placement in enumerate(placements, 1):
        print(f"\n[{i}] {placement['filename']}")
        print(f"    Time: {placement['startTime']:.2f}s - {placement['endTime']:.2f}s ({placement['duration']:.2f}s)")
        print(f"    Score: {placement['similarity_score']:.2f}")
        print(f"    Context: \"{placement['matched_text']}\"")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Process video with B-roll matching")
    parser.add_argument("--video-url", type=str, required=True, help="Main video URL")
    parser.add_argument("--captions", type=str, required=True, help="Path to ASS captions file")
    parser.add_argument("--coverage", type=float, default=40.0, help="Target B-roll coverage % (default: 40)")
    parser.add_argument("--output", type=str, default="output_submagic.json", help="Output JSON file")
    parser.add_argument("--library", type=str, default="broll_library.json", help="B-roll library JSON")

    args = parser.parse_args()

    # Read captions file
    with open(args.captions, 'r', encoding='utf-8') as f:
        captions_text = f.read()

    # Process video
    process_video(
        video_url=args.video_url,
        captions=captions_text,
        coverage_percent=args.coverage,
        output_path=args.output,
        library_path=args.library
    )
