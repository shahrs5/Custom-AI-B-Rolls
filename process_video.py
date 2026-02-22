#!/usr/bin/env python3
"""
Main Video Processor
Matches B-roll clips to main video using a RAG pipeline:
  Step 1 — Embed & retrieve top candidates per transcript chunk
  Step 2 — Gemini re-ranks candidates to pick the best contextual match
"""

import os
import json
import re
import hashlib
from pathlib import Path
from typing import List, Dict, Optional
from sentence_transformers import SentenceTransformer
import numpy as np
from google import genai
from dotenv import load_dotenv

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

# Embedding model — retrieval-optimized, same size as MiniLM
EMBEDDING_MODEL_NAME = "BAAI/bge-small-en-v1.5"

# Filler words / trivial text patterns to skip
FILLER_PATTERNS = re.compile(
    r"^(um+|uh+|ah+|oh+|like|yeah|okay|ok|so|and|but|right|you know|i mean)[\s.,!?]*$",
    re.IGNORECASE,
)


def parse_ass_captions(caption_text: str) -> List[Dict]:
    """Parse ASS/SSA caption format to extract dialogue with timestamps."""
    segments = []
    # ASS format: Dialogue: Layer,Start,End,Style,Name,MarginL,MarginR,MarginV,Effect,Text
    # Text is everything after the 9th comma. We capture timestamps + the rest.
    dialogue_pattern = r'Dialogue: \d+,(\d+):(\d+):(\d+(?:\.\d+)?),(\d+):(\d+):(\d+(?:\.\d+)?),(.*)'

    for match in re.finditer(dialogue_pattern, caption_text, re.MULTILINE):
        start_h, start_m, start_s = match.group(1), match.group(2), match.group(3)
        end_h, end_m, end_s = match.group(4), match.group(5), match.group(6)
        rest = match.group(7)

        # Text is after the 6th comma in rest (Style,Name,MarginL,MarginR,MarginV,Effect,Text)
        parts = rest.split(',', 6)
        text = parts[6].strip() if len(parts) > 6 else rest.strip()
        # Remove ASS override tags like {\pos(x,y)}
        text = re.sub(r'\{[^}]*\}', '', text)
        text = text.replace('\\N', ' ').replace('\\n', ' ').strip()

        start_time = int(start_h) * 3600 + int(start_m) * 60 + float(start_s)
        end_time = int(end_h) * 3600 + int(end_m) * 60 + float(end_s)

        if text:
            segments.append({
                'start': start_time,
                'end': end_time,
                'duration': end_time - start_time,
                'text': text
            })

    return segments


def parse_srt_captions(caption_text: str) -> List[Dict]:
    """Parse SRT caption format to extract dialogue with timestamps."""
    segments = []
    # SRT format: index\ntimestamp --> timestamp\ntext\n\n
    srt_pattern = re.compile(
        r'\d+\s*\n'
        r'(\d{2}):(\d{2}):(\d{2})[,.](\d{3})\s*-->\s*(\d{2}):(\d{2}):(\d{2})[,.](\d{3})\s*\n'
        r'((?:(?!\n\n|\d+\s*\n\d{2}:\d{2}).+\n?)+)',
        re.MULTILINE,
    )

    for match in srt_pattern.finditer(caption_text):
        sh, sm, ss, sms = match.group(1), match.group(2), match.group(3), match.group(4)
        eh, em, es, ems = match.group(5), match.group(6), match.group(7), match.group(8)
        text = match.group(9).strip().replace('\n', ' ')

        # Remove HTML-like tags (e.g. <i>, <b>)
        text = re.sub(r'<[^>]+>', '', text)

        start_time = int(sh) * 3600 + int(sm) * 60 + int(ss) + int(sms) / 1000
        end_time = int(eh) * 3600 + int(em) * 60 + int(es) + int(ems) / 1000

        if text:
            segments.append({
                'start': start_time,
                'end': end_time,
                'duration': end_time - start_time,
                'text': text
            })

    return segments


def parse_captions(caption_text: str, file_path: str) -> List[Dict]:
    """Auto-detect caption format and parse."""
    ext = Path(file_path).suffix.lower()
    if ext == '.srt':
        return parse_srt_captions(caption_text)
    elif ext in ('.ass', '.ssa'):
        return parse_ass_captions(caption_text)
    else:
        # Try ASS first, fall back to SRT
        segments = parse_ass_captions(caption_text)
        if not segments:
            segments = parse_srt_captions(caption_text)
        return segments


def load_broll_library(library_path: str = "broll_library.json") -> List[Dict]:
    """Load B-roll library with annotations."""
    if not os.path.exists(library_path):
        raise FileNotFoundError(f"B-roll library not found: {library_path}")

    with open(library_path, 'r', encoding='utf-8') as f:
        library = json.load(f)

    valid_library = [
        entry for entry in library
        if entry.get('annotation') and
        'Error' not in entry['annotation'] and
        'Failed' not in entry['annotation']
    ]

    print(f"   Loaded {len(valid_library)} valid B-roll clips (filtered from {len(library)} total)")
    return valid_library


def combine_segments_into_chunks(
    segments: List[Dict],
    min_duration: float = 5.0,
    max_duration: float = 10.0,
) -> List[Dict]:
    """Combine small segments into semantic chunks with a max duration cap."""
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
        gap = segment['start'] - current_chunk['end']

        # Start new chunk if: long enough + pause, OR hit max duration
        if (current_duration >= min_duration and gap > 0.5) or current_duration >= max_duration:
            current_chunk['duration'] = current_chunk['end'] - current_chunk['start']
            chunks.append(current_chunk)
            current_chunk = {
                'start': segment['start'],
                'end': segment['end'],
                'text': segment['text']
            }
        else:
            current_chunk['end'] = segment['end']
            current_chunk['text'] += ' ' + segment['text']

    # Add final chunk
    current_chunk['duration'] = current_chunk['end'] - current_chunk['start']
    chunks.append(current_chunk)

    return chunks


def _is_trivial_chunk(chunk: Dict, min_words: int = 3, min_duration: float = 2.0) -> bool:
    """Check if a chunk is too short or filler text."""
    if chunk['duration'] < min_duration:
        return True
    text = chunk['text'].strip()
    if len(text.split()) < min_words:
        return True
    if FILLER_PATTERNS.match(text):
        return True
    return False


# --- Embedding Index ---

def _library_hash(broll_library: List[Dict]) -> str:
    """Hash of annotation texts to detect changes."""
    h = hashlib.md5()
    for entry in broll_library:
        h.update(entry.get('annotation', '').encode('utf-8'))
    return h.hexdigest()


def build_embedding_index(
    broll_library: List[Dict],
    model: SentenceTransformer,
    cache_dir: str = ".",
) -> np.ndarray:
    """Embed all B-roll annotations. Caches to .npy file next to library."""
    index_path = os.path.join(cache_dir, "broll_embeddings.npy")
    hash_path = os.path.join(cache_dir, "broll_embeddings_hash.txt")

    current_hash = _library_hash(broll_library)

    # Check cache
    if os.path.exists(index_path) and os.path.exists(hash_path):
        with open(hash_path, 'r') as f:
            cached_hash = f.read().strip()
        if cached_hash == current_hash:
            print("   Loading cached B-roll embeddings...")
            return np.load(index_path)

    # Build fresh
    print(f"   Building embedding index for {len(broll_library)} clips...")
    texts = [entry['annotation'] for entry in broll_library]
    embeddings = model.encode(texts, normalize_embeddings=True)

    np.save(index_path, embeddings)
    with open(hash_path, 'w') as f:
        f.write(current_hash)

    return embeddings


# --- Gemini Re-ranking ---

def gemini_rerank(
    chunk_text: str,
    candidates: List[Dict],
) -> Optional[int]:
    """
    Ask Gemini to pick the best B-roll match for a transcript chunk.
    Returns the 0-based index of the best candidate, or None if nothing fits.
    """
    if not candidates:
        return None

    client = genai.Client(api_key=GEMINI_API_KEY)

    candidate_list = ""
    for i, c in enumerate(candidates):
        candidate_list += f"\n[{i}] {c['filename']}: {c['annotation']}"

    prompt = f"""You are matching B-roll video clips to a transcript segment.

TRANSCRIPT: "{chunk_text}"

CANDIDATE B-ROLL CLIPS:{candidate_list}

Which clip best complements this transcript as B-roll? Consider topical relevance, not just visual similarity.
Reply with ONLY the number (e.g. "0" or "2") of the best match, or "none" if nothing fits well."""

    try:
        try:
            response = client.models.generate_content(
                model='models/gemini-2.0-flash',
                contents=[prompt],
            )
        except Exception as e:
            if '404' in str(e):
                response = client.models.generate_content(
                    model='models/gemini-2.5-flash',
                    contents=[prompt],
                )
            else:
                raise

        answer = response.text.strip().lower()
        if answer == "none":
            return None
        # Extract first number from response
        num_match = re.search(r'\d+', answer)
        if num_match:
            idx = int(num_match.group())
            if 0 <= idx < len(candidates):
                return idx
        return None
    except Exception as e:
        print(f"   Gemini re-rank error: {e}")
        return None


# --- Main RAG Matching ---

def match_broll_to_segments(
    segments: List[Dict],
    broll_library: List[Dict],
    coverage_percent: float = 40.0,
    min_segment_duration: float = 3.0,
    library_path: str = "broll_library.json",
) -> List[Dict]:
    """
    RAG-based B-roll matching:
      1. Embed transcript chunks + B-roll annotations
      2. Retrieve top-5 candidates per chunk via cosine similarity
      3. Gemini re-ranks to pick the best contextual match
    """
    print(f"\n   Matching B-roll clips (RAG pipeline)...")
    print(f"   Target coverage: {coverage_percent}%")

    # Load embedding model
    print(f"   Loading embedding model ({EMBEDDING_MODEL_NAME})...")
    model = SentenceTransformer(EMBEDDING_MODEL_NAME)

    total_duration = segments[-1]['end'] if segments else 0
    target_broll_duration = (total_duration * coverage_percent) / 100

    print(f"   Video duration: {total_duration:.2f}s")
    print(f"   Target B-roll duration: {target_broll_duration:.2f}s")

    # Build chunks
    chunks = combine_segments_into_chunks(segments, min_duration=5.0, max_duration=10.0)
    # Filter trivial chunks
    chunks = [c for c in chunks if not _is_trivial_chunk(c)]
    print(f"   Created {len(chunks)} semantic chunks from {len(segments)} segments")

    # Build/load embedding index
    cache_dir = str(Path(library_path).parent)
    broll_embeddings = build_embedding_index(broll_library, model, cache_dir)

    # Embed transcript chunks
    chunk_texts = [chunk['text'] for chunk in chunks]
    chunk_embeddings = model.encode(chunk_texts, normalize_embeddings=True)

    # Compute similarity matrix
    similarity_matrix = chunk_embeddings @ broll_embeddings.T

    # Track used B-roll clips for deduplication
    used_broll_ids = set()

    # Sort chunks by match quality (best top-1 similarity first)
    chunk_max_scores = [float(np.max(similarity_matrix[i])) for i in range(len(chunks))]
    sorted_chunk_indices = sorted(range(len(chunks)), key=lambda i: chunk_max_scores[i], reverse=True)

    placements = []
    total_placed_duration = 0

    print(f"   Running Gemini re-ranking on top candidates...")

    for chunk_idx in sorted_chunk_indices:
        if total_placed_duration >= target_broll_duration:
            break

        chunk = chunks[chunk_idx]
        if chunk['duration'] < min_segment_duration:
            continue

        # Retrieve top-5 candidates (excluding already-used clips)
        chunk_similarities = similarity_matrix[chunk_idx]
        top_indices = np.argsort(chunk_similarities)[::-1]

        candidates = []
        candidate_indices = []
        for idx in top_indices:
            if len(candidates) >= 5:
                break
            broll = broll_library[int(idx)]
            broll_id = broll.get('userMediaId', broll.get('filename'))
            if broll_id in used_broll_ids:
                continue
            if broll.get('duration', 0) < min_segment_duration:
                continue
            if chunk_similarities[int(idx)] < 0.15:
                break  # Remaining scores too low
            candidates.append(broll)
            candidate_indices.append(int(idx))

        if not candidates:
            continue

        # Gemini re-rank
        best_local_idx = gemini_rerank(chunk['text'], candidates)

        if best_local_idx is None:
            # Fall back to top embedding match
            best_local_idx = 0

        best_match = candidates[best_local_idx]
        best_score = float(chunk_similarities[candidate_indices[best_local_idx]])

        # Place the B-roll
        placement_duration = min(chunk['duration'], best_match['duration'])
        broll_id = best_match.get('userMediaId', best_match.get('filename'))
        used_broll_ids.add(broll_id)

        placements.append({
            'userMediaId': best_match['userMediaId'],
            'filename': best_match['filename'],
            'startTime': chunk['start'],
            'endTime': chunk['start'] + placement_duration,
            'duration': placement_duration,
            'similarity_score': best_score,
            'matched_text': chunk['text'][:100] + ('...' if len(chunk['text']) > 100 else ''),
        })

        total_placed_duration += placement_duration

    # Sort by start time
    placements.sort(key=lambda x: x['startTime'])

    # Remove overlaps
    placements = remove_overlapping_placements(placements)

    # Recompute actual coverage after overlap removal
    actual_placed = sum(p['duration'] for p in placements)
    actual_coverage = (actual_placed / total_duration * 100) if total_duration > 0 else 0
    print(f"\n   Matched {len(placements)} B-roll clips")
    print(f"   Actual coverage: {actual_coverage:.1f}% ({actual_placed:.2f}s)")

    return placements


def remove_overlapping_placements(placements: List[Dict]) -> List[Dict]:
    """Remove overlapping B-roll placements, keeping higher scoring ones."""
    if not placements:
        return []

    sorted_placements = sorted(placements, key=lambda x: x['similarity_score'], reverse=True)

    result = []
    for placement in sorted_placements:
        overlaps = False
        for selected in result:
            if not (placement['endTime'] <= selected['startTime'] or
                   placement['startTime'] >= selected['endTime']):
                overlaps = True
                break
        if not overlaps:
            result.append(placement)

    result.sort(key=lambda x: x['startTime'])
    return result


def generate_submagic_json(
    video_url: str,
    placements: List[Dict],
    output_path: str = "output_submagic.json"
) -> Dict:
    """Generate Submagic API JSON configuration."""
    print(f"\n   Generating Submagic JSON...")

    items = []
    for placement in placements:
        items.append({
            "type": "user-media",
            "startTime": round(placement['startTime'], 2),
            "endTime": round(placement['endTime'], 2),
            "userMediaId": placement['userMediaId']
        })

    config = {
        "videoUrl": video_url,
        "items": items
    }

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(config, f, indent=2)

    print(f"   Saved Submagic JSON to: {output_path}")
    print(f"   Video: {video_url}")
    print(f"   B-roll placements: {len(items)}")

    return config


def process_video(
    video_url: str,
    captions_text: str,
    captions_path: str,
    coverage_percent: float = 40.0,
    output_path: str = "output_submagic.json",
    library_path: str = "broll_library.json"
):
    """Main function to process video and generate B-roll placements."""
    print("=" * 60)
    print("   VIDEO B-ROLL PROCESSOR (RAG Pipeline)")
    print("=" * 60)

    # Parse captions (auto-detect format)
    print("\n   Parsing captions...")
    segments = parse_captions(captions_text, captions_path)
    print(f"   Parsed {len(segments)} caption segments")

    if not segments:
        print("   No segments found in captions")
        return

    # Load B-roll library
    print(f"\n   Loading B-roll library from {library_path}...")
    broll_library = load_broll_library(library_path)

    if not broll_library:
        print("   No valid B-roll clips in library")
        return

    # Match B-roll to segments (RAG pipeline)
    placements = match_broll_to_segments(
        segments,
        broll_library,
        coverage_percent=coverage_percent,
        library_path=library_path,
    )

    if not placements:
        print("   No B-roll matches found")
        return

    # Generate Submagic JSON
    config = generate_submagic_json(video_url, placements, output_path)

    # Print summary
    print("\n" + "=" * 60)
    print("   PROCESSING COMPLETE")
    print("=" * 60)
    print(f"   Main video: {video_url[:50]}...")
    print(f"   Caption segments: {len(segments)}")
    print(f"   B-roll placements: {len(placements)}")
    print(f"   Output saved to: {output_path}")
    print("=" * 60)

    # Print placement details
    print("\n   B-Roll Placement Details:")
    print("-" * 60)
    for i, placement in enumerate(placements, 1):
        print(f"\n[{i}] {placement['filename']}")
        print(f"    Time: {placement['startTime']:.2f}s - {placement['endTime']:.2f}s ({placement['duration']:.2f}s)")
        print(f"    Score: {placement['similarity_score']:.2f}")
        print(f"    Context: \"{placement['matched_text']}\"")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Process video with B-roll matching (RAG pipeline)")
    parser.add_argument("--video-url", type=str, required=True, help="Main video URL")
    parser.add_argument("--captions", type=str, required=True, help="Path to captions file (.srt or .ass)")
    parser.add_argument("--coverage", type=float, default=40.0, help="Target B-roll coverage %% (default: 40)")
    parser.add_argument("--output", type=str, default="output_submagic.json", help="Output JSON file")
    parser.add_argument("--library", type=str, default="broll_library.json", help="B-roll library JSON")

    args = parser.parse_args()

    with open(args.captions, 'r', encoding='utf-8') as f:
        captions_text = f.read()

    process_video(
        video_url=args.video_url,
        captions_text=captions_text,
        captions_path=args.captions,
        coverage_percent=args.coverage,
        output_path=args.output,
        library_path=args.library
    )
