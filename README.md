# AI B-Roll Automation System

Automatically match B-roll clips to video transcripts using a RAG pipeline (embedding retrieval + Gemini re-ranking), then generate Submagic JSON for automated editing.

## How It Works

1. **Upload & Annotate** (`broll_uploader.py`) — Upload B-roll videos to Submagic and generate structured annotations with Gemini (visual description, topic keywords, use-case phrases)
2. **Match & Place** (`script.py`) — Parse transcript captions, embed chunks + annotations with `BAAI/bge-small-en-v1.5`, retrieve top candidates, Gemini re-ranks for best contextual match
3. **Output** — Generates Submagic JSON with timed B-roll placements

## Setup

### 1. Install Dependencies

```bash
python -m venv venv

# Windows Git Bash
source venv/Scripts/activate
# Mac/Linux
source venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure API Keys

```bash
cp .env.example .env
```

Edit `.env`:
```
SUBMAGIC_API_KEY=your_submagic_api_key
GEMINI_API_KEY=your_gemini_api_key
```

- **Submagic:** [Dashboard](https://app.submagic.co/) > Settings > API
- **Gemini:** [Google AI Studio](https://makersuite.google.com/app/apikey)

### 3. Add B-Roll Videos

Place videos in the `videos/` folder. Supported: `.mp4`, `.mov`, `.avi`, `.mkv`, `.webm`, `.flv`, `.m4v`

## Usage

### Step 1: Build B-Roll Library

```bash
python broll_uploader.py
python broll_uploader.py --folder /path/to/videos --output my_library.json
```

Each video is uploaded to Submagic and annotated by Gemini with structured metadata (visual description, topic keywords, use-case phrases).

### Step 2: Fix/Re-annotate (optional)

```bash
# Re-annotate all clips with the updated prompt
python fix_annotations.py --force

# Only fix entries with errors
python fix_annotations.py
```

### Step 3: Match B-Roll to Video

```bash
python script.py --video-url "https://example.com/video.mp4" --captions transcript.srt
python script.py --video-url "https://example.com/video.mp4" --captions transcript.ass --coverage 50
```

**Options:**
| Flag | Default | Description |
|------|---------|-------------|
| `--video-url` | (required) | URL of the main video |
| `--captions` | (required) | Path to caption file (.srt or .ass) |
| `--coverage` | 40 | Target B-roll coverage percentage |
| `--output` | output_submagic.json | Output JSON path |
| `--library` | broll_library.json | B-roll library JSON path |

## RAG Matching Pipeline

1. **Parse captions** — Auto-detects .srt/.ass format
2. **Chunk transcript** — Combines segments into 5-10s semantic chunks, filters filler
3. **Embed & retrieve** — `BAAI/bge-small-en-v1.5` embeddings, top-5 candidates per chunk via cosine similarity
4. **Gemini re-rank** — Gemini Flash picks the best contextual match (or "none")
5. **Deduplicate** — Each B-roll clip used at most once
6. **Remove overlaps** — Higher-scoring placements kept, coverage recomputed

## Output Format

`broll_library.json`:
```json
[
  {
    "userMediaId": "cm123abc...",
    "filename": "office_worker.mp4",
    "duration": 12.5,
    "annotation": "VISUAL: Person typing on laptop...\nTOPICS: productivity, remote work\nUSE-CASES: \"working from home\", \"office productivity\"",
    "uploadedAt": "2025-12-30 14:23:10"
  }
]
```

`output_submagic.json`:
```json
{
  "videoUrl": "https://example.com/video.mp4",
  "items": [
    { "type": "user-media", "startTime": 3.32, "endTime": 7.77, "userMediaId": "cm123abc..." }
  ]
}
```

## Troubleshooting

- **"API key not found"** — Check `.env` exists with correct keys
- **"Upload failed"** — Verify Submagic API key and account credits
- **"Gemini processing failed"** — Check Gemini API key; try shorter clips
- **0 segments parsed** — Verify caption file format matches extension (.srt/.ass)
