# AI B-Roll Automation System

Automatically upload B-roll videos to Submagic, extract metadata, and generate semantic annotations using Google Gemini.

## Setup Instructions

### 1. Install Dependencies

Make sure you have **Python 3.9+** installed.

**Create virtual environment and install packages:**
```bash
# Create virtual environment
python -m venv venv

# Activate (Windows Git Bash/MSYS)
source venv/Scripts/activate

# Or activate (Windows CMD)
venv\Scripts\activate

# Or activate (Mac/Linux)
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Configure API Keys

1. Copy `.env.example` to `.env`:
   ```bash
   cp .env.example .env
   ```

2. Edit `.env` and add your API keys:
   ```
   SUBMAGIC_API_KEY=your_actual_submagic_api_key
   GEMINI_API_KEY=your_actual_gemini_api_key
   ```

**Where to get API keys:**
- **Submagic API Key:** [Submagic Dashboard](https://app.submagic.co/) → Settings → API
- **Gemini API Key:** [Google AI Studio](https://makersuite.google.com/app/apikey) (free tier available)

### 3. Add B-Roll Videos

Place your B-roll video files in the `videos/` folder (will be created automatically).

**Supported formats:** `.mp4`, `.mov`, `.avi`, `.mkv`, `.webm`, `.flv`, `.m4v`

## Usage

### Process B-Roll Library

Run the uploader to process all videos in the `videos/` folder:

```bash
python broll_uploader.py
```

**Custom folder:**
```bash
python broll_uploader.py --folder /path/to/your/videos
```

**Custom output file:**
```bash
python broll_uploader.py --output my_library.json
```

### What It Does

For each video file:
1. ✅ Extracts video duration using FFmpeg
2. ✅ Uploads to Submagic and receives `userMediaId`
3. ✅ Analyzes video content with Gemini Vision API
4. ✅ Generates semantic annotation (description, themes, use cases)
5. ✅ Saves metadata to `broll_library.json`

### Output Format

The script generates `broll_library.json` with this structure:

```json
[
  {
    "userMediaId": "cm123abc...",
    "filename": "office_worker.mp4",
    "duration": 12.5,
    "annotation": "Visual Description: Person typing on laptop...\nKey Themes: productivity, remote work, technology\nSuggested Use Cases: Software tutorials, corporate presentations",
    "uploadedAt": "2025-12-30 14:23:10"
  }
]
```

## Features

- **Crash Recovery:** Progress saved after each video (safe to interrupt and resume)
- **Skip Duplicates:** Won't re-process videos already in library
- **Rate Limiting:** 2-second delay between uploads to avoid API throttling
- **Error Handling:** Continues processing even if individual videos fail

## Troubleshooting

**"API key not found"**
- Check that `.env` file exists (not `.env.example`)
- Verify API keys are set correctly without quotes

**"Upload failed"**
- Check Submagic API key is valid
- Verify you have available credits in Submagic account
- Check file size (Submagic may have upload limits)

**"Gemini processing failed"**
- Verify Gemini API key is correct
- Check video format is supported (MP4 recommended)
- Try with a shorter video clip first

## Next Steps

Once your B-roll library is built, you can use it for:
- **Video processing script** (match B-rolls to main video transcripts)
- **Submagic JSON generation** (automated editing configurations)
- **Batch video production** (scale to 50+ videos/week)
