# Video Sorter

A CLI tool that organizes home videos by faces and events. Uses DeepFace for face detection/clustering and Claude for scene classification.

## Features

- **Face clustering** — Detects faces across videos and groups clips by person
- **Scene detection** — Identifies scene changes and cuts clips automatically
- **Event classification** — Uses Claude to categorize scenes (birthday, travel, sports, etc.)
- **Deck tracker** — Shows which cards remain in the deck as they're drawn
- **HTML viewer** — Browse results in a visual web page
- **Sorted folders** — Clips organized into `faces/person_X/` and `events/category/`
- **Multi-video support** — Process a directory of videos at once

## Setup

```bash
git clone https://github.com/samipparikh/video-sorter.git
cd video-sorter
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
brew install ffmpeg  # macOS
```

## Usage

```bash
# Basic usage
python video_sorter.py /path/to/videos/ -o ./output/

# Single video
python video_sorter.py myvideo.mp4 -o ./output/

# Skip Claude classification (face sorting only)
python video_sorter.py /path/to/videos/ -o ./output/ --skip-classification

# With scene classification (requires API key)
export ANTHROPIC_API_KEY=your-key
python video_sorter.py /path/to/videos/ -o ./output/
```

## Options

| Flag | Default | Description |
|------|---------|-------------|
| `-o, --output` | `./sorted_output` | Output directory |
| `--interval` | `2.0` | Frame extraction interval in seconds |
| `--face-tolerance` | `10.0` | Face clustering tolerance (lower = stricter) |
| `--scene-threshold` | `30.0` | Scene change sensitivity |
| `--skip-classification` | off | Skip Claude scene classification |

## Output Structure

```
output/
├── faces/
│   ├── person_0/
│   │   ├── face.jpg          # Representative face thumbnail
│   │   ├── clip_000_12s.mp4
│   │   └── clip_001_45s.mp4
│   └── person_1/
│       └── ...
├── events/
│   ├── birthday/
│   ├── family_gathering/
│   └── outdoors/
└── viewer.html               # HTML viewer
```

## Requirements

- Python 3.10+ (3.12 recommended)
- ffmpeg
- ~500MB disk for model weights (downloaded on first run)
