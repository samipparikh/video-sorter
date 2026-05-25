#!/usr/bin/env python3
"""
Video Sorter — Splits home videos into clips sorted by faces and events.
Uses DeepFace for face clustering and Claude for scene classification.
Outputs sorted folders + an HTML viewer.
"""

import os
import sys
import json
import argparse
import base64
import subprocess
import shutil
from pathlib import Path
from collections import defaultdict

import cv2
import numpy as np
from deepface import DeepFace
from sklearn.cluster import DBSCAN
from tqdm import tqdm
from PIL import Image
import anthropic


def extract_frames(video_path, output_dir, interval_sec=2):
    """Extract frames from video at given interval."""
    os.makedirs(output_dir, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_interval = int(fps * interval_sec)

    frames = []
    frame_idx = 0

    pbar = tqdm(total=total_frames // frame_interval, desc="Extracting frames")
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % frame_interval == 0:
            timestamp = frame_idx / fps
            frame_path = os.path.join(output_dir, f"frame_{frame_idx:06d}.jpg")
            cv2.imwrite(frame_path, frame)
            frames.append({
                "path": frame_path,
                "frame_idx": frame_idx,
                "timestamp": timestamp,
            })
            pbar.update(1)

        frame_idx += 1

    pbar.close()
    cap.release()
    return frames


def detect_faces_in_frames(frames):
    """Detect and encode faces in all extracted frames using DeepFace."""
    all_face_data = []

    for frame_info in tqdm(frames, desc="Detecting faces"):
        try:
            results = DeepFace.represent(
                img_path=frame_info["path"],
                model_name="Facenet",
                detector_backend="opencv",
                enforce_detection=False,
            )
            for result in results:
                if result["face_confidence"] > 0.7:
                    facial_area = result["facial_area"]
                    all_face_data.append({
                        "encoding": np.array(result["embedding"]),
                        "location": (facial_area["y"], facial_area["x"] + facial_area["w"],
                                     facial_area["y"] + facial_area["h"], facial_area["x"]),
                        "frame": frame_info,
                    })
        except Exception:
            continue

    return all_face_data


def cluster_faces(face_data, tolerance=10.0):
    """Cluster face encodings into groups using DBSCAN."""
    if not face_data:
        return {}

    encodings = np.array([f["encoding"] for f in face_data])
    clustering = DBSCAN(eps=tolerance, min_samples=3, metric="euclidean").fit(encodings)

    clusters = defaultdict(list)
    for i, label in enumerate(clustering.labels_):
        if label == -1:
            continue
        clusters[label].append(face_data[i])

    return clusters


def save_face_thumbnail(face_data_item, output_path):
    """Save a cropped face thumbnail."""
    img = cv2.imread(face_data_item["frame"]["path"])
    top, right, bottom, left = face_data_item["location"]
    margin = 30
    h, w = img.shape[:2]
    top = max(0, top - margin)
    left = max(0, left - margin)
    bottom = min(h, bottom + margin)
    right = min(w, right + margin)
    face_img = img[top:bottom, left:right]
    cv2.imwrite(output_path, face_img)


def detect_scenes(video_path, threshold=30.0):
    """Detect scene changes based on frame difference."""
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)

    scenes = []
    prev_frame = None
    frame_idx = 0
    scene_start = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            if scene_start < frame_idx:
                scenes.append({
                    "start_frame": scene_start,
                    "end_frame": frame_idx,
                    "start_time": scene_start / fps,
                    "end_time": frame_idx / fps,
                })
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (21, 21), 0)

        if prev_frame is not None:
            diff = cv2.absdiff(prev_frame, gray)
            mean_diff = diff.mean()

            if mean_diff > threshold:
                scenes.append({
                    "start_frame": scene_start,
                    "end_frame": frame_idx,
                    "start_time": scene_start / fps,
                    "end_time": frame_idx / fps,
                })
                scene_start = frame_idx

        prev_frame = gray
        frame_idx += 1

    cap.release()

    # Merge very short scenes (< 2 sec)
    merged = []
    for scene in scenes:
        if merged and (scene["start_time"] - merged[-1]["end_time"]) < 0.1 and (scene["end_time"] - scene["start_time"]) < 2.0:
            merged[-1]["end_frame"] = scene["end_frame"]
            merged[-1]["end_time"] = scene["end_time"]
        else:
            merged.append(scene)

    return merged


def get_scene_frame(video_path, timestamp):
    """Get a single frame at a specific timestamp."""
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(timestamp * fps))
    ret, frame = cap.read()
    cap.release()
    if ret:
        return frame
    return None


def classify_scene_with_claude(frame, api_key):
    """Use Claude to classify a scene from a frame image."""
    _, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 60])
    img_b64 = base64.b64encode(buffer).decode('utf-8')

    client = anthropic.Anthropic(api_key=api_key)
    response = client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=100,
        messages=[{
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/jpeg",
                        "data": img_b64,
                    }
                },
                {
                    "type": "text",
                    "text": "Classify this home video frame into exactly ONE category. Respond with ONLY the category name, nothing else. Categories: birthday, wedding, holiday, outdoors, sports, cooking, pets, kids_playing, family_gathering, travel, celebration, everyday, other"
                }
            ]
        }]
    )

    return response.content[0].text.strip().lower()


def classify_scenes(video_path, scenes, api_key, sample_every=3):
    """Classify scenes using Claude, sampling every Nth scene to save API calls."""
    classifications = []

    scenes_to_classify = scenes[::sample_every] if len(scenes) > 20 else scenes

    for scene in tqdm(scenes_to_classify, desc="Classifying scenes"):
        mid_time = (scene["start_time"] + scene["end_time"]) / 2
        frame = get_scene_frame(video_path, mid_time)

        if frame is not None:
            try:
                category = classify_scene_with_claude(frame, api_key)
                scene["category"] = category
            except Exception as e:
                print(f"  Warning: classification failed ({e}), defaulting to 'other'")
                scene["category"] = "other"
        else:
            scene["category"] = "other"

        classifications.append(scene)

    # Fill in unclassified scenes with nearest classified neighbor
    classified_map = {s["start_frame"]: s.get("category", "other") for s in classifications}
    for scene in scenes:
        if "category" not in scene:
            nearest = min(classified_map.keys(), key=lambda k: abs(k - scene["start_frame"]))
            scene["category"] = classified_map[nearest]

    return scenes


def cut_clip(video_path, start_time, end_time, output_path):
    """Cut a clip from video using FFmpeg."""
    duration = end_time - start_time
    if duration < 1.0:
        duration = 1.0

    cmd = [
        "ffmpeg", "-y", "-ss", str(start_time),
        "-i", video_path,
        "-t", str(duration),
        "-c", "copy",
        "-avoid_negative_ts", "make_zero",
        output_path
    ]
    subprocess.run(cmd, capture_output=True)


def export_sorted_clips(video_path, scenes, face_clusters, frames, output_dir):
    """Export clips into sorted folders."""
    events_dir = os.path.join(output_dir, "events")
    faces_dir = os.path.join(output_dir, "faces")
    os.makedirs(events_dir, exist_ok=True)
    os.makedirs(faces_dir, exist_ok=True)

    # Export by event category
    print("\nExporting event clips...")
    for i, scene in enumerate(tqdm(scenes, desc="Cutting event clips")):
        cat = scene.get("category", "other")
        cat_dir = os.path.join(events_dir, cat)
        os.makedirs(cat_dir, exist_ok=True)

        clip_name = f"clip_{i:03d}_{scene['start_time']:.0f}s.mp4"
        cut_clip(video_path, scene["start_time"], scene["end_time"],
                 os.path.join(cat_dir, clip_name))

    # Export by face cluster
    print("\nExporting face clips...")
    for cluster_id, face_data_list in face_clusters.items():
        face_dir = os.path.join(faces_dir, f"person_{cluster_id}")
        os.makedirs(face_dir, exist_ok=True)

        # Save a representative face thumbnail
        save_face_thumbnail(face_data_list[0], os.path.join(face_dir, "face.jpg"))

        # Get unique timestamps for this person and cut clips
        timestamps = sorted(set(f["frame"]["timestamp"] for f in face_data_list))

        # Group nearby timestamps into clips
        clips = []
        clip_start = timestamps[0]
        clip_end = timestamps[0]
        for t in timestamps[1:]:
            if t - clip_end <= 4.0:
                clip_end = t
            else:
                clips.append((clip_start, clip_end))
                clip_start = t
                clip_end = t
        clips.append((clip_start, clip_end))

        for j, (start, end) in enumerate(clips):
            clip_name = f"clip_{j:03d}_{start:.0f}s.mp4"
            cut_clip(video_path, max(0, start - 1), end + 1,
                     os.path.join(face_dir, clip_name))

    return events_dir, faces_dir


def generate_html_viewer(output_dir, scenes, face_clusters):
    """Generate an HTML viewer for browsing results."""
    html_path = os.path.join(output_dir, "viewer.html")

    face_sections = ""
    for cluster_id, face_data_list in sorted(face_clusters.items()):
        face_thumb = f"faces/person_{cluster_id}/face.jpg"
        count = len(set(f["frame"]["timestamp"] for f in face_data_list))
        face_sections += f"""
        <div class="person-card">
            <img src="{face_thumb}" alt="Person {cluster_id}">
            <div class="person-info">
                <h3>Person {cluster_id}</h3>
                <p>{count} appearances</p>
                <a href="faces/person_{cluster_id}/">View clips</a>
            </div>
        </div>"""

    event_counts = defaultdict(int)
    for scene in scenes:
        event_counts[scene.get("category", "other")] += 1

    event_sections = ""
    for cat, count in sorted(event_counts.items(), key=lambda x: -x[1]):
        event_sections += f"""
        <div class="event-card">
            <h3>{cat.replace('_', ' ').title()}</h3>
            <p>{count} clips</p>
            <a href="events/{cat}/">View clips</a>
        </div>"""

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Video Sorter — Results</title>
    <style>
        * {{ margin: 0; padding: 0; box-sizing: border-box; }}
        body {{ font-family: system-ui, sans-serif; background: #1a1a2e; color: #fff; padding: 40px 20px; }}
        h1 {{ text-align: center; font-size: 2.5rem; margin-bottom: 10px; }}
        h2 {{ color: #4ecdc4; margin: 40px 0 20px; font-size: 1.5rem; }}
        .subtitle {{ text-align: center; color: #a0a0b0; margin-bottom: 40px; }}
        .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(200px, 1fr)); gap: 16px; }}
        .person-card, .event-card {{
            background: rgba(255,255,255,0.05);
            border: 1px solid rgba(255,255,255,0.1);
            border-radius: 12px;
            padding: 16px;
            text-align: center;
        }}
        .person-card img {{
            width: 80px; height: 80px; border-radius: 50%;
            object-fit: cover; margin-bottom: 12px;
            border: 2px solid #4ecdc4;
        }}
        .person-info h3, .event-card h3 {{ margin-bottom: 6px; }}
        .person-info p, .event-card p {{ color: #a0a0b0; font-size: 0.9rem; margin-bottom: 10px; }}
        a {{ color: #ff6b6b; text-decoration: none; font-weight: 600; }}
        a:hover {{ text-decoration: underline; }}
    </style>
</head>
<body>
    <h1>Video Sorter Results</h1>
    <p class="subtitle">Organized by faces and events</p>

    <h2>People ({len(face_clusters)} found)</h2>
    <div class="grid">{face_sections}</div>

    <h2>Events</h2>
    <div class="grid">{event_sections}</div>
</body>
</html>"""

    with open(html_path, "w") as f:
        f.write(html)

    return html_path


def main():
    parser = argparse.ArgumentParser(description="Sort home videos by faces and events")
    parser.add_argument("video", help="Path to video file (or directory of videos)")
    parser.add_argument("-o", "--output", default="./sorted_output", help="Output directory")
    parser.add_argument("--interval", type=float, default=2.0, help="Frame extraction interval in seconds (default: 2)")
    parser.add_argument("--face-tolerance", type=float, default=10.0, help="Face clustering tolerance (lower = stricter, default: 10.0)")
    parser.add_argument("--scene-threshold", type=float, default=30.0, help="Scene change threshold (default: 30)")
    parser.add_argument("--skip-classification", action="store_true", help="Skip Claude scene classification (just detect scenes)")
    args = parser.parse_args()

    video_path = os.path.abspath(args.video)
    output_dir = os.path.abspath(args.output)

    if not os.path.exists(video_path):
        print(f"Error: {video_path} does not exist")
        sys.exit(1)

    # Check for ffmpeg
    if shutil.which("ffmpeg") is None:
        print("Error: ffmpeg not found. Install with: brew install ffmpeg")
        sys.exit(1)

    # Check for API key if classification enabled
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not args.skip_classification and not api_key:
        print("Warning: ANTHROPIC_API_KEY not set. Skipping scene classification.")
        print("  Set it with: export ANTHROPIC_API_KEY=your-key")
        args.skip_classification = True

    # Handle directory of videos
    if os.path.isdir(video_path):
        videos = [os.path.join(video_path, f) for f in os.listdir(video_path)
                  if f.lower().endswith(('.mp4', '.mov', '.avi', '.mkv', '.m4v'))]
        if not videos:
            print("No video files found in directory")
            sys.exit(1)
        print(f"Found {len(videos)} videos")
    else:
        videos = [video_path]

    os.makedirs(output_dir, exist_ok=True)
    frames_dir = os.path.join(output_dir, ".frames")

    all_frames = []
    all_face_data = []
    all_scenes = []

    for video in videos:
        print(f"\n{'='*60}")
        print(f"Processing: {os.path.basename(video)}")
        print(f"{'='*60}")

        # Step 1: Extract frames
        vid_frames_dir = os.path.join(frames_dir, Path(video).stem)
        frames = extract_frames(video, vid_frames_dir, args.interval)
        print(f"  Extracted {len(frames)} frames")
        all_frames.extend(frames)

        # Step 2: Detect faces
        face_data = detect_faces_in_frames(frames)
        print(f"  Found {len(face_data)} face instances")
        all_face_data.extend(face_data)

        # Step 3: Detect scenes
        print("  Detecting scenes...")
        scenes = detect_scenes(video, args.scene_threshold)
        print(f"  Found {len(scenes)} scenes")

        # Step 4: Classify scenes
        if not args.skip_classification:
            scenes = classify_scenes(video, scenes, api_key)

        for s in scenes:
            s["video"] = video
        all_scenes.extend(scenes)

        # Step 5: Export clips
        vid_output = os.path.join(output_dir, Path(video).stem) if len(videos) > 1 else output_dir
        face_clusters = cluster_faces(all_face_data if len(videos) == 1 else [f for f in all_face_data if any(fr["path"].startswith(vid_frames_dir) for fr in [f["frame"]])], args.face_tolerance)
        export_sorted_clips(video, scenes, face_clusters, frames, vid_output)

    # Final face clustering across all videos
    if len(videos) > 1:
        print("\n\nClustering faces across all videos...")
        face_clusters = cluster_faces(all_face_data, args.face_tolerance)
        # Re-export combined face clips would go here for multi-video

    # Generate HTML viewer
    face_clusters = cluster_faces(all_face_data, args.face_tolerance)
    html_path = generate_html_viewer(output_dir, all_scenes, face_clusters)

    # Cleanup frames
    shutil.rmtree(frames_dir, ignore_errors=True)

    print(f"\n{'='*60}")
    print(f"Done! Output at: {output_dir}")
    print(f"  Faces found: {len(face_clusters)} people")
    print(f"  Scenes found: {len(all_scenes)} clips")
    print(f"  Viewer: {html_path}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
