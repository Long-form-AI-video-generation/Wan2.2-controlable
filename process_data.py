
import json
import os
from pathlib import Path
from collections import defaultdict
import subprocess

def process_animeshooter_annotations(max_videos=None):
    """Process the AnimeShooter annotations and prepare for download.
    
    Args:
        max_videos: Maximum number of videos to process (None = all videos)
    """
    
    print("=" * 70)
    print("AnimeShooter Dataset Processor")
    print("=" * 70)
    
    # Path to JSON files
    annotations_dir = Path("data/animeshooter/annotations/video_scripts_with_ref_filtered_changed_keys")
    
    if not annotations_dir.exists():
        print(f"\n Directory not found: {annotations_dir}")
        return None, None
    
    print(f"\nFound annotations directory")
    
    # Find all JSON files
    json_files = list(annotations_dir.glob("*.json"))
    print(f" Found {len(json_files)} JSON annotation files")
    
    if len(json_files) == 0:
        print("\n No JSON files found!")
        return None, None
    
    # Limit number of files to process
    if max_videos is not None:
        json_files = json_files[:max_videos]
        print(f" Processing only first {max_videos} videos (for testing)")
    
    # Process all JSON files
    all_videos = []
    all_shots = []
    
    print(f"\n Processing {len(json_files)} annotations...")
    
    for i, json_file in enumerate(json_files):
        if (i + 1) % 10 == 0 or (i + 1) == len(json_files):
            print(f"  Processed {i + 1}/{len(json_files)} files...")
        
        try:
            with open(json_file, 'r', encoding='utf-8') as f:
                video_data = json.load(f)
            
            # Extract video-level info
            video_id = video_data.get('video ID', '')
            url = video_data.get('url', '')
            fps = video_data.get('fps', 24.0)
            
            if not video_id or not url:
                continue
            
            video_info = {
                'video_id': video_id,
                'url': url,
                'fps': fps,
                'num_segments': len(video_data.get('segments', [])),
                'json_file': json_file.name
            }
            all_videos.append(video_info)
            
            # Extract shot-level info
            segments = video_data.get('segments', [])
            
            for seg_idx, segment in enumerate(segments):
                story_script = segment.get('story script', {})
                shots = story_script.get('shots', [])
                
                for shot_idx, shot in enumerate(shots):
                    visual_annotation = shot.get('visual annotation', {})
                    
                    shot_info = {
                        'video_id': video_id,
                        'url': url,
                        'fps': fps,
                        'segment_idx': seg_idx,
                        'shot_idx': shot_idx,
                        'start_time': shot.get('start time', ''),
                        'end_time': shot.get('end time', ''),
                        'narrative_caption': visual_annotation.get('narrative_caption', ''),
                        'descriptive_caption': visual_annotation.get('descriptive caption', ''),
                        'main_characters': shot.get('main characters', []),
                        'scene': shot.get('scene', ''),
                        'segment_start_frame': segment.get('start frame index', 0),
                        'segment_end_frame': segment.get('end frame index', 0),
                    }
                    all_shots.append(shot_info)
        
        except Exception as e:
            print(f"\n  Error processing {json_file.name}: {e}")
            continue
    
    print(f"\n Processing complete!")
    
    # Print statistics
    print(f"\n Dataset Statistics:")
    print(f"  Total videos: {len(all_videos)}")
    print(f"  Total shots: {len(all_shots)}")
    if len(all_videos) > 0:
        print(f"  Average shots per video: {len(all_shots) / len(all_videos):.1f}")
    
    # Show sample captions
    if all_shots:
        print(f"\n Sample Captions (first 3 shots):")
        for i, shot in enumerate(all_shots[:3], 1):
            print(f"\n  Shot {i}:")
            print(f"    Video: {shot['video_id']}")
            print(f"    Time: {shot['start_time']} - {shot['end_time']}")
            print(f"    Narrative: {shot['narrative_caption'][:80]}...")
            if shot['descriptive_caption']:
                print(f"    Descriptive: {shot['descriptive_caption'][:80]}...")
    
    # Save processed data
    output_dir = Path("data/animeshooter")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save video URLs
    videos_file = output_dir / "video_urls.json"
    with open(videos_file, 'w', encoding='utf-8') as f:
        json.dump(all_videos, f, indent=2, ensure_ascii=False)
    print(f"\n Saved {len(all_videos)} video URLs to: {videos_file}")
    
    # Save shot metadata
    shots_file = output_dir / "shots_metadata.json"
    with open(shots_file, 'w', encoding='utf-8') as f:
        json.dump(all_shots, f, indent=2, ensure_ascii=False)
    print(f" Saved {len(all_shots)} shots metadata to: {shots_file}")
    
    return all_videos, all_shots


def download_videos(video_list, max_videos=10, output_dir="data/animeshooter/videos"):
    """Download videos using yt-dlp."""
    
    print("\n" + "=" * 70)
    print(f"Downloading Videos (max: {max_videos})")
    print("=" * 70)
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    successful = 0
    failed = 0
    
    for i, video in enumerate(video_list[:max_videos]):
        video_id = video['video_id']
        url = video['url']
        
        output_path = output_dir / f"{video_id}.mp4"
        
        if output_path.exists():
            print(f" [{i+1}/{max_videos}] {video_id} already exists")
            successful += 1
            continue
        
        print(f"\n [{i+1}/{max_videos}] Downloading {video_id}...")
        print(f"    URL: {url}")
        
        # yt-dlp command with quality settings
        cmd = [
    "python", "-m", "yt_dlp",
    "-f", "bestvideo[height<=720][ext=mp4]+bestaudio[ext=m4a]/best[height<=720]",
    "--merge-output-format", "mp4",
    "-o", str(output_path),
    "--no-warnings",
    url
]

        
        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=600  # 10 minute timeout per video
            )
            
            if result.returncode == 0 and output_path.exists():
                file_size = output_path.stat().st_size / (1024 * 1024)  # MB
                print(f" Downloaded successfully ({file_size:.1f} MB)")
                successful += 1
            else:
                print(f" Failed to download")
                if result.stderr:
                    print(f"    Error: {result.stderr[:200]}")
                failed += 1
        
        except subprocess.TimeoutExpired:
            print(f" Download timeout (>10 minutes)")
            failed += 1
        except Exception as e:
            print(f" Error: {e}")
            failed += 1
    
    print(f"\n" + "=" * 70)
    print(f"Download Summary:")
    print(f"   Successful: {successful}")
    print(f"  Failed: {failed}")
    print(f"   Videos saved to: {output_dir}")
    print("=" * 70)
    
    return successful, failed


def main():
    """Main workflow."""
    
    # Step 0: Ask how many videos to process
    print("\n" + "=" * 70)
    print("AnimeShooter Dataset Setup")
    print("=" * 70)
    print("\nHow many videos do you want to process?")
    print("  - Start small: 10 videos (recommended for testing)")
    print("  - Medium: 50-100 videos")
    print("  - All: press Enter (processes everything)")
    
    num_process = input("\nNumber of videos to process (default: 10): ").strip()
    
    if num_process == '':
        num_process = 10
    elif num_process.lower() == 'all':
        num_process = None
    else:
        try:
            num_process = int(num_process)
        except:
            print("Invalid input, using default: 10")
            num_process = 10
    
    # Step 1: Process annotations
    videos, shots = process_animeshooter_annotations(max_videos=num_process)
    
    if not videos:
        print("\n No videos found. Exiting.")
        return
    
    # Step 2: Ask about downloading
    print("\n" + "=" * 70)
    print("Download Videos")
    print("=" * 70)
    print(f"\nProcessed {len(videos)} videos")
   
    
    response = input("\nDownload videos now? (yes/no): ").strip().lower()
    
    if response in ['yes', 'y']:
        num_videos = input(f"How many videos to download? (default: {len(videos)}): ").strip()
        num_videos = int(num_videos) if num_videos.isdigit() else len(videos)
        
        download_videos(videos, max_videos=num_videos)
    else:
        print("\nSkipping download. You can download later by running:")
     
    
    print("\n" + "=" * 70)
    print("Setup Complete!")
    print("=" * 70)
   


if __name__ == "__main__":
    main()