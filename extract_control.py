#this code is supposed to do 
#1. fetch videos with their shot data
#2. extract shots based on the video id
#3. extract depth , edge and motion vectors for each shot
import json
import cv2
import numpy as np
import torch
from pathlib import Path
from tqdm import tqdm
import warnings

def load_midas_model(device='cuda'):
    #load depth extractor model
    print("Loading MiDaS model...")
    model_type = "DPT_Large"
    midas = torch.hub.load("intel-isl/MiDaS", model_type)
    midas.to(device)
    midas.eval()
    
    midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms")
    transform = midas_transforms.dpt_transform
    
    print(f"✓ MiDaS {model_type} loaded on {device}")
    return midas, transform


def extract_depth(frame, model, transform, device='cuda', target_size=(360, 640)):
    """Extract depth with spatial downsampling"""
    
    # Original depth extraction
    input_batch = transform(frame).to(device)
    with torch.no_grad():
        prediction = model(input_batch)
        prediction = torch.nn.functional.interpolate(
            prediction.unsqueeze(1),
            size=target_size,  # ← Resize to 360p instead of original
            mode="bicubic",
            align_corners=False,
        ).squeeze()
    
    depth_map = prediction.cpu().numpy()
    depth_map = (depth_map - depth_map.min()) / (depth_map.max() - depth_map.min())
    depth_map = (depth_map * 255).astype(np.uint8)
    
    return depth_map


def extract_edges(frame):
    """Extract edges using Canny edge detection."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 100, 200)
    return edges


def extract_optical_flow(prev_frame, curr_frame):
    """Extract optical flow between two frames."""
    prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
    curr_gray = cv2.cvtColor(curr_frame, cv2.COLOR_BGR2GRAY)
    
    flow = cv2.calcOpticalFlowFarneback(
        prev_gray, curr_gray, None,
        pyr_scale=0.5, levels=3, winsize=15,
        iterations=3, poly_n=5, poly_sigma=1.2,
        flags=0
    )
    
    # Visualize flow
    mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
    hsv = np.zeros((*prev_frame.shape[:2], 3), dtype=np.uint8)
    hsv[..., 0] = ang * 180 / np.pi / 2
    hsv[..., 1] = 255
    hsv[..., 2] = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX)
    flow_vis = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    
    return flow, flow_vis


def process_single_shot(video_path, shot, output_dir, midas_model, midas_transform, 
                       device='cuda', sample_rate=4, target_size=(360, 640)):
    """Process shot and extract control metrics - OPTIMIZED VERSION"""
    video_id = shot['video_id']
    shot_idx = shot['shot_id']
    start_frame = shot['segment_start_frame']
    end_frame = shot['segment_end_frame']
    num_frames = end_frame - start_frame
    
    output_path = Path(output_dir) / video_id
    output_path.mkdir(parents=True, exist_ok=True) 
    
    # Open video ONCE, outside the loop
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"  ❌ Failed to open video: {video_path}")
        return False
    
    # Collect all frames in memory-efficient arrays
    depth_maps = []
    edge_maps = []
    flow_maps = []
    
    prev_frame = None
    
    # Calculate which frames to process
    frames_to_process = list(range(0, num_frames, sample_rate))
    pbar = tqdm(total=len(frames_to_process), desc=f"Shot {shot_idx}", unit="frame")
    
    # Process ONLY sampled frames
    for frame_offset in frames_to_process:
        # Seek to specific frame
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame + frame_offset)
        ret, frame = cap.read()
        if not ret:
            break
        
        # Resize frame once for all extractions
        frame_resized = cv2.resize(frame, target_size[::-1])  # (W, H) - OpenCV uses (W, H)
        
        # Extract depth - already returns uint8, no need for float16
        depth_map = extract_depth(frame_resized, midas_model, midas_transform, device)
        depth_maps.append(depth_map)  # Keep as uint8 (you already normalize to 0-255)
        
        # Extract edges - store as bool (8x smaller than uint8)
        edges = extract_edges(frame_resized)
        edge_maps.append(edges > 0)  # Convert to boolean
        
        # Extract optical flow
        if prev_frame is not None:
            flow, _ = extract_optical_flow(prev_frame, frame_resized)
            flow_maps.append(flow.astype(np.float16))  # Half precision
        
        prev_frame = frame_resized.copy()
        pbar.update(1)
    
    pbar.close()
    cap.release()  # Close video ONCE at the end
    
    # Save as compressed NPZ (all controls in ONE file per shot)
    np.savez_compressed(
        output_path / f"shot_{shot_idx}_controls.npz",
        depth=np.stack(depth_maps),
        edges=np.stack(edge_maps),
        flow=np.stack(flow_maps) if flow_maps else np.array([]),
        metadata=np.array([{
            'sample_rate': sample_rate,
            'target_size': target_size,
            'original_frames': num_frames
        }], dtype=object)
    )
    
    return True

def process_dataset(video_dir, shot_dir,output_dirc,device,sample_rate=4):
    #this function takes videos and shot data and extract their shot data
    #load metadata
    with open(shot_dir, 'r') as f:
        all_shots = json.load(f)
    #catagorize shot by video id
    from collections import defaultdict
    shots_by_video = defaultdict(list)
    for shot in all_shots:
        shots_by_video[shot['video_id']].append(shot)

    midas_model, midas_transform = load_midas_model(device)
  
    for video_idx, (video_id, shots) in enumerate(shots_by_video.items(), 1):
        output_path = Path(output_dirc) / video_id
        if output_path.exists():
            print(f"  ✓ Directory exists for {video_id}, skipping {len(shots)} shots")
            
            continue

        video_path = Path(video_dir) / f"{video_id}.mp4"
        if not video_path.exists():
            print(f"  ⚠️ Video not found: {video_path}")
            print(f"  Skipping {len(shots)} shots")
            total_failed += len(shots)
            continue
        
        for shot in shots:
            process_single_shot(video_path,shot,output_dirc,midas_model,midas_transform,sample_rate=sample_rate)
        

def main():
    SHOTS_METADATA = "data/animeshooter/shots_metadata.json"
    VIDEOS_DIR = "data/animeshooter/videos"
    OUTPUT_DIR = "data/animeshooter/control_signals"
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


    process_dataset(video_dir=VIDEOS_DIR,shot_dir=SHOTS_METADATA, output_dirc=OUTPUT_DIR, sample_rate=4, device=DEVICE)
    


if __name__ =="__main__":
    main()