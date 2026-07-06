import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import rankdata
from skimage.filters import threshold_otsu
import sys
import os
import json
import multiprocessing
from functools import partial
from tqdm import tqdm
import math

try:
    import pandas as pd
    PANDAS_AVAILABLE = True
except ImportError:
    PANDAS_AVAILABLE = False

# =========================================================
# File I/O Helpers
# =========================================================

def load_lvb_entries(json_path: str = "/mnt/storage/LongVideoHaystack/.cache/huggingface/longvideobench/lvb_val.json"):
    """
    LongVideoBench JSON 파일에서 엔트리 리스트를 로드합니다.
    """
    def _read_json_robust(path: str):
        if not os.path.exists(path):
            raise FileNotFoundError(f"입력 파일을 찾을 수 없습니다: {path}")
        file_size = os.path.getsize(path)
        if file_size == 0:
            raise ValueError(f"입력 파일이 비어 있습니다: {path}")

        last_decode_error = None
        for enc in ["utf-8", "utf-8-sig", "latin-1"]:
            try:
                with open(path, "r", encoding=enc) as f:
                    text = f.read()
                break
            except UnicodeDecodeError as e:
                last_decode_error = e
                text = None
        else:
            try:
                import chardet  # type: ignore
                with open(path, "rb") as fb:
                    raw = fb.read()
                detected = chardet.detect(raw)
                enc = detected.get("encoding")
                if not enc:
                    raise UnicodeDecodeError("unknown", b"", 0, 1, "encoding detection failed")
                text = raw.decode(enc, errors="strict")
            except Exception as e:
                raise UnicodeDecodeError(
                    "unknown", b"", 0, 1,
                    f"Failed to decode file. Last error: {last_decode_error or e}"
                )

        stripped = text.strip()
        if not stripped:
            raise ValueError(f"입력 파일이 비어 있거나 공백만 포함합니다: {path}")

        if stripped[0] == '[':
            return json.loads(stripped)

        if stripped[0] == '{':
            obj = json.loads(stripped)
            return [obj]

        entries = []
        for ln in stripped.splitlines():
            s = ln.strip()
            if not s: continue
            if s.startswith('//'): continue
            try:
                entries.append(json.loads(s))
            except json.JSONDecodeError as e:
                raise json.JSONDecodeError(
                    f"지원하지 않는 JSON 형식이거나 손상된 파일일 수 있습니다: {path}", s, e.pos
                ) from e
        if entries:
            return entries

        raise json.JSONDecodeError(f"JSON/JSONL 형식이 아닙니다: {path}", stripped[:50], 0)

    return _read_json_robust(json_path)

def get_video_id_from_entry(entry: dict) -> str:
    """Video ID 우선순위: videoID > video_id > videoId > video > vid > id"""
    for key in ["videoID", "video_id", "videoId", "video", "vid", "id"]:
        val = entry.get(key)
        if val is not None and str(val) != "":
            return str(val)
    return ""

def _to_jsonable(obj):
    """np.ndarray/np.generic/pandas types를 JSON 직렬화 가능 형태로 변환 (재귀)."""
    if isinstance(obj, dict):
        return {_to_jsonable(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, np.generic):
        val = obj.item()
        if isinstance(val, float) and (math.isnan(val) or math.isinf(val)):
            return None
        return val
    if isinstance(obj, np.ndarray):
        return _to_jsonable(obj.tolist())
    if PANDAS_AVAILABLE:
        pd = __import__('pandas')
        if hasattr(obj, 'to_pydatetime'):
            return str(obj)
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    return obj

# =========================================================
# Sampling Class
# =========================================================

class ProActiveSampler:
    """
    Optimized Pro-Active Video Keyframe Sampler (Score-Only Version)
    """
    
    def __init__(self):
        pass

    # Module 1: Dynamic Perona-Malik with Savitzky-Golay
    def perona_malik_smooth_1d(self, signal, n_iter=20, kappa=None, gamma=0.1, use_savgol_prefilter=True):
        from scipy.signal import savgol_filter
        
        u = signal.astype(np.float64)
        
        if use_savgol_prefilter and len(u) >= 7:
            window_length = min(7, len(u) if len(u) % 2 == 1 else len(u) - 1)
            if window_length >= 3:
                u = savgol_filter(u, window_length=window_length, polyorder=2)
        
        if kappa is None:
            gradients = np.abs(np.diff(u))
            if len(gradients) > 0 and np.max(gradients) > 1e-9:
                kappa = np.percentile(gradients, 90)
                kappa = max(kappa, 1e-6)
            else:
                kappa = 0.15
        
        inv_kappa_sq = 1.0 / (kappa ** 2)
        
        for _ in range(n_iter):
            dx_east = u[1:] - u[:-1]
            c_east = np.exp(-(dx_east ** 2) * inv_kappa_sq)
            flow = c_east * dx_east
            u[1:-1] += gamma * (flow[1:] - flow[:-1])
            
        return u

    # Module 2: Rosin's Unimodal Thresholding
    def rosin_threshold(self, scores, n_bins=256):
        scores = np.asarray(scores).flatten()
        if len(scores) == 0: return 0.5
        
        hist, bin_edges = np.histogram(scores, bins=n_bins, range=(0, 1))
        bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
        
        peak_idx = np.argmax(hist)
        peak_x = bin_centers[peak_idx]
        peak_y = hist[peak_idx]
        
        non_zero_bins = np.where(hist > 0)[0]
        if len(non_zero_bins) == 0: return 0.5
        last_idx = non_zero_bins[-1]
        last_x = bin_centers[last_idx]
        last_y = hist[last_idx]
        
        if peak_idx >= last_idx:
            return np.percentile(scores, 90)
        
        A = last_y - peak_y
        B = -(last_x - peak_x)
        C = (last_x - peak_x) * peak_y - (last_y - peak_y) * peak_x
        
        distances = np.zeros(n_bins)
        norm = np.sqrt(A**2 + B**2)
        if norm < 1e-9:
            return np.percentile(scores, 90)
        
        for i in range(peak_idx, last_idx + 1):
            x = bin_centers[i]
            y = hist[i]
            distances[i] = np.abs(A * x + B * y + C) / norm
        
        threshold_idx = np.argmax(distances)
        threshold = bin_centers[threshold_idx]
        
        return threshold

    def local_adaptive_threshold(self, scores, window_size=60, alpha=1.5):
        scores = np.asarray(scores).flatten()
        n = len(scores)
        local_thresholds = np.zeros(n)
        half_window = window_size // 2
        
        for i in range(n):
            start = max(0, i - half_window)
            end = min(n, i + half_window)
            window = scores[start:end]
            mu = np.mean(window)
            sigma = np.std(window)
            local_thresholds[i] = mu + alpha * sigma
        
        return local_thresholds

    def get_adaptive_candidates(self, scores, window_size=60, alpha=1.0, top_k=5):
        scores = np.asarray(scores).flatten()
        n = len(scores)
        
        try:
            global_thresh = self.rosin_threshold(scores)
            local_thresh = self.local_adaptive_threshold(scores, window_size, alpha)
            
            global_mask = scores >= global_thresh
            local_mask = scores >= local_thresh
            threshold_indices = np.where(global_mask | local_mask)[0]
            
        except Exception as e:
            print(f"Threshold Error: {e}, falling back to Top-{top_k}")
            global_thresh = 0.0
            local_thresh = np.zeros(n)
            threshold_indices = np.array([], dtype=int)
        
        effective_k = min(top_k, n)
        if effective_k > 0:
            top_k_indices = np.argpartition(scores, -effective_k)[-effective_k:]
        else:
            top_k_indices = np.array([], dtype=int)
        
        final_candidates = np.union1d(threshold_indices, top_k_indices)
        return final_candidates.astype(int), global_thresh, local_thresh

    # Module 3: MMR Selection (Temporal Aware)
    def select_temporal_mmr(self, candidate_indices, scores, max_frames=32, lambda_param=0.6, sigma=15.0):
        """
        Temporal MMR Selection.
        Video Feature가 없을 때, 시간적 거리(Temporal Distance)를 이용하여 Diversity를 확보합니다.
        
        Args:
            candidate_indices: 후보 프레임 인덱스 배열
            scores: 전체 프레임의 점수 배열
            max_frames (k): 선택할 프레임 수
            lambda_param: 0~1 사이 값. 클수록 점수(Relevance) 중시, 작을수록 다양성(Diversity) 중시.
            sigma: 시간적 유사도 감쇄 파라미터. (프레임 간격이 이 값보다 가까우면 페널티가 큼)
        """
        # 후보가 k보다 적으면 그냥 반환
        if len(candidate_indices) <= max_frames:
            return sorted(candidate_indices)

        selected = []
        candidates = list(candidate_indices)
        
        # 반복적으로 MMR 점수가 가장 높은 프레임 선택
        while len(selected) < max_frames and candidates:
            best_idx = -1
            best_mmr_score = -float('inf')

            for cand_idx in candidates:
                relevance = scores[cand_idx]
                
                # 이미 선택된 프레임들과의 최대 유사도(Redundancy) 계산
                if not selected:
                    redundancy = 0
                else:
                    # 시간적 유사도: 거리가 가까울수록 1에 가까움 (Gaussian Kernel)
                    # Sim(i, j) = exp( - (dist^2) / (2 * sigma^2) )
                    sims = [math.exp(-((cand_idx - sel_idx)**2) / (2 * sigma**2)) for sel_idx in selected]
                    redundancy = max(sims)

                # MMR 식: Lambda * Relevance - (1-Lambda) * Redundancy
                mmr_score = lambda_param * relevance - (1 - lambda_param) * redundancy

                if mmr_score > best_mmr_score:
                    best_mmr_score = mmr_score
                    best_idx = cand_idx
            
            # 선택된 프레임 등록 및 후보에서 제거
            selected.append(best_idx)
            candidates.remove(best_idx)

        return sorted(selected)


# =========================================================
# Visualization Helper
# =========================================================
def save_visualization(entry, scores, output_dir, frame_indices, selected_indices, thresholds=None):
    try:
        os.makedirs(output_dir, exist_ok=True)
        video_id = get_video_id_from_entry(entry)
        question_id = entry.get('question_idx', str(entry.get('video_idx', 'unknown')))
        question = entry.get('question', '')
        
        plt.figure(figsize=(16, 6))
        plt.plot(scores, color='blue', linewidth=1.5, label='BLIP Score')

        if thresholds:
            global_thresh, local_thresh_arr = thresholds
            plt.axhline(y=global_thresh, color='gray', linestyle='--', alpha=0.6, label=f'Global Thresh ({global_thresh:.2f})')
            if local_thresh_arr is not None and len(local_thresh_arr) == len(scores):
                plt.plot(local_thresh_arr, color='purple', linestyle='--', alpha=0.6, linewidth=1, label='Local Adaptive Thresh')

        if len(selected_indices) > 0:
             plt.scatter(selected_indices, 
                       [scores[i] for i in selected_indices],
                       color='orange', marker='o', s=50, zorder=4, 
                       label=f'Selected ({len(selected_indices)})', edgecolors='darkorange')
             
             for idx in selected_indices:
                 plt.axvline(x=idx, color='orange', linewidth=1, linestyle=':', alpha=0.5)

        q_text = question[:80] + "..." if len(question) > 80 else question
        plt.title(f"Video: {video_id} | Q: {q_text}", fontsize=12, fontweight='bold')
        plt.xlabel("Score Index (Mapped to Frames)")
        plt.ylabel("Score")
        plt.ylim(0, 1.1)
        plt.legend(loc='upper right')
        plt.grid(alpha=0.3)
        plt.tight_layout()
        
        save_path = os.path.join(output_dir, f"{question_id}.png")
        plt.savefig(save_path, dpi=100)
        plt.close()
    except Exception as e:
        print(f"Error visualizing {entry.get('question_idx')}: {e}")

# =========================================================
# Worker Function for Multiprocessing
# =========================================================
def process_single_entry(entry_data, k, round_to_int, sort_by_score=False, visualize=False, visualization_dir=None):
    """
    Worker function that runs in a separate process.
    entry_data: (entry, blip_scores, frame_indices)
    """
    entry, blip_scores, frame_indices = entry_data
    
    try:
        # Validate data integrity
        n_scores = len(blip_scores)
        n_frames = len(frame_indices)
        
        if n_scores != n_frames:
            n_min = min(n_scores, n_frames)
            blip_scores = blip_scores[:n_min]
            frame_indices = frame_indices[:n_min]
        
        raw_clip_scores = np.array(blip_scores)
        # Normalize scores to 0-1
        raw_clip_scores = np.clip(raw_clip_scores, 0, 1)
        
        # 3. Run Advanced Sampler Pipeline
        sampler = ProActiveSampler()
        
        # Step 1: Dynamic Perona-Malik smoothing
        pm_scores = sampler.perona_malik_smooth_1d(raw_clip_scores) 
        
        # Step 2: Hybrid thresholding
        candidates, global_thresh, local_thresh_arr = sampler.get_adaptive_candidates(pm_scores)
        
        # Ensure candidates is not empty
        if len(candidates) == 0:
            candidates = np.argsort(raw_clip_scores)[-k:]
        
        # Step 3: MMR Selection (Replaced Top-K)
        # lambda_param: Relevance(0.6) vs Diversity(0.4)
        # sigma: Temporal distance sensitivity
        selected_indices = sampler.select_temporal_mmr(
            candidates, 
            pm_scores, 
            max_frames=k,
            lambda_param=0.6,
            sigma=15.0 
        )

        if sort_by_score:
            # Sort by score ascending (larger score at the back)
            selected_indices = sorted(selected_indices, key=lambda x: pm_scores[x])
        else:
            # Sort by temporal order (index) - Default behavior
            selected_indices = sorted(selected_indices)
        
        # 4. Map to Real Frame Indices
        mapped_frames = [frame_indices[idx] for idx in selected_indices]
            
        entry["frame_idx"] = mapped_frames
        entry["frame_num"] = len(mapped_frames)
        entry["use_topk"] = False # Flag changed to False (using MMR)

        if visualize and visualization_dir:
            save_visualization(entry, pm_scores, visualization_dir, frame_indices, selected_indices, thresholds=(global_thresh, local_thresh_arr))
        
    except Exception as e:
        print(f"Error processing {entry.get('video_idx', 'unknown')}: {e}")
        entry["frame_idx"] = []
        
    return entry


# =========================================================
# Optimized Main Processor
# =========================================================
def process_lvb_dataset_parallel(
    input_json_path="/mnt/storage/LongVideoHaystack/.cache/huggingface/longvideobench/lvb_val.json",
    output_json_path="/mnt/storage/LongVideoHaystack/include_frame_idx.json",
    blip_score_path="/mnt/storage/LongVideoHaystack/AKS/outscores/longvideobench/blip/scores.json",
    frames_json_path="/mnt/storage/LongVideoHaystack/AKS/outscores/longvideobench/blip/frames.json",
    k=32,
    round_to_int=True,
    sort_by_score=False,
    max_entries=None,
    num_workers=16,
    visualize=False,
    visualization_dir="/mnt/storage/LongVideoHaystack/visualize"
):
    """
    Main processor using precomputed scores and frame indices.
    """
    # 1. Load Data
    print(f"📂 Loading entries from {input_json_path}...")
    entries = load_lvb_entries(input_json_path)
    if max_entries:
        entries = entries[:max_entries]

    # 2. Load Precomputed BLIP Scores and Frames
    print(f"⚡ Loading precomputed BLIP scores from {blip_score_path}...")
    with open(blip_score_path, "r") as f:
        all_blip_scores = json.load(f)
        
    print(f"🎞️ Loading precomputed Frame Indices from {frames_json_path}...")
    with open(frames_json_path, "r") as f:
        all_frame_indices = json.load(f)
        
    # Validation
    if len(all_blip_scores) != len(entries):
        print(f"⚠️ Warning: Mismatch in entries ({len(entries)}) vs scores ({len(all_blip_scores)}).")
    
    if len(all_blip_scores) != len(all_frame_indices):
        print(f"⚠️ Critical Warning: Scores count ({len(all_blip_scores)}) != Frames count ({len(all_frame_indices)}). Please check data integrity.")

    # 4. Prepare Args
    worker_args = []
    # Zip together entries, scores, and frames
    for entry, b_scores, f_indices in zip(entries, all_blip_scores, all_frame_indices):
        worker_args.append((entry, b_scores, f_indices))
        
    # 5. Parallel Processing
    print(f"🔥 Processing {len(worker_args)} items using {num_workers} workers...")
    
    worker_fn = partial(
        process_single_entry,
        k=k,
        round_to_int=round_to_int,
        sort_by_score=sort_by_score,
        visualize=visualize,
        visualization_dir=visualization_dir
    )
    
    augmented_entries = []
    
    with multiprocessing.Pool(processes=num_workers) as pool:
        for result in tqdm(pool.imap(worker_fn, worker_args), total=len(worker_args), desc="Sampling Videos (MMR)"):
            augmented_entries.append(result)
            
    # 6. Save
    print(f"💾 Saving results to {output_json_path}...")
    safe_augmented = [_to_jsonable(e) for e in augmented_entries]
    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(safe_augmented, f, ensure_ascii=False)
        
    print(f"✅ Done! Output saved to {output_json_path}")
    return output_json_path


if __name__ == "__main__":
    from datetime import datetime
    timestamp = datetime.now().strftime("%m%d%H%M")
    output_path = f"/mnt/storage/LongVideoHaystack/include_frame_idx_MMR_{timestamp}.json"
    
    # Configure paths
    input_entries = "/mnt/storage/LongVideoHaystack/.cache/huggingface/egoschema/test.json"
    scores_path = "/mnt/storage/LongVideoHaystack/AKS/outscores/egoschema/blip/scores.json"
    frames_path = "/mnt/storage/LongVideoHaystack/AKS/outscores/egoschema/blip/frames.json"
    
    process_lvb_dataset_parallel(
        input_json_path=input_entries,
        output_json_path=output_path,
        blip_score_path=scores_path,
        frames_json_path=frames_path,
        k=8,
        max_entries=None,
        num_workers=min(multiprocessing.cpu_count(), 32),
        visualize=False 
    )