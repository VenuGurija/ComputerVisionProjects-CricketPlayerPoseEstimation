"""
analyze_youtube_shot.py

Reusable functions:
 - download_video: (optional) uses yt-dlp to download a video
 - extract_frames: extract frames from any video
 - build_reference_from_video: process an 'ideal' video and save reference landmarks + annotated frames
 - analyze_poses_from_frames: pose estimation, metrics, scoring, contact detection
 - helper utilities
All functions are top-level and import-safe for use in Streamlit app.
"""

import os
import cv2
import subprocess
import math
import json
from typing import List, Dict, Optional, Tuple

import mediapipe as mp

# ---------- Constants ----------
KEYPOINTS_TO_USE = [
    mp.solutions.pose.PoseLandmark.NOSE,
    mp.solutions.pose.PoseLandmark.LEFT_SHOULDER,
    mp.solutions.pose.PoseLandmark.RIGHT_SHOULDER,
    mp.solutions.pose.PoseLandmark.LEFT_ELBOW,
    mp.solutions.pose.PoseLandmark.RIGHT_ELBOW,
    mp.solutions.pose.PoseLandmark.LEFT_WRIST,
    mp.solutions.pose.PoseLandmark.RIGHT_WRIST,
    mp.solutions.pose.PoseLandmark.LEFT_HIP,
    mp.solutions.pose.PoseLandmark.RIGHT_HIP,
    mp.solutions.pose.PoseLandmark.LEFT_KNEE,
    mp.solutions.pose.PoseLandmark.RIGHT_KNEE,
    mp.solutions.pose.PoseLandmark.LEFT_ANKLE,
    mp.solutions.pose.PoseLandmark.RIGHT_ANKLE,
]

# ---------- MediaPipe setup ----------
mp_drawing = mp.solutions.drawing_utils
mp_pose = mp.solutions.pose


# ----------------- Utilities -----------------
def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def download_video(video_url: str, output_path: str = "downloads/cover_drive.mp4") -> str:
    """
    Download using yt-dlp. Optional - keep for convenience.
    """
    ensure_dir(os.path.dirname(output_path) or ".")
    cmd = ["yt-dlp", "-f", "mp4", "-o", output_path, video_url]
    print("Running:", " ".join(cmd))
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"yt-dlp failed: {result.stderr}")
    return output_path


def extract_frames(video_path: str, frame_dir: str = "output/frames", every_nth_frame: int = 5) -> List[str]:
    """
    Extract frames from video and return list of saved filenames (sorted).
    """
    ensure_dir(frame_dir)
    cap = cv2.VideoCapture(video_path)
    frame_count = 0
    saved_files = []
    while True:
        success, frame = cap.read()
        if not success:
            break
        if frame_count % every_nth_frame == 0:
            fname = os.path.join(frame_dir, f"frame_{frame_count}.jpg")
            cv2.imwrite(fname, frame)
            saved_files.append(fname)
        frame_count += 1
    cap.release()
    saved_files.sort()
    return saved_files


# ----------------- Pose helpers -----------------
def get_landmark_coords(landmark, w: int, h: int) -> Tuple[int, int]:
    """Convert normalized landmark to pixel coords."""
    return int(landmark.x * w), int(landmark.y * h)


def calculate_angle(a: Tuple[int, int], b: Tuple[int, int], c: Tuple[int, int]) -> float:
    """Angle at point b formed by points a-b-c in degrees."""
    ab = (a[0] - b[0], a[1] - b[1])
    cb = (c[0] - b[0], c[1] - b[1])
    dot = ab[0] * cb[0] + ab[1] * cb[1]
    mag_ab = math.hypot(ab[0], ab[1])
    mag_cb = math.hypot(cb[0], cb[1])
    if mag_ab * mag_cb == 0:
        return 0.0
    cosv = max(-1.0, min(1.0, dot / (mag_ab * mag_cb)))
    return math.degrees(math.acos(cosv))


def score_shot_metrics(metrics: Dict[str, float]) -> Dict[str, int]:
    """Heuristic scoring mapping metrics to 0-10 integers."""
    scores = {}
    align = metrics.get("head_knee_alignment_px", 1000)
    if align < 20:
        scores["footwork"] = 10
    elif align < 40:
        scores["footwork"] = 8
    elif align < 60:
        scores["footwork"] = 6
    else:
        scores["footwork"] = 4

    spine = metrics.get("spine_lean_angle", 0.0)
    if 10 <= spine <= 25:
        scores["balance"] = 10
    elif 5 <= spine <= 30:
        scores["balance"] = 8
    else:
        scores["balance"] = 5

    elbow = metrics.get("elbow_angle", 0.0)
    if 150 <= elbow <= 170:
        scores["bat_swing"] = 10
    elif 130 <= elbow < 150:
        scores["bat_swing"] = 8
    else:
        scores["bat_swing"] = 5

    scores["head_position"] = scores["footwork"]
    scores["follow_through"] = 10 if 140 <= elbow <= 170 else 7
    return scores


# ----------------- Reference builder -----------------
def build_reference_from_video(reference_video_path: str,
                               ref_frame_dir: str = "reference/frames",
                               ref_annotated_dir: str = "reference/annotated",
                               ref_landmarks_path: str = "reference/landmarks.json",
                               every_nth_frame: int = 5) -> Dict[str, Dict]:
    """
    Process a reference (ideal) video: extract frames, run pose, save annotated images
    and a JSON of normalized landmarks per frame. Returns the saved landmarks dict.
    """
    ensure_dir(ref_frame_dir)
    ensure_dir(ref_annotated_dir)
    frames = extract_frames(reference_video_path, frame_dir=ref_frame_dir, every_nth_frame=every_nth_frame)

    pose = mp_pose.Pose(static_image_mode=True, min_detection_confidence=0.5)
    ref_landmarks = {}

    for fpath in sorted(frames):
        image = cv2.imread(fpath)
        h, w = image.shape[:2]
        results = pose.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        fname = os.path.basename(fpath)
        if results.pose_landmarks:
            lm = results.pose_landmarks.landmark
            # store normalized coords for selected keypoints
            kp = {}
            for k in KEYPOINTS_TO_USE:
                kp_name = k.name
                landmark = lm[k.value]
                kp[kp_name] = {"x": float(landmark.x), "y": float(landmark.y), "z": float(landmark.z)}
            ref_landmarks[fname] = kp

            # save annotated image
            annotated = image.copy()
            mp_drawing.draw_landmarks(annotated, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)
            cv2.imwrite(os.path.join(ref_annotated_dir, fname), annotated)
        else:
            ref_landmarks[fname] = None

    pose.close()

    ensure_dir(os.path.dirname(ref_landmarks_path) or ".")
    with open(ref_landmarks_path, "w") as f:
        json.dump(ref_landmarks, f, indent=2)

    return ref_landmarks


# ----------------- Main analysis -----------------
def analyze_poses_from_frames(frame_dir: str = "output/frames",
                              annotated_dir: str = "output/annotated",
                              report_path: str = "output/feedback.json",
                              reference_landmarks_path: Optional[str] = None):
    """
    Analyze frames: pose detection, compute metrics, score, contact detection.
    If reference_landmarks_path is provided (reference/landmarks.json), compute per-frame similarity.
    Saves annotated frames, feedback.json and feedback_contact_frame.txt (if found).
    """
    ensure_dir(annotated_dir)
    ensure_dir(os.path.dirname(report_path) or ".")

    # load reference landmarks if any
    ref_landmarks = {}
    if reference_landmarks_path and os.path.exists(reference_landmarks_path):
        with open(reference_landmarks_path) as f:
            ref_landmarks = json.load(f)
        print(f"Loaded {len(ref_landmarks)} reference frames from {reference_landmarks_path}")

    pose = mp_pose.Pose(static_image_mode=True, min_detection_confidence=0.5)
    feedback_report = {}
    wrist_x_positions = []    # (filename, x, y)
    frames_files = sorted([f for f in os.listdir(frame_dir) if f.lower().endswith(".jpg")])

    # First pass: detect poses and basic metrics and store wrist positions
    for fname in frames_files:
        fpath = os.path.join(frame_dir, fname)
        image = cv2.imread(fpath)
        h, w = image.shape[:2]
        results = pose.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        fb = {}

        if results.pose_landmarks:
            lm = results.pose_landmarks.landmark
            try:
                # key coords using .value
                rs = get_landmark_coords(lm[mp_pose.PoseLandmark.RIGHT_SHOULDER.value], w, h)
                re = get_landmark_coords(lm[mp_pose.PoseLandmark.RIGHT_ELBOW.value], w, h)
                rw = get_landmark_coords(lm[mp_pose.PoseLandmark.RIGHT_WRIST.value], w, h)
                ls = get_landmark_coords(lm[mp_pose.PoseLandmark.LEFT_SHOULDER.value], w, h)
                lh = get_landmark_coords(lm[mp_pose.PoseLandmark.LEFT_HIP.value], w, h)
                rh = get_landmark_coords(lm[mp_pose.PoseLandmark.RIGHT_HIP.value], w, h)
                lk = get_landmark_coords(lm[mp_pose.PoseLandmark.LEFT_KNEE.value], w, h)
                nose = get_landmark_coords(lm[mp_pose.PoseLandmark.NOSE.value], w, h)

                elbow_angle = calculate_angle(rs, re, rw)
                spine_angle = calculate_angle(ls, lh, rh)
                head_knee_dx = abs(nose[0] - lk[0])

                fb["elbow_angle"] = round(elbow_angle, 2)
                fb["spine_lean_angle"] = round(spine_angle, 2)
                fb["head_knee_alignment_px"] = int(head_knee_dx)
                fb["scores"] = score_shot_metrics(fb)

                # store wrist pos for contact detection
                wrist_x_positions.append((fname, rw[0], rw[1]))

                # annotate and save (basic)
                annotated = image.copy()
                mp_drawing.draw_landmarks(annotated, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)
                cv2.imwrite(os.path.join(annotated_dir, fname), annotated)

            except Exception as e:
                fb["error"] = str(e)
        else:
            fb["error"] = "No landmarks detected"
        feedback_report[fname] = fb

    pose.close()

    # ---------------- Contact detection (using wrist speed drop heuristic) ----------------
    contact_frame = None
    if wrist_x_positions:
        speeds = []
        # compute per-frame wrist speed (euclidean) between consecutive sampled frames
        for i in range(1, len(wrist_x_positions)):
            _, x0, y0 = wrist_x_positions[i - 1]
            fname_i, x1, y1 = wrist_x_positions[i]
            speed = math.hypot(x1 - x0, y1 - y0)
            speeds.append((wrist_x_positions[i][0], speed))

        # compute accel (difference of speeds)
        accels = []
        for i in range(1, len(speeds)):
            prev_speed = speeds[i - 1][1]
            cur_speed = speeds[i][1]
            accel = cur_speed - prev_speed
            accels.append((speeds[i][0], accel))

        # find largest negative accel (biggest drop in speed) -> candidate for contact
        if accels:
            most_negative = min(accels, key=lambda x: x[1])  # smallest accel
            contact_frame = most_negative[0]

    if contact_frame:
        # annotate contact frame image to highlight
        contact_img_path = os.path.join(annotated_dir, contact_frame)
        if os.path.exists(contact_img_path):
            img = cv2.imread(contact_img_path)
            h, w = img.shape[:2]
            # Put a red border and text
            cv2.rectangle(img, (0, 0), (w - 1, h - 1), (0, 0, 255), 8)
            cv2.putText(img, "CONTACT", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 0, 255), 4)
            cv2.imwrite(contact_img_path, img)
        # write contact frame to file
        with open(report_path.replace(".json", "_contact_frame.txt"), "w") as f:
            f.write(contact_frame)

    # ---------------- Reference comparison ----------------
    if ref_landmarks:
        # For each user frame, compute similarity to best matching reference frame
        # Similarity metric: average Euclidean distance of selected normalized keypoints
        def compute_frame_similarity(user_landmarks: Dict, ref_landmarks_dict: Dict) -> Tuple[str, float]:
            """Find best ref frame and return (ref_fname, score) where score is normalized similarity (lower = more similar)."""
            best_ref = None
            best_score = float("inf")
            for ref_fname, ref_kp in ref_landmarks_dict.items():
                if ref_kp is None:
                    continue
                # compare only if both have same keypoints
                total = 0.0
                count = 0
                for k in KEYPOINTS_TO_USE:
                    kname = k.name
                    if user_landmarks.get(kname) is None or ref_kp.get(kname) is None:
                        continue
                    ux, uy = user_landmarks[kname]["x"], user_landmarks[kname]["y"]
                    rx, ry = ref_kp[kname]["x"], ref_kp[kname]["y"]
                    total += math.hypot(ux - rx, uy - ry)
                    count += 1
                if count == 0:
                    continue
                avg = total / count
                if avg < best_score:
                    best_score = avg
                    best_ref = ref_fname
            return best_ref, best_score

        # Build user normalized landmarks per frame (re-run pose quickly to produce normalized coords)
        pose = mp_pose.Pose(static_image_mode=True, min_detection_confidence=0.5)
        user_norm_landmarks = {}
        for fname in frames_files:
            fpath = os.path.join(frame_dir, fname)
            image = cv2.imread(fpath)
            h, w = image.shape[:2]
            results = pose.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            if results.pose_landmarks:
                lm = results.pose_landmarks.landmark
                kp = {}
                for k in KEYPOINTS_TO_USE:
                    l = lm[k.value]
                    kp[k.name] = {"x": float(l.x), "y": float(l.y)}
                user_norm_landmarks[fname] = kp
            else:
                user_norm_landmarks[fname] = None
        pose.close()

        # load reference landmarks (they are normalized)
        ref_kp_dict = ref_landmarks  # already loaded above
        for fname, user_kp in user_norm_landmarks.items():
            if not user_kp:
                feedback_report[fname]["comparison"] = None
                continue
            best_ref_fname, avg_dist = compute_frame_similarity(user_kp, ref_kp_dict)
            # convert avg_dist (normalized coords) to similarity percentage (1 - normalized_distance / max_possible)
            # max possible distance between two normalized points is sqrt(2) ~ 1.414
            similarity_pct = max(0.0, 100.0 * (1.0 - (avg_dist / 1.41421356)))
            feedback_report[fname]["comparison"] = {
                "best_ref_frame": best_ref_fname,
                "avg_normalized_distance": round(avg_dist, 4),
                "similarity_percent": round(similarity_pct, 2)
            }

    # Save report
    with open(report_path, "w") as f:
        json.dump(feedback_report, f, indent=2)

    print(f"Analysis complete. Saved feedback to {report_path}")
    if contact_frame:
        print("Detected contact frame:", contact_frame)
    return {
        "report_path": report_path,
        "contact_frame": contact_frame
    }
