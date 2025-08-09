"""
app.py - Streamlit UI for the AthleteRise Cover Drive Analyzer.

Features:
 - Upload video
 - Optionally upload a reference 'ideal' video (or use previously built reference)
 - Run analysis and display annotated frames
 - Show detected bat-ball contact frame
 - Show per-frame comparison (similarity %) vs reference
"""

import streamlit as st
import os
import json
from analyze_youtube_shot import (
    extract_frames,
    analyze_poses_from_frames,
    build_reference_from_video,
    download_video,
    ensure_dir,
)

st.set_page_config(page_title="AthleteRise Cover Drive Analyzer", layout="wide")
st.title("🏏 AthleteRise — Cover Drive Analyzer")

ensure_dir("uploads")
ensure_dir("output/frames")
ensure_dir("output/annotated")
ensure_dir("reference/frames")
ensure_dir("reference/annotated")

with st.sidebar:
    st.header("Options")
    every_nth = st.number_input("Extract every Nth frame", min_value=1, max_value=30, value=5)
    use_reference_file = st.checkbox("Use existing reference landmarks (reference/landmarks.json)", value=False)
    build_new_reference = st.checkbox("Upload & build reference from an 'ideal' video", value=False)
    st.markdown("---")
    st.markdown("**How to use**\n\n1. (Optional) Build reference by uploading an ideal cover-drive video.\n2. Upload your shot video and press Analyze.\n3. View annotated frames, detected contact frame, and comparison scores.")


# --- Reference building ---
if build_new_reference:
    ref_file = st.file_uploader("Upload reference (ideal) video (MP4)", type=["mp4"], key="ref")
    if ref_file:
        ref_path = "reference/uploaded_reference.mp4"
        with open(ref_path, "wb") as f:
            f.write(ref_file.read())
        st.info("Processing reference video (this may take a while)...")
        build_reference_from_video(ref_path,
                                   ref_frame_dir="reference/frames",
                                   ref_annotated_dir="reference/annotated",
                                   ref_landmarks_path="reference/landmarks.json",
                                   every_nth_frame=every_nth)
        st.success("Reference built and saved to reference/landmarks.json")

# --- Main: upload user video ---
uploaded = st.file_uploader("Upload your cricket shot (MP4)", type=["mp4"], key="main")

if uploaded:
    video_path = "uploads/uploaded_video.mp4"
    with open(video_path, "wb") as f:
        f.write(uploaded.read())
    st.success("Video uploaded ✅")

    if st.button("Analyze"):
        st.info("Running analysis — this may take a few minutes depending on video length & frame sampling...")
        # extract frames
        extract_frames(video_path, frame_dir="output/frames", every_nth_frame=every_nth)

        reference_landmarks_path = "reference/landmarks.json" if (use_reference_file or os.path.exists("reference/landmarks.json")) else None
        analysis = analyze_poses_from_frames(frame_dir="output/frames",
                                             annotated_dir="output/annotated",
                                             report_path="output/feedback.json",
                                             reference_landmarks_path=reference_landmarks_path)
        st.success("Analysis complete ✅")

        # show detected contact frame
        contact_txt = "output/feedback_contact_frame.txt"
        contact_frame = None
        if os.path.exists(contact_txt):
            with open(contact_txt) as f:
                contact_frame = f.read().strip()

        col1, col2 = st.columns([1, 1])
        with col1:
            st.header("🏏 Detected Contact Frame")
            if contact_frame and os.path.exists(f"output/annotated/{contact_frame}"):
                st.image(f"output/annotated/{contact_frame}", use_column_width=True)
                st.write(f"**{contact_frame}**")
            else:
                st.write("No contact frame confidently detected.")

        with col2:
            st.header("📄 Summary / Top frames")
            # Show top 3 frames by bat_swing or by similarity if reference exists
            with open("output/feedback.json") as f:
                data = json.load(f)

            # convert to list and sort by similarity or composite score
            items = []
            for fname, info in data.items():
                s = 0.0
                if info.get("scores"):
                    s = info["scores"].get("bat_swing", 0) + info["scores"].get("balance", 0)
                similarity = info.get("comparison", {}).get("similarity_percent", None)
                items.append((fname, s, similarity or 0))

            # if reference present sort by similarity
            if reference_landmarks_path:
                items.sort(key=lambda x: x[2], reverse=True)  # similarity percent desc
            else:
                items.sort(key=lambda x: x[1], reverse=True)

            top = items[:6]
            for t in top:
                st.write(f"**{t[0]}** — score-composite: {t[1]}, similarity%: {round(t[2],2)}")

        # show annotated frames with side-by-side comparison (if reference exists)
        st.header("🖼️ Annotated Frames")
        annotated_files = sorted(os.listdir("output/annotated"))
        for fname in annotated_files:
            cols = st.columns([2, 1])
            with cols[0]:
                st.image(os.path.join("output/annotated", fname), caption=fname, use_column_width=True)
            with cols[1]:
                # show JSON info
                with open("output/feedback.json") as f:
                    dat = json.load(f)
                st.json(dat.get(fname, {}))

        # If reference is available, show side-by-side best matches for a few frames
        if reference_landmarks_path:
            st.header("🔁 Side-by-side comparison with best-matching reference frames")
            with open("output/feedback.json") as f:
                dat = json.load(f)
            # pick a few frames with best similarity
            frames_sorted = sorted(dat.items(), key=lambda x: (x[1].get("comparison", {}).get("similarity_percent") or 0), reverse=True)
            sample = frames_sorted[:6]
            for fname, info in sample:
                if not info.get("comparison"):
                    continue
                best_ref = info["comparison"]["best_ref_frame"]
                user_img = os.path.join("output/annotated", fname)
                ref_img = os.path.join("reference/annotated", best_ref) if best_ref else None
                cols = st.columns(2)
                with cols[0]:
                    st.image(user_img, caption=f"User: {fname}", use_column_width=True)
                with cols[1]:
                    if ref_img and os.path.exists(ref_img):
                        st.image(ref_img, caption=f"Reference: {best_ref}", use_column_width=True)
                    else:
                        st.write("Reference frame not available for display.")
