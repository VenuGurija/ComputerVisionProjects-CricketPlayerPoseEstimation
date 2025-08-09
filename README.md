# 🏏 AthleteRise – AI-Powered Cricket Cover Drive Analysis

This project analyzes a cricket player's **cover drive** using **pose estimation**, biomechanical metrics, and comparison with a reference "ideal" cover drive video. It also **automatically detects the bat–ball contact frame**.

Built using:
- [Mediapipe](https://github.com/google/mediapipe) for pose detection
- [OpenCV](https://opencv.org/) for video frame extraction and annotation
- [Streamlit](https://streamlit.io/) for the web UI
- [yt-dlp](https://github.com/yt-dlp/yt-dlp) for video downloads

---

##  Features
- **Upload a cricket video** (MP4) or use a YouTube link
- **Pose estimation** for each frame
- **Biomechanical metrics**:
  - Elbow angle
  - Spine lean
  - Head–knee alignment
- **Scoring system** (footwork, balance, bat swing, follow-through)
- **Compare** against an "ideal" reference video
- **Automatically detect and highlight** bat–ball contact frame
- Save **annotated frames** and a **feedback report (JSON)**

---

##  Project Structure
AthleteRise_Coverdrive/
│
├── analyze_youtube_shot.py # Core functions for video download, frame extraction, pose analysis
├── app.py # Streamlit UI
├── environment.yml # Conda environment definition
├── README.md # This file
├── downloads/ # Downloaded videos
├── output/
│ ├── frames/ # Extracted frames
│ ├── annotated/ # Frames with pose drawings
│ ├── feedback.json # Biomechanical analysis report
│ └── feedback_contact_frame.txt # Detected contact frame filename