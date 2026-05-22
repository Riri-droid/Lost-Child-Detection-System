# Lost Child Detection System

This project is a real-time video analysis application designed to detect and track a specific person (a "lost child") in CCTV footage using computer vision. It leverages the YOLOv8 object detection model and the ByteTrack tracking algorithm, all wrapped in a user-friendly Streamlit web interface.

## Features

- **Real-time Object Detection**: Utilizes the powerful YOLOv8 model to detect people in video streams.
- **Object Tracking**: Employs the ByteTrack algorithm to assign and maintain a unique ID for each detected person across frames.
- **Target Profiling**: Allows the operator to define a target profile for the person of interest based on:
  - Upper and lower clothing color.
  - Backpack color.
  - Approximate size, age, and gender.
  - A free-text description for more detailed matching.
- **Alert System**: Automatically captures snapshots and can be configured to send alerts (e.g., via Twilio) when the tracked person is lost for a specified duration.
- **Web-Based UI**: A simple and interactive interface built with Streamlit that allows for easy configuration and monitoring.
- **Flexible Configuration**: Easily adjust parameters like model confidence, IoU threshold, and tracker settings through the UI.

## How It Works

1.  **Input**: The system takes a video stream as input (either from an uploaded file or a local path).
2.  **Detection**: The YOLOv8 model processes each frame to detect all people present.
3.  **Tracking**: The ByteTrack algorithm tracks each detected person, assigning them a persistent ID.
4.  **Matching**: The system compares the defined target profile against the tracked individuals to find a match.
5.  **State Monitoring**: Once a target is identified, the system monitors their state:
    - **Acquired**: The target is being actively tracked.
    - **Reacquiring**: The target was lost and the system is trying to find them again.
    - **Lost**: The target has been missing for a configurable number of frames, triggering an alert.
6.  **Output**: The processed video stream is displayed in the web UI with bounding boxes and tracking information. Snapshots and alerts are generated as needed.

## Project Structure

```
.
├── app/
│   ├── alerts.py         # Manages alert notifications (e.g., Twilio)
│   ├── color_matcher.py  # Logic for matching clothing colors
│   ├── main.py           # The main Streamlit application UI and logic
│   ├── requirements.txt  # Python dependencies
│   ├── tracker.py        # Core LostChildTracker class
│   ├── ui.py             # UI components for Streamlit
│   └── utils.py          # Utility functions and data structures
├── models/               # (Optional) Place for additional models
├── outputs/              # Directory for saving snapshots and other outputs
│   └── uploads/
├── videos/               # Sample video files
├── .gitignore            # Files to be ignored by Git
├── main.py               # Main entry point to launch the Streamlit app
└── yolov8n.pt            # The default YOLOv8 model file
```

### Prerequisites

- Python 3.8 or newer
- `pip` for package installation

### Installation

1.  **Clone the repository:**
    ```bash
    git clone <your-repository-url>
    cd <repository-directory>
    ```

2.  **Create and activate a virtual environment (recommended):**
    ```bash
    python -m venv .venv
    source .venv/bin/activate  # On Windows, use: .venv\Scripts\activate
    ```

3.  **Install the required dependencies:**
    ```bash
    pip install -r app/requirements.txt
    ```

### Running the Application

To start the Streamlit web server, run the main entry point script:

```bash
python main.py
```

This will launch the application in your default web browser.

From the sidebar, you can:
-   Load a video file.
-   Adjust detection and tracking parameters.
-   Define the profile of the person you want to track.
-   Start and stop the tracking process.