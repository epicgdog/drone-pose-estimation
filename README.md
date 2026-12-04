# Drone Pose Estimation
Using a DJI Tello Drone to estimate 3D poses live. 

## Demo:

https://drive.google.com/file/d/1GlePJSBsNQUn87vVD26X2ZX4zRpNtk25/view?usp=drive_link

### Current approach

Our approach involves using the flow matching model outlined in [FMPose3D](https://arxiv.org/abs/2602.05755) in order to lift from 2D poses to 3D poses live. 

We loaded YOLO11s-pose (`yolo11s-pose`) as our 2D pose estimator with a custom [One Euro filter](https://gery.casiez.net/1euro/) ([paper](https://doi.org/10.1145/2207676.2208639)) to smooth out poses.
The YOLO model was also pre compiled to CoreML (FP16), which runs on Apple's Neural Engine and is about 1.6x faster than the PyTorch model on the mps device. The 3D model also kept reloading into memory and slowed down inference, which was stopped in these changes. 

Next, we add people tracking with a PD controller and a feedforward yaw to keep the person in frame. I also went to a hackathon to develop a 
harness to train a better flow-matching model, in a separate repo: https://github.com/epicgdog/Flo. The model generated, as seen in the demo, was significantly better. 

Lastly, a basic frontend is created with an html file with threejs, served by fastapi to see the results of the tracker. 

## Architecture

The Tello is only a flying camera. A Mac on the Tello's Wi-Fi does all inference and control, sends RC commands back each frame, and streams everything to a local dashboard.

```mermaid
flowchart LR
    person(["Person"])

    subgraph tello["DJI Tello"]
        cam["Camera"]
        fc["Flight controller"]
    end

    subgraph mac["Mac (main.py)"]
        direction TB
        subgraph video["Video thread"]
            reader["Frame reader<br/>newest frame only"]
        end
        subgraph loop["Main loop, every frame"]
            gains["Pending gains"] --> yolo["YOLO11s-pose<br/>CoreML FP16, Neural Engine"]
            yolo -->|raw keypoints| measure["Measure<br/>torso cx, cy, size"]
            measure --> tracker["PersonTracker<br/>PD fb/ud, feedforward yaw"]
            tracker --> rc["send_rc_control"]
            rc --> csv[("FrameLog<br/>logs/track_*.csv")]
        end
        subgraph lift["Lift workers"]
            euro["One Euro filter"] --> slot["LatestSlot<br/>newest only"]
            slot --> flo["Flo, CPU"]
            slot --> fmp["FMPose3D, MPS"]
        end
        subgraph web["Web thread (live_view.py)"]
            server["LiveServer<br/>127.0.0.1:8000"]
        end
        reader --> yolo
        yolo -->|keypoints| euro
        measure -.->|torso found| slot
        flo --> publish["publish<br/>frame, 2D, 3D, cmd"]
        fmp --> publish
        publish --> server
    end

    dash["Dashboard (browser)<br/>web/index.html, three.js"]

    cam -.->|watches| person
    cam -->|"H.264 video, UDP 11111"| reader
    fc -->|"height, yaw state, UDP 8890"| tracker
    rc ==>|"RC lr, fb, ud, yaw, UDP 8889"| fc
    server -->|SSE /events| dash
    dash -->|"POST /control<br/>gains, lifters, land"| gains
```

- **Control never waits for 3D.** The main loop runs only YOLO and the controller. The 3D lifters read from newest-only slots, so a slow lift skips frames instead of delaying a command.
- **Control uses raw keypoints.** The One Euro filter only smooths what is shown and lifted, so it adds no lag to the drone.
- **Follow controller** (`tracker.py`): forward/back and up/down are PD controlled on torso size and height. Yaw is feedforward from the person's bearing rate, using the heading from one video latency ago (85 ms). It holds the last command through dropouts up to 0.3 s, hovers when the person is lost, and stays between 50 and 250 cm.
- **Dashboard** (`live_view.py`, `web/index.html`): live camera, 2D and 3D pose, commands, lifter switch, gain sliders and a land button. It only accepts control requests from its own origin.

## Setup

Needs a Mac (YOLO runs as CoreML on the Neural Engine, FMPose3D on MPS), [uv](https://docs.astral.sh/uv/), Node/npm and a DJI Tello.

Do these steps once, while you still have internet. The Tello's Wi-Fi has none.

1. **Python dependencies** (Python 3.12):
   ```sh
   uv sync
   ```
2. **three.js for the dashboard**, served locally from `node_modules/`:
   ```sh
   npm install
   ```
3. **YOLO pose weights.** Download `yolo11s-pose.pt` and export it to CoreML FP16. The result, `yolo11s-pose.mlpackage`, sits in the repo root and is gitignored:
   ```sh
   uv run --with "numpy<=2.3.5" --with coremltools python3 -c \
     "from ultralytics import YOLO; YOLO('yolo11s-pose.pt').export(format='coreml', half=True)"
   ```
4. **Flo lifter weights.** Copy `model.pt` from Flo (tag v6, `history/0040/model`) into `flo_model/`. It is gitignored. See [flo_model/README.md](flo_model/README.md).
5. **FMPose3D weights.** These come from Hugging Face. The app runs offline by default, so cache them once with any recorded video:
   ```sh
   HF_HUB_OFFLINE=0 uv run python3 main.py --video videos/<some>.mp4
   ```

### Run

Turn on the Tello, join its Wi-Fi, then:

```sh
uv run python3 main.py                       # take off and follow until ctrl+c
uv run python3 main.py --flight-s 60         # land after 60 s
uv run python3 main.py --lifters both        # start with Flo and FMPose3D side by side
uv run python3 main.py --video videos/x.mp4  # replay a recording, never flies, yaw stays 0
```

The dashboard opens at http://127.0.0.1:8000. Land from the dashboard (two clicks) or with ctrl+c in the terminal. Per-frame logs go to `logs/`.

### Calibrate (optional)

The yaw feedforward constants in `TrackerConfig` were measured on one drone. To measure your own:

```sh
uv run python3 calibrate.py rate    # spin test: RC yaw -> deg/s
uv run python3 calibrate.py sweep   # stand in front, drone swings left/right: video latency + camera FOV
uv run python3 calibrate.py fit logs/calib_*.csv   # redo the fit on saved logs
```
