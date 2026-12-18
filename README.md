# CCTV Face Entry System

Registers people's faces (with consent), recognises them on a webcam / CCTV
stream / recorded video, and logs entry events to a database with a web
dashboard. Runs fully on your laptop; CPU only, no GPU or dlib needed.

```
camera / video ──► live.py ──► detect (YuNet) ─► track ─► embed (SFace) ─► match ─► entry log
                                                                              ▲
dashboard.py ◄── SQLite (people, embeddings, logs) ◄── registration ──────────┘
   (browser)        data/storage/ (face crops, snapshots - optionally encrypted)
```

| Module (from the plan) | Where it lives |
| --- | --- |
| 1 Face registration | `cctvface/registration.py`, `register_cli.py`, dashboard **Register** page |
| 2 Storage | `cctvface/storage.py` (private local store, Fernet encryption), `cctvface/db.py` |
| 3 Face recognition | `cctvface/face_engine.py`, `cctvface/gallery.py` (embeddings kept in memory) |
| 4 Live CCTV processing | `live.py`, `cctvface/pipeline.py` (tracker) |
| 5 Entry logging | `cctvface/pipeline.py` (confirm-then-log + cooldown), dashboard **Logs** page |

## 1. Setup (once)

Needs Python 3.10+.

**Windows (PowerShell or cmd)**
```bat
cd cctv_face_project
py -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python manage.py download-models
copy .env.example .env
```

**macOS / Linux**
```bash
cd cctv_face_project
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python manage.py download-models
cp .env.example .env
```

`download-models` fetches two small ONNX files from the official OpenCV model
zoo into `models/`. If it fails (e.g. a college network blocks GitHub),
download them in a browser and put them in `models/`:

- https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx
- https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx

**Check it works:**
```bash
pip install -r requirements-dev.txt
python manage.py selftest            # registers + recognises a sample face in a temp DB
python -m pytest -q                  # unit tests
```
You can also run the self-test on your own photo: `python manage.py selftest --image me.jpg`.

## 2. Run it

Open two terminals (activate `.venv` in both).

**Terminal 1 - dashboard**
```bash
python dashboard.py
```
Open http://127.0.0.1:5000

**Register people** - on the dashboard's *Register* page, type the name and
press **Start camera**. The page guides the person through 4 poses and takes
each photo automatically once the face is inside the oval and in position:

1. look straight at the camera
2. turn the head to their left
3. turn the head to their right
4. tilt the head up

Instructions are shown on screen and spoken aloud (untick *Speak
instructions* to mute). Then tick the consent box and press **Register**.

The same guided flow works from the terminal:
```bash
python register_cli.py --name "Asha Kumar" --webcam            # R = restart, Q = cancel
python register_cli.py --name "Asha Kumar" --images photos/asha/
```
Uploading photos is still possible under *Upload photos instead*.

**Terminal 2 - live recognition**
```bash
python live.py                        # laptop webcam
python live.py --source recording.mp4 # recorded CCTV video
python live.py --source "rtsp://user:pass@192.168.1.20:554/stream1" --camera-id gate-1
```
A window shows boxes and names (green = recognised, yellow = checking,
red = unknown). Press **Q** to stop. The dashboard's Overview page shows the
live frame and the latest events; people registered on the dashboard are
picked up by `live.py` within a few seconds - no restart needed.

> Tip: close the dashboard's webcam preview before starting `live.py` on the
> same webcam - most laptops let only one program use the camera at a time.

### Using cameras you can only see in viewing software (e.g. KVMS Pro)

If the camera stream can't be opened directly (no RTSP password), run the
project on the PC that shows the cameras and read the picture off its screen:

1. In KVMS Pro, double-click one camera so it fills most of the screen.
2. Run `python live.py --source screen`. After 3 seconds it takes a
   screenshot: drag a box around the camera picture and press ENTER. The area
   is remembered (`data/screen_region.json`); use `--pick-region` to choose
   again, or `--region x,y,width,height` to give it directly.
3. Keep the small preview window **outside** the chosen area (or use
   `--headless` and watch the dashboard), otherwise it captures itself.

Faces must be reasonably large in that area, so zoom the PTZ camera towards
the door and use one camera full-screen rather than the 4-camera grid.

## 3. How entry logging works

- Each face is followed across frames by a tracker (track #).
- A track is **confirmed** as a registered person after it matches them in
  `CCTV_CONFIRM_FRAMES` frames (default 3) - one lucky frame isn't enough.
- It is logged **once** as an `entry`; the same person isn't logged again
  for `CCTV_ENTRY_COOLDOWN` seconds (default 120), even if they leave and
  come back into view.
- A track that fails to match for `CCTV_UNKNOWN_FRAMES` frames (default 8) is
  an **unregistered visitor**. Its face is compared with earlier unregistered
  faces: the same person keeps the same ID (`V0001`, `V0002`, ...), otherwise a
  new ID is created. It is logged as `unknown` with the visitor ID and a
  snapshot, again at most once per cooldown period.
- Every log row records the camera ID and its location (`CCTV_CAMERA_LOCATION`,
  e.g. "Main entrance"), so the dashboard can say where and when someone was seen.

### Where is the data?

Everything is stored locally in the project's `data` folder:

| What | Where |
| --- | --- |
| Registered people (name, ID, consent, registration method) | `data/cctv.db`, table `persons` |
| Face templates (128-number embeddings) of registered people | `data/cctv.db`, table `face_samples` |
| Every entry / unregistered sighting (time, person or visitor, camera, location, match score) | `data/cctv.db`, table `entry_logs` |
| Unregistered visitors (V0001...) and their face template | `data/cctv.db`, table `visitors` |
| Face crops and snapshots (encrypted when `CCTV_STORAGE_KEY` is set) | `data/storage/faces/`, `data/storage/snapshots/` |

`cctv.db` is a single SQLite file: open it with "DB Browser for SQLite" to look
inside, or export logs from the dashboard (Entry logs, Export CSV). Older
databases are upgraded automatically the first time the new version starts,
and earlier "unknown" sightings are given visitor IDs from their snapshots.

## 3a. Registering someone who is not present (passport photo)

Dashboard: **Register a person, From a passport photo**. Upload one clear,
front-facing photo (up to 5 is better), enter the name, tick consent, press
**Register from photo**. Each photo is checked for a usable face as soon as
you choose it. The person is recognised the next time they pass a camera.

Command line: `python register_cli.py --name "Asha Kumar" --photo passport.jpg`

Tip: a single photo is weaker than the 4-angle camera registration. If the
person is later seen as "Unknown", register them again in front of the camera
when they are available, or add 2-3 more photos.

## 3b. Finding a person by photo

Dashboard: **Find by photo**. Upload any photo of a face. The system compares
it with every registered person **and** every unregistered visitor and shows:

- who it is (name, or visitor ID) and how closely it matches,
- how many times they were seen, first and last time, and the places,
- a timeline of every sighting with time, camera/location and snapshot.

If the photo matches an unregistered visitor, you can register them on the
spot; their earlier sightings then show their name. The uploaded photo is not
saved. Command line: `python manage.py search face.jpg`; API:
`curl -F photo=@face.jpg http://127.0.0.1:5000/api/search`.

The **Visitors** page lists every unregistered person the cameras have seen.

## 4. Tuning

All settings are in `.env` (see `.env.example`).

| Problem | Fix |
| --- | --- |
| Registered person shown as Unknown | Register 5 photos in the camera's real lighting; lower `CCTV_MATCH_THRESHOLD` slightly (e.g. 0.33) |
| Wrong person recognised | Raise `CCTV_MATCH_THRESHOLD` (e.g. 0.42) |
| Faces far from camera not detected | Lower `CCTV_MIN_FACE_SIZE`, raise `CCTV_FRAME_MAX_WIDTH` (slower) |
| Too slow | Lower `CCTV_FRAME_MAX_WIDTH` (e.g. 640) |
| Same person logged too often | Raise `CCTV_ENTRY_COOLDOWN` |
| Search by photo misses people / finds wrong people | Lower / raise `CCTV_SEARCH_THRESHOLD` (default 0.363) |
| One unregistered person gets several visitor IDs | Lower `CCTV_VISITOR_MATCH_THRESHOLD` (default 0.40) |
| Two different visitors share one ID | Raise `CCTV_VISITOR_MATCH_THRESHOLD` |
| Passport photo rejected as "face too small" | Use a larger scan, or lower `CCTV_MIN_PHOTO_FACE_SIZE` (default 60) |
| Registration won't accept the left/right turn | Lower `CCTV_POSE_TURN_MIN_YAW` (default 0.15 ≈ 20°; e.g. 0.12) |
| Registration won't accept "tilt up" | Lower `CCTV_POSE_UP_MIN_PITCH` (default 0.08 ≈ 15°; e.g. 0.06) |
| Keeps saying "Move closer" | Lower `CCTV_GUIDE_MIN_FACE` (default 0.25 of the frame height) |

The Register page shows live `yaw` / `pitch` numbers under the camera, which
help pick these values.

The similarity score of every entry is in the logs, which helps pick a threshold.

## 5. Admin commands

```bash
python manage.py people                    # list registered people
python manage.py delete P1A2B3C4D5         # remove someone + their face data
python manage.py export-logs logs.csv
python manage.py purge-snapshots --days 30 # enforce snapshot retention
python manage.py gen-key                   # key for encrypting stored images
python manage.py visitors                  # list unregistered visitors
python manage.py search face.jpg           # who is this, and where/when were they seen?
python manage.py backfill-visitors         # give older "unknown" logs a visitor ID
```

## 6. Privacy and security (please read)

Face images and embeddings are biometric data.

- Registration requires a consent confirmation; record how consent was given in the note field.
- Only the 112x112 aligned face crop is stored, not the full photo.
- Set `CCTV_STORAGE_KEY` (from `python manage.py gen-key`) **before registering anyone** to encrypt stored images at rest. Back the key up - without it they can't be read.
- Set `CCTV_DASHBOARD_PASSWORD`, and keep `CCTV_HOST=127.0.0.1` so the dashboard isn't reachable from the network.
- Run `purge-snapshots` regularly (or schedule it) to apply your retention period.
- Deleting a person removes their face samples; their past log rows remain (they are your attendance record) - export and clear `data/cctv.db` if those must go too.
- Put up notices where cameras record, and follow your institution's rules for recording people.

## 7. Moving to the HPC server later

The code is already split so the recognition backend can move:

1. Copy the project (without `.venv`, `data/`) to the server with Git or WinSCP, then create the venv there. Use `opencv-python-headless` instead of `opencv-python` on a server without a display.
2. Run `live.py --headless --source <recorded video or reachable stream>` as an approved job, or run `dashboard.py` with `CCTV_API_KEY` set and send frames to `POST /api/recognize`:
   ```bash
   curl -H "X-API-Key: YOUR_KEY" -F image=@frame.jpg http://127.0.0.1:5000/api/recognize
   ```
3. To see the server's dashboard on your laptop, keep it bound to 127.0.0.1 and use an SSH tunnel instead of opening the port. In PuTTY: *Connection → SSH → Tunnels*, source port `5000`, destination `127.0.0.1:5000`, *Add*, then connect and open http://127.0.0.1:5000 locally.
4. Swap `LocalStorage` for an S3 / institutional-storage class with the same `put_bytes`, `get_bytes`, `delete`, `save_image` methods if images must live in cloud storage.

## Project layout

```
cctv_face_project/
├── dashboard.py          web dashboard, registration UI, /api/recognize
├── live.py               camera / video recognition loop
├── register_cli.py       register from webcam or photo folder
├── manage.py             admin + self-test
├── cctvface/
│   ├── config.py         all settings (.env overrides)
│   ├── face_engine.py    YuNet detection + SFace embeddings
│   ├── gallery.py        in-memory matching
│   ├── registration.py   quality checks, consistency + duplicate checks, passport-photo registration
│   ├── search.py         find by photo, where/when timelines, visitor registration
│   ├── pose.py           head-pose checks for the 4-angle guided capture
│   ├── screen_capture.py read the camera picture off the screen (KVMS Pro)
│   ├── pipeline.py       tracker, entry/unknown decisions, drawing
│   ├── db.py             SQLite schema, queries, visitors, automatic upgrade
│   ├── storage.py        private (optionally encrypted) image storage
│   ├── model_files.py    model download
│   └── utils.py
├── templates/, static/   dashboard pages
├── tests/test_core.py
├── models/               ONNX files go here
└── data/                 created at runtime: cctv.db, storage/
```
