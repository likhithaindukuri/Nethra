"""Run live recognition on a webcam, IP/RTSP CCTV stream or recorded video.

    python live.py                          # default camera from config (.env)
    python live.py --source 0               # laptop webcam
    python live.py --source rtsp://user:pass@192.168.1.20:554/stream1
    python live.py --source recording.mp4   # recorded CCTV footage
    python live.py --headless               # no window (servers / HPC)
    python live.py --source screen          # read the camera picture off the screen
                                            # (e.g. from KVMS Pro); asks you to pick the area once
    python live.py --source screen --pick-region   # choose the screen area again

Press Q or Esc in the window to stop.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2

from cctvface import config
from cctvface.db import Database
from cctvface.face_engine import FaceEngine
from cctvface.gallery import FaceGallery
from cctvface.pipeline import RecognitionPipeline, draw_results
from cctvface.storage import LocalStorage
from cctvface.utils import encode_jpeg, resize_max_width, write_atomic


def open_capture(source, region=None, pick=False):
    if source == "screen":
        from cctvface.screen_capture import ScreenCapture

        return ScreenCapture(region=region, pick=pick)
    cap = cv2.VideoCapture(source)
    if isinstance(source, str) and source.lower().startswith(("rtsp://", "http://", "https://")):
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # keep latency low on network streams
    return cap


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", help="webcam index, video file, stream URL, or 'screen'")
    ap.add_argument("--region", help="with --source screen: area to read as x,y,width,height")
    ap.add_argument("--pick-region", action="store_true", help="with --source screen: choose the area again")
    ap.add_argument("--camera-id", default=config.CAMERA_ID)
    ap.add_argument("--location", default=config.CAMERA_LOCATION,
                    help="where this camera is, shown in logs and search results (e.g. 'Main gate')")
    ap.add_argument("--headless", action="store_true", help="don't open a preview window")
    ap.add_argument("--max-width", type=int, default=config.FRAME_MAX_WIDTH)
    ap.add_argument("--realtime", action="store_true", help="for video files: play at the file's frame rate")
    args = ap.parse_args()

    source = config.camera_source(args.source) if args.source is not None else config.CAMERA_SOURCE
    region = None
    if args.region:
        from cctvface.screen_capture import parse_region

        try:
            region = parse_region(args.region)
        except ValueError as exc:
            raise SystemExit(str(exc))
    is_file = isinstance(source, str) and Path(source).exists()

    db = Database()
    storage = LocalStorage()
    try:
        engine = FaceEngine()
    except FileNotFoundError as exc:
        raise SystemExit(str(exc))
    gallery = FaceGallery(db)
    pipeline = RecognitionPipeline(engine, db, storage, gallery, camera_id=args.camera_id, location=args.location)
    if gallery.person_count == 0:
        print("[warn] nobody is registered yet - every face will be 'Unknown'. Register people first.")
    else:
        print(f"[info] {gallery.person_count} registered person(s) loaded")

    cap = open_capture(source, region, args.pick_region)
    if not cap.isOpened():
        raise SystemExit(f"Could not open video source: {source!r}")
    if source == "screen":
        print(f"[info] reading screen area x,y,w,h = {','.join(map(str, cap.region))} (using {cap.backend})")
        print("[info] keep the preview window OUTSIDE that area, or run with --headless")
        if not args.headless:  # small, movable window so it can sit beside the camera software
            cv2.namedWindow("CCTV face entry - press Q to quit", cv2.WINDOW_NORMAL)
            rw, rh = cap.region[2], cap.region[3]
            cv2.resizeWindow("CCTV face entry - press Q to quit", 640, max(120, int(640 * rh / rw)))
    file_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    print(f"[info] reading from {source!r} as camera '{args.camera_id}' ({args.location}). Press Q to quit.")

    failures, last_gallery_check, last_live_write = 0, 0.0, 0.0
    fps, fps_t, fps_n = 0.0, time.time(), 0
    try:
        while True:
            t0 = time.time()
            ok, frame = cap.read()
            if not ok:
                if is_file:
                    print("[info] end of video")
                    break
                failures += 1
                if failures >= 30:
                    print("[warn] stream lost, reconnecting...")
                    cap.release()
                    time.sleep(2)
                    cap = open_capture(source, region)
                    failures = 0
                continue
            failures = 0
            frame = resize_max_width(frame, args.max_width)

            now = time.time()
            if now - last_gallery_check > 3:  # pick up people registered from the dashboard
                last_gallery_check = now
                if gallery.refresh_if_changed():
                    print(f"[info] gallery reloaded: {gallery.person_count} person(s)")

            results, events = pipeline.process(frame, now)
            for e in events:
                stamp = time.strftime("%H:%M:%S", time.localtime(e["ts"]))
                if e["event_type"] == "entry":
                    print(f"[ENTRY]   {stamp}  {e['name']} ({e['person_id']})  sim={e['similarity']:.2f}  track #{e['track_id']}")
                else:
                    print(f"[UNKNOWN] {stamp}  unregistered visitor {e.get('visitor_id') or '-'}  track #{e['track_id']}")

            draw_results(frame, results)
            fps_n += 1
            if now - fps_t >= 1.0:
                fps, fps_t, fps_n = fps_n / (now - fps_t), now, 0
            cv2.putText(frame, f"{args.camera_id}  {fps:.1f} fps", (10, 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)

            if now - last_live_write > 0.5:  # the dashboard shows this frame
                write_atomic(config.LIVE_FRAME_PATH, encode_jpeg(frame, 75))
                last_live_write = now

            if not args.headless:
                cv2.imshow("CCTV face entry - press Q to quit", frame)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
            if is_file and args.realtime:
                time.sleep(max(0.0, 1.0 / file_fps - (time.time() - t0)))
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        if not args.headless:
            cv2.destroyAllWindows()
        config.LIVE_FRAME_PATH.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
