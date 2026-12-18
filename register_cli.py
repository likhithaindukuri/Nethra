"""Register a person from the command line.

    python register_cli.py --name "Asha Kumar" --webcam
    python register_cli.py --name "Asha Kumar" --images photos/asha/
    python register_cli.py --name "Asha Kumar" --images a.jpg b.jpg c.jpg --consent
    python register_cli.py --name "Asha Kumar" --photo passport.jpg      # one photo is enough

Webcam mode is hands-free: follow the on-screen (and spoken) instructions -
look straight, turn left, turn right, tilt up - and a photo is taken
automatically each time your face is in position. R = start over, Q = cancel.
"""
from __future__ import annotations

import argparse
import time

import cv2
import numpy as np

from cctvface import config
from cctvface.db import Database
from cctvface.face_engine import FaceEngine
from cctvface.pose import OVAL, PROMPTS, STEPS, GuidedCapture
from cctvface.registration import RegistrationError, RegistrationService
from cctvface.storage import LocalStorage
from cctvface.utils import collect_image_paths, read_image, speak

ARROWS = {"left": "<<<", "right": ">>>", "up": "^^^"}


def _text(img, text, org, scale=0.8, color=(255, 255, 255), thick=2):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 3, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def guided_capture(engine: FaceEngine, source, voice: bool = True) -> list:
    """Returns the 4 frames (straight, left, right, up) or [] if cancelled."""
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"Could not open camera {source!r} - close other apps using it (e.g. live.py)")
    guide = GuidedCapture()
    say = speak if voice else (lambda _t: None)
    failures, flash_until, pause_until, announced = 0, 0.0, 0.0, None
    last_msg, msg_since, last_spoken = "", 0.0, 0.0
    print("Follow the instructions in the window.  R = start over, Q = cancel")
    try:
        while not guide.done:
            ok, frame = cap.read()
            if not ok:
                failures += 1
                if failures > 60:
                    raise SystemExit("Camera stopped sending frames")
                continue
            failures = 0
            now = time.time()
            step = guide.step
            if announced != step:
                announced = step
                say(PROMPTS[step])
                last_spoken = now
                pause_until = now + 1.2

            faces = engine.detect(frame)
            if now < pause_until:
                good, msg = False, "Get ready..."
            else:
                sharp = engine.sharpness(engine.align(frame, faces[0])) if faces else None
                good, msg, captured_step = guide.feed(frame, faces, sharp)
                if captured_step:
                    print(f"  captured: {captured_step}")
                    flash_until = now + 0.25
                    continue
                if not good:  # repeat a hint aloud if it's been stuck for a while
                    if msg != last_msg:
                        last_msg, msg_since = msg, now
                    elif now - msg_since > 2.5 and now - last_spoken > 5:
                        say(msg)
                        last_spoken = now

            # ---- draw (mirrored, like a selfie camera) ----
            view = cv2.flip(frame, 1)
            h, w = view.shape[:2]
            center = (int(OVAL["cx"] * w), int(OVAL["cy"] * h))
            axes = (int(OVAL["rx_h"] * h), int(OVAL["ry_h"] * h))
            inside = np.zeros((h, w), np.uint8)
            cv2.ellipse(inside, center, axes, 0, 0, 360, 255, -1)
            view[inside == 0] = (view[inside == 0] * 0.55).astype(view.dtype)
            color = (80, 220, 80) if good else (60, 180, 245)
            cv2.ellipse(view, center, axes, 0, 0, 360, color, 4, cv2.LINE_AA)
            _text(view, f"Step {guide.index + 1}/4: {PROMPTS[step]}", (16, 36), 0.8)
            _text(view, msg, (16, 70), 0.7, color)
            if step in ARROWS:
                pos = {"left": (int(w * 0.05), h // 2), "right": (int(w * 0.85), h // 2),
                       "up": (w // 2 - 40, int(h * 0.08))}[step]
                _text(view, ARROWS[step], pos, 1.6, (255, 255, 255), 4)
            for i, s in enumerate(STEPS):  # progress dots
                c = (80, 220, 80) if i < guide.index else ((255, 255, 255) if i == guide.index else (120, 120, 120))
                cv2.circle(view, (w - 24 - (3 - i) * 26, 30), 9, c, -1 if i < guide.index else 2, cv2.LINE_AA)
            _text(view, "R = restart   Q = cancel", (16, h - 16), 0.55)
            if now < flash_until:
                view[:] = 255 - (255 - view) // 3

            cv2.imshow("Registration", view)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                return []
            if key == ord("r"):
                guide.restart()
                announced = None
                print("  restarted")
        say("All four photos captured")
        return [guide.captures[s] for s in STEPS]
    finally:
        cap.release()
        cv2.destroyAllWindows()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--webcam", action="store_true")
    src.add_argument("--images", nargs="+", help="image files and/or folders")
    src.add_argument("--photo", nargs="+", help="passport-size photo(s) of someone who is not present")
    ap.add_argument("--camera", default=None, help="camera index/URL for --webcam (default from config)")
    ap.add_argument("--no-voice", action="store_true", help="don't speak the instructions")
    ap.add_argument("--consent", action="store_true", help="confirm the person has consented")
    ap.add_argument("--note", default="", help="consent note, e.g. 'signed form 2026-10-09'")
    ap.add_argument("--allow-duplicate", action="store_true")
    args = ap.parse_args()

    consent = args.consent
    if not consent:
        answer = input(f"Has {args.name} agreed to have their face registered for this system? [y/N] ")
        consent = answer.strip().lower() in {"y", "yes"}
    if not consent:
        raise SystemExit("Cancelled: registration requires consent.")

    try:
        engine = FaceEngine()
    except FileNotFoundError as exc:
        raise SystemExit(str(exc))
    service = RegistrationService(engine, Database(), LocalStorage())

    labels = None
    if args.photo:
        paths = collect_image_paths(args.photo)
        if not paths:
            raise SystemExit("No images found")
        try:
            result = service.register_from_photos(args.name, [read_image(p) for p in paths], consent=True,
                                                  consent_note=args.note, allow_duplicate=args.allow_duplicate,
                                                  labels=[p.name for p in paths])
        except RegistrationError as exc:
            raise SystemExit(f"Registration failed: {exc}")
        print(f"Registered {result.name} as {result.person_id} from {len(paths)} photo(s).")
        for w in result.warnings:
            print(f"  note: {w}")
        return
    if args.webcam:
        source = config.camera_source(args.camera) if args.camera is not None else config.CAMERA_SOURCE
        images = guided_capture(engine, source, voice=not args.no_voice)
        if not images:
            raise SystemExit("Cancelled.")
        labels = list(STEPS)
    else:
        paths = collect_image_paths(args.images)
        if not paths:
            raise SystemExit("No images found")
        images = [read_image(p) for p in paths]
        labels = [p.name for p in paths]
        print(f"Loaded {len(images)} image(s)")

    try:
        result = service.register(args.name, images, consent=True, consent_note=args.note,
                                  allow_duplicate=args.allow_duplicate, labels=labels)
    except RegistrationError as exc:
        raise SystemExit(f"Registration failed: {exc}")
    print(f"Registered {result.name} as {result.person_id} with {result.samples_saved} face sample(s).")
    for w in result.warnings:
        print(f"  note: {w}")


if __name__ == "__main__":
    main()
