"""Admin commands.

    python manage.py download-models     # fetch the two ONNX models (once)
    python manage.py selftest            # check everything works end to end
    python manage.py people              # list registered people
    python manage.py delete P1A2B3C4D5   # remove a person and their face data
    python manage.py export-logs logs.csv
    python manage.py purge-snapshots --days 30
    python manage.py gen-key             # key for encrypting stored images
    python manage.py visitors            # list unregistered visitors (V0001, ...)
    python manage.py backfill-visitors   # give older 'unknown' logs a visitor ID
    python manage.py search face.jpg     # who is this, and where/when were they seen?
"""
from __future__ import annotations

import argparse
import csv
import sys
import tempfile
from pathlib import Path


def cmd_download_models(_args) -> None:
    from cctvface.model_files import download_models

    download_models()


def cmd_people(_args) -> None:
    from cctvface.db import Database

    people = Database().list_persons()
    if not people:
        print("Nobody registered yet.")
        return
    print(f"{'ID':<12} {'Name':<28} {'Samples':>7}  {'Registered':<26} Last seen")
    for p in people:
        print(f"{p['person_id']:<12} {p['name'][:28]:<28} {p['samples']:>7}  {p['created_at']:<26} {p['last_seen'] or '-'}")


def cmd_delete(args) -> None:
    from cctvface.db import Database
    from cctvface.storage import LocalStorage

    db, storage = Database(), LocalStorage()
    person = db.get_person(args.person_id)
    if not person:
        raise SystemExit(f"No person with id {args.person_id}")
    for key in db.delete_person(args.person_id):
        storage.delete(key)
    print(f"Deleted {person['name']} ({args.person_id}) and their face samples.")


def cmd_export_logs(args) -> None:
    from cctvface.db import Database

    rows = Database().query_logs(limit=10_000_000)
    fields = ["log_id", "created_at", "event_type", "person_id", "person_name", "visitor_id", "camera_id",
              "location", "track_id", "similarity", "snapshot_key"]
    with open(args.output, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(reversed(rows))
    print(f"Wrote {len(rows)} log rows to {args.output}")


def cmd_purge_snapshots(args) -> None:
    from cctvface import config
    from cctvface.db import Database
    from cctvface.storage import LocalStorage

    days = args.days if args.days is not None else config.SNAPSHOT_RETENTION_DAYS
    storage = LocalStorage()
    keys = Database().expire_snapshots(days)
    for key in keys:
        storage.delete(key)
    print(f"Removed {len(keys)} snapshot(s) older than {days} days.")


def cmd_gen_key(_args) -> None:
    from cryptography.fernet import Fernet

    print(Fernet.generate_key().decode())
    print("Put this in .env as CCTV_STORAGE_KEY=... and keep a safe copy - without it stored images can't be read.")


def cmd_visitors(_args) -> None:
    from cctvface.db import Database

    rows = Database().list_visitors()
    if not rows:
        print("No unregistered visitors yet.")
        return
    print(f"{'Visitor':<9} {'Sightings':>9}  {'First seen':<26} {'Last seen':<26} Last place")
    for v in rows:
        print(f"{v['visitor_id']:<9} {v['events']:>9}  {v['first_seen_at']:<26} {v['last_seen_at']:<26} "
              f"{v['last_location'] or '-'} ({v['last_camera'] or '-'})")


def cmd_backfill_visitors(_args) -> None:
    from cctvface.db import Database
    from cctvface.face_engine import FaceEngine
    from cctvface.search import backfill_visitors
    from cctvface.storage import LocalStorage

    n = backfill_visitors(FaceEngine(), Database(), LocalStorage())
    print(f"Linked {n} earlier unknown sighting(s) to visitor IDs.")


def cmd_search(args) -> None:
    from cctvface.db import Database
    from cctvface.face_engine import FaceEngine
    from cctvface.gallery import FaceGallery
    from cctvface.search import SearchError, search_by_photo
    from cctvface.utils import read_image

    db = Database()
    try:
        r = search_by_photo(FaceEngine(), db, FaceGallery(db), read_image(args.image))
    except SearchError as exc:
        raise SystemExit(str(exc))
    if not r["match"]:
        best = r["candidates"][0]["percent"] if r["candidates"] else 0
        print(f"No match (closest {best}%, need {round(r['threshold'] * 100)}%).")
        return
    m = r["match"]
    print(f"Match: {m['label']} ({m['id']}), {m['percent']}%")
    if not r["logs"]:
        print("  not seen by any camera yet")
    for l in r["logs"]:
        print(f"  {l['created_at'][:19].replace('T', ' ')}  {l['location'] or '-'} ({l['camera_id']})  {l['event_type']}")


def cmd_selftest(_args) -> None:
    """Register a sample face from augmented copies, then recognise a new copy of it."""
    import numpy as np

    from cctvface import config
    from cctvface.db import Database
    from cctvface.face_engine import FaceEngine
    from cctvface.gallery import FaceGallery
    from cctvface.model_files import missing_models
    from cctvface.registration import RegistrationService
    from cctvface.storage import LocalStorage
    from cctvface.utils import read_image

    import cv2

    print(f"OpenCV {cv2.__version__}")
    if missing_models():
        raise SystemExit("Models missing - run: python manage.py download-models")
    engine = FaceEngine()
    print("[ok] models load")

    image = read_image(_args.image) if _args.image else None
    if image is None:
        try:
            from skimage import data

            image = cv2.cvtColor(data.astronaut(), cv2.COLOR_RGB2BGR)
            print("[ok] using scikit-image sample photo")
        except ImportError:
            raise SystemExit("Give a photo of a face:  python manage.py selftest --image me.jpg  "
                             "(or pip install scikit-image to use its sample photo)")
    faces = engine.detect(image)
    if not faces:
        raise SystemExit("[fail] no face detected in the test image")
    print(f"[ok] detected {len(faces)} face(s), largest {faces[0].size}px, score {faces[0].score:.2f}")

    def variant(img, alpha, beta, scale):
        out = cv2.convertScaleAbs(img, alpha=alpha, beta=beta)
        return cv2.resize(out, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    with tempfile.TemporaryDirectory() as tmp:
        db = Database(Path(tmp) / "t.db")
        storage = LocalStorage(Path(tmp) / "store", key="")
        svc = RegistrationService(engine, db, storage)
        reg = svc.register("Selftest Person", [variant(image, a, b, s) for a, b, s in
                                               [(1.0, 0, 1.0), (1.15, 10, 0.9), (0.85, -10, 1.1), (1.0, 25, 0.8)]],
                           consent=True)
        print(f"[ok] registered {reg.person_id} with {reg.samples_saved} samples")
        gallery = FaceGallery(db)
        probe = variant(cv2.GaussianBlur(image, (3, 3), 0), 0.95, 5, 0.7)
        pf = engine.detect(probe)[0]
        m = gallery.match(engine.embed(probe, pf))
        print(f"[{'ok' if m.known else 'FAIL'}] probe matched: {m.name}  similarity {m.similarity:.3f} "
              f"(threshold {config.MATCH_THRESHOLD})")
        noise = np.random.default_rng(0).normal(size=128).astype(np.float32)
        nm = gallery.match(noise / np.linalg.norm(noise))
        print(f"[{'ok' if not nm.known else 'FAIL'}] random embedding rejected (similarity {nm.similarity:.3f})")
        if not m.known or nm.known:
            sys.exit(1)
    print("Self-test passed.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("download-models").set_defaults(fn=cmd_download_models)
    p = sub.add_parser("selftest"); p.add_argument("--image"); p.set_defaults(fn=cmd_selftest)
    sub.add_parser("people").set_defaults(fn=cmd_people)
    p = sub.add_parser("delete"); p.add_argument("person_id"); p.set_defaults(fn=cmd_delete)
    p = sub.add_parser("export-logs"); p.add_argument("output"); p.set_defaults(fn=cmd_export_logs)
    p = sub.add_parser("purge-snapshots"); p.add_argument("--days", type=int); p.set_defaults(fn=cmd_purge_snapshots)
    sub.add_parser("gen-key").set_defaults(fn=cmd_gen_key)
    sub.add_parser("visitors").set_defaults(fn=cmd_visitors)
    sub.add_parser("backfill-visitors").set_defaults(fn=cmd_backfill_visitors)
    p = sub.add_parser("search"); p.add_argument("image"); p.set_defaults(fn=cmd_search)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
