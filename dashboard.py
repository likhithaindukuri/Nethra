"""Monitoring dashboard + registration UI + search + recognition API.

    python dashboard.py            ->  http://127.0.0.1:5000  (port set by CCTV_PORT in .env)

Run `python live.py` in a second terminal to feed it live camera results.
"""
from __future__ import annotations

import csv
import hmac
import io
import threading
import time
from datetime import datetime

from flask import (Flask, Response, abort, flash, jsonify, redirect, render_template, request,
                   session, url_for)

from cctvface import config
from cctvface import pose as posemod
from cctvface.db import Database
from cctvface.face_engine import FaceEngine
from cctvface.gallery import FaceGallery
from cctvface.registration import RegistrationError, RegistrationService
from cctvface.search import SearchError, backfill_visitors, register_visitor, search_by_photo, timeline
from cctvface.storage import LocalStorage
from cctvface.utils import decode_image

app = Flask(__name__)
app.config["SECRET_KEY"] = config.SECRET_KEY
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024

db = Database()
storage = LocalStorage()
_engine: FaceEngine | None = None
_gallery: FaceGallery | None = None
_lock = threading.Lock()

REG_METHODS = {"camera": "Camera, 4 angles", "photo": "Uploaded photo", "visitor": "From visitor",
               "upload": "Uploaded photos"}


def get_engine() -> FaceEngine:
    global _engine
    with _lock:
        if _engine is None:
            _engine = FaceEngine()
        return _engine


def get_gallery() -> FaceGallery:
    global _gallery
    with _lock:
        if _gallery is None:
            _gallery = FaceGallery(db)
        else:
            _gallery.refresh_if_changed()
        return _gallery


def _backfill_in_background() -> None:
    """Older 'unknown' log entries get visitor IDs from their snapshots, once, at startup."""
    def run():
        try:
            n = backfill_visitors(get_engine(), db, storage)
            if n:
                print(f"[info] linked {n} earlier unknown sighting(s) to visitor IDs")
        except Exception as exc:  # models missing, unreadable snapshot, ...
            print(f"[warn] visitor backfill skipped: {exc}")
    threading.Thread(target=run, daemon=True).start()


# -- optional password ----------------------------------------------------------
@app.before_request
def require_login():
    if not config.DASHBOARD_PASSWORD or request.endpoint in ("login", "static", "api_recognize"):
        return None
    if not session.get("auth"):
        return redirect(url_for("login", next=request.path))
    return None


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        if hmac.compare_digest(request.form.get("password", ""), config.DASHBOARD_PASSWORD):
            session["auth"] = True
            nxt = request.args.get("next", "/")
            return redirect(nxt if nxt.startswith("/") and not nxt.startswith("//") else "/")
        flash("Wrong password", "error")
    return render_template("login.html")


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


# -- template helpers -------------------------------------------------------------
@app.template_filter("short_time")
def short_time(value: str | None) -> str:
    return value.replace("T", " ")[:19] if value else "-"


@app.template_filter("clock")
def clock(value: str | None) -> str:
    """'2026-11-11T16:56:11+05:30' -> '16:56'."""
    return value[11:16] if value and len(value) >= 16 else "-"


@app.template_filter("day")
def day(value: str | None) -> str:
    """'2026-11-11T...' -> 'Today' / 'Yesterday' / '9 Nov 2026'."""
    if not value:
        return "-"
    try:
        d = datetime.fromisoformat(value).date()
    except ValueError:
        return value[:10]
    today = datetime.now().date()
    if d == today:
        return "Today"
    if (today - d).days == 1:
        return "Yesterday"
    return f"{d.day} {d.strftime('%b %Y')}"


@app.template_filter("ago")
def ago(value: str | None) -> str:
    if not value:
        return "never"
    try:
        secs = (datetime.now().astimezone() - datetime.fromisoformat(value)).total_seconds()
    except ValueError:
        return value
    if secs < 60:
        return "just now"
    if secs < 3600:
        return f"{int(secs // 60)} min ago"
    if secs < 86400:
        return f"{int(secs // 3600)} h ago"
    return f"{int(secs // 86400)} d ago"


@app.template_filter("initials")
def initials(name: str | None) -> str:
    parts = (name or "?").split()
    return (parts[0][0] + (parts[-1][0] if len(parts) > 1 else "")).upper()


@app.context_processor
def inject_globals():
    try:
        s = db.stats()
    except Exception:
        s = {}
    return {"nav_counts": s, "camera_id": config.CAMERA_ID, "camera_location": config.CAMERA_LOCATION,
            "reg_methods": REG_METHODS}


# -- pages ------------------------------------------------------------------------
@app.route("/")
def index():
    return render_template("index.html", stats=db.stats(), logs=db.query_logs(limit=12))


@app.route("/people")
def people():
    q = (request.args.get("q") or "").strip().lower()
    rows = db.list_persons()
    if q:
        rows = [p for p in rows if q in p["name"].lower() or q in p["person_id"].lower()]
    return render_template("people.html", people=rows, q=q)


@app.route("/people/<person_id>")
def person_profile(person_id):
    person = db.get_person(person_id)
    if not person:
        abort(404)
    return render_template("profile.html", kind="person", profile=person, **timeline(db, person_id=person_id))


@app.post("/people/<person_id>/delete")
def delete_person(person_id):
    person = db.get_person(person_id)
    if not person:
        abort(404)
    for key in db.delete_person(person_id):
        storage.delete(key)
    flash(f"Deleted {person['name']} and their face data.", "ok")
    return redirect(url_for("people"))


def _register_page(form=None, tab="camera"):
    return render_template("register.html", form=form or {"name": "", "note": ""}, tab=tab,
                           min_samples=config.MIN_REGISTRATION_SAMPLES,
                           steps=posemod.STEPS, prompts=posemod.PROMPTS, oval=posemod.OVAL)


@app.route("/register", methods=["GET", "POST"])
def register():
    """Guided 4-angle camera registration (and the older multi-photo upload)."""
    if request.method == "GET":
        return _register_page(tab=request.args.get("tab", "camera"))
    form = {"name": request.form.get("name", ""), "note": request.form.get("note", "")}
    files = [f for f in request.files.getlist("images") if f and f.filename]
    images = [decode_image(f.read()) for f in files]
    labels = [f.filename.rsplit(".", 1)[0] for f in files]
    try:
        service = RegistrationService(get_engine(), db, storage)
        captured = any(l in posemod.STEPS for l in labels)
        result = service.register(
            form["name"], images,
            consent=request.form.get("consent") == "on",
            consent_note=form["note"],
            allow_duplicate=request.form.get("allow_duplicate") == "on",
            labels=labels,
            reg_method="camera" if captured else "upload",
        )
    except (RegistrationError, FileNotFoundError) as exc:
        flash(str(exc), "error")
        return _register_page(form, "camera")
    msg = f"Registered {result.name} ({result.person_id}) with {result.samples_saved} face samples."
    if result.warnings:
        msg += " Notes: " + " ".join(result.warnings)
    flash(msg, "ok")
    return redirect(url_for("person_profile", person_id=result.person_id))


@app.post("/register/photo")
def register_photo():
    """Register someone who is not here, from a passport-size photo."""
    form = {"name": request.form.get("name", ""), "note": request.form.get("note", "")}
    files = [f for f in request.files.getlist("photos") if f and f.filename]
    images = [decode_image(f.read()) for f in files]
    labels = [f.filename for f in files]
    try:
        service = RegistrationService(get_engine(), db, storage)
        result = service.register_from_photos(
            form["name"], images,
            consent=request.form.get("consent") == "on",
            consent_note=form["note"],
            allow_duplicate=request.form.get("allow_duplicate") == "on",
            labels=labels,
        )
    except (RegistrationError, FileNotFoundError) as exc:
        flash(str(exc), "error")
        return _register_page(form, "photo")
    flash(f"Registered {result.name} ({result.person_id}) from {len(images)} photo(s). "
          f"They will be recognised the next time they pass a camera.", "ok")
    return redirect(url_for("person_profile", person_id=result.person_id))


@app.route("/search", methods=["GET", "POST"])
def search():
    """Upload a photo: who is this, and where and when have they been seen?"""
    if request.method == "GET":
        return render_template("search.html", result=None)
    upload = request.files.get("photo")
    image = decode_image(upload.read()) if upload and upload.filename else None
    try:
        result = search_by_photo(get_engine(), db, get_gallery(), image)
    except SearchError as exc:
        flash(str(exc), "error")
        return render_template("search.html", result=None)
    except FileNotFoundError as exc:
        flash(str(exc), "error")
        return render_template("search.html", result=None)
    return render_template("search.html", result=result)


@app.route("/visitors")
def visitors():
    return render_template("visitors.html", visitors=db.list_visitors())


@app.route("/visitors/<visitor_id>")
def visitor_profile(visitor_id):
    v = db.get_visitor(visitor_id)
    if not v:
        abort(404)
    if v["status"] == "registered" and v.get("person_id") and db.get_person(v["person_id"]):
        return redirect(url_for("person_profile", person_id=v["person_id"]))
    return render_template("profile.html", kind="visitor", profile=v, **timeline(db, visitor_id=visitor_id))


@app.post("/visitors/<visitor_id>/register")
def visitor_register(visitor_id):
    try:
        service = RegistrationService(get_engine(), db, storage)
        result, relabelled = register_visitor(
            service, db, storage, visitor_id, request.form.get("name", ""),
            consent=request.form.get("consent") == "on", note=request.form.get("note", ""),
            allow_duplicate=request.form.get("allow_duplicate") == "on")
    except (RegistrationError, FileNotFoundError) as exc:
        flash(str(exc), "error")
        return redirect(url_for("visitor_profile", visitor_id=visitor_id))
    flash(f"Registered visitor {visitor_id} as {result.name}. {relabelled} earlier sighting(s) now show their name.",
          "ok")
    return redirect(url_for("person_profile", person_id=result.person_id))


@app.post("/visitors/<visitor_id>/delete")
def visitor_delete(visitor_id):
    if not db.get_visitor(visitor_id):
        abort(404)
    for key in db.delete_visitor(visitor_id):
        storage.delete(key)
    flash(f"Removed visitor {visitor_id} and their snapshots. Their log rows remain without a photo.", "ok")
    return redirect(url_for("visitors"))


@app.post("/api/face-check")
def api_face_check():
    """Guided registration: is this webcam frame a good capture for the current step?"""
    upload = request.files.get("image")
    image = decode_image(upload.read()) if upload else None
    step = request.form.get("step", "straight")
    if image is None or step not in posemod.STEPS:
        return jsonify(ok=False, message="bad request"), 400
    baseline = None
    try:
        if request.form.get("base_yaw") not in (None, ""):
            baseline = posemod.Baseline(float(request.form["base_yaw"]), float(request.form["base_pitch"]))
    except (KeyError, ValueError):
        return jsonify(ok=False, message="bad baseline"), 400
    try:
        engine = get_engine()
    except FileNotFoundError as exc:
        return jsonify(ok=False, message=str(exc)), 500
    h, w = image.shape[:2]
    faces = engine.detect(image)
    sharp = engine.sharpness(engine.align(image, faces[0])) if faces else None
    ok, message, pose = posemod.check_step(step, faces, w, h, baseline, sharp)
    box = None
    if faces:
        x, y, bw, bh = faces[0].box
        box = [x / w, y / h, bw / w, bh / h]
    return jsonify(ok=ok, message=message, box=box,
                   yaw=None if pose is None else round(pose.yaw, 3),
                   pitch=None if pose is None else round(pose.pitch, 3))


@app.post("/api/photo-check")
def api_photo_check():
    """Upload preview: does this photo contain one usable face? (Nothing is stored.)"""
    upload = request.files.get("image")
    image = decode_image(upload.read()) if upload else None
    if image is None:
        return jsonify(ok=False, message="Not an image file"), 400
    try:
        engine = get_engine()
    except FileNotFoundError as exc:
        return jsonify(ok=False, message=str(exc)), 500
    faces = engine.detect(image)
    if not faces:
        return jsonify(ok=False, message="No face found in this photo")
    f = faces[0]
    if len(faces) > 1 and faces[1].area > 0.25 * f.area:
        return jsonify(ok=False, message=f"{len(faces)} faces found - use a photo of one person")
    if f.size < config.MIN_PHOTO_FACE_SIZE:
        return jsonify(ok=False, message=f"Face is small ({f.size}px) - use a larger photo")
    return jsonify(ok=True, message=f"Face found ({f.size}px)")


def _log_filters():
    return {
        "person_id": request.args.get("person_id") or None,
        "visitor_id": request.args.get("visitor_id") or None,
        "event_type": request.args.get("event_type") or None,
        "date": request.args.get("date") or None,
        "camera_id": request.args.get("camera_id") or None,
    }


@app.route("/logs")
def logs():
    filters = _log_filters()
    try:
        rows = db.query_logs(limit=500, **filters)
    except ValueError:
        flash("Date must be YYYY-MM-DD", "error")
        rows = []
    return render_template("logs.html", logs=rows, filters=filters, people=db.list_persons(),
                           visitors=db.list_visitors(status=None))


@app.route("/logs.csv")
def logs_csv():
    rows = db.query_logs(limit=1_000_000, **_log_filters())
    buf = io.StringIO()
    fields = ["log_id", "created_at", "event_type", "person_id", "person_name", "visitor_id",
              "camera_id", "location", "track_id", "similarity"]
    w = csv.DictWriter(buf, fieldnames=fields, extrasaction="ignore")
    w.writeheader()
    w.writerows(reversed(rows))
    return Response(buf.getvalue(), mimetype="text/csv",
                    headers={"Content-Disposition": "attachment; filename=entry_logs.csv"})


@app.route("/media/<path:key>")
def media(key):
    if not db.media_key_known(key):
        abort(404)
    try:
        data = storage.get_bytes(key)
    except (FileNotFoundError, ValueError):
        abort(404)
    return Response(data, mimetype="image/jpeg", headers={"Cache-Control": "private, max-age=300"})


@app.route("/live.jpg")
def live_frame():
    path = config.LIVE_FRAME_PATH
    try:
        if time.time() - path.stat().st_mtime > 5:
            abort(404)
        data = path.read_bytes()
    except (FileNotFoundError, PermissionError):
        abort(404)
    return Response(data, mimetype="image/jpeg", headers={"Cache-Control": "no-store"})


# -- JSON API -------------------------------------------------------------------
@app.route("/api/recent")
def api_recent():
    logs_ = db.query_logs(limit=12)
    for l in logs_:
        l["snapshot_url"] = url_for("media", key=l["snapshot_key"]) if l["snapshot_key"] else None
        l["link"] = (url_for("person_profile", person_id=l["person_id"]) if l["person_id"]
                     else url_for("visitor_profile", visitor_id=l["visitor_id"]) if l["visitor_id"] else None)
        l["clock"] = clock(l["created_at"])
        l["day"] = day(l["created_at"])
    return jsonify(stats=db.stats(), logs=logs_)


@app.post("/api/search")
def api_search():
    """Same as the Find-by-photo page, as JSON: curl -F photo=@face.jpg http://127.0.0.1:5000/api/search"""
    upload = request.files.get("photo") or request.files.get("image")
    image = decode_image(upload.read()) if upload else None
    try:
        result = search_by_photo(get_engine(), db, get_gallery(), image)
    except SearchError as exc:
        return jsonify(error=str(exc)), 400
    result.pop("query_face", None)
    return jsonify(result)


@app.post("/api/recognize")
def api_recognize():
    """Stateless recognition endpoint - the piece you move to the HPC server later.

    curl -H "X-API-Key: $KEY" -F image=@frame.jpg http://host:5000/api/recognize
    """
    if not config.API_KEY:
        return jsonify(error="API disabled - set CCTV_API_KEY in .env"), 403
    if not hmac.compare_digest(request.headers.get("X-API-Key", ""), config.API_KEY):
        return jsonify(error="invalid API key"), 401
    upload = request.files.get("image")
    image = decode_image(upload.read()) if upload else None
    if image is None:
        return jsonify(error="send an image file in the 'image' field"), 400
    engine, gallery = get_engine(), get_gallery()
    faces = []
    for face in engine.detect(image):
        if face.size < config.MIN_FACE_SIZE:
            continue
        m = gallery.match(engine.embed(image, face))
        faces.append({"box": list(face.box), "detection_score": round(face.score, 3),
                      "person_id": m.person_id, "name": m.name, "similarity": round(m.similarity, 4),
                      "known": m.known})
    return jsonify(faces=faces, threshold=gallery.threshold)


if __name__ == "__main__":
    print(f"Dashboard: http://{config.DASHBOARD_HOST}:{config.DASHBOARD_PORT}")
    _backfill_in_background()
    app.run(host=config.DASHBOARD_HOST, port=config.DASHBOARD_PORT, debug=False, threaded=True)
