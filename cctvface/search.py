"""Find a person by photo, build their movement timeline, and manage unregistered visitors."""
from __future__ import annotations

import base64
from collections import Counter

import numpy as np

from . import config
from .registration import RegistrationError
from .utils import encode_jpeg


class SearchError(Exception):
    pass


def timeline(db, person_id: str | None = None, visitor_id: str | None = None, limit: int = 500) -> dict:
    """All logged sightings of one person or visitor, with a summary of where and when."""
    if not person_id and not visitor_id:
        return {"logs": [], "summary": None}
    logs = db.query_logs(limit=limit, person_id=person_id, visitor_id=visitor_id)
    summary = None
    if logs:
        places = Counter(f"{l['location'] or 'Unknown location'} ({l['camera_id']})" for l in logs)
        summary = {
            "sightings": len(logs),
            "first_seen": logs[-1]["created_at"],
            "last_seen": logs[0]["created_at"],
            "last_place": f"{logs[0]['location'] or 'Unknown location'} ({logs[0]['camera_id']})",
            "places": places.most_common(),
            "days": len({l["created_at"][:10] for l in logs}),
        }
    return {"logs": logs, "summary": summary}


def search_by_photo(engine, db, gallery, image: np.ndarray) -> dict:
    """Identify the main face in `image` among registered people and tracked visitors."""
    if image is None or image.size == 0:
        raise SearchError("Could not read that file as an image.")
    faces = engine.detect(image)
    if not faces:
        raise SearchError("No face found in the photo. Use a clear, front-facing photo.")
    face = faces[0]  # largest
    aligned = engine.align(image, face)
    emb = engine.embed_aligned(aligned)
    thr = config.SEARCH_THRESHOLD

    candidates = [{"kind": "person", "id": m.person_id, "label": m.name, "similarity": m.similarity}
                  for m in gallery.rank(emb, k=5)]
    rows = db.visitor_embeddings(include_registered=False)
    if rows:
        sims = np.vstack([v for _, v in rows]) @ emb
        for (vid, _), s in sorted(zip(rows, sims), key=lambda t: -t[1])[:5]:
            candidates.append({"kind": "visitor", "id": vid, "label": f"Unregistered visitor {vid}",
                               "similarity": float(s)})
    candidates.sort(key=lambda c: c["similarity"], reverse=True)
    for c in candidates:
        c["percent"] = max(0, min(100, round(c["similarity"] * 100)))
        c["is_match"] = c["similarity"] >= thr

    best = candidates[0] if candidates and candidates[0]["is_match"] else None
    result = {
        "faces_found": len(faces),
        "query_face": base64.b64encode(encode_jpeg(aligned, 90)).decode(),
        "candidates": candidates[:6],
        "match": best,
        "threshold": thr,
        "profile": None,
        "logs": [],
        "summary": None,
    }
    if best and best["kind"] == "person":
        result["profile"] = db.get_person(best["id"])
        result.update(timeline(db, person_id=best["id"]))
    elif best:
        result["profile"] = db.get_visitor(best["id"])
        result.update(timeline(db, visitor_id=best["id"]))
    return result


def backfill_visitors(engine, db, storage) -> int:
    """Give older 'unknown' log entries (saved before visitor tracking existed) a visitor ID,
    using their saved snapshot. Safe to run any number of times."""
    done = 0
    for row in db.unknown_logs_without_visitor():
        try:
            image = storage.load_image(row["snapshot_key"])
        except Exception:
            continue
        faces = engine.detect(image) if image is not None else []
        if not faces:
            continue
        emb = engine.embed(image, faces[0])
        vid, _ = db.assign_visitor(emb, row["ts_epoch"], thumb_key=row["snapshot_key"],
                                   quality=float(faces[0].size))
        db.attach_visitor_to_log(row["log_id"], vid, emb)
        done += 1
    return done


def register_visitor(service, db, storage, visitor_id: str, name: str, consent: bool, note: str = "",
                     allow_duplicate: bool = False):
    """Turn an unregistered visitor into a registered person, using their saved snapshots.
    Their earlier sightings are re-labelled with the new name."""
    visitor = db.get_visitor(visitor_id)
    if not visitor:
        raise RegistrationError("That visitor no longer exists.")
    keys = [visitor["thumb_key"]] if visitor.get("thumb_key") else []
    keys += [l["snapshot_key"] for l in db.query_logs(limit=20, visitor_id=visitor_id) if l["snapshot_key"]]
    keys = list(dict.fromkeys(k for k in keys if k))[:5]
    images = []
    for k in keys:
        try:
            images.append(storage.load_image(k))
        except Exception:
            pass
    if not images:
        raise RegistrationError("No saved snapshot of this visitor - register them by uploading a photo instead.")
    result = service.register_from_photos(name, images, consent, note or f"Registered from visitor {visitor_id}",
                                          allow_duplicate=allow_duplicate, reg_method="visitor")
    relabelled = db.set_visitor_registered(visitor_id, result.person_id, result.name)
    return result, relabelled
