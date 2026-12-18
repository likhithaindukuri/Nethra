"""Module 1 + 2: validate face images, register a person, store samples."""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from . import config
from .gallery import FaceGallery


class RegistrationError(Exception):
    pass


@dataclass
class Sample:
    aligned: np.ndarray  # 112x112 aligned face crop (this is what gets stored)
    embedding: np.ndarray


@dataclass
class RegistrationResult:
    person_id: str
    name: str
    samples_saved: int
    warnings: list[str] = field(default_factory=list)


class RegistrationService:
    def __init__(self, engine, db, storage, threshold: float | None = None):
        self.engine = engine
        self.db = db
        self.storage = storage
        self.threshold = config.MATCH_THRESHOLD if threshold is None else threshold

    def check_image(self, image: np.ndarray | None, min_size: int | None = None) -> Sample:
        """Validate one registration photo and return its aligned crop + embedding."""
        min_size = config.MIN_REGISTRATION_FACE_SIZE if min_size is None else min_size
        if image is None or image.size == 0:
            raise RegistrationError("could not read the image")
        faces = self.engine.detect(image)
        if not faces:
            raise RegistrationError("no face detected")
        if len(faces) > 1 and faces[1].area > 0.25 * faces[0].area:
            raise RegistrationError("more than one face - only the person being registered should be visible")
        face = faces[0]
        if face.size < min_size:
            raise RegistrationError(
                f"face too small ({face.size}px, need {min_size}px) - move closer or use a larger photo"
            )
        aligned = self.engine.align(image, face)
        if self.engine.sharpness(aligned) < config.MIN_SHARPNESS:
            raise RegistrationError("image too blurry")
        return Sample(aligned, self.engine.embed_aligned(aligned))

    def register(
        self,
        name: str,
        images: list,
        consent: bool,
        consent_note: str = "",
        min_samples: int | None = None,
        allow_duplicate: bool = False,
        labels: list[str] | None = None,
        reg_method: str = "camera",
        min_face_size: int | None = None,
        add_mirrored: bool = False,
    ) -> RegistrationResult:
        name = " ".join((name or "").split())
        if not name:
            raise RegistrationError("Name is required.")
        if len(name) > 100:
            raise RegistrationError("Name is too long (max 100 characters).")
        if not consent:
            raise RegistrationError(
                "Registration needs the person's consent. Confirm consent was given before registering."
            )
        min_samples = min_samples or config.MIN_REGISTRATION_SAMPLES

        samples: list[Sample] = []
        warnings: list[str] = []
        for idx, image in enumerate(images, 1):
            label = labels[idx - 1] if labels and idx <= len(labels) else f"Image {idx}"
            try:
                samples.append(self.check_image(image, min_face_size))
            except RegistrationError as exc:
                warnings.append(f"{label}: {exc}")
        if len(samples) < min_samples:
            raise RegistrationError(
                f"Only {len(samples)} usable image(s); at least {min_samples} are needed. "
                + " ".join(warnings)
            )

        # Consistency: drop samples that don't look like the rest (wrong person / bad crop).
        mat = np.vstack([s.embedding for s in samples])
        centroid = mat.mean(axis=0)
        centroid /= np.linalg.norm(centroid) + 1e-12
        sims = mat @ centroid
        if len(samples) == 1:
            sims = np.ones(1)  # nothing to compare a single photo with
        kept = [s for s, sim in zip(samples, sims) if sim >= config.REG_CONSISTENCY_THRESHOLD]
        if len(kept) < len(samples):
            warnings.append(f"{len(samples) - len(kept)} image(s) didn't match the others and were skipped")
        if len(kept) < min_samples:
            raise RegistrationError("The images don't consistently show the same person. " + " ".join(warnings))

        # Duplicate check against people already registered.
        if not allow_duplicate:
            match = FaceGallery(self.db, threshold=self.threshold).match(centroid)
            if match.known:
                raise RegistrationError(
                    f"This face already matches {match.name} ({match.person_id}, similarity "
                    f"{match.similarity:.2f}). Tick 'allow duplicate' only if this really is a different person."
                )

        if add_mirrored:
            # A single frontal photo gives one view of the face; its mirror image is a cheap
            # second view that makes matching against live video more tolerant of head turns.
            kept = kept + [Sample(m, self.engine.embed_aligned(m))
                           for m in (np.ascontiguousarray(cv2.flip(s.aligned, 1)) for s in list(kept))]

        person_id = self.db.add_person(name, "granted", consent_note, reg_method=reg_method)
        saved: list[str] = []
        try:
            for s in kept:
                key = self.storage.save_image(f"faces/{person_id}", s.aligned)
                saved.append(key)
                self.db.add_sample(person_id, key, s.embedding)
        except Exception:
            for key in saved:
                self.storage.delete(key)
            self.db.delete_person(person_id)
            raise
        self.db.bump_gallery_version()
        return RegistrationResult(person_id, name, len(kept), warnings)


    def register_from_photos(self, name: str, images: list, consent: bool, consent_note: str = "",
                             allow_duplicate: bool = False, labels: list[str] | None = None,
                             reg_method: str = "photo") -> RegistrationResult:
        """Register someone who is not present, from one or more uploaded photos (e.g. passport size).

        One clear, front-facing photo is enough. Its mirror image is stored as an extra sample.
        """
        if not images:
            raise RegistrationError("Upload at least one photo of the person.")
        return self.register(name, images, consent, consent_note, min_samples=1,
                             allow_duplicate=allow_duplicate, labels=labels, reg_method=reg_method,
                             min_face_size=config.MIN_PHOTO_FACE_SIZE, add_mirrored=True)
