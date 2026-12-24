"""Auto Face-Tracking vertikal 9:16 menggunakan OpenCV dan MediaPipe FaceMesh/FaceLandmarker."""

import math
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import mediapipe as mp
import numpy as np

from config import TEMP_DIR, ensure_workspace_dirs

FACE_LANDMARKER_MODEL_URL: str = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
DEFAULT_MODEL_PATH: Path = TEMP_DIR / "models" / "face_landmarker.task"

DEFAULT_SAMPLE_EVERY_N_FRAMES: int = 5
DEFAULT_DETECTION_WIDTH: int = 640
TILE_DETECTION_WIDTH: int = 480
MAX_TRACKED_FACES: int = 4
TARGET_OUTPUT_WIDTH: int = 1080
TARGET_OUTPUT_HEIGHT: int = 1920

MIN_FACE_DETECTION_CONFIDENCE: float = 0.25
DEDUP_FACE_DISTANCE_RATIO: float = 0.12
GAMMA_LIFT: float = 1.5

SCENE_CUT_CORR_THRESHOLD: float = 0.65
SCENE_CUT_MAD_THRESHOLD: float = 22.0
DEADZONE_RATIO: float = 0.08
RECENTER_CONFIRM_SEC: float = 0.6
SMOOTHING_ALPHA: float = 0.20
SPEAKER_HYSTERESIS_SEC: float = 1.2
SPEAKER_MAR_SWITCH_MARGIN: float = 0.04
MOUTH_OPEN_MIN_THRESHOLD: float = 0.06
NO_FACE_FALLBACK_SEC: float = 4.0
FACE_MATCH_DISTANCE_RATIO: float = 0.18
HAAR_MAX_Y_CENTER_RATIO: float = 0.72

# Indeks landmark bibir standar MediaPipe FaceMesh / FaceLandmarker
UPPER_LIP_IDX: int = 13
LOWER_LIP_IDX: int = 14
MOUTH_LEFT_IDX: int = 78
MOUTH_RIGHT_IDX: int = 308

_GAMMA_LUT: np.ndarray = np.array(
    [min(255, int(((i / 255.0) ** (1.0 / GAMMA_LIFT)) * 255.0)) for i in range(256)],
    dtype=np.uint8,
)


class TrackingError(RuntimeError):
    """Raised when face tracking model loading, detection, or cropping fails."""


@dataclass(frozen=True)
class FaceObservation:
    """Satu hasil observasi wajah dalam koordinat lebar video asli."""

    center_x: float
    mar: float
    area: float


def ensure_face_landmarker_model(
    model_path: Path | str = DEFAULT_MODEL_PATH,
    *,
    timeout_sec: int = 30,
) -> Path:
    """Memastikan model MediaPipe `face_landmarker.task` tersedia secara lokal.

    Pada `mediapipe >= 0.10.30` / `1.x`, `mp.solutions.face_mesh` sudah dihapus
    sehingga digantikan oleh Tasks API `FaceLandmarker` yang membutuhkan file model.
    Model diunduh otomatis sekali (~3.7 MB) ke `workspace/temp/models/`.
    """
    ensure_workspace_dirs()
    target_path = Path(model_path)
    if target_path.is_file() and target_path.stat().st_size > 0:
        return target_path

    target_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = target_path.with_suffix(target_path.suffix + ".part")

    try:
        with urllib.request.urlopen(FACE_LANDMARKER_MODEL_URL, timeout=timeout_sec) as resp:
            data = resp.read()
        if not data:
            raise TrackingError("File model FaceLandmarker yang diunduh kosong.")
        part_path.write_bytes(data)
        part_path.replace(target_path)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        part_path.unlink(missing_ok=True)
        raise TrackingError(
            "Gagal mengunduh model MediaPipe FaceLandmarker secara otomatis. "
            f"Pastikan koneksi internet aktif, atau unduh manual dari:\n{FACE_LANDMARKER_MODEL_URL}\n"
            f"lalu simpan ke: {target_path}\nDetail: {exc}"
        ) from exc

    return target_path


def _enhance_low_light_bgr(frame_bgr: np.ndarray) -> np.ndarray:
    """Mencerahkan area gelap dengan Gamma LUT + CLAHE untuk rescue deteksi wajah."""
    lifted = cv2.LUT(frame_bgr, _GAMMA_LUT)
    lab = cv2.cvtColor(lifted, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    l_enhanced = clahe.apply(l_ch)
    return cv2.cvtColor(cv2.merge([l_enhanced, a_ch, b_ch]), cv2.COLOR_LAB2BGR)


def _deduplicate_faces(
    faces: list[FaceObservation],
    orig_width: int,
) -> list[FaceObservation]:
    """Menghapus deteksi wajah duplikat di zona overlap tile atau lintas cascade."""
    if len(faces) <= 1:
        return faces

    min_sep = DEDUP_FACE_DISTANCE_RATIO * float(orig_width)
    sorted_faces = sorted(faces, key=lambda f: (f.mar, f.area), reverse=True)
    kept: list[FaceObservation] = []
    for candidate in sorted_faces:
        if all(abs(existing.center_x - candidate.center_x) > min_sep for existing in kept):
            kept.append(candidate)
    return kept


def compute_mouth_aspect_ratio(
    landmarks: Any,
    frame_width: int,
    frame_height: int,
) -> float:
    """Menghitung Mouth Aspect Ratio (MAR) dari landmark bibir MediaPipe."""
    if not landmarks or len(landmarks) <= max(
        UPPER_LIP_IDX, LOWER_LIP_IDX, MOUTH_LEFT_IDX, MOUTH_RIGHT_IDX
    ):
        return 0.0

    upper = landmarks[UPPER_LIP_IDX]
    lower = landmarks[LOWER_LIP_IDX]
    left = landmarks[MOUTH_LEFT_IDX]
    right = landmarks[MOUTH_RIGHT_IDX]

    vertical = math.hypot(
        (upper.x - lower.x) * frame_width,
        (upper.y - lower.y) * frame_height,
    )
    horizontal = math.hypot(
        (right.x - left.x) * frame_width,
        (right.y - left.y) * frame_height,
    )
    if horizontal <= 1e-6:
        return 0.0
    return vertical / horizontal


def _landmarks_to_observation(
    landmarks: Any,
    small_w: int,
    small_h: int,
    orig_width: int,
    *,
    x_offset_px: float = 0.0,
    span_width_px: float | None = None,
) -> FaceObservation | None:
    """Mengonversi satu set landmark wajah menjadi FaceObservation pada skala asli."""
    if not landmarks:
        return None

    xs = [float(lm.x) for lm in landmarks]
    ys = [float(lm.y) for lm in landmarks]
    min_x = max(0.0, min(xs))
    max_x = min(1.0, max(xs))
    min_y = max(0.0, min(ys))
    max_y = min(1.0, max(ys))

    box_w = max(0.0, max_x - min_x)
    box_h = max(0.0, max_y - min_y)
    if box_w <= 1e-4 or box_h <= 1e-4:
        return None

    effective_span = float(orig_width) if span_width_px is None else float(span_width_px)
    center_x = x_offset_px + ((min_x + max_x) / 2.0) * effective_span
    mar = compute_mouth_aspect_ratio(landmarks, small_w, small_h)
    return FaceObservation(center_x=center_x, mar=mar, area=box_w * box_h)


class _MediaPipeFaceDetector:
    """Detektor wajah cascade 3 tahap: MediaPipe -> Tiled Low-Light MP -> OpenCV Haar."""

    def __init__(self, model_path: Path | str | None = None) -> None:
        self._mode: str
        self._landmarker: Any = None
        self._face_mesh: Any = None

        frontal_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_alt2.xml"
        profile_path = Path(cv2.data.haarcascades) / "haarcascade_profileface.xml"
        self._haar_frontal = cv2.CascadeClassifier(str(frontal_path))
        self._haar_profile = cv2.CascadeClassifier(str(profile_path))

        if hasattr(mp, "solutions") and hasattr(mp.solutions, "face_mesh"):
            self._mode = "solutions"
            self._face_mesh = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=True,
                max_num_faces=MAX_TRACKED_FACES,
                refine_landmarks=True,
                min_detection_confidence=MIN_FACE_DETECTION_CONFIDENCE,
            )
            return

        try:
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision
        except ImportError:
            mp_python = None
            vision = None

        if mp_python is not None and vision is not None:
            resolved_model = ensure_face_landmarker_model(
                model_path if model_path is not None else DEFAULT_MODEL_PATH
            )
            # Gunakan model_asset_buffer agar aman terhadap path Windows / karakter non-ASCII.
            options = vision.FaceLandmarkerOptions(
                base_options=mp_python.BaseOptions(
                    model_asset_buffer=resolved_model.read_bytes()
                ),
                running_mode=vision.RunningMode.IMAGE,
                num_faces=MAX_TRACKED_FACES,
                min_face_detection_confidence=MIN_FACE_DETECTION_CONFIDENCE,
                min_face_presence_confidence=MIN_FACE_DETECTION_CONFIDENCE,
                min_tracking_confidence=MIN_FACE_DETECTION_CONFIDENCE,
            )
            self._mode = "tasks"
            self._landmarker = vision.FaceLandmarker.create_from_options(options)
            return

        raise TrackingError(
            "Versi MediaPipe yang terinstal tidak menyediakan FaceLandmarker maupun FaceMesh."
        )

    def _run_mediapipe(
        self,
        bgr_frame: np.ndarray,
        orig_width: int,
        *,
        x_offset_px: float = 0.0,
        span_width_px: float | None = None,
    ) -> list[FaceObservation]:
        """Menjalankan MediaPipe FaceLandmarker/FaceMesh pada satu gambar BGR."""
        small_h, small_w = bgr_frame.shape[:2]
        rgb = np.ascontiguousarray(cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB))

        if self._mode == "solutions":
            result = self._face_mesh.process(rgb)
            raw_faces = [f.landmark for f in (result.multi_face_landmarks or [])]
        else:
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = self._landmarker.detect(mp_image)
            raw_faces = list(result.face_landmarks or [])

        observations: list[FaceObservation] = []
        for landmarks in raw_faces:
            obs = _landmarks_to_observation(
                landmarks,
                small_w,
                small_h,
                orig_width,
                x_offset_px=x_offset_px,
                span_width_px=span_width_px,
            )
            if obs is not None:
                observations.append(obs)
        return observations

    def _detect_tiled_low_light(
        self,
        src_bgr: np.ndarray,
        orig_width: int,
    ) -> list[FaceObservation]:
        """Tahap 2: deteksi 2 tile horizontal tumpang tindih dengan pencahayaan diperbaiki."""
        src_h, src_w = src_bgr.shape[:2]
        scale_to_orig = float(orig_width) / float(src_w)
        found: list[FaceObservation] = []

        for x0_ratio, x1_ratio in ((0.0, 0.58), (0.42, 1.0)):
            x0 = int(round(src_w * x0_ratio))
            x1 = int(round(src_w * x1_ratio))
            tile_w = x1 - x0
            if tile_w <= 16:
                continue
            tile = src_bgr[:, x0:x1]
            if tile_w > TILE_DETECTION_WIDTH:
                new_h = max(2, int(round(src_h * (float(TILE_DETECTION_WIDTH) / float(tile_w)))))
                tile = cv2.resize(tile, (TILE_DETECTION_WIDTH, new_h), interpolation=cv2.INTER_AREA)
            enhanced_tile = _enhance_low_light_bgr(tile)
            obs_list = self._run_mediapipe(
                enhanced_tile,
                orig_width,
                x_offset_px=float(x0) * scale_to_orig,
                span_width_px=float(tile_w) * scale_to_orig,
            )
            found.extend(obs_list)

        return _deduplicate_faces(found, orig_width)

    def _detect_haar_fallback(
        self,
        small_bgr: np.ndarray,
        orig_width: int,
    ) -> list[FaceObservation]:
        """Tahap 3: fallback Haar frontal & profil samping (kiri/kanan) pada gambar dicerahkan."""
        small_h, small_w = small_bgr.shape[:2]
        enhanced = _enhance_low_light_bgr(small_bgr)
        gray = cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY)
        scale_x = float(orig_width) / float(small_w)
        frame_area = float(small_w * small_h)
        found: list[FaceObservation] = []

        if not self._haar_frontal.empty():
            for (x, y, bw, bh) in self._haar_frontal.detectMultiScale(
                gray, 1.1, 6, minSize=(32, 32)
            ):
                y_center_ratio = (float(y) + float(bh) / 2.0) / float(small_h)
                if y_center_ratio > HAAR_MAX_Y_CENTER_RATIO:
                    continue
                found.append(
                    FaceObservation(
                        center_x=(float(x) + float(bw) / 2.0) * scale_x,
                        mar=0.0,
                        area=float(bw * bh) / frame_area,
                    )
                )

        if not self._haar_profile.empty():
            for (x, y, bw, bh) in self._haar_profile.detectMultiScale(
                gray, 1.1, 5, minSize=(32, 32)
            ):
                y_center_ratio = (float(y) + float(bh) / 2.0) / float(small_h)
                if y_center_ratio > HAAR_MAX_Y_CENTER_RATIO:
                    continue
                found.append(
                    FaceObservation(
                        center_x=(float(x) + float(bw) / 2.0) * scale_x,
                        mar=0.0,
                        area=float(bw * bh) / frame_area,
                    )
                )
            flipped = cv2.flip(gray, 1)
            for (x, y, bw, bh) in self._haar_profile.detectMultiScale(
                flipped, 1.1, 5, minSize=(32, 32)
            ):
                y_center_ratio = (float(y) + float(bh) / 2.0) / float(small_h)
                if y_center_ratio > HAAR_MAX_Y_CENTER_RATIO:
                    continue
                mirrored_cx = float(small_w) - (float(x) + float(bw) / 2.0)
                found.append(
                    FaceObservation(
                        center_x=mirrored_cx * scale_x,
                        mar=0.0,
                        area=float(bw * bh) / frame_area,
                    )
                )

        return _deduplicate_faces(found, orig_width)

    def detect(
        self,
        small_bgr: np.ndarray,
        orig_width: int,
        *,
        full_bgr: np.ndarray | None = None,
    ) -> list[FaceObservation]:
        """Mendeteksi wajah dengan cascade 3 tahap dan mengembalikan koordinat asli."""
        # Tahap 1: MediaPipe cepat pada frame 640px
        faces = self._run_mediapipe(small_bgr, orig_width)
        if faces:
            return _deduplicate_faces(faces, orig_width)

        # Tahap 2: Rescue low-light & wide shot (2 tile horizontal + Gamma/CLAHE)
        src_for_tiles = full_bgr if full_bgr is not None else small_bgr
        faces = self._detect_tiled_low_light(src_for_tiles, orig_width)
        if faces:
            return faces

        # Tahap 3: Rescue profil samping via OpenCV Haar cascade
        return self._detect_haar_fallback(small_bgr, orig_width)

    def close(self) -> None:
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None
        if self._face_mesh is not None:
            self._face_mesh.close()
            self._face_mesh = None

    def __enter__(self) -> "_MediaPipeFaceDetector":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def _create_face_detector(model_path: Path | str | None = None) -> _MediaPipeFaceDetector:
    """Factory detektor wajah (dipisahkan agar mudah diuji dengan mock)."""
    return _MediaPipeFaceDetector(model_path=model_path)


def compute_hsv_histogram(frame_bgr: np.ndarray) -> np.ndarray:
    """Menghitung histogram warna HSV (H & S) ter-normalisasi untuk deteksi scene cut."""
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [32, 32], [0, 180, 0, 256])
    cv2.normalize(hist, hist, alpha=0.0, beta=1.0, norm_type=cv2.NORM_MINMAX)
    return hist


def compute_gray_thumbnail(frame_bgr: np.ndarray) -> np.ndarray:
    """Menghitung thumbnail grayscale 64x36 untuk deteksi scene cut spatial MAD."""
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, (64, 36), interpolation=cv2.INTER_AREA)


def is_scene_cut(
    prev_hist: np.ndarray | None,
    curr_hist: np.ndarray,
    threshold: float = SCENE_CUT_CORR_THRESHOLD,
    *,
    prev_thumb: np.ndarray | None = None,
    curr_thumb: np.ndarray | None = None,
    mad_threshold: float = SCENE_CUT_MAD_THRESHOLD,
) -> bool:
    """Mendeteksi perpindahan sudut kamera (kombinasi korelasi HSV dan spatial MAD)."""
    if prev_hist is None:
        return False
    corr = float(cv2.compareHist(prev_hist, curr_hist, cv2.HISTCMP_CORREL))
    if corr < threshold:
        return True
    if prev_thumb is not None and curr_thumb is not None:
        mad = float(np.mean(cv2.absdiff(prev_thumb, curr_thumb)))
        if mad > mad_threshold:
            return True
    return False


def _find_nearest_face(
    target_x: float,
    faces: list[FaceObservation],
    max_dist: float,
) -> tuple[int, FaceObservation] | None:
    """Mencari wajah terdekat dari koordinat horizontal tertentu dalam batas jarak."""
    best: tuple[int, FaceObservation] | None = None
    best_dist = max_dist
    for idx, face in enumerate(faces):
        dist = abs(face.center_x - target_x)
        if dist <= best_dist:
            best_dist = dist
            best = (idx, face)
    return best


class FaceTrackController:
    """State machine pelacakan wajah: Tripod Lock, Hard Cut pembicara, scene cut, fallback."""

    def __init__(
        self,
        frame_width: int,
        *,
        deadzone_ratio: float = DEADZONE_RATIO,
        recenter_confirm_sec: float = RECENTER_CONFIRM_SEC,
        smoothing_alpha: float = SMOOTHING_ALPHA,
        hysteresis_sec: float = SPEAKER_HYSTERESIS_SEC,
        mar_switch_margin: float = SPEAKER_MAR_SWITCH_MARGIN,
        mouth_open_min: float = MOUTH_OPEN_MIN_THRESHOLD,
        no_face_fallback_sec: float = NO_FACE_FALLBACK_SEC,
    ) -> None:
        self.frame_width: float = float(frame_width)
        self.center_x: float = self.frame_width / 2.0
        self.smoothed_x: float = self.center_x
        self.focus_x: float = self.center_x

        self.deadzone_px: float = deadzone_ratio * self.frame_width
        self.match_dist_px: float = FACE_MATCH_DISTANCE_RATIO * self.frame_width
        self.recenter_confirm_sec: float = recenter_confirm_sec
        self.smoothing_alpha: float = smoothing_alpha
        self.hysteresis_sec: float = hysteresis_sec
        self.mar_switch_margin: float = mar_switch_margin
        self.mouth_open_min: float = mouth_open_min
        self.no_face_fallback_sec: float = no_face_fallback_sec

        self._prev_faces: list[FaceObservation] = []
        self._challenger_x: float | None = None
        self._challenger_elapsed: float = 0.0
        self._no_face_elapsed: float = 0.0
        self._drift_elapsed: float = 0.0
        self._has_locked_face_in_shot: bool = False

    def _compute_activities(self, faces: list[FaceObservation]) -> list[float]:
        """Menghitung skor aktivitas mulut (MAR + perubahan MAR terhadap sampel sebelumnya)."""
        activities: list[float] = []
        for face in faces:
            matched = _find_nearest_face(face.center_x, self._prev_faces, self.match_dist_px)
            prev_mar = matched[1].mar if matched is not None else face.mar
            activity = face.mar + 1.5 * abs(face.mar - prev_mar)
            activities.append(activity)
        return activities

    def _pick_initial_face(
        self,
        faces: list[FaceObservation],
        activities: list[float],
    ) -> FaceObservation:
        """Memilih wajah paling aktif berbicara, atau wajah terbesar jika semua diam."""
        max_mar = max(f.mar for f in faces)
        if max_mar >= self.mouth_open_min:
            best_idx = max(range(len(faces)), key=lambda i: (activities[i], faces[i].area))
        else:
            best_idx = max(range(len(faces)), key=lambda i: faces[i].area)
        return faces[best_idx]

    def update(
        self,
        faces: list[FaceObservation],
        dt: float,
        *,
        scene_cut: bool = False,
    ) -> tuple[float, bool]:
        """Memperbarui koordinat target horizontal dan mengembalikan `(smoothed_x, snapped)`."""
        step_dt = max(0.0, float(dt))
        activities = self._compute_activities(faces) if faces else []

        if scene_cut:
            self._challenger_x = None
            self._challenger_elapsed = 0.0
            self._no_face_elapsed = 0.0
            self._drift_elapsed = 0.0
            if faces:
                chosen = self._pick_initial_face(faces, activities)
                self.focus_x = chosen.center_x
                self._has_locked_face_in_shot = True
            else:
                self.focus_x = self.center_x
                self._has_locked_face_in_shot = False
            self.smoothed_x = self.focus_x
            self._prev_faces = list(faces)
            return self.smoothed_x, True

        # Snap instan saat wajah pertama kali ditemukan pada shot baru (hindari merayap dari tengah).
        if faces and not self._has_locked_face_in_shot:
            chosen = faces[0] if len(faces) == 1 else self._pick_initial_face(faces, activities)
            self._no_face_elapsed = 0.0
            self._challenger_x = None
            self._challenger_elapsed = 0.0
            self._drift_elapsed = 0.0
            self.focus_x = chosen.center_x
            self.smoothed_x = chosen.center_x
            self._has_locked_face_in_shot = True
            self._prev_faces = list(faces)
            return self.smoothed_x, True

        target_x = self.focus_x

        if not faces:
            self._challenger_x = None
            self._challenger_elapsed = 0.0
            self._drift_elapsed = 0.0
            self._no_face_elapsed += step_dt
            if self._no_face_elapsed >= self.no_face_fallback_sec:
                target_x = self.center_x
                self.focus_x = self.center_x
                self._has_locked_face_in_shot = False
        elif len(faces) == 1:
            self._no_face_elapsed = 0.0
            self._challenger_x = None
            self._challenger_elapsed = 0.0
            target_x = faces[0].center_x
            self.focus_x = target_x
        else:
            self._no_face_elapsed = 0.0
            incumbent_match = _find_nearest_face(self.focus_x, faces, self.match_dist_px)
            best_idx = max(range(len(faces)), key=lambda i: (activities[i], faces[i].area))
            best_face = faces[best_idx]
            best_activity = activities[best_idx]

            if incumbent_match is None:
                chosen = self._pick_initial_face(faces, activities)
                self._challenger_x = None
                self._challenger_elapsed = 0.0
                target_x = chosen.center_x
                self.focus_x = target_x
            else:
                incumbent_idx, incumbent_face = incumbent_match
                incumbent_activity = activities[incumbent_idx]
                if best_idx == incumbent_idx:
                    self._challenger_x = None
                    self._challenger_elapsed = 0.0
                    target_x = incumbent_face.center_x
                    self.focus_x = target_x
                elif (
                    best_face.mar >= self.mouth_open_min
                    and best_activity > incumbent_activity + self.mar_switch_margin
                ):
                    if (
                        self._challenger_x is not None
                        and abs(best_face.center_x - self._challenger_x) <= self.match_dist_px
                    ):
                        self._challenger_elapsed += step_dt
                    else:
                        self._challenger_elapsed = step_dt
                    self._challenger_x = best_face.center_x

                    if self._challenger_elapsed >= self.hysteresis_sec:
                        # Hard Cut instan ke pembicara baru agar tidak panning melewati dinding kosong.
                        self.focus_x = best_face.center_x
                        self.smoothed_x = best_face.center_x
                        self._challenger_x = None
                        self._challenger_elapsed = 0.0
                        self._drift_elapsed = 0.0
                        self._prev_faces = list(faces)
                        return self.smoothed_x, True
                    else:
                        target_x = incumbent_face.center_x
                        self.focus_x = target_x
                else:
                    self._challenger_x = None
                    self._challenger_elapsed = 0.0
                    target_x = incumbent_face.center_x
                    self.focus_x = target_x

        self._prev_faces = list(faces)

        # Tripod Lock: tahan diam total di dalam deadzone; hanya geser bila konsisten keluar.
        if abs(target_x - self.smoothed_x) >= self.deadzone_px:
            if not faces and self._no_face_elapsed >= self.no_face_fallback_sec:
                self.smoothed_x += self.smoothing_alpha * (target_x - self.smoothed_x)
            else:
                self._drift_elapsed += step_dt
                if self._drift_elapsed >= self.recenter_confirm_sec:
                    self.smoothed_x += self.smoothing_alpha * (target_x - self.smoothed_x)
        else:
            self._drift_elapsed = 0.0

        return self.smoothed_x, False


def _resize_for_detection(frame_bgr: np.ndarray, max_width: int) -> np.ndarray:
    """Mengecilkan lebar frame sementara agar deteksi MediaPipe ringan di CPU."""
    height, width = frame_bgr.shape[:2]
    if width <= max_width:
        return frame_bgr
    scale = float(max_width) / float(width)
    new_height = max(2, int(round(height * scale)))
    return cv2.resize(frame_bgr, (max_width, new_height), interpolation=cv2.INTER_AREA)


def _crop_and_resize_frame(
    frame_bgr: np.ndarray,
    center_x: float,
    crop_w: int,
    crop_h: int,
    output_width: int,
    output_height: int,
) -> np.ndarray:
    """Memotong jendela 9:16 berpusat di `center_x` dan resize ke ukuran target."""
    frame_h, frame_w = frame_bgr.shape[:2]
    x1 = int(round(center_x - crop_w / 2.0))
    x1 = max(0, min(x1, frame_w - crop_w))
    y1 = max(0, (frame_h - crop_h) // 2)
    cropped = frame_bgr[y1 : y1 + crop_h, x1 : x1 + crop_w]
    if cropped.shape[1] == output_width and cropped.shape[0] == output_height:
        return cropped
    return cv2.resize(cropped, (output_width, output_height), interpolation=cv2.INTER_LINEAR)


def track_and_crop_video(
    input_video_path: Path | str,
    output_video_path: Path | str,
    *,
    sample_every_n: int = DEFAULT_SAMPLE_EVERY_N_FRAMES,
    detection_width: int = DEFAULT_DETECTION_WIDTH,
    output_width: int = TARGET_OUTPUT_WIDTH,
    output_height: int = TARGET_OUTPUT_HEIGHT,
    model_path: Path | str | None = None,
) -> Path:
    """Memproses potongan video menjadi crop 9:16 dinamis berbasis Auto Face-Tracking.

    Menulis ulang seluruh frame dengan FPS identik input (tanpa drop/duplikasi) agar
    sinkronisasi audio tetap terjaga saat digabung kembali lewat FFmpeg.
    """
    source_path = Path(input_video_path)
    if not source_path.exists():
        raise FileNotFoundError(f"File video input tidak ditemukan: {source_path}")
    if not source_path.is_file():
        raise ValueError(f"Path video input bukan sebuah file: {source_path}")

    if isinstance(sample_every_n, bool) or not isinstance(sample_every_n, int) or sample_every_n < 1:
        raise ValueError("sample_every_n harus berupa bilangan bulat >= 1.")
    if isinstance(detection_width, bool) or not isinstance(detection_width, int) or detection_width < 160:
        raise ValueError("detection_width harus berupa bilangan bulat >= 160.")

    ensure_workspace_dirs()
    target_path = Path(output_video_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(source_path))
    if not cap.isOpened():
        raise TrackingError(f"OpenCV gagal membuka file video: {source_path}")

    writer: cv2.VideoWriter | None = None
    detector: _MediaPipeFaceDetector | None = None
    frames_written = 0

    try:
        orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        if not math.isfinite(fps) or fps <= 0:
            fps = 30.0
        if orig_w <= 0 or orig_h <= 0:
            raise TrackingError(f"Dimensi video tidak valid ({orig_w}x{orig_h}): {source_path}")

        crop_w = min(orig_w, max(2, int(round(orig_h * 9 / 16))))
        crop_h = min(orig_h, max(2, int(round(orig_w * 16 / 9))))

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(target_path), fourcc, fps, (output_width, output_height))
        if not writer.isOpened():
            raise TrackingError(f"OpenCV gagal membuat VideoWriter untuk: {target_path}")

        detector = _create_face_detector(model_path=model_path)
        controller = FaceTrackController(orig_w)

        ok, first_frame = cap.read()
        if not ok or first_frame is None:
            raise TrackingError(f"Video tidak memiliki frame yang bisa dibaca: {source_path}")

        small_first = _resize_for_detection(first_frame, detection_width)
        prev_hist = compute_hsv_histogram(small_first)
        prev_thumb = compute_gray_thumbnail(small_first)
        first_faces = detector.detect(small_first, orig_w, full_bgr=first_frame)
        prev_x, _ = controller.update(first_faces, dt=0.0, scene_cut=True)

        writer.write(
            _crop_and_resize_frame(first_frame, prev_x, crop_w, crop_h, output_width, output_height)
        )
        frames_written += 1

        while True:
            chunk: list[np.ndarray] = []
            for _ in range(sample_every_n):
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                chunk.append(frame)

            if not chunk:
                break

            last_frame = chunk[-1]
            small_last = _resize_for_detection(last_frame, detection_width)
            curr_hist = compute_hsv_histogram(small_last)
            curr_thumb = compute_gray_thumbnail(small_last)
            cut = is_scene_cut(
                prev_hist,
                curr_hist,
                prev_thumb=prev_thumb,
                curr_thumb=curr_thumb,
            )
            prev_hist = curr_hist
            prev_thumb = curr_thumb

            faces = detector.detect(small_last, orig_w, full_bgr=last_frame)
            dt = float(len(chunk)) / fps
            next_x, snapped = controller.update(faces, dt=dt, scene_cut=cut)

            chunk_len = len(chunk)
            for idx, frame in enumerate(chunk):
                if snapped:
                    interp_x = next_x
                else:
                    ratio = float(idx + 1) / float(chunk_len)
                    interp_x = prev_x + (next_x - prev_x) * ratio
                writer.write(
                    _crop_and_resize_frame(
                        frame, interp_x, crop_w, crop_h, output_width, output_height
                    )
                )
                frames_written += 1

            prev_x = next_x
    except Exception:
        if writer is not None:
            writer.release()
            writer = None
        target_path.unlink(missing_ok=True)
        raise
    finally:
        if detector is not None:
            detector.close()
        if writer is not None:
            writer.release()
        cap.release()

    if frames_written == 0 or not target_path.exists() or target_path.stat().st_size == 0:
        target_path.unlink(missing_ok=True)
        raise TrackingError(f"Output video hasil tracking kosong: {target_path}")

    return target_path
