"""
Flask Web Application & Inference Logger for GTSRB Traffic Sign CNN.
Provides:
  - Image classification via PC file upload, remote URL, or live image search
  - Optional center-crop preprocessing toggle for full-frame photos
  - Confidence gating (>=85% PASS vs <85% UNCERTAIN) aligned with AV safety audit
  - Persistent structured inference & system logs (/logs and /api/logs)
  - Model performance & safety audit plots viewer (/outputs/<filename>)
"""

import base64
import io
import json
import os
import threading
import time
import urllib.parse
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests
import torch
from flask import Flask, Response, jsonify, render_template, request, send_from_directory
from PIL import Image, ImageOps
from torchvision import transforms

from .config import (
    CHECKPOINT_DIR,
    DATA_DIR,
    DEVICE,
    IMAGE_SIZE,
    MEAN,
    NUM_CLASSES,
    OUTPUTS_DIR,
    PROJECT_ROOT,
    SIGN_CATEGORIES,
    SIGN_CLASSES,
)
from .model import TrafficSignCNN, count_parameters

CONFIDENCE_THRESHOLD = 85.0
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB
LOGS_DIR = PROJECT_ROOT / "logs"
LOG_FILE = LOGS_DIR / "inference_logs.jsonl"
ALLOWED_OUTPUT_FILES = {
    "training_curves.png",
    "per_class_accuracy.png",
    "confusion_matrix.png",
    "misclassified_examples.png",
}
HTTP_HEADERS = {"User-Agent": "GTSRB-TrafficSign-CNN/1.0 (https://github.com/IriXsi/gtsrb-traffic-sign-cnn)"}


def get_sign_category(class_id: int) -> str:
    """Return the human-readable category group for a GTSRB class ID."""
    for category, ids in SIGN_CATEGORIES.items():
        if class_id in ids:
            return category
    return "Other"


class InferenceLogger:
    """Thread-safe structured logger backed by JSONL file + in-memory buffer."""

    def __init__(self, log_file: Path = LOG_FILE, max_memory: int = 500):
        self.log_file = log_file
        self.log_file.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._entries: deque = deque(maxlen=max_memory)
        self._load_existing()

    def _load_existing(self) -> None:
        if not self.log_file.exists():
            return
        try:
            with open(self.log_file, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        self._entries.append(json.loads(line))
        except Exception:
            pass

    def log(
        self,
        level: str,
        event: str,
        source: str,
        prediction: str = "-",
        confidence: Optional[float] = None,
        latency_ms: Optional[float] = None,
        details: str = "",
    ) -> Dict[str, Any]:
        entry = {
            "id": int(time.time() * 1000),
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "level": level,
            "event": event,
            "source": source,
            "prediction": prediction,
            "confidence": round(confidence, 2) if confidence is not None else None,
            "latency_ms": round(latency_ms, 2) if latency_ms is not None else None,
            "details": details,
        }
        with self._lock:
            self._entries.append(entry)
            with open(self.log_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry) + "\n")
        return entry

    def get_entries(self, level: str = "ALL", query: str = "") -> List[Dict[str, Any]]:
        with self._lock:
            items = list(reversed(self._entries))
        if level and level.upper() != "ALL":
            items = [e for e in items if e["level"].upper() == level.upper()]
        if query:
            q = query.lower().strip()
            items = [
                e
                for e in items
                if q in e["source"].lower()
                or q in e["prediction"].lower()
                or q in e["details"].lower()
                or q in e["event"].lower()
            ]
        return items

    def summary(self) -> Dict[str, int]:
        with self._lock:
            items = list(self._entries)
        return {
            "total": len(items),
            "pass": sum(1 for e in items if e["level"] == "PASS"),
            "uncertain": sum(1 for e in items if e["level"] == "UNCERTAIN"),
            "error": sum(1 for e in items if e["level"] == "ERROR"),
            "info": sum(1 for e in items if e["level"] == "INFO"),
        }

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            if self.log_file.exists():
                self.log_file.write_text("", encoding="utf-8")


def _pil_to_data_uri(img: Image.Image, fmt: str = "PNG") -> str:
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    mime = "image/png" if fmt.upper() == "PNG" else "image/jpeg"
    return f"data:{mime};base64,{encoded}"


def _fetch_image_from_url(url: str) -> Tuple[bytes, str]:
    parsed = urllib.parse.urlparse(url.strip())
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError("Please enter a valid http:// or https:// image URL.")

    try:
        resp = requests.get(url.strip(), headers=HTTP_HEADERS, timeout=12, stream=True)
        resp.raise_for_status()
        content_type = resp.headers.get("Content-Type", "")
        chunks = []
        total = 0
        for chunk in resp.iter_content(chunk_size=65536):
            if chunk:
                total += len(chunk)
                if total > MAX_UPLOAD_BYTES:
                    raise ValueError("Remote image exceeds the 10 MB size limit.")
                chunks.append(chunk)
        return b"".join(chunks), content_type
    except requests.HTTPError as e:
        code = e.response.status_code if e.response is not None else "error"
        raise ValueError(f"Server returned HTTP {code} while fetching URL.") from e
    except requests.RequestException as e:
        raise ValueError(f"Could not reach URL ({e}).") from e


def _search_google_custom(query: str, api_key: str, cx: str, limit: int = 12) -> List[Dict[str, str]]:
    """Query official Google Custom Search JSON API (image search)."""
    results: List[Dict[str, str]] = []
    # Google CSE returns max 10 per call
    num = min(limit, 10)
    resp = requests.get(
        "https://www.googleapis.com/customsearch/v1",
        params={
            "q": query,
            "cx": cx,
            "key": api_key,
            "searchType": "image",
            "num": num,
            "safe": "active",
        },
        headers=HTTP_HEADERS,
        timeout=10,
    )
    resp.raise_for_status()
    data = resp.json()
    for item in data.get("items", []):
        link = item.get("link")
        if not link:
            continue
        thumb = item.get("image", {}).get("thumbnailLink") or link
        results.append({
            "title": item.get("title") or "Google Image",
            "thumb_url": thumb,
            "image_url": link,
            "provider": "Google Images",
        })
    return results


def _search_openverse(query: str, limit: int = 8) -> List[Dict[str, str]]:
    """Query Openverse public image search API (no key required)."""
    resp = requests.get(
        "https://api.openverse.org/v1/images/",
        params={"q": query, "page_size": limit},
        headers=HTTP_HEADERS,
        timeout=10,
    )
    resp.raise_for_status()
    results: List[Dict[str, str]] = []
    for item in resp.json().get("results", []):
        img_url = item.get("url")
        thumb = item.get("thumbnail") or img_url
        if not img_url and not thumb:
            continue
        results.append({
            "title": item.get("title") or "Openverse Image",
            "thumb_url": thumb,
            "image_url": thumb or img_url,
            "provider": "Openverse",
        })
    return results


def _search_wikimedia(query: str, limit: int = 8) -> List[Dict[str, str]]:
    """Query Wikimedia Commons public API (renders crisp SVG/JPG sign thumbnails)."""
    resp = requests.get(
        "https://commons.wikimedia.org/w/api.php",
        params={
            "action": "query",
            "generator": "search",
            "gsrsearch": query,
            "gsrnamespace": 6,
            "gsrlimit": limit,
            "prop": "imageinfo",
            "iiprop": "url|mime|size",
            "iiurlwidth": 320,
            "format": "json",
        },
        headers=HTTP_HEADERS,
        timeout=10,
    )
    resp.raise_for_status()
    pages = resp.json().get("query", {}).get("pages", {})
    results: List[Dict[str, str]] = []
    for p in pages.values():
        info = (p.get("imageinfo") or [{}])[0]
        thumb = info.get("thumburl") or info.get("url")
        if not thumb:
            continue
        mime = info.get("mime", "")
        # Skip non-image documents like PDFs if any slip through
        if mime and not mime.startswith("image/"):
            continue
        title = (p.get("title") or "Wikimedia Sign").replace("File:", "")
        results.append({
            "title": title,
            "thumb_url": thumb,
            "image_url": thumb,
            "provider": "Wikimedia",
        })
    return results


def search_web_images(
    query: str,
    provider: str = "auto",
    google_api_key: str = "",
    google_cx: str = "",
    limit: int = 12,
) -> Tuple[List[Dict[str, str]], str]:
    """
    Search for traffic sign images across Google Custom Search (if configured)
    or public APIs (Openverse + Wikimedia Commons).
    """
    api_key = (google_api_key or os.environ.get("GOOGLE_API_KEY", "")).strip()
    cx = (google_cx or os.environ.get("GOOGLE_CSE_ID", "")).strip()

    if provider == "google" or (provider == "auto" and api_key and cx):
        if not (api_key and cx):
            raise ValueError("Google Custom Search requires both an API Key and a Search Engine ID (CX).")
        return _search_google_custom(query, api_key, cx, limit=limit), "Google Custom Search"

    combined: List[Dict[str, str]] = []
    errors: List[str] = []

    if provider in ("auto", "wikimedia"):
        try:
            combined.extend(_search_wikimedia(query, limit=6 if provider == "auto" else limit))
        except Exception as exc:
            errors.append(f"Wikimedia: {exc}")

    if provider in ("auto", "openverse"):
        try:
            combined.extend(_search_openverse(query, limit=6 if provider == "auto" else limit))
        except Exception as exc:
            errors.append(f"Openverse: {exc}")

    if not combined and errors:
        raise ValueError("Image search failed (" + "; ".join(errors) + ")")

    # Deduplicate by thumb_url
    seen = set()
    unique: List[Dict[str, str]] = []
    for item in combined:
        if item["thumb_url"] not in seen:
            seen.add(item["thumb_url"])
            unique.append(item)

    used_label = "Wikimedia + Openverse" if provider == "auto" else provider.capitalize()
    return unique[:limit], used_label


def _apply_center_crop(img: Image.Image, ratio: float = 0.70) -> Image.Image:
    w, h = img.size
    side = int(min(w, h) * ratio)
    if side < 16:
        return img
    left = (w - side) // 2
    top = (h - side) // 2
    return img.crop((left, top, left + side, top + side))


def _load_sample_test_images() -> List[Dict[str, str]]:
    """
    Loads up to 4 real GTSRB test sign thumbnails if data/gtsrb is extracted locally.
    Returns empty list gracefully when dataset is absent.
    """
    csv_path = DATA_DIR / "gtsrb" / "GT-final_test.csv"
    img_dir = DATA_DIR / "gtsrb" / "GTSRB" / "Final_Test" / "Images"
    if not csv_path.exists() or not img_dir.exists():
        return []

    target_classes = {14: "Stop", 1: "Speed limit (30km/h)", 22: "Bumpy road", 13: "Yield"}
    found: Dict[int, Dict[str, str]] = {}

    try:
        with open(csv_path, "r", encoding="utf-8") as f:
            f.readline()
            for line in f:
                parts = line.strip().split(";")
                if len(parts) < 8:
                    continue
                fname, cls_id = parts[0], int(parts[7])
                if cls_id in target_classes and cls_id not in found:
                    p = img_dir / fname
                    if p.exists():
                        with Image.open(p) as im:
                            rgb = im.convert("RGB")
                            thumb = rgb.resize((96, 96), Image.Resampling.NEAREST)
                            found[cls_id] = {
                                "id": str(cls_id),
                                "filename": fname,
                                "true_label": f"[{cls_id}] {SIGN_CLASSES[cls_id]}",
                                "short_name": target_classes[cls_id],
                                "data_uri": _pil_to_data_uri(thumb),
                            }
                if len(found) == len(target_classes):
                    break
    except Exception:
        return []

    return list(found.values())


def create_app(checkpoint_path: Optional[Path] = None) -> Flask:
    """Create and configure the Flask web application."""
    app = Flask(
        __name__,
        template_folder=str(PROJECT_ROOT / "templates"),
    )
    app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES

    ckpt_path = Path(checkpoint_path) if checkpoint_path else (CHECKPOINT_DIR / "best_traffic_sign_cnn.pt")
    logger = InferenceLogger()

    # Load model once at startup
    model = TrafficSignCNN(num_classes=NUM_CLASSES)
    model_loaded = False
    ckpt_meta: Dict[str, Any] = {
        "loaded": False,
        "path": str(ckpt_path),
        "epoch": None,
        "val_acc": None,
        "params": count_parameters(model),
        "device": str(DEVICE),
        "google_env_configured": bool(os.environ.get("GOOGLE_API_KEY") and os.environ.get("GOOGLE_CSE_ID")),
    }

    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=DEVICE)
        state_dict = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
        model.load_state_dict(state_dict)
        model_loaded = True
        ckpt_meta["loaded"] = True
        ckpt_meta["epoch"] = ckpt.get("epoch") if isinstance(ckpt, dict) else None
        ckpt_meta["val_acc"] = round(float(ckpt["val_acc"]), 2) if isinstance(ckpt, dict) and "val_acc" in ckpt else None
        logger.log(
            level="INFO",
            event="SYSTEM",
            source=ckpt_path.name,
            details=(
                f"Model loaded on {DEVICE} | params={ckpt_meta['params']:,}"
                + (f" | epoch={ckpt_meta['epoch']} val_acc={ckpt_meta['val_acc']}%" if ckpt_meta["val_acc"] else "")
            ),
        )
    else:
        logger.log(
            level="ERROR",
            event="SYSTEM",
            source=str(ckpt_path),
            details="Checkpoint file not found. Running with untrained weights.",
        )

    model.to(DEVICE)
    model.eval()

    eval_transform = transforms.Compose([
        transforms.Resize(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=torch.tensor([0.2724, 0.2608, 0.2669]).tolist()),
    ])

    samples_cache = _load_sample_test_images()
    sign_catalog = [
        {"id": i, "name": SIGN_CLASSES[i], "category": get_sign_category(i)}
        for i in range(NUM_CLASSES)
    ]

    def run_inference(pil_img: Image.Image, source_type: str, source_label: str, center_crop: bool) -> Dict[str, Any]:
        t0 = time.perf_counter()
        rgb = ImageOps.exif_transpose(pil_img).convert("RGB")
        orig_w, orig_h = rgb.size

        processed = _apply_center_crop(rgb) if center_crop else rgb
        crop_w, crop_h = processed.size

        tensor_img = eval_transform(processed).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            logits = model(tensor_img)
            probs = torch.softmax(logits, dim=1).squeeze(0)

        top5_probs, top5_ids = torch.topk(probs, 5)
        top_id = int(top5_ids[0].item())
        top_conf = float(top5_probs[0].item() * 100.0)
        top_name = SIGN_CLASSES[top_id]
        category = get_sign_category(top_id)
        gate_passed = top_conf >= CONFIDENCE_THRESHOLD
        latency_ms = (time.perf_counter() - t0) * 1000.0

        display_orig = rgb.copy()
        display_orig.thumbnail((520, 520), Image.Resampling.LANCZOS)
        cnn_32 = processed.resize(IMAGE_SIZE, Image.Resampling.BILINEAR)
        cnn_view = cnn_32.resize((160, 160), Image.Resampling.NEAREST)

        top5 = [
            {
                "id": int(idx.item()),
                "name": SIGN_CLASSES[int(idx.item())],
                "category": get_sign_category(int(idx.item())),
                "confidence": round(float(p.item() * 100.0), 2),
            }
            for idx, p in zip(top5_ids, top5_probs)
        ]

        level = "PASS" if gate_passed else "UNCERTAIN"
        gate_label = (
            f"CONFIDENCE PASS (>= {CONFIDENCE_THRESHOLD:.0f}%)"
            if gate_passed
            else f"SAFETY GATE: UNCERTAIN (< {CONFIDENCE_THRESHOLD:.0f}%)"
        )
        crop_note = f" | center-cropped {crop_w}x{crop_h}" if center_crop else ""
        log_entry = logger.log(
            level=level,
            event=source_type,
            source=source_label,
            prediction=f"[{top_id}] {top_name}",
            confidence=top_conf,
            latency_ms=latency_ms,
            details=f"orig={orig_w}x{orig_h}{crop_note} | {category} | {gate_label}",
        )

        return {
            "ok": True,
            "model_loaded": model_loaded,
            "prediction": {
                "id": top_id,
                "name": top_name,
                "category": category,
                "confidence": round(top_conf, 2),
                "gate_passed": gate_passed,
                "gate_threshold": CONFIDENCE_THRESHOLD,
            },
            "top5": top5,
            "meta": {
                "source_type": source_type,
                "source": source_label,
                "original_size": f"{orig_w} x {orig_h} px",
                "center_crop": center_crop,
                "latency_ms": round(latency_ms, 2),
                "timestamp": log_entry["timestamp"],
            },
            "previews": {
                "original": _pil_to_data_uri(display_orig, fmt="PNG"),
                "cnn_input": _pil_to_data_uri(cnn_view, fmt="PNG"),
            },
        }

    @app.route("/")
    def index():
        return render_template(
            "index.html",
            initial_tab="classifier",
            model_meta=ckpt_meta,
            confidence_threshold=CONFIDENCE_THRESHOLD,
            samples=samples_cache,
            sign_catalog=sign_catalog,
            has_outputs=any((OUTPUTS_DIR / f).exists() for f in ALLOWED_OUTPUT_FILES),
        )

    @app.route("/logs")
    def logs_page():
        return render_template(
            "index.html",
            initial_tab="logs",
            model_meta=ckpt_meta,
            confidence_threshold=CONFIDENCE_THRESHOLD,
            samples=samples_cache,
            sign_catalog=sign_catalog,
            has_outputs=any((OUTPUTS_DIR / f).exists() for f in ALLOWED_OUTPUT_FILES),
        )

    @app.route("/api/health")
    def health():
        return jsonify({"ok": True, "model": ckpt_meta, "logs": logger.summary()})

    @app.route("/api/search", methods=["POST", "GET"])
    def image_search():
        if request.method == "POST":
            payload = request.get_json(silent=True) or {}
            query = (payload.get("q") or "").strip()
            provider = (payload.get("provider") or "auto").strip().lower()
            google_key = (payload.get("google_api_key") or "").strip()
            google_cx = (payload.get("google_cx") or "").strip()
        else:
            query = (request.args.get("q") or "").strip()
            provider = (request.args.get("provider") or "auto").strip().lower()
            google_key = ""
            google_cx = ""

        if not query:
            return jsonify({"ok": False, "error": "Please enter a search query (e.g. 'German stop sign')."}), 400

        try:
            results, used_provider = search_web_images(
                query=query,
                provider=provider,
                google_api_key=google_key,
                google_cx=google_cx,
                limit=12,
            )
            logger.log(
                level="INFO",
                event="IMAGE_SEARCH",
                source=query,
                details=f"Provider: {used_provider} | returned {len(results)} images",
            )
            return jsonify({"ok": True, "provider": used_provider, "query": query, "results": results})
        except Exception as exc:
            logger.log(
                level="ERROR",
                event="IMAGE_SEARCH",
                source=query,
                details=f"Search failed: {exc}",
            )
            return jsonify({"ok": False, "error": str(exc)}), 400

    @app.route("/api/predict", methods=["POST"])
    def predict():
        center_crop = request.form.get("center_crop", "false").lower() == "true"

        # Case 1: Uploaded file from PC
        if "file" in request.files and request.files["file"].filename:
            f = request.files["file"]
            filename = Path(f.filename).name
            try:
                raw_bytes = f.read()
                if not raw_bytes:
                    raise ValueError("Uploaded file is empty.")
                img = Image.open(io.BytesIO(raw_bytes))
                img.load()
                return jsonify(run_inference(img, "PC_UPLOAD", filename, center_crop))
            except Exception as exc:
                logger.log(
                    level="ERROR",
                    event="PC_UPLOAD",
                    source=filename,
                    details=f"Invalid image upload: {exc}",
                )
                return jsonify({"ok": False, "error": f"Could not read image '{filename}': {exc}"}), 400

        # Case 2: JSON payload (URL, Image Search click, or local sample)
        payload = request.get_json(silent=True) or {}
        if "center_crop" in payload:
            center_crop = bool(payload["center_crop"])

        image_url = (payload.get("image_url") or request.form.get("image_url") or "").strip()
        if image_url:
            source_type = payload.get("source_type") or "URL_FETCH"
            if source_type not in ("URL_FETCH", "SEARCH_CLICK"):
                source_type = "URL_FETCH"
            source_title = payload.get("source_title")
            source_label = f"{source_title} ({image_url})" if source_title else image_url
            try:
                raw_bytes, _ = _fetch_image_from_url(image_url)
                img = Image.open(io.BytesIO(raw_bytes))
                img.load()
                return jsonify(run_inference(img, source_type, source_label, center_crop))
            except Exception as exc:
                logger.log(
                    level="ERROR",
                    event=source_type,
                    source=source_label,
                    details=f"URL inference failed: {exc}",
                )
                return jsonify({"ok": False, "error": str(exc)}), 400

        sample_id = payload.get("sample_id")
        if sample_id is not None:
            match = next((s for s in samples_cache if s["id"] == str(sample_id)), None)
            if not match:
                return jsonify({"ok": False, "error": "Sample sign not found locally."}), 404
            sample_path = DATA_DIR / "gtsrb" / "GTSRB" / "Final_Test" / "Images" / match["filename"]
            try:
                with Image.open(sample_path) as img:
                    res = run_inference(img, "SAMPLE_TEST", f"{match['filename']} (True: {match['true_label']})", center_crop)
                res["meta"]["true_label"] = match["true_label"]
                return jsonify(res)
            except Exception as exc:
                logger.log(level="ERROR", event="SAMPLE_TEST", source=match["filename"], details=str(exc))
                return jsonify({"ok": False, "error": str(exc)}), 400

        return jsonify({"ok": False, "error": "Please select an image file or provide an image URL."}), 400

    @app.route("/api/logs", methods=["GET"])
    def get_logs():
        level = request.args.get("level", "ALL")
        query = request.args.get("q", "")
        return jsonify({
            "ok": True,
            "summary": logger.summary(),
            "entries": logger.get_entries(level=level, query=query),
        })

    @app.route("/api/logs/clear", methods=["POST"])
    def clear_logs():
        logger.clear()
        logger.log(level="INFO", event="SYSTEM", source="Web Console", details="Inference log history cleared by user.")
        return jsonify({"ok": True, "summary": logger.summary(), "entries": logger.get_entries()})

    @app.route("/api/logs/download", methods=["GET"])
    def download_logs():
        content = LOG_FILE.read_text(encoding="utf-8") if LOG_FILE.exists() else ""
        return Response(
            content,
            mimetype="application/x-ndjson",
            headers={"Content-Disposition": "attachment; filename=gtsrb_inference_logs.jsonl"},
        )

    @app.route("/outputs/<path:filename>")
    def serve_output_plot(filename: str):
        if filename not in ALLOWED_OUTPUT_FILES:
            return jsonify({"error": "Not found"}), 404
        return send_from_directory(str(OUTPUTS_DIR), filename)

    return app
