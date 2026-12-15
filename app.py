"""Flask browser interface + JSON endpoint for reproducible parity testing."""
from __future__ import annotations

import base64
import io
import warnings
from functools import lru_cache

from flask import Flask, jsonify, render_template, request
from PIL import Image, UnidentifiedImageError
from werkzeug.exceptions import RequestEntityTooLarge

from inference import ImagePredictor

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png"}
MAX_IMAGE_PIXELS = 16_000_000
Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS


@lru_cache(maxsize=1)
def get_predictor() -> ImagePredictor:
    # Loads the trained checkpoint exactly once, when the first valid upload arrives.
    return ImagePredictor()


def read_uploaded_image(file) -> Image.Image:
    if file is None or not file.filename:
        raise ValueError("Please choose a JPG or PNG image before analysing.")
    extension = file.filename.rsplit(".", 1)[-1].lower() if "." in file.filename else ""
    if extension not in ALLOWED_EXTENSIONS:
        raise ValueError("Unsupported file type. Please upload a JPG or PNG image.")
    contents = file.read()
    if not contents:
        raise ValueError("The uploaded file is empty. Choose a valid image.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(contents)) as im:
                if im.format not in {"JPEG", "PNG"}:
                    raise ValueError("The file content is not a JPEG or PNG image.")
                if im.width * im.height > MAX_IMAGE_PIXELS:
                    raise ValueError("Image dimensions are too large.")
                rgb = im.convert("RGB")
                rgb.load()
                return rgb
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise ValueError("The image is invalid, corrupted, or too large to decode.") from exc


def create_app(predictor=None) -> Flask:
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024
    app.config["TESTING"] = False

    @app.get("/")
    def index():
        return render_template("index.html", result=None, error=None, preview=None)

    def analyse():
        image = read_uploaded_image(request.files.get("image"))
        service = predictor if predictor is not None else get_predictor()
        return image, service.predict(image)

    @app.post("/")
    def upload():
        try:
            image, result = analyse()
            thumb = image.copy()
            thumb.thumbnail((520, 520))
            buffer = io.BytesIO()
            thumb.save(buffer, format="PNG")
            preview = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
            return render_template("index.html", result=result, error=None, preview=preview)
        except (ValueError, FileNotFoundError) as exc:
            return render_template("index.html", result=None, error=str(exc), preview=None), 400

    @app.post("/api/predict")
    def predict_api():
        try:
            _, result = analyse()
            return jsonify(result)
        except (ValueError, FileNotFoundError) as exc:
            return jsonify({"error": str(exc)}), 400

    @app.errorhandler(RequestEntityTooLarge)
    def too_large(_exc):
        msg = "File too large. Upload a JPG or PNG smaller than 8 MB."
        if request.path.startswith("/api/"):
            return jsonify({"error": msg}), 413
        return render_template("index.html", result=None, error=msg, preview=None), 413

    return app


app = create_app()

if __name__ == "__main__":
    # Development server for local coursework demonstration, not production hosting.
    app.run(host="127.0.0.1", port=5000, debug=False)
