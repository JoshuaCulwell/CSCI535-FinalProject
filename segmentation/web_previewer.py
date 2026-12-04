"""
Side-by-side previewer for the five segmentation methods in methods.py:
  - Watershed, 4 neighbors, every local minimum
  - Watershed, 8 neighbors, every local minimum
  - Persistent watershed, 4 neighbors          parameter: persistence threshold h
  - Persistent watershed, 8 neighbors          parameter: persistence threshold h
  - Multi-Otsu                                 parameter: number of classes

Run from the project root with:  venv/bin/python segmentation/web_previewer.py
Then open http://127.0.0.1:5000
"""
import base64
import time
from io import BytesIO

import numpy as np
from flask import Flask, jsonify, render_template_string, request
from PIL import Image

from io_utils import class_rgb, prepare_gray, region_rgb
from methods import multi_otsu, watershed_all_minima, watershed_persistent

app = Flask(__name__)


# Each method takes (gray image, parameter) and returns (overlay image, summary text).
# Watershed overlays fill each region with its own color. Otsu's overlay is the class map
def _watershed(labels: np.ndarray) -> tuple[np.ndarray, str]:
    return region_rgb(labels), f"{labels.max()} regions"


def _otsu(gray: np.ndarray, n_classes: int) -> tuple[np.ndarray, str]:
    return class_rgb(multi_otsu(gray, n_classes), n_classes), f"{n_classes} classes"


# key used in the form and JSON -> (segmentation function, how to read its parameter, or None)
METHODS = {
    "ws_c4": (lambda gray, _: _watershed(watershed_all_minima(gray, 1)), None),
    "ws_c8": (lambda gray, _: _watershed(watershed_all_minima(gray, 2)), None),
    "ws_c4_persistent": (lambda gray, h: _watershed(watershed_persistent(gray, 1, h)), float),
    "ws_c8_persistent": (lambda gray, h: _watershed(watershed_persistent(gray, 2, h)), float),
    "otsu": (_otsu, int),
}


HTML = """
<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>Segmentation Comparison</title>

<style>
body {
    font-family: sans-serif;
    margin: 20px;
}

.controls {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 16px;
    margin-bottom: 12px;
}

.compare {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(380px, 1fr));
    gap: 20px;
}

.panel h3 {
    margin: 0 0 6px 0;
}

.panel .parameter {
    display: flex;
    align-items: center;
    gap: 8px;
    margin-bottom: 8px;
    min-height: 26px;
}

.panel .parameter input {
    width: 80px;
}

.status {
    color: #666;
    font-size: 0.9em;
}

.viewer {
    position: relative;
    width: 100%;
}

.viewer img {
    width: 100%;
    height: auto;
    display: block;
}

.viewer .overlay {
    position: absolute;
    top: 0;
    left: 0;
    width: 100%;
    height: 100%;
    pointer-events: none;
    image-rendering: pixelated;
}

.slider-container {
    margin: 20px 0;
    max-width: 1000px;
}

.slider-container label {
    display: flex;
    align-items: center;
    gap: 10px;
}

#slider {
    flex: 1;
}
</style>
</head>

<body>

<h2>Segmentation Comparison</h2>

<div class="controls">
    <input type="file" id="fileInput" accept="image/*">
    <label>Max side (px): <input id="maxSide" type="number" min="16" step="16" value="512" style="width: 80px"></label>
    <label><input id="invert" type="checkbox"> Invert (bright objects on dark background)</label>
    <button id="segmentButton">Segment</button>
</div>
<p>You can also paste an image with Ctrl+V. Leave max side empty to use the full image.</p>

<div class="slider-container">
    <label>
        <strong>Segmentation overlay:</strong>
        <input id="slider" type="range" min="0" max="100" value="50">
        <span id="sliderValue">50%</span>
    </label>
</div>

<div class="compare">

    <div class="panel">
        <h3>Watershed, 4 neighbors</h3>
        <div class="parameter">
            <span>Every local minimum</span>
            <span class="status" id="status_ws_c4"></span>
        </div>
        <div class="viewer">
            <img class="original">
            <img id="overlay_ws_c4" class="overlay">
        </div>
    </div>

    <div class="panel">
        <h3>Watershed, 8 neighbors</h3>
        <div class="parameter">
            <span>Every local minimum</span>
            <span class="status" id="status_ws_c8"></span>
        </div>
        <div class="viewer">
            <img class="original">
            <img id="overlay_ws_c8" class="overlay">
        </div>
    </div>

    <div class="panel">
        <h3>Persistent watershed, 4 neighbors</h3>
        <div class="parameter">
            <label for="param_ws_c4_persistent">Persistence &gt;</label>
            <input id="param_ws_c4_persistent" type="number" step="0.01" min="0" max="1" value="0.1">
            <span class="status" id="status_ws_c4_persistent"></span>
        </div>
        <div class="viewer">
            <img class="original">
            <img id="overlay_ws_c4_persistent" class="overlay">
        </div>
    </div>

    <div class="panel">
        <h3>Persistent watershed, 8 neighbors</h3>
        <div class="parameter">
            <label for="param_ws_c8_persistent">Persistence &gt;</label>
            <input id="param_ws_c8_persistent" type="number" step="0.01" min="0" max="1" value="0.1">
            <span class="status" id="status_ws_c8_persistent"></span>
        </div>
        <div class="viewer">
            <img class="original">
            <img id="overlay_ws_c8_persistent" class="overlay">
        </div>
    </div>

    <div class="panel">
        <h3>Multi-Otsu</h3>
        <div class="parameter">
            <label for="param_otsu">Classes:</label>
            <input id="param_otsu" type="number" step="1" min="2" max="5" value="3">
            <span class="status" id="status_otsu"></span>
        </div>
        <div class="viewer">
            <img class="original">
            <img id="overlay_otsu" class="overlay">
        </div>
    </div>

</div>

<script>

// Must match the keys in METHODS on the server
const METHOD_KEYS = ["ws_c4", "ws_c8", "ws_c4_persistent", "ws_c8_persistent", "otsu"];

let currentFile = null;

const slider = document.getElementById("slider");
const sliderValue = document.getElementById("sliderValue");


function applyOverlayOpacity() {
    const opacity = slider.value / 100;

    for (const key of METHOD_KEYS) {
        document.getElementById(`overlay_${key}`).style.opacity = opacity;
    }

    sliderValue.textContent = `${slider.value}%`;
}

slider.addEventListener("input", applyOverlayOpacity);


function loadImage(file) {
    currentFile = file;
    const imageUrl = URL.createObjectURL(file);

    // Shows the original image under every overlay, and clears old results
    for (const original of document.querySelectorAll(".original")) {
        original.src = imageUrl;
    }

    for (const key of METHOD_KEYS) {
        document.getElementById(`overlay_${key}`).removeAttribute("src");
        document.getElementById(`status_${key}`).textContent = "";
    }
}


document.getElementById("fileInput").addEventListener("change", e => {
    if (e.target.files.length) {
        loadImage(e.target.files[0]);
    }
});


document.addEventListener("paste", e => {
    for (const item of e.clipboardData.items) {
        if (item.type.startsWith("image/")) {
            loadImage(item.getAsFile());
            break;
        }
    }
});


document.getElementById("segmentButton").addEventListener("click", async () => {
    if (!currentFile) {
        alert("Choose or paste an image");
        return;
    }

    const data = new FormData();
    data.append("image", currentFile);
    data.append("max_side", document.getElementById("maxSide").value);
    data.append("invert", document.getElementById("invert").checked ? "1" : "");

    for (const key of METHOD_KEYS) {
        const input = document.getElementById(`param_${key}`);
        if (input) {
            data.append(`param_${key}`, input.value);
        }
    }

    const button = document.getElementById("segmentButton");
    button.disabled = true;
    button.textContent = "Segmenting...";

    try {
        const response = await fetch("/segment", { method: "POST", body: data });

        if (!response.ok) {
            alert("Segmentation failed");
            return;
        }

        const result = await response.json();

        for (const key of METHOD_KEYS) {
            const overlay = document.getElementById(`overlay_${key}`);
            const status = document.getElementById(`status_${key}`);
            const methodResult = result[key];

            if (methodResult.error) {
                overlay.removeAttribute("src");
                status.textContent = `Error: ${methodResult.error}`;
            } else {
                overlay.src = "data:image/png;base64," + methodResult.image;
                status.textContent = `${methodResult.summary}, ${methodResult.seconds.toFixed(2)}s`;
            }
        }

        applyOverlayOpacity();

    } catch (error) {
        console.error(error);
        alert("Segmentation failed");

    } finally {
        button.disabled = false;
        button.textContent = "Segment";
    }
});

applyOverlayOpacity();

</script>

</body>
</html>
"""


@app.route("/")
def index():
    return render_template_string(HTML)


def image_to_base64(image: np.ndarray) -> str:
    output = BytesIO()
    Image.fromarray(image).save(output, format="PNG")
    return base64.b64encode(output.getvalue()).decode("ascii")


@app.route("/segment", methods=["POST"])
def segment():
    # Converting to RGB handles palette, grayscale and RGBA uploads the same way
    image = np.array(Image.open(request.files["image"]).convert("RGB"))
    max_side = int(request.form["max_side"]) if request.form.get("max_side") else None
    gray = prepare_gray(image, max_side=max_side, invert=bool(request.form.get("invert")))

    results = {}

    for key, (segment_function, parse_parameter) in METHODS.items():
        # Runs each method on its own, so one method failing (for example, too many Otsu classes for
        # the image) still shows the other results
        try:
            parameter = parse_parameter(request.form[f"param_{key}"]) if parse_parameter else None

            start = time.perf_counter()
            overlay, summary = segment_function(gray, parameter)
            seconds = time.perf_counter() - start

            results[key] = {
                "image": image_to_base64(overlay),
                "summary": summary,
                "seconds": seconds,
            }

        except Exception as error:
            results[key] = {"error": str(error)}

    return jsonify(results)


if __name__ == "__main__":
    app.run()
