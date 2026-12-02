"""
Side-by-side previewer for all four segmentation methods:
  - H0 / our watershed        (watershed_segmentation.py)          parameter: min persistence
  - H1 / our persistent loops (h1_segmentation.py)                 parameter: min persistence
  - scikit-image watershed    (skimage_watershed_segmentation.py)  parameter: h-minima depth
  - Otsu thresholding         (otsu_segmentation.py)               parameter: number of classes

Run from the project root with:  python web_app_previewer/server_comparison.py
"""
from flask import Flask, request, render_template_string, jsonify
from PIL import Image
from io import BytesIO
from pathlib import Path
import sys
import time
import base64
import numpy as np

sys.path.append(str(Path(__file__).resolve().parent.parent))
from watershed_segmentation import segment_single_image_web as h0
from h1_segmentation import segment_single_image_web as h1
from skimage_watershed_segmentation import segment_single_image_web as skimage_watershed
from otsu_segmentation import segment_single_image_web as otsu


app = Flask(__name__)


# One entry per method: (key used in the form / JSON, segmentation function, how to read its parameter)
METHODS = [
    ("h0", h0, float),
    ("h1", h1, float),
    ("skimage_watershed", skimage_watershed, float),
    ("otsu", otsu, int),
]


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
    margin-bottom: 20px;
}

#segmentButton {
    margin-top: 12px;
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
}

.panel .parameter input {
    width: 80px;
}

.panel .status {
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
    opacity: .5;
    pointer-events: none;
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
    <p>You can also paste an image with Ctrl+V.</p>
    <button id="segmentButton">Segment</button>
</div>

<div class="slider-container">
    <label>
        <strong>Segmentation overlay:</strong>
        <input id="slider" type="range" min="0" max="100" value="50">
        <span id="sliderValue">50%</span>
    </label>
</div>

<div class="compare">

    <div class="panel">
        <h3>H0 / Our Watershed</h3>
        <div class="parameter">
            <label for="param_h0">Min persistence:</label>
            <input id="param_h0" type="number" step="0.01" value="0.13">
            <span class="status" id="status_h0"></span>
        </div>
        <div class="viewer">
            <img class="original">
            <img id="overlay_h0" class="overlay">
        </div>
    </div>

    <div class="panel">
        <h3>H1 / Our Persistent Loops</h3>
        <div class="parameter">
            <label for="param_h1">Min persistence:</label>
            <input id="param_h1" type="number" step="0.01" value="0.13">
            <span class="status" id="status_h1"></span>
        </div>
        <div class="viewer">
            <img class="original">
            <img id="overlay_h1" class="overlay">
        </div>
    </div>

    <div class="panel">
        <h3>scikit-image Watershed (gradient + h-minima)</h3>
        <div class="parameter">
            <label for="param_skimage_watershed">h-minima depth:</label>
            <input id="param_skimage_watershed" type="number" step="0.01" min="0" max="1" value="0.1">
            <span class="status" id="status_skimage_watershed"></span>
        </div>
        <div class="viewer">
            <img class="original">
            <img id="overlay_skimage_watershed" class="overlay">
        </div>
    </div>

    <div class="panel">
        <h3>Otsu Thresholding (scikit-image)</h3>
        <div class="parameter">
            <label for="param_otsu">Classes:</label>
            <input id="param_otsu" type="number" step="1" min="2" max="5" value="2">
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
const METHOD_KEYS = ["h0", "h1", "skimage_watershed", "otsu"];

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

    for (const key of METHOD_KEYS) {
        data.append(`param_${key}`, document.getElementById(`param_${key}`).value);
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
                status.textContent = `${methodResult.seconds.toFixed(2)}s`;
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

</script>

</body>
</html>
"""


@app.route("/")
def index():
    return render_template_string(HTML)


def image_to_base64(image: Image.Image) -> str:
    output = BytesIO()
    image.save(output, format="PNG")
    return base64.b64encode(output.getvalue()).decode("ascii")


@app.route("/segment", methods=["POST"])
def segment():
    uploaded = request.files["image"]
    image = np.array(Image.open(uploaded))

    results = {}

    for key, segment_function, parse_parameter in METHODS:
        # Runs each method on its own, so one method failing (for example, too many Otsu classes for
        # the image) still shows the other three results
        try:
            parameter = parse_parameter(request.form[f"param_{key}"])

            start = time.perf_counter()
            rgb = segment_function(image, parameter)
            seconds = time.perf_counter() - start

            results[key] = {
                "image": image_to_base64(Image.fromarray(rgb)),
                "seconds": seconds,
            }

        except Exception as error:
            results[key] = {"error": str(error)}

    return jsonify(results)


if __name__ == "__main__":
    app.run(debug=True)
