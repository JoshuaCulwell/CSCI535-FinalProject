from flask import Flask, request, render_template_string, jsonify
from PIL import Image
from io import BytesIO
from pathlib import Path
import sys
import base64
import numpy as np

sys.path.append(str(Path(__file__).resolve().parent.parent))
from watershed_segmentation import segment_single_image_web as h0
from h1_segmentation import segment_single_image_web as h1


app = Flask(__name__)


HTML = """
<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>H0 vs H1 Segmentation</title>

<style>
body {
    font-family: sans-serif;
    margin: 20px;
}

.controls {
    margin-bottom: 20px;
}

.persistence-group {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    margin-right: 20px;
}

.persistence-group label {
    font-weight: 600;
}

.persistence-group input {
    width: 90px;
}

#segmentButton {
    margin-left: 5px;
}

.compare {
    display: flex;
    gap: 20px;
    align-items: flex-start;
    flex-wrap: wrap;
}

.panel {
    flex: 1 1 450px;
    min-width: 300px;
}

.panel h3 {
    margin: 0 0 8px 0;
}

.viewer {
    position: relative;
    display: inline-block;
    max-width: 100%;
    width: 100%;
}

.viewer img {
    max-width: 100%;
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
    margin-top: 20px;
    width: 100%;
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

<h2>H0 vs H1 Segmentation</h2>

<div class="controls">

    <input type="file" id="fileInput" accept="image/*">

    <div style="margin-top: 12px;">
        <div class="persistence-group">
            <label for="h0Persistence">H0 minimum:</label>
            <input
                id="h0Persistence"
                type="number"
                step="0.01"
                value="1.0">
        </div>

        <div class="persistence-group">
            <label for="h1Persistence">H1 minimum:</label>
            <input
                id="h1Persistence"
                type="number"
                step="0.01"
                value="0.13">
        </div>

        <button id="segmentButton">
            Segment
        </button>
    </div>

    <p>
        You can also paste an image with Ctrl+V.
    </p>

</div>

<div class="compare">

    <div class="panel">
        <h3>H0 / Watershed</h3>

        <div class="viewer">
            <img id="originalH0">
            <img id="overlayH0" class="overlay">
        </div>
    </div>

    <div class="panel">
        <h3>H1 / Persistent Loops</h3>

        <div class="viewer">
            <img id="originalH1">
            <img id="overlayH1" class="overlay">
        </div>
    </div>

</div>

<div class="slider-container">
    <label>
        <strong>Segmentation overlay:</strong>
        <input
            id="slider"
            type="range"
            min="0"
            max="100"
            value="50">
        <span id="sliderValue">50%</span>
    </label>
</div>

<script>

let currentFile = null;

const originalH0 =
    document.getElementById("originalH0");

const originalH1 =
    document.getElementById("originalH1");

const overlayH0 =
    document.getElementById("overlayH0");

const overlayH1 =
    document.getElementById("overlayH1");

const slider =
    document.getElementById("slider");

const sliderValue =
    document.getElementById("sliderValue");


slider.addEventListener("input", e => {

    const opacity = e.target.value / 100;

    overlayH0.style.opacity = opacity;
    overlayH1.style.opacity = opacity;

    sliderValue.textContent =
        `${e.target.value}%`;
});


function loadImage(file) {

    currentFile = file;

    const imageUrl =
        URL.createObjectURL(file);

    originalH0.src = imageUrl;
    originalH1.src = imageUrl;
}


document
.getElementById("fileInput")
.addEventListener("change", e => {

    if (e.target.files.length) {
        loadImage(e.target.files[0]);
    }
});


document
.addEventListener("paste", e => {

    for (const item of e.clipboardData.items) {

        if (item.type.startsWith("image/")) {

            loadImage(
                item.getAsFile()
            );

            break;
        }
    }
});


document
.getElementById("segmentButton")
.addEventListener("click", async () => {

    if (!currentFile) {
        alert("Choose or paste an image");
        return;
    }

    const data = new FormData();

    data.append(
        "image",
        currentFile
    );

    data.append(
        "h0_persistence_min",
        document.getElementById("h0Persistence").value
    );

    data.append(
        "h1_persistence_min",
        document.getElementById("h1Persistence").value
    );

    const button =
        document.getElementById("segmentButton");

    button.disabled = true;
    button.textContent = "Segmenting...";

    try {

        const response =
            await fetch("/segment", {
                method: "POST",
                body: data
            });

        if (!response.ok) {
            alert("Segmentation failed");
            return;
        }

        const result =
            await response.json();

        overlayH0.src =
            "data:image/png;base64," + result.h0;

        overlayH1.src =
            "data:image/png;base64," + result.h1;

        // Keep the current slider value when a new segmentation
        // is generated.
        const opacity =
            slider.value / 100;

        overlayH0.style.opacity = opacity;
        overlayH1.style.opacity = opacity;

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

    h0_persistence_min = float(
        request.form["h0_persistence_min"]
    )

    h1_persistence_min = float(
        request.form["h1_persistence_min"]
    )

    uploaded = request.files["image"]

    image = np.array(Image.open(uploaded))

    result_h0 = h0(
        image,
        h0_persistence_min
    )

    result_h1 = h1(
        image,
        h1_persistence_min
    )

    result_h0 = Image.fromarray(result_h0)
    result_h1 = Image.fromarray(result_h1)

    return jsonify({
        "h0": image_to_base64(result_h0),
        "h1": image_to_base64(result_h1),
    })


if __name__ == "__main__":
    app.run(debug=True)
