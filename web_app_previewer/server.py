from flask import Flask, request, send_file, render_template_string
from PIL import Image
from io import BytesIO
from pathlib import Path
import sys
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
<title>Segmentation</title>

<style>
body{
    font-family:sans-serif;
    margin:20px;
}

.viewer{
    position:relative;
    display:inline-block;
    max-width:90vw;
}

.viewer img{
    max-width:100%;
    display:block;
}

#overlay{
    position:absolute;
    top:0;
    left:0;
    width:100%;
    height:100%;
    opacity:.5;
    pointer-events:none;
}
</style>
</head>

<body>

<h2>Segmentation Tool</h2>

<input type="file" id="fileInput" accept="image/*">

<input
    id="persistence"
    type="number"
    step="0.01"
    value="1.0">

<button id="segmentButton">
    Segment
</button>

<p>
You can also paste an image with Ctrl+V.
</p>

<div class="viewer">
    <img id="original">
    <img id="overlay">
</div>

<br><br>

<label>
Overlay:
<input
    id="slider"
    type="range"
    min="0"
    max="100"
    value="50">
</label>

<script>

let currentFile = null;

const original =
    document.getElementById("original");

const overlay =
    document.getElementById("overlay");

document
.getElementById("slider")
.addEventListener("input", e => {

    overlay.style.opacity =
        e.target.value / 100;
});

function loadImage(file){

    currentFile = file;

    original.src =
        URL.createObjectURL(file);
}

document
.getElementById("fileInput")
.addEventListener("change", e => {

    if(e.target.files.length){
        loadImage(e.target.files[0]);
    }
});

document
.addEventListener("paste", e => {

    for(const item of e.clipboardData.items){

        if(item.type.startsWith("image/")){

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

    if(!currentFile){
        alert("Choose or paste an image");
        return;
    }

    const data = new FormData();

    data.append(
        "image",
        currentFile
    );

    data.append(
        "persistence_min",
        document.getElementById("persistence").value
    );

    const response =
        await fetch("/segment",{
            method:"POST",
            body:data
        });

    if(!response.ok){
        alert("Segmentation failed");
        return;
    }

    const blob =
        await response.blob();

    overlay.src =
        URL.createObjectURL(blob);
});
</script>

</body>
</html>
"""


@app.route("/")
def index():
    return render_template_string(HTML)


@app.route("/segment", methods=["POST"])
def segment():

    persistence_min = float(
        request.form["persistence_min"]
    )

    uploaded = request.files["image"]

    image = np.array(Image.open(uploaded))

    result_h0 = h0(
        image,
        persistence_min
    )
    result_h0 = Image.fromarray(result_h0)

    output = BytesIO()

    result_h0.save(output, format="PNG")

    output.seek(0)

    return send_file(
        output,
        mimetype="image/png"
    )


if __name__ == "__main__":
    app.run(debug=True)
