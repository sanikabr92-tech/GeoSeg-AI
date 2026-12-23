from flask import (
    Flask,
    jsonify,
    send_file,
    send_from_directory,
    request,
    Response
)
from flask_cors import CORS

import subprocess
import os
import requests
import sys


# =====================================================
# FLASK APP
# =====================================================

app = Flask(__name__)
CORS(app)


# =====================================================
# PROJECT PATHS
# =====================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(BASE_DIR)


# =====================================================
# FRONTEND PAGES
# =====================================================

@app.route("/")
def home():
    return send_from_directory(PROJECT_DIR, "index.html")


@app.route("/wms.html")
def wms():
    return send_from_directory(PROJECT_DIR, "wms.html")


@app.route("/map.html")
def map_page():
    return send_from_directory(PROJECT_DIR, "map.html")


@app.route("/analysis.html")
def analysis():
    return send_from_directory(PROJECT_DIR, "analysis.html")


@app.route("/results.html")
def results():
    return send_from_directory(PROJECT_DIR, "results.html")


@app.route("/export.html")
def export():
    return send_from_directory(PROJECT_DIR, "export.html")


@app.route("/style.css")
def style():
    return send_from_directory(PROJECT_DIR, "style.css")


# =====================================================
# WMS IMAGE PROXY
# =====================================================

@app.route("/wms-image")
def wms_image():

    try:

        # -------------------------------------------------
        # Get parameters from browser
        # -------------------------------------------------

        wms_url = request.args.get("url")
        layer = request.args.get("layer")
        bbox = request.args.get("bbox")

        # -------------------------------------------------
        # Validate parameters
        # -------------------------------------------------

        if not wms_url:
            return jsonify({
                "success": False,
                "error": "WMS URL is missing"
            }), 400

        if not layer:
            return jsonify({
                "success": False,
                "error": "WMS layer is missing"
            }), 400

        if not bbox:
            return jsonify({
                "success": False,
                "error": "BBOX is missing"
            }), 400

        # -------------------------------------------------
        # WMS GetMap parameters
        # -------------------------------------------------

        params = {
            "SERVICE": "WMS",
            "REQUEST": "GetMap",
            "VERSION": "1.3.0",
            "LAYERS": layer,
            "STYLES": "",
            "FORMAT": "image/png",
            "TRANSPARENT": "true",
            "CRS": "EPSG:3857",
            "BBOX": bbox,
            "WIDTH": "1024",
            "HEIGHT": "1024"
        }

        # -------------------------------------------------
        # Print information in terminal
        # -------------------------------------------------

        print()
        print("================================")
        print("WMS IMAGE REQUEST")
        print("================================")
        print("WMS URL:", wms_url)
        print("Layer:", layer)
        print("BBOX:", bbox)
        print("================================")

        # -------------------------------------------------
        # Request image from WMS server
        # -------------------------------------------------

        response = requests.get(
            wms_url,
            params=params,
            timeout=30
        )

        # -------------------------------------------------
        # Check HTTP response
        # -------------------------------------------------

        response.raise_for_status()

        # -------------------------------------------------
        # Check whether response is actually an image
        # -------------------------------------------------

        content_type = response.headers.get(
            "Content-Type",
            ""
        )

        if "image" not in content_type.lower():

            print("WMS returned non-image response:")
            print(response.text[:500])

            return jsonify({
                "success": False,
                "error": "WMS server did not return an image",
                "content_type": content_type
            }), 500

        # -------------------------------------------------
        # Success
        # -------------------------------------------------

        print("WMS image received successfully!")
        print("Content-Type:", content_type)
        print("Image size:", len(response.content), "bytes")
        print()

        return Response(
            response.content,
            content_type=content_type
        )

    except requests.exceptions.Timeout:

        print("WMS request timed out.")

        return jsonify({
            "success": False,
            "error": "WMS server request timed out"
        }), 504

    except requests.exceptions.RequestException as e:

        print("WMS request error:", str(e))

        return jsonify({
            "success": False,
            "error": str(e)
        }), 500

    except Exception as e:

        print("WMS proxy error:", str(e))

        return jsonify({
            "success": False,
            "error": str(e)
        }), 500


# =====================================================
# AI SEGMENTATION
# =====================================================

@app.route("/segment", methods=["POST"])
def segment():

    print()
    print("================================")
    print("STARTING AI SEGMENTATION")
    print("================================")

    try:

        # -------------------------------------------------
        # Run segmentation.py using current virtual
        # environment Python
        # -------------------------------------------------

        result = subprocess.run(
            [
                sys.executable,
                "segmentation.py"
            ],
            cwd=BASE_DIR,
            capture_output=True,
            text=True
        )

        # -------------------------------------------------
        # Print AI output
        # -------------------------------------------------

        print("SEGMENTATION OUTPUT:")
        print(result.stdout)

        # -------------------------------------------------
        # Check for errors
        # -------------------------------------------------

        if result.returncode != 0:

            print("SEGMENTATION ERROR:")
            print(result.stderr)

            return jsonify({
                "success": False,
                "error": result.stderr
            }), 500

        # -------------------------------------------------
        # Success
        # -------------------------------------------------

        print("AI SEGMENTATION COMPLETED!")
        print("================================")
        print()

        return jsonify({
            "success": True,
            "message": "AI segmentation completed",
            "result": "/segmentation_result.png",
            "mask": "/segmentation_mask.png"
        })

    except Exception as e:

        print("Segmentation exception:", str(e))

        return jsonify({
            "success": False,
            "error": str(e)
        }), 500


# =====================================================
# SEGMENTATION RESULT IMAGE
# =====================================================

@app.route("/segmentation_result.png")
def segmentation_result():

    path = os.path.join(
        BASE_DIR,
        "segmentation_result.png"
    )

    if not os.path.exists(path):

        return jsonify({
            "success": False,
            "error": "Segmentation result image not found"
        }), 404

    return send_file(
        path,
        mimetype="image/png"
    )


# =====================================================
# SEGMENTATION MASK IMAGE
# =====================================================

@app.route("/segmentation_mask.png")
def segmentation_mask():

    path = os.path.join(
        BASE_DIR,
        "segmentation_mask.png"
    )

    if not os.path.exists(path):

        return jsonify({
            "success": False,
            "error": "Segmentation mask image not found"
        }), 404

    return send_file(
        path,
        mimetype="image/png"
    )


# =====================================================
# HEALTH CHECK
# =====================================================

@app.route("/health")
def health():

    return jsonify({
        "status": "ok",
        "service": "GeoSeg AI Backend"
    })


# =====================================================
# START SERVER
# =====================================================

if __name__ == "__main__":

    print()
    print("========================================")
    print("        GeoSeg AI Backend")
    print("========================================")
    print("Server running at:")
    print("http://127.0.0.1:5000")
    print("========================================")
    print()

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True
    )