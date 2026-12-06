
"""
PhotoShield API
Homepage + image protection research adapter.
No guarantee against Gemini, ChatGPT, or other AI editors.
"""

from pathlib import Path
from tempfile import TemporaryDirectory
from io import BytesIO
import os
import subprocess
import uuid

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent

DIFFUSIONGUARD_DIR = Path(
    os.environ.get(
        "DIFFUSIONGUARD_DIR",
        "../DiffusionGuard"
    )
).resolve()

app = FastAPI(title="PhotoShield API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=os.environ.get("ALLOWED_ORIGINS", "*").split(","),
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


# Homepage
@app.get("/", include_in_schema=False)
def homepage():
    html_file = BASE_DIR / "index.html"

    if not html_file.exists():
        raise HTTPException(404, "index.html not found")

    return FileResponse(
        html_file,
        media_type="text/html"
    )


# Health check
@app.get("/health")
def health():
    return {
        "status": "online",
        "engine": "DiffusionGuard adapter",
        "gpu_required": True
    }


# Image protection endpoint
@app.post("/api/protect")
async def protect(image: UploadFile = File(...)):

    if image.content_type not in {
        "image/jpeg",
        "image/png",
        "image/webp"
    }:
        raise HTTPException(
            415,
            "Upload a JPG, PNG, or WebP image."
        )

    raw = await image.read()

    if len(raw) > 12 * 1024 * 1024:
        raise HTTPException(
            413,
            "Image must be 12 MB or smaller."
        )

    if not DIFFUSIONGUARD_DIR.exists():
        raise HTTPException(
            503,
            "DiffusionGuard is not installed on this server."
        )

    if not (DIFFUSIONGUARD_DIR / "main.py").exists():
        raise HTTPException(
            503,
            "DiffusionGuard main.py was not found."
        )

    job = "ps_" + uuid.uuid4().hex[:10]

    assets = DIFFUSIONGUARD_DIR / "assets"
    assets.mkdir(parents=True, exist_ok=True)

    source_name = job + ".png"
    mask_name = job + "_mask.png"

    try:
        im = Image.open(BytesIO(raw)).convert("RGB")

        if max(im.size) > 2400:
            im.thumbnail((2400, 2400))

        im.save(
            assets / source_name,
            format="PNG"
        )

        Image.new(
            "RGB",
            (512, 512),
            (255, 255, 255)
        ).save(assets / mask_name)

        cmd = [
            "python",
            "main.py",
            "--config-name",
            "diffusionguard",
            f"orig_image_name={source_name}",
            f"mask_image_names=[{mask_name}]",
            f"exp_name={job}",
        ]

        proc = subprocess.run(
            cmd,
            cwd=DIFFUSIONGUARD_DIR,
            capture_output=True,
            text=True,
            timeout=1800
        )

        if proc.returncode != 0:
            raise HTTPException(
                500,
                "Research engine failed. Check server logs."
            )

        output = (
            DIFFUSIONGUARD_DIR
            / "protected_images"
            / job
            / source_name
            / "adv_image.png"
        )

        if not output.exists():
            output = (
                DIFFUSIONGUARD_DIR
                / "protected_images"
                / job
                / job
                / "adv_image.png"
            )

        if not output.exists():
            raise HTTPException(
                500,
                "Engine output was not found."
            )

        return FileResponse(
            output,
            media_type="image/png",
            filename="photoshield-protected.png"
        )

    except HTTPException:
        raise

    except Exception as exc:
        raise HTTPException(
            500,
            f"Processing failed: {type(exc).__name__}: {exc}"
        )

    finally:
        for p in (
            assets / source_name,
            assets / mask_name
        ):
            try:
                p.unlink(missing_ok=True)
            except Exception:
                pass
