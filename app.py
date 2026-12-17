import base64
from io import BytesIO
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps

ROOT = Path(__file__).parent
WEIGHTS = ROOT / 'weights'
MODELS = None
if all((WEIGHTS / f'{name}.pt').is_file() for name in ('b1', 'b2')):
    from ml import load_models
    MODELS = load_models(WEIGHTS)

app = FastAPI(title='OraLens research API')


@app.middleware('http')
async def no_cache(request, call_next):
    response = await call_next(request)
    if request.url.path.startswith('/api/'):
        response.headers['Cache-Control'] = 'no-store'
    return response


@app.get('/api/status')
def status():
    return {'models_loaded': MODELS is not None}


def decode(raw):
    try:
        with Image.open(BytesIO(raw), formats=['JPEG', 'PNG']) as source:
            if source.width * source.height > 16_000_000 or min(source.size) < 64:
                raise HTTPException(422, 'Use at least 64 pixels per side and at most 16 megapixels.')
            image = ImageOps.exif_transpose(source).convert('RGB')
            original = image.size
            image.thumbnail((960, 960))
            return image, original
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        raise HTTPException(422, 'Please choose a valid JPEG or PNG image.')


def render(image):
    buffer = BytesIO()
    image.save(buffer, 'JPEG', quality=90, exif=b'')
    return 'data:image/jpeg;base64,' + base64.b64encode(buffer.getvalue()).decode()


def overlay(image, cam):
    pixels = np.array(image, dtype=float)
    color = np.stack([np.ones_like(cam), 1 - cam, .18 * (1 - cam)], axis=-1)
    opacity = cam[:, :, None] * .75
    return render(Image.fromarray((pixels * (1 - opacity) + color * 255 * opacity).astype('uint8')))


@app.post('/api/analyze')
def analyze(file: UploadFile, sample: bool = False):
    limit = 10 * 1024**2
    raw = file.file.read(limit + 1)
    if len(raw) > limit:
        raise HTTPException(413, 'The image must be 10 MB or smaller.')
    image, dimensions = decode(raw)
    result = dict(mode='preview', dimensions=dimensions, preview=render(image),
                  brightness=round(np.asarray(image.convert('L')).mean() / 255 * 100))
    if MODELS and not sample:
        from ml import infer
        scores, cam = infer(MODELS, image)
        score = sum(scores.values()) / len(scores)
        band = 'Lower' if score < .35 else 'Intermediate' if score < .65 else 'Higher'
        result.update(mode='research', scores=scores, score=score, band=band, heatmap=overlay(image, cam),
                      recommendation='Review with an oral health professional. This research score cannot diagnose or exclude cancer.')
    return result


if (ROOT / 'web/dist').exists():
    app.mount('/', StaticFiles(directory=ROOT / 'web/dist', html=True))
