import hmac
import io
import os
import threading

import torch

from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

from anyio import CapacityLimiter, to_thread
from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response
from PIL import Image, ImageOps
from starlette.datastructures import UploadFile
from starlette.types import Message, Receive
from torch.nn.functional import interpolate
from torchvision.transforms.functional import normalize, to_tensor
from transformers import AutoModelForImageSegmentation


ALPHA_FOREGROUND = 0.5
ALPHA_UNCERTAIN_HIGH = 0.9
ALPHA_UNCERTAIN_LOW = 0.1
COVERAGE_MAX = 0.99
COVERAGE_MIN = 0.01
CUTOUT_CONCURRENT_MAX = 2
DEVICE = 'cuda'
ICC_PROFILE_MODES = ('RGB', 'RGBA')
IMAGE_FORMATS = ('JPEG', 'PNG', 'WEBP')
IMAGE_PIXELS_MAX = 64 * 1024 * 1024
IMAGE_SIDE_MAX = 16383
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
MODEL_PATH = Path(__file__).resolve().parent / 'model'
MODEL_SIZE = 1024
UPLOAD_BYTES_MAX = 64 * 1024 * 1024
WEBP_OPTIONS = {'lossless': True, 'method': 0, 'quality': 0}

api_key = os.environ.get('VLLM_API_KEY', '')

if not api_key:
    message = 'VLLM_API_KEY is empty, so the service refuses to start without authentication.'
    raise RuntimeError(message)

app = FastAPI()
cutout_limiter = CapacityLimiter(CUTOUT_CONCURRENT_MAX)
model = AutoModelForImageSegmentation.from_pretrained(MODEL_PATH, trust_remote_code=True)
model_lock = threading.Lock()

model.eval()
model.to(device=DEVICE, dtype=torch.float16)

with torch.inference_mode():
    model(torch.zeros((1, 3, MODEL_SIZE, MODEL_SIZE), device=DEVICE, dtype=torch.float16))


@dataclass(frozen=True, slots=True)
class Cutout:
    confidence: float
    coverage: float
    webp: bytes


class ReceiveBounded:
    def __init__(self, receive: Receive) -> None:
        self.receive = receive
        self.received_bytes = 0

    async def __call__(self) -> Message:
        asgi_message = await self.receive()
        self.received_bytes += len(asgi_message.get('body', b''))

        if self.received_bytes > UPLOAD_BYTES_MAX:
            message = f'The upload is larger than {UPLOAD_BYTES_MAX} bytes.'
            raise HTTPException(status_code=413, detail=message)

        return asgi_message


def api_key_verify(authorization: str = Header(default='')) -> None:
    expected = f'Bearer {api_key}'

    if not hmac.compare_digest(authorization.encode(), expected.encode()):
        message = 'The API key is missing or wrong.'
        raise HTTPException(status_code=401, detail=message)


@app.post('/v1/images/background-removal', dependencies=[Depends(api_key_verify)])
async def background_removal(request: Request) -> Response:
    request_bounded = Request(request.scope, ReceiveBounded(request.receive))

    async with request_bounded.form(max_files=1) as form:
        upload = form.get('image')

        if not isinstance(upload, UploadFile):
            message = 'The request has no file in a multipart field named image.'
            raise HTTPException(status_code=400, detail=message)

        cutout = await to_thread.run_sync(cutout_render, upload.file, limiter=cutout_limiter)

    headers = {
        'X-Cutout-Confidence': f'{cutout.confidence:.3f}',
        'X-Cutout-Coverage': f'{cutout.coverage:.3f}',
    }

    return Response(content=cutout.webp, headers=headers, media_type='image/webp')


def cutout_alpha(image: Image.Image) -> tuple[Image.Image, float, float]:
    resized = image.resize((MODEL_SIZE, MODEL_SIZE), Image.Resampling.BILINEAR)
    batch = normalize(to_tensor(resized), IMAGENET_MEAN, IMAGENET_STD).unsqueeze(0)

    with model_lock, torch.inference_mode():
        logits = model(batch.to(device=DEVICE, dtype=torch.float16))[-1]
        prediction = logits.float().sigmoid()

        if prediction.shape != (1, 1, MODEL_SIZE, MODEL_SIZE):
            message = f'invariant violated: the prediction has shape {tuple(prediction.shape)}'
            raise RuntimeError(message)

        band = (prediction > ALPHA_UNCERTAIN_LOW) & (prediction < ALPHA_UNCERTAIN_HIGH)
        coverage = (prediction >= ALPHA_FOREGROUND).float().mean().item()
        uncertain = band.float().mean().item()
        size = (image.height, image.width)
        alpha = interpolate(prediction, size=size, mode='bilinear', align_corners=False)
        alpha_bytes = alpha[0, 0].mul(255).round().to(torch.uint8).cpu().numpy()

    confidence = cutout_confidence(coverage=coverage, uncertain=uncertain)
    return Image.fromarray(alpha_bytes), confidence, coverage


def cutout_confidence(*, coverage: float, uncertain: float) -> float:
    if coverage < COVERAGE_MIN or coverage > COVERAGE_MAX:
        return 0.0

    return max(0.0, 1.0 - uncertain / coverage)


def cutout_render(upload: BinaryIO) -> Cutout:
    image, icc_profile = image_decode(upload)
    alpha, confidence, coverage = cutout_alpha(image)
    buffer = io.BytesIO()

    image.putalpha(alpha)
    image.save(buffer, format='WEBP', icc_profile=icc_profile, **WEBP_OPTIONS)

    return Cutout(confidence=confidence, coverage=coverage, webp=buffer.getvalue())


@app.get('/health')
def health() -> dict[str, str]:
    return {'status': 'ok'}


def image_decode(upload: BinaryIO) -> tuple[Image.Image, bytes | None]:
    try:
        source = Image.open(upload, formats=IMAGE_FORMATS)
    except Image.DecompressionBombError as error:
        message = f'The image holds more than {IMAGE_PIXELS_MAX} pixels.'
        raise HTTPException(status_code=413, detail=message) from error
    except (OSError, ValueError) as error:
        message = 'The upload is not a JPEG, PNG, or WebP image.'
        raise HTTPException(status_code=400, detail=message) from error

    if source.width * source.height > IMAGE_PIXELS_MAX:
        message = f'The image holds more than {IMAGE_PIXELS_MAX} pixels.'
        raise HTTPException(status_code=413, detail=message)

    if max(source.size) > IMAGE_SIDE_MAX:
        message = f'The image is wider or taller than {IMAGE_SIDE_MAX} pixels.'
        raise HTTPException(status_code=413, detail=message)

    try:
        ImageOps.exif_transpose(source, in_place=True)
        image = source.convert('RGB')
    except (OSError, SyntaxError, ValueError) as error:
        message = 'The image is damaged or in a pixel format that Pillow cannot convert.'
        raise HTTPException(status_code=400, detail=message) from error

    icc_profile = source.info.get('icc_profile') if source.mode in ICC_PROFILE_MODES else None
    return image, icc_profile
