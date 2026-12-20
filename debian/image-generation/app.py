import hmac
import io
import math
import os
import secrets
import threading

import torch

from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import BinaryIO

from anyio import CapacityLimiter, WouldBlock, to_thread
from diffusers import (
    DiffusionPipeline,
    ZImageImg2ImgPipeline,
    ZImageInpaintPipeline,
    ZImagePipeline,
)
from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response
from PIL import Image, ImageOps
from starlette.datastructures import FormData, UploadFile
from starlette.types import Message, Receive


ASPECT_RATIO_MAX = 4
DEVICE = 'cuda'
FORM_FIELDS_MAX = 5
GENERATION_CONCURRENT_MAX = 2
GENERATION_PENDING_MAX = 4
GENERATION_STEPS = 9
ICC_PROFILE_MODES = ('RGB', 'RGBA')
IMAGE_FORMATS = ('JPEG', 'PNG', 'WEBP')
IMAGE_PIXELS_MAX = 64 * 1024 * 1024
IMAGE_SIDE_MAX = 16383
INPAINT_BACKDROP = (128, 128, 128, 255)
MODEL_PATH = Path(__file__).resolve().parent / 'model'
PATCH_SIZE = 16
PIXELS_MAX = 2048 * 1024
PROMPT_TOKENS_MAX = 512
RETRY_AFTER_SECONDS = 30
SEED_LIMIT = 2**32
SIZE_DEFAULT = 1024
SIZE_MAX = 2048
SIZE_MIN = 256
STRENGTH_DEFAULT = 0.6
UPLOAD_BYTES_MAX = 64 * 1024 * 1024
WARMUP_PROMPT = 'A tractor parked on a gravel lot on a clear day'
WEBP_OPTIONS = {'lossless': True, 'method': 0, 'quality': 0}
WORKING_PIXELS = 1024 * 1024

api_key = os.environ.get('VLLM_API_KEY', '')

if not api_key:
    message = 'VLLM_API_KEY is empty, so the service refuses to start without authentication.'
    raise RuntimeError(message)

admission_limiter = CapacityLimiter(GENERATION_PENDING_MAX)
app = FastAPI()
generation_limiter = CapacityLimiter(GENERATION_CONCURRENT_MAX)
generation_lock = threading.Lock()

text_to_image_pipeline = ZImagePipeline.from_pretrained(
    MODEL_PATH,
    device_map=DEVICE,
    dtype=torch.bfloat16,
)

image_to_image_pipeline = ZImageImg2ImgPipeline(**text_to_image_pipeline.components)
inpaint_pipeline = ZImageInpaintPipeline(**text_to_image_pipeline.components)

image_to_image_pipeline.set_progress_bar_config(disable=True)
inpaint_pipeline.set_progress_bar_config(disable=True)
text_to_image_pipeline.set_progress_bar_config(disable=True)
text_to_image_pipeline(WARMUP_PROMPT, guidance_scale=0.0, num_inference_steps=GENERATION_STEPS)


@dataclass(frozen=True, slots=True)
class Generation:
    seed: int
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


def form_float(form: FormData, name: str) -> float | None:
    text = form_text(form, name)

    if text is None:
        return None

    try:
        return float(text)
    except ValueError as error:
        message = f'The {name} field is not a number.'
        raise HTTPException(status_code=400, detail=message) from error


def form_int(form: FormData, name: str) -> int | None:
    text = form_text(form, name)

    if text is None:
        return None

    try:
        return int(text)
    except ValueError as error:
        message = f'The {name} field is not a whole number.'
        raise HTTPException(status_code=400, detail=message) from error


def form_text(form: FormData, name: str) -> str | None:
    value = form.get(name)

    if isinstance(value, UploadFile):
        message = f'The {name} field must be text, not a file.'
        raise HTTPException(status_code=400, detail=message)

    return value


async def generation_of(request: Request) -> Generation:
    request_bounded = Request(request.scope, ReceiveBounded(request.receive))

    async with request_bounded.form(max_files=1, max_fields=FORM_FIELDS_MAX) as form:
        prompt = prompt_of(form)
        seed = seed_of(form)
        upload = form.get('image')

        if isinstance(upload, str):
            message = 'The image field must be a file.'
            raise HTTPException(status_code=400, detail=message)

        if upload is None:
            render = partial(text_render, prompt, seed, *text_options(form))
        else:
            render = partial(photo_render, upload.file, prompt, seed, photo_options(form))

        return await to_thread.run_sync(render, limiter=generation_limiter)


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
        image = source.convert('RGBA' if source.has_transparency_data else 'RGB')
    except (OSError, SyntaxError, ValueError) as error:
        message = 'The image is damaged or in a pixel format that Pillow cannot convert.'
        raise HTTPException(status_code=400, detail=message) from error

    icc_profile = source.info.get('icc_profile') if source.mode in ICC_PROFILE_MODES else None

    if image.mode == 'RGBA' and image.getchannel('A').getextrema()[0] == 255:
        return image.convert('RGB'), icc_profile

    return image, icc_profile


@app.post('/v1/images/image-generation', dependencies=[Depends(api_key_verify)])
async def image_generation(request: Request) -> Response:
    try:
        admission_limiter.acquire_nowait()
    except WouldBlock as error:
        headers = {'Retry-After': str(RETRY_AFTER_SECONDS)}
        message = f'The service already has {GENERATION_PENDING_MAX} requests in progress.'
        raise HTTPException(status_code=503, detail=message, headers=headers) from error

    try:
        generation = await generation_of(request)
    finally:
        admission_limiter.release()

    headers = {'X-Image-Seed': str(generation.seed)}
    return Response(content=generation.webp, headers=headers, media_type='image/webp')


def image_to_image_run(
    image: Image.Image,
    prompt: str,
    seed: int,
    strength: float | None,
) -> Image.Image:
    size = working_size(image.size)
    resized = image.resize(size, Image.Resampling.LANCZOS)

    generated = pipeline_run(
        image_to_image_pipeline,
        prompt,
        seed,
        height=size[1],
        image=resized,
        strength=STRENGTH_DEFAULT if strength is None else strength,
        width=size[0],
    )

    return generated.resize(image.size, Image.Resampling.LANCZOS)


def inpaint_mask(alpha: Image.Image, size: tuple[int, int]) -> Image.Image:
    width, height = size
    alpha_working = alpha.resize(size, Image.Resampling.BOX)
    translucent = alpha_working.point(lambda value: 255 if value < 255 else 0)
    cells = translucent.resize((width // PATCH_SIZE, height // PATCH_SIZE), Image.Resampling.BOX)
    covered = cells.point(lambda value: 255 if value > 0 else 0)

    return covered.resize(size, Image.Resampling.NEAREST)


def inpaint_run(image: Image.Image, prompt: str, seed: int) -> Image.Image:
    size = working_size(image.size)
    backdrop = Image.new('RGBA', size, INPAINT_BACKDROP)
    resized = image.resize(size, Image.Resampling.LANCZOS)
    flattened = Image.alpha_composite(backdrop, resized).convert('RGB')
    mask = inpaint_mask(image.getchannel('A'), size)

    generated = pipeline_run(
        inpaint_pipeline,
        prompt,
        seed,
        height=size[1],
        image=flattened,
        mask_image=mask,
        strength=1.0,
        width=size[0],
    )

    background = generated.resize(image.size, Image.Resampling.LANCZOS).convert('RGBA')
    return Image.alpha_composite(background, image).convert('RGB')


def photo_options(form: FormData) -> float | None:
    strength = form_float(form, 'strength')

    if form.get('height') is not None or form.get('width') is not None:
        message = 'Width and height apply only without an image, because the result keeps its size.'
        raise HTTPException(status_code=400, detail=message)

    if strength is not None and not 0 < strength <= 1:
        message = 'The strength must be above 0 and at most 1.'
        raise HTTPException(status_code=400, detail=message)

    return strength


def photo_render(upload: BinaryIO, prompt: str, seed: int, strength: float | None) -> Generation:
    image, icc_profile = image_decode(upload)

    if image.mode == 'RGBA' and strength is not None:
        message = 'Strength applies only to an image with no transparent areas.'
        raise HTTPException(status_code=400, detail=message)

    if image.mode == 'RGBA':
        result = inpaint_run(image, prompt, seed)
    else:
        result = image_to_image_run(image, prompt, seed, strength)

    return Generation(seed=seed, webp=webp_encode(result, icc_profile))


def pipeline_run(
    pipeline: DiffusionPipeline,
    prompt: str,
    seed: int,
    **inputs: object,
) -> Image.Image:
    with generation_lock:
        tokens = prompt_tokens(prompt)

        if tokens > PROMPT_TOKENS_MAX:
            message = f'The prompt is {tokens} tokens, over the limit of {PROMPT_TOKENS_MAX}.'
            raise HTTPException(status_code=400, detail=message)

        generator = torch.Generator(device=DEVICE).manual_seed(seed)

        output = pipeline(
            prompt,
            generator=generator,
            guidance_scale=0.0,
            num_inference_steps=GENERATION_STEPS,
            **inputs,
        )

    return output.images[0]


def prompt_of(form: FormData) -> str:
    prompt = (form_text(form, 'prompt') or '').strip()

    if not prompt:
        message = 'The request has no prompt.'
        raise HTTPException(status_code=400, detail=message)

    return prompt


def prompt_tokens(prompt: str) -> int:
    messages = [{'content': prompt, 'role': 'user'}]
    tokenizer = text_to_image_pipeline.tokenizer

    text = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        enable_thinking=True,
        tokenize=False,
    )

    return len(tokenizer(text).input_ids)


def seed_of(form: FormData) -> int:
    seed = form_int(form, 'seed')

    if seed is None:
        return secrets.randbelow(SEED_LIMIT)

    if not 0 <= seed < SEED_LIMIT:
        message = f'The seed must be from 0 to {SEED_LIMIT - 1}.'
        raise HTTPException(status_code=400, detail=message)

    return seed


def text_options(form: FormData) -> tuple[int, int]:
    height = form_int(form, 'height')
    width = form_int(form, 'width')
    size = (SIZE_DEFAULT if width is None else width, SIZE_DEFAULT if height is None else height)

    if form.get('strength') is not None:
        message = 'Strength applies only with an image.'
        raise HTTPException(status_code=400, detail=message)

    if any(side < SIZE_MIN or side > SIZE_MAX or side % PATCH_SIZE != 0 for side in size):
        message = f'Width and height must be {SIZE_MIN} to {SIZE_MAX}, in steps of {PATCH_SIZE}.'
        raise HTTPException(status_code=400, detail=message)

    if size[0] * size[1] > PIXELS_MAX:
        message = f'Width times height must be at most {PIXELS_MAX}.'
        raise HTTPException(status_code=400, detail=message)

    return size


def text_render(prompt: str, seed: int, width: int, height: int) -> Generation:
    image = pipeline_run(text_to_image_pipeline, prompt, seed, height=height, width=width)
    return Generation(seed=seed, webp=webp_encode(image, None))


def webp_encode(image: Image.Image, icc_profile: bytes | None) -> bytes:
    buffer = io.BytesIO()

    image.save(buffer, format='WEBP', icc_profile=icc_profile, **WEBP_OPTIONS)

    return buffer.getvalue()


def working_size(size: tuple[int, int]) -> tuple[int, int]:
    width, height = size

    if max(width, height) > ASPECT_RATIO_MAX * min(width, height):
        message = f'One side of the image is more than {ASPECT_RATIO_MAX} times the other.'
        raise HTTPException(status_code=400, detail=message)

    scale = math.sqrt(WORKING_PIXELS / (width * height)) / PATCH_SIZE
    return (round(width * scale) * PATCH_SIZE, round(height * scale) * PATCH_SIZE)
