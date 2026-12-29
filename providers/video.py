"""Video picker catalogue and non-retrying REST clients for Google and fal."""
import asyncio
import base64
import os
import time

import httpx

from config import GEMINI_API_KEY
from providers.veo_utils import _select_veo_aspect_ratio
from services.server_effects import visual_prompt

OMNI = "gemini-omni-1.2-flash"
LTX = "ltx-2.3-fast"
KLING = "kling-v3-standard"
PRO = "kling-v3-pro"
# provider, label, durations, silent/audio USD per second, resolution
MODELS = {
    OMNI: ("google", "Gemini Omni 1.2 Flash", (5, 10, 15), {True: .07}, "720p"),
    LTX: ("fal", "LTX 2.3 Fast", (6, 10, 14), {True: .06}, "1080p"),
    KLING: ("fal", "Kling 3 Standard", (5, 10, 15), {False: .084, True: .126}, "720p"),
    PRO: ("fal", "Kling 3 Pro", (5, 10, 15), {False: .112, True: .168}, "1080p"),
}


def available_providers():
    return {k for k, v in (("google", GEMINI_API_KEY), ("fal", os.getenv("FAL_KEY"))) if v and v.strip()}


def video_price(model, seconds, audio):
    _, _, durations, rates, _ = MODELS[model]
    if seconds not in durations:
        raise ValueError("Unsupported duration")
    return round(rates[audio] * seconds, 2)


def video_options(providers):
    options = []
    for model, (provider, label, durations, rates, resolution) in MODELS.items():
        if provider not in providers:
            continue
        for audio in rates:
            name = f"{label} · {'audio' if audio else 'silent'}"
            for seconds in durations:
                cost = video_price(model, seconds, audio)
                options.append(dict(
                    model=model, provider=provider, provider_label=name, seconds=seconds,
                    cost=cost, audio=audio, value=f"{provider}|{model}|{seconds}|{int(audio)}",
                    label=f"{name} · {seconds}s · ${cost:.2f}",
                    emoji="🔊" if audio else "🔇", description=f"{resolution} · {provider} · estimated USD",
                ))
    return options


class VideoRejected(Exception):
    """Definitive refusal before any output was produced."""
    def __init__(self, status_code):
        self.status_code = status_code
        super().__init__(f"Provider rejected the video request (HTTP {status_code}).")


async def _submit(client, url, headers, payload):
    response = await client.post(url, headers=headers, json=payload)
    if response.status_code in (400, 401, 403, 404, 422, 429):
        raise VideoRejected(response.status_code)
    response.raise_for_status()
    return response.json()


async def _omni(client, prompt, seconds, image, mime, aspect):
    parts = [{"type": "text", "text": prompt}]
    if image:
        parts.append({"type": "image", "mime_type": mime, "data": image})
    result = await _submit(client, "https://generativelanguage.googleapis.com/v1beta/interactions",
                           {"x-goog-api-key": GEMINI_API_KEY}, {
        "model": OMNI, "input": parts,
        "response_format": {"type": "video", "resolution": "720p",
                            "duration": f"{seconds}s", "aspect_ratio": aspect},
    })
    for step in result.get("steps", []):
        if step.get("type") == "model_output":
            for part in step.get("content", []):
                if part.get("type") == "video" and part.get("data"):
                    return base64.b64decode(part["data"], validate=True)
    raise ValueError("No video output")


def _queue_url(url):
    parsed = httpx.URL(url)
    if parsed.scheme != "https" or parsed.host != "queue.fal.run" or parsed.port not in (None, 443):
        raise ValueError("Unexpected queue URL")
    return parsed


async def _fal(client, prompt, model, seconds, audio, image, mime, aspect, progress):
    mode = "image-to-video" if image else "text-to-video"
    payload = {"prompt": prompt, "generate_audio": audio}
    if model == LTX:
        endpoint = f"ltx-2.3/{mode}/fast"
        payload.update(duration=seconds, fps=25, resolution="1080p")
    else:
        tier = "standard" if model == KLING else "pro"
        endpoint = f"kling-video/v3/{tier}/{mode}"
        payload["duration"] = str(seconds)
    if image:
        payload["image_url" if model == LTX else "start_image_url"] = f"data:{mime};base64,{image}"
    else:
        payload["aspect_ratio"] = aspect
    headers = {"Authorization": "Key " + os.environ["FAL_KEY"].strip()}
    job = await _submit(client, "https://queue.fal.run/fal-ai/" + endpoint, headers, payload)
    status_url = _queue_url(job["status_url"])
    result_url = _queue_url(job["response_url"])
    started = time.monotonic()
    while time.monotonic() - started < 600:
        response = await client.get(status_url, headers=headers, timeout=30)
        response.raise_for_status()
        state = response.json()["status"]
        if state == "COMPLETED":
            break
        if state not in ("IN_QUEUE", "IN_PROGRESS"):
            raise ValueError("Unexpected queue state")
        progress.update(status="Rendering" if state == "IN_PROGRESS" else "In queue",
                        progress=min(.9, .1 + (time.monotonic() - started) / 180))
        await asyncio.sleep(3)
    else:
        raise TimeoutError
    response = await client.get(result_url, headers=headers, timeout=60)
    if response.status_code in (400, 422):
        raise VideoRejected(response.status_code)
    response.raise_for_status()
    url = httpx.URL(response.json()["video"]["url"])
    if url.scheme != "https" or not (url.host == "fal.media" or url.host.endswith(".fal.media")):
        raise ValueError("Unexpected media host")
    progress.update(status="Downloading", progress=.95)
    # Never forward the queue credential to the file server.
    result = await client.get(url, timeout=90)
    result.raise_for_status()
    return result.content


async def generate_video(prompt, *, model, seconds, generate_audio, image_data=None,
                         image_content_type=None, progress_state=None):
    progress = progress_state if progress_state is not None else {}
    progress.update(status="Submitting", progress=.05)
    video_price(model, seconds, generate_audio)
    image = base64.b64encode(image_data).decode() if image_data else None
    mime = image_content_type or "image/png"
    aspect = _select_veo_aspect_ratio(image_data)
    prompt = visual_prompt(prompt)
    async with httpx.AsyncClient(timeout=600, follow_redirects=False) as client:
        if model == OMNI:
            content = await _omni(client, prompt, seconds, image, mime, aspect)
        else:
            content = await _fal(client, prompt, model, seconds, generate_audio, image, mime, aspect, progress)
    if not content:
        raise ValueError("Empty video")
    progress.update(status="Complete", progress=1.)
    return content
