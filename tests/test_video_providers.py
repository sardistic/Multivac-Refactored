import base64
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx

from providers import video
from services import usage_costs


class VideoProviders(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, FAL_KEY="test-only"))
        self.enterContext(patch.object(video, "GEMINI_API_KEY", "test-only"))
        self.enterContext(patch.object(video, "visual_prompt", side_effect=lambda p: p))

    async def request(self, handler, model, seconds, audio=True, image=None):
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        with patch.object(video.httpx, "AsyncClient", return_value=client):
            return await video.generate_video("A coffee knight", model=model, seconds=seconds,
                                              generate_audio=audio, image_data=image)

    async def test_omni_video_step_and_reference(self):
        def handler(req):
            self.assertEqual(req.url.path, "/v1beta/interactions")
            self.assertEqual(req.headers["x-goog-api-key"], "test-only")
            body = json.loads(req.content)
            self.assertEqual(body["input"][1]["data"], "YWJj")
            self.assertEqual(body["response_format"]["duration"], "15s")
            part = {"type": "video", "data": base64.b64encode(b"movie").decode()}
            return httpx.Response(200, json={"steps": [{"type": "user_input"},
                {"type": "model_output", "content": [part]}]})
        self.assertEqual(await self.request(handler, video.OMNI, 15, image=b"abc"), b"movie")

    async def test_fal_payloads_queue_and_download(self):
        for model, seconds, audio, image, endpoint, field in (
            (video.LTX, 14, True, b"abc", "ltx-2.3/image-to-video/fast", "image_url"),
            (video.KLING, 5, False, None, "kling-video/v3/standard/text-to-video", None),
            (video.PRO, 10, True, b"abc", "kling-video/v3/pro/image-to-video", "start_image_url"),
        ):
            def handler(req):
                if req.url.host == "v3.fal.media":
                    self.assertNotIn("Authorization", req.headers)
                    return httpx.Response(200, content=b"movie")
                self.assertEqual(req.headers["Authorization"], "Key test-only")
                if req.method == "POST":
                    self.assertEqual(req.url.path, "/fal-ai/" + endpoint)
                    body = json.loads(req.content)
                    self.assertEqual(body["generate_audio"], audio)
                    self.assertEqual(body["duration"], seconds if model == video.LTX else str(seconds))
                    if field:
                        self.assertEqual(body[field], "data:image/png;base64,YWJj")
                    return httpx.Response(200, json={"status_url": "https://queue.fal.run/status",
                                                      "response_url": "https://queue.fal.run/result"})
                if req.url.path == "/status":
                    return httpx.Response(200, json={"status": "COMPLETED"})
                return httpx.Response(200, json={"video": {"url": "https://v3.fal.media/a.mp4"}})
            self.assertEqual(await self.request(handler, model, seconds, audio, image), b"movie")

    async def test_rejection_releases_but_unknown_outcome_retains_hold(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(usage_costs, "DB_PATH", str(Path(tmp)/"cost.db")):
            for code, error in ((404, video.VideoRejected), (503, httpx.HTTPStatusError)):
                with self.assertRaises(error), usage_costs.reserve_spend("video", .35):
                    await self.request(lambda req: httpx.Response(code), video.OMNI, 5)
                self.assertEqual(usage_costs.monthly_budget()["held"], 0 if code == 404 else .35)

    async def test_queue_credentials_stay_on_fal(self):
        with self.assertRaises(ValueError):
            await self.request(lambda req: httpx.Response(200, json={
                "status_url": "https://example.org/status"}), video.LTX, 6)
