import json
import unittest
import weakref
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from bot import app_actions, chat_handler, image_handler
from bot.intent_dispatcher import resolve_keyword_intent
from providers import stability_generation
from services import image_options, portrait_history as portraits

WRITE = ("give me a prompt to generate a selfie of <@234> considering all the "
         "information and chats you have about me from this channel")
DRAW = "generate me a selfie of myself based on my chat history you have"
BRIEF = "Candid portrait beside a telescope under a star map."


class PortraitHistoryTests(unittest.IsolatedAsyncioTestCase):
    def test_gemini_transport_stays_open_during_draft(self):
        class Client:
            def __init__(self):
                owner = weakref.ref(self)

                def generate_content(**kwargs):
                    if owner() is None:
                        raise RuntimeError("Client closed before generation")
                    return SimpleNamespace(text=BRIEF, usage_metadata=None)

                self.models = SimpleNamespace(generate_content=generate_content)

        with patch("providers.gemini_client.get_gemini_client", side_effect=Client):
            self.assertEqual(portraits._gemini_prompt("test", "gemini-3.8-flash"), BRIEF)

    def setUp(self):
        self.message = SimpleNamespace(
            id=100, author=SimpleNamespace(id=7), channel=SimpleNamespace(id=8),
            guild=SimpleNamespace(id=9), created_at=datetime.now(timezone.utc), reply=AsyncMock(),
        )
        self.search = self.enterContext(patch.object(portraits, "search_raw", return_value={
            "hits": {"hits": [{"_source": {"content": s}} for s in
                              ("I like stargazing <@123> https://example.org", DRAW)]}
        }))
        self.draft = self.enterContext(patch.object(
            portraits, "generate_openai_messages_response",
            AsyncMock(return_value=json.dumps({"prompt": BRIEF})),
        ))
        self.status = SimpleNamespace(edit=AsyncMock())

    async def live(self, message, **kwargs):
        return self.status, await kwargs["coro"]

    def test_prompt_and_image_routing(self):
        self.assertEqual(resolve_keyword_intent(WRITE, WRITE, False), "chat")
        self.assertEqual(resolve_keyword_intent(DRAW, DRAW, False), "generate_image")
        for text in ("a selfie of a cat", "summarize my chat history",
                     "generate a selfie without using my messages", "find images in my chat history"):
            self.assertFalse(portraits.wants_portrait_history(text))

    async def test_prompt_uses_only_author_in_channel_and_no_general_memory(self):
        send = AsyncMock()
        with patch.object(chat_handler, "build_chat_context") as general:
            await chat_handler.handle_chat_intent(
                message=self.message, prompt=WRITE, raw_prompt=WRITE, user_id=7,
                ref_msg=None, is_reply_to_bot=False, image_urls=[], gemini_parts=[],
                channel_context=[{"role": "user", "content": "other speaker"}],
                duration_estimate=1, stream_ok=False, live_status_with_progress=self.live,
                send_or_edit_with_truncation=send, moderation_view_factory=Mock(),
            )
        general.assert_not_called()
        self.assertEqual(send.await_args.args[0], BRIEF)
        query = self.search.call_args.args[0]["bool"]
        for key, value in (("guild_id", "9"), ("channel_id", "8"), ("user_id", "7"), ("role", "user")):
            self.assertIn({"term": {key: value}}, query["filter"])
        self.assertIn({"range": {"timestamp": {"lt": self.message.created_at.isoformat()}}}, query["filter"])
        self.assertEqual(query["must_not"], [{"term": {"message_id": "100"}}])
        payload = json.loads(self.draft.await_args.args[0][-1]["content"])
        self.assertEqual(payload["samples"], ["I like stargazing"])

    async def render(self):
        with patch.object(image_handler, "choose_image_config", AsyncMock(return_value=image_options.DEFAULT_IMAGE_CONFIG)), patch.object(
            image_handler, "handle_image_generation", AsyncMock(return_value=None)
        ) as render:
            await image_handler.handle_generate_image_intent(
                message=self.message, prompt=DRAW, ref_msg=SimpleNamespace(content="other speaker"),
                duration_estimate=1, stream_ok=False, live_status_with_progress=self.live,
            )
        return render

    async def test_only_brief_reaches_renderer(self):
        render = await self.render()
        self.assertEqual(render.await_args.args[1], BRIEF)
        self.assertIsNone(render.await_args.kwargs["reply_msg"])
        self.assertFalse(render.await_args.kwargs["retry_context"])
        self.assertEqual(self.draft.await_args.kwargs["model"], "gpt-6-luna")

    async def test_missing_history_or_bad_output_skips_render(self):
        self.draft.return_value = "provider error"
        (await self.render()).assert_not_awaited()
        self.search.return_value = {}
        (await self.render()).assert_not_awaited()
        self.draft.assert_awaited_once()
        self.message.reply.assert_awaited_with(portraits.NO_CONTEXT)

    async def test_app_uses_selected_provider_and_dm_scope(self):
        item = self.message
        item.guild, item.user = None, item.author
        del item.author
        item.response = SimpleNamespace(defer=AsyncMock())
        item.followup = SimpleNamespace(send=AsyncMock())
        with patch.object(app_actions, "choose_image_config", AsyncMock(return_value=image_options.IMAGE_CONFIGS[-1])), patch.object(
            app_actions, "check_rate_limit", return_value=SimpleNamespace(allowed=True)
        ), patch.object(portraits, "_gemini_prompt", return_value=json.dumps({"prompt": BRIEF})), patch.object(
            stability_generation, "handle_image_generation", AsyncMock(return_value=None)
        ) as render:
            await app_actions.AppActionsCog(SimpleNamespace()).generate(item, DRAW)
        self.assertEqual(render.await_args.args[1], BRIEF)
        self.assertIn({"term": {"guild_id": "DM"}}, self.search.call_args.args[0]["bool"]["filter"])
        self.draft.assert_not_awaited()
