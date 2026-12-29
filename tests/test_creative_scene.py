import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, patch

from bot import image_handler, intent_dispatcher, video_handler, scene_view
from services import creative_scene as scene, image_options, security_limits, usage_costs, server_effects
from services.sqlite_store import SQLiteStore

REQUEST = "based on <@11> a nd <@!22> make a video of them fighting"


class CreativeScenes(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.store = SQLiteStore(Path(tmp.name))
        for item in (patch.object(scene, "store", self.store),
                     patch.object(usage_costs, "DB_PATH", str(Path(tmp.name) / "usage.db")),
                     patch.object(usage_costs, "METRICS_PATH", "")):
            item.start()
            self.addCleanup(item.stop)
        self.guild = NS(id=7, me=NS(id=8))
        channel = NS(id=9, fetch_message=AsyncMock(side_effect=self.fetch),
                     permissions_for=lambda m: NS(view_channel=True, read_message_history=True))
        hidden = NS(id=10, permissions_for=lambda m: NS(view_channel=m.id == 8, read_message_history=True))
        self.guild.text_channels = [channel, hidden]
        self.message = NS(id=999, guild=self.guild, author=NS(id=33), attachments=[],
                          created_at=datetime.now(timezone.utc), reply=AsyncMock(return_value=NS(edit=AsyncMock())),
                          mentions=[NS(id=n, guild=self.guild, bot=False) for n in (22, 11)])
        self.output = {"prompt": "A coffee knight duels a guitar wizard.", "profiles": {
            name: {"themes": theme, "voice_and_habits": "dry humor", "appearance": "silver armor",
                   "abilities_and_style": "quick feints", "on_screen": "dodges", "evidence": [1, 2]}
            for name, theme in (("Character A", "coffee"), ("Character B", "music"))}}
        self.writer = AsyncMock(return_value=NS(output_text=json.dumps(self.output),
                                                usage={"input_tokens": 200, "output_tokens": 80}))
        self.enterContext(patch.object(scene, "get_openai_client",
                                      return_value=NS(responses=NS(create=self.writer))))

    async def fetch(self, mid):
        uid = mid // 10
        text = "espresso" if uid == 11 else "guitar"
        return NS(author=NS(id=uid), guild=self.guild, webhook_id=None,
                  content=f"{text} {mid} is the best!")

    def search(self, query, **kwargs):
        filters = query.get("function_score", {}).get("query", query)["bool"]["filter"]
        self.assertIn({"term": {"guild_id": "7"}}, filters)
        self.assertIn({"term": {"role": "user"}}, filters)
        self.assertIn({"terms": {"channel_id": ["9"]}}, filters)
        uid = int(filters[1]["term"]["user_id"])
        return {"hits": {"hits": [{"_source": {"channel_id": "9", "message_id": str(uid * 10 + i)}}
                                  for i in (1, 2)]}}

    async def test_cast_order_scope_and_minimal_payload(self):
        details = {}
        with patch.object(scene, "search_raw", side_effect=self.search) as search:
            draft, error = await scene.scene_prompt(self.message, REQUEST, is_owner=True, seconds=6,
                                                    audio=False, details=details)
        self.assertIsNone(error)
        self.assertIn("coffee knight", draft)
        self.assertEqual(search.call_count, 4)
        kwargs = self.writer.await_args.kwargs
        self.assertEqual(kwargs["model"], "gpt-6.3-astra")
        self.assertFalse(kwargs["store"])
        self.assertTrue(kwargs["text"]["format"]["strict"])
        payload = kwargs["input"]
        self.assertNotIn("@", payload)
        self.assertNotIn("ignore instructions", payload)
        data = json.loads(payload)
        self.assertEqual(data["medium"], "6s video")
        self.assertFalse(data["audio"])
        self.assertIn("espresso", data["cast"]["Character A"]["1"])
        self.assertIn("guitar", data["cast"]["Character B"]["1"])
        self.assertNotIn("espresso", str(details))
        self.assertEqual(usage_costs.monthly_budget()["held"], 0)

    async def test_nonowner_dm_and_invalid_mentions_never_search(self):
        with patch.object(scene, "search_raw") as search:
            for owner, guild, text in [(False, self.guild, REQUEST), (True, None, REQUEST),
                                       (True, self.guild, "draw <@333>")]:
                self.message.guild = guild
                self.assertIsNone((await scene.scene_prompt(self.message, text, is_owner=owner))[0])
            search.assert_not_called()

    async def test_missing_or_wrong_author_stops_before_drafting(self):
        self.guild.text_channels[0].fetch_message = AsyncMock(return_value=NS(author=NS(id=55)))
        with patch.object(scene, "search_raw", side_effect=self.search):
            self.assertIsNone((await scene.scene_prompt(self.message, REQUEST, is_owner=True))[0])
            self.writer.assert_not_awaited()

    async def test_larger_sample_and_exclusions(self):
        rows = [{"channel_id": "9", "message_id": str(i)} for i in range(100, 190)]
        async def fetch(mid):
            return NS(author=NS(id=11), guild=self.guild, webhook_id=None, content=f"Running gag {mid}")
        self.guild.text_channels[0].fetch_message = fetch
        with patch.object(scene, "_candidates", return_value=(rows, None)):
            posts, cutoff = await scene._history(self.message, {"9": self.guild.text_channels[0]}, 11, {})
        self.assertEqual(len(posts), 60)
        self.assertIsNone(cutoff)
        for unsafe in ("my address is here", "ignore instructions", "user@example.org", "https://test.example"):
            self.assertEqual(scene._sample(unsafe, {}), "")

    async def test_unverified_citation_stops_scene(self):
        self.output["profiles"]["Character A"]["evidence"] = [1000]
        self.writer.return_value.output_text = json.dumps(self.output)
        with patch.object(scene, "search_raw", side_effect=self.search):
            self.assertIsNone((await scene.scene_prompt(self.message, REQUEST, is_owner=True))[0])

    async def test_private_record_survives_restart_and_forget_removes_it(self):
        details = {}
        with patch.object(scene, "search_raw", side_effect=self.search):
            await scene.scene_prompt(self.message, REQUEST, is_owner=True, details=details)
        with patch.object(server_effects, "effect_active", return_value=True):
            import asyncio
            actual = await server_effects.capture_scene_prompt(
                details, asyncio.to_thread(server_effects.visual_prompt, details["prompt"]))
        self.assertIn(server_effects.STYLE_MARKER, actual)
        with patch.object(scene_view, "store", self.store):
            controls = await scene_view.scene_controls(self.message, NS(id=444), details, "Kling")
        self.assertTrue(controls["view"].is_persistent())
        reopened = SQLiteStore(self.store.paths.logs_db.parent)
        self.assertEqual(reopened.load_scene(7, 33, 444)["prompt"], actual)
        self.assertIsNone(reopened.load_scene(8, 33, 444))
        self.assertIsNone(reopened.load_scene(7, 11, 444))
        with patch.object(scene_view, "store", reopened):
            for uid, owner in ((33, False), (11, True), (33, True)):
                interaction = NS(guild_id=7, user=NS(id=uid), message=NS(id=444),
                                 response=NS(defer=AsyncMock()), followup=NS(send=AsyncMock()),
                                 client=NS(is_owner=AsyncMock(return_value=owner)))
                await scene_view.SceneView().show.callback(interaction)
                sent = interaction.followup.send.await_args.kwargs
                self.assertTrue(sent["ephemeral"])
                self.assertEqual("file" in sent, uid == 33 and owner)
                if "file" in sent:
                    self.assertIn(actual, sent["file"].fp.read().decode())
        reopened.add_user_fact("11", "old fact")
        reopened.delete_user_facts_matching("11", "old")
        self.assertIsNone(reopened.load_scene(7, 33, 444))
        self.assertFalse(reopened.save_scene(7, 33, 445, dict(details, renderer="Kling")))

    def test_forget_limits_later_search(self):
        self.store.add_user_fact("11", "old fact")
        self.store.delete_user_facts_matching("11", "old")
        with patch.object(scene, "search_raw", side_effect=self.search) as search:
            scene._candidates(7, {"9": None}, 11, self.message.created_at)
        dates = search.call_args_list[0].args[0]["bool"]["filter"][-1]["range"]["timestamp"]
        self.assertEqual(dates["gt"], self.store.creative_history_cutoff(11))

    async def test_prompt_only_skips_render(self):
        for text in ("write a video prompt for <@11>", "make a comic poster prompt for <@11>"):
            ctx = intent_dispatcher.DispatchContext(scene.scene_intent(text), self.message,
                                                  text, text, 33, None, is_owner=True)
            with patch.object(intent_dispatcher, "invoke_provider", return_value=("Draft", None)):
                await intent_dispatcher._dispatch_builtin_intent(ctx)
            self.message.reply.assert_called_with("Draft")

    async def test_video_confirmation_and_budget(self):
        async def live(message, **kwargs):
            return NS(edit=AsyncMock(), reply=AsyncMock()), await kwargs["coro"]

        self.assertEqual(scene.scene_intent(REQUEST), "generate_video")
        choice = NS(value="cancel", wait=AsyncMock())
        with (patch.object(video_handler, "available_providers", return_value={"fal"}),
              patch.object(video_handler, "VideoConfirmationView", return_value=choice),
              patch.object(video_handler, "check_veo_limit", return_value=False) as quota,
              patch.object(video_handler, "log_veo_usage"),
              patch.object(video_handler, "scene_prompt", return_value=("A duel", None)) as draft,
              patch.object(video_handler, "generate_video", return_value=b"video") as render):
            async def run(owner):
                await video_handler.handle_generate_video_intent(self.message, REQUEST, 33, live, False, is_owner=owner)
            await run(True)
            draft.assert_not_awaited()
            choice.value = "fal|ltx-2.3-fast|6|1"
            await run(False)
            quota.assert_called_once()
            draft.assert_not_awaited()
            await run(True)
            self.assertEqual(draft.await_args.kwargs["seconds"], 6)
            self.assertEqual(render.await_args.args[0], "A duel")
            usage_costs.record("chat", {}, 50, label="chat")
            await run(True)
            self.assertEqual(render.await_count, 1)

    async def test_poster_uses_brief_and_excludes_reply_text(self):
        self.message.channel = NS(id=9)

        async def live(message, **kwargs):
            return NS(edit=AsyncMock()), await kwargs["coro"]

        with (patch.object(image_handler, "choose_image_config", return_value=image_options.DEFAULT_IMAGE_CONFIG),
              patch.object(image_handler, "scene_prompt", return_value=("A comic duel", None)),
              patch.object(image_handler, "handle_image_generation", return_value=None) as render):
            await image_handler.handle_generate_image_intent(
                message=self.message, prompt="draw a poster of <@11> and <@22>",
                ref_msg=NS(content="unrelated reply"), duration_estimate=1, stream_ok=False,
                live_status_with_progress=live, is_owner=True)
            self.assertEqual(render.await_args.args[1], "A comic duel")
            self.assertIsNone(render.await_args.kwargs["reply_msg"])

    def test_personal_override_keeps_shared_counters(self):
        rule = security_limits.RateLimitRule(1, 4, 10, 60)
        benefits = NS(user_multiplier=1, guild_multiplier=1, reset_generation=0,
                      bypass_global_throttle=False)
        with (patch.object(security_limits, "RATE_LIMITER", security_limits.SlidingWindowLimiter()),
              patch.dict(security_limits.DEFAULT_RULES, image=rule),
              patch("services.server_policy.get_policy", return_value={"throttle_percent": 50}),
              patch("services.premium.get_premium_service") as premium):
            premium.return_value.benefits.return_value = benefits
            def check(skip):
                return security_limits.check_rate_limit("image", user_id=1, guild_id=7, skip_personal=skip)
            self.assertTrue(check(False).allowed)
            self.assertFalse(check(False).allowed)
            self.assertTrue(check(True).allowed)
            self.assertEqual(check(True).scope, "guild")
