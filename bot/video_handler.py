from services.usage_costs import reserve_spend
import io
import time
import logging
import re

import discord

from providers.openai_images import image_input_to_upload
from providers.video import (
    OMNI, PRO, VideoRejected, available_providers, generate_video, video_options,
)
from services import usage_costs
from services.creative_scene import scene_intent, scene_prompt
from services.server_effects import capture_scene_prompt
from bot.scene_view import scene_controls
from services.behavior_registry import invoke_provider
from services.model_preferences import preference_tier
from services.progress_cards import build_run_receipt, receipts_enabled, requester_label
from services.database_utils import (
    check_veo_limit,
    log_veo_usage,
)

logger = logging.getLogger("discord_bot")

_VIDEO_REPLY_PROMPT_MAX_CHARS = 1500


def _compose_reply_aware_video_prompt(prompt: str, ref_msg=None) -> str:
    """Fold a replied-to message's text into the video prompt. Without this,
    'make this a video' in reply to a greentext generated an unrelated clip —
    the reply content was never passed to the video provider."""
    base = (prompt or "").strip()
    reply_text = (getattr(ref_msg, "content", "") or "").strip()
    if not reply_text:
        return base
    reply_text = re.sub(r"\s+", " ", reply_text)
    if len(reply_text) > _VIDEO_REPLY_PROMPT_MAX_CHARS:
        reply_text = reply_text[:_VIDEO_REPLY_PROMPT_MAX_CHARS].rstrip() + "..."
    if base:
        return f"{base}\n\nBase the video on this content:\n{reply_text}"
    return reply_text


def _record_video_cost(model, seconds, cost, audio):
    usage_costs.record(model, None, cost, label="video_generation",
                       meta={"seconds": seconds, "audio": audio})


def build_video_config_options():
    return video_options(available_providers())


def _set_default(options, tier):
    target = {"economy": .35, "balanced": .70, "quality": 1.68}.get(tier, .35)
    preferred = PRO if tier == "quality" else OMNI
    best = min(options, key=lambda o: (abs(o["cost"] - target), o["model"] != preferred, not o["audio"]))
    for option in options:
        option["default"] = option is best


def _video_progress_summary(provider_label: str, progress_data: dict) -> str:
    pct = int(float(progress_data.get("progress", 0.0)) * 100)
    status = str(progress_data.get("status") or "Processing")
    return f"{provider_label}: {status} ({pct}%)"


def _build_video_cost_message(prompt, options):
    lines = ["**Video generation**", discord.utils.escape_mentions(prompt[:180]),
             "Select a clip below to confirm. Prices are estimates in USD."]
    for name in dict.fromkeys(o["provider_label"] for o in options):
        prices = " · ".join(f"{o['seconds']}s ${o['cost']:.2f}" for o in options if o["provider_label"] == name)
        lines.append(f"**{name}**  {prices}")
    return "\n".join(lines)


async def _resolve_video_reference_upload(message, image_urls=None):
    if message.attachments:
        for att in message.attachments:
            if att.content_type and att.content_type.startswith("image/"):
                try:
                    image_data = await att.read()
                    logger.info("Received image attachment for video generation: %s (%s bytes)", att.filename, len(image_data))
                    return image_data, (att.filename or "input"), (att.content_type or "image/png")
                except Exception as e:
                    logger.error("Failed to download attachment: %s", e)

    for idx, image_input in enumerate(image_urls or [], start=1):
        upload = await image_input_to_upload(image_input, fallback_name=f"input_{idx}")
        if upload:
            image_data, filename, content_type = upload
            logger.info("Resolved video reference image from collected inputs: %s (%s bytes)", filename, len(image_data))
            return image_data, filename, content_type

    return None


class VideoConfigSelect(discord.ui.Select):
    def __init__(self, video_options):
        options = [
            discord.SelectOption(
                label=option["label"],
                value=option["value"],
                description=option["description"],
                emoji=option["emoji"],
                default=option.get("default", False),
            )
            for option in video_options
        ]
        super().__init__(placeholder="Select Configuration...", min_values=1, max_values=1, options=options)

    async def callback(self, interaction: discord.Interaction):
        await interaction.response.defer()
        self.view.value = self.values[0]
        self.view.stop()


class VideoConfirmationView(discord.ui.View):
    def __init__(self, author_id, video_options):
        super().__init__(timeout=60)
        self.author_id = author_id
        self.value = None
        self.add_item(VideoConfigSelect(video_options))

    async def interaction_check(self, interaction: discord.Interaction) -> bool:
        if interaction.user.id != self.author_id:
            await interaction.response.send_message("Not your request!", ephemeral=True)
            return False
        return True

    @discord.ui.button(label="Cancel", style=discord.ButtonStyle.danger, row=1)
    async def cancel_button(self, interaction: discord.Interaction, button: discord.ui.Button):
        self.value = "cancel"
        await interaction.response.edit_message(content="❌ Cancelled.", view=None)
        self.stop()


async def handle_generate_video_intent(message, prompt: str, user_id, live_status_with_progress, stream_ok: bool, image_urls=None, ref_msg=None, *, is_owner=False):
    image_data = None
    image_filename = None
    image_content_type = None
    base_fail_msg = "Generation failed."

    # The text the video is actually generated from: user instruction + the
    # replied-to message's content (so "make this a video" animates that post).
    # remix/edit detection below stays on the raw instruction, not this.
    personalized = is_owner and scene_intent(prompt)
    effective_prompt = prompt if personalized else _compose_reply_aware_video_prompt(prompt, ref_msg)

    lower_prompt = prompt.lower()
    if "remix" in lower_prompt:
        await message.reply("Video remixing and editing are no longer available. You can generate a new video from a prompt or reference image.")
        return

    video_options = build_video_config_options()
    if not video_options:
        await message.reply("Video generation is currently unavailable. Please try again later.")
        return
    from services.server_policy import video_config_allowed
    guild_id = getattr(getattr(message, "guild", None), "id", None)
    video_options = [option for option in video_options if video_config_allowed(option, guild_id)]
    if not video_options:
        await message.reply("No video configurations are available under this server's current maximum video tier.")
        return
    reference_upload = await _resolve_video_reference_upload(message, image_urls=image_urls)
    if reference_upload:
        image_data, image_filename, image_content_type = reference_upload
        base_fail_msg = "Image-to-Video failed."
    if not image_data and "edit" in lower_prompt and "video" in lower_prompt:
        await message.reply("Video editing is no longer available. You can generate a new video from a prompt or reference image.")
        return

    _set_default(video_options, preference_tier(user_id, "video"))
    cost_msg = _build_video_cost_message(effective_prompt, video_options)
    if personalized:
        cost_msg += "\nAstra uses filtered server history to write this scene. Drafting costs extra."
    view = VideoConfirmationView(author_id=user_id, video_options=video_options)
    confirm_msg = await message.reply(cost_msg, view=view)
    await view.wait()

    if not view.value or view.value == "cancel":
        if view.value is None:
            try:
                await confirm_msg.edit(content="❌ Timed out.", view=None)
            except Exception:
                pass
        return

    selected_config = next((o for o in video_options if o["value"] == view.value), None)
    if not selected_config:
        await confirm_msg.edit(content="❌ This video configuration is no longer available. Start a new video request.", view=None)
        return
    if not video_config_allowed(selected_config, guild_id):
        await confirm_msg.edit(content="This configuration exceeds the server's current maximum video tier.", view=None)
        return

    provider = selected_config["provider"]
    provider_label = selected_config["provider_label"]
    selected_model = selected_config["model"]
    selected_seconds = int(selected_config["seconds"])
    estimated_cost = float(selected_config["cost"])
    logger.info(
        "Video configuration selected: provider=%s label=%s model=%s seconds=%s has_reference=%s",
        provider,
        provider_label,
        selected_model,
        selected_seconds,
        bool(image_data),
    )

    if not is_owner and not check_veo_limit(str(user_id), limit=2, window_seconds=3600):
        await confirm_msg.edit(content="⏳ You have reached the limit of 2 videos per hour. Please try again later.", view=None)
        return

    details = {} if personalized else None
    if personalized:
        await confirm_msg.edit(content="Astra is preparing fictional characters from server history…", view=None)
        effective_prompt, error = await invoke_provider(
            "scene.prompt", scene_prompt, message, prompt, is_owner=is_owner, seconds=selected_seconds,
            audio=selected_config["audio"], details=details,
        )
        if error:
            await confirm_msg.edit(content=error, view=None)
            return

    try:
        await confirm_msg.edit(content=f"✅ **Queued:** {provider_label} ({selected_seconds}s)", view=None)
    except Exception:
        pass

    progress_data = {"progress": 0.0, "status": "Queued"}

    async def _generate_video_task():
        try:
            with reserve_spend("video", estimated_cost):
                content = await capture_scene_prompt(details, invoke_provider(
                    f"video.{provider}.generate",
                    generate_video,
                    effective_prompt,
                    model=selected_model,
                    seconds=selected_seconds,
                    image_data=image_data,
                    image_content_type=image_content_type,
                    generate_audio=selected_config["audio"],
                    progress_state=progress_data,
                ))
                if not content:
                    return None, "No video was returned."
                _record_video_cost(selected_model, selected_seconds, estimated_cost, selected_config["audio"])
                log_veo_usage(str(user_id), video_id=f"{selected_model}:{selected_seconds}")
        except VideoRejected as exc:
            return None, f"{provider_label} rejected this request (HTTP {exc.status_code}). The video hold was released."
        except usage_costs.BudgetExceeded:
            return None, "The monthly video budget cannot cover this clip."
        except Exception as exc:
            logger.warning("Video request failed for %s (%s)", selected_model, type(exc).__name__)
            return None, "Video delivery could not be confirmed. No automatic retry was made."
        return io.BytesIO(content), None

    duration_estimate = 45 + 8 * selected_seconds
    started_at = time.monotonic()
    status_msg, result = await live_status_with_progress(
        message,
        action_label=f"Generating ({provider_label}, {selected_seconds}s)",
        emoji="🎥",
        coro=_generate_video_task(),
        duration_estimate=duration_estimate,
        summarizer=(lambda: _video_progress_summary(provider_label, progress_data)) if stream_ok else None,
        progress_tracker=progress_data,
        existing_status_msg=confirm_msg,
    )

    if result and isinstance(result, tuple):
        file_obj, err = result
        if file_obj:
            final_msg = (
                f"**Video generated** ({provider_label}, {selected_seconds}s)\n"
                f"Est. Cost: ${estimated_cost:.2f} | Support: <https://ko-fi.com/sardistic/goal?g=32>\n"
                f"Prompt: {effective_prompt[:100]}..."
            )
            filename = "multivac_video.mp4"
            controls = await scene_controls(message, status_msg, details, f"{provider_label} · {selected_seconds}s")
            max_size = getattr(getattr(message, "guild", None), "filesize_limit", 10 * 1024 * 1024)
            if file_obj.getbuffer().nbytes > max_size:
                await status_msg.edit(content="The generated video exceeds this server’s upload limit. Generation was billed.", **controls)
                return
            await status_msg.reply(file=discord.File(file_obj, filename=filename))
            receipt = None
            try:
                if receipts_enabled("video"):
                    receipt = build_run_receipt(
                        "Video generated",
                        elapsed=time.monotonic() - started_at,
                        model=f"{provider_label} · {selected_seconds}s",
                        requested_by=requester_label(message),
                        extra_rows=[("est. cost", f"${estimated_cost:.2f}")],
                    )
            except Exception:
                logger.debug("receipt card skipped", exc_info=True)
            if receipt:
                await status_msg.edit(
                    content=final_msg,
                    attachments=[discord.File(receipt, "receipt.png")],
                    **controls,
                )
            else:
                await status_msg.edit(content=final_msg, **controls)
            return

        await status_msg.edit(content=f"❌ {err or base_fail_msg}")
        return

    await status_msg.edit(content="❌ Unknown error during generation.")
