"""Persistent private creative briefs for owner-directed Discord scenes."""
import asyncio
import io
import logging

import discord

from services.database_utils import store

logger = logging.getLogger(__name__)


def format_brief(data):
    lines = [f"Writer  {data['writer']}", f"Output  {data['renderer']}",
             "Characters follow mention order. Designs and abilities are fictional."]
    for name, profile in data["profiles"].items():
        lines.extend(["", f"{name} · {profile['sources']}",
                      "Source themes — " + profile["themes"],
                      "Voice and habits — " + profile["voice_and_habits"],
                      "Costume and appearance — " + profile["appearance"],
                      "Abilities and fighting style — " + profile["abilities_and_style"],
                      "On screen — " + profile["on_screen"]])
    return "\n".join(lines + ["", "Full prompt", data["prompt"]])


class SceneView(discord.ui.View):
    def __init__(self):
        super().__init__(timeout=None)

    @discord.ui.button(label="Show reasoning", custom_id="multivac:scene:brief:v1",
                       style=discord.ButtonStyle.secondary)
    async def show(self, interaction, button):
        await interaction.response.defer(ephemeral=True, thinking=True)
        if not interaction.guild_id or not await interaction.client.is_owner(interaction.user):
            await interaction.followup.send("Only the requesting bot owner can view this.", ephemeral=True)
            return
        data = await asyncio.to_thread(store.load_scene, interaction.guild_id,
                                       interaction.user.id, interaction.message.id)
        if not data:
            await interaction.followup.send("This scene record is unavailable.", ephemeral=True)
            return
        brief = format_brief(data)
        await interaction.followup.send(
            brief if len(brief) <= 1900 else "The attached brief includes the cast, source themes and full prompt.",
            file=discord.File(io.BytesIO(brief.encode()), filename="creative-brief.txt"),
            ephemeral=True, allowed_mentions=discord.AllowedMentions.none())


async def scene_controls(message, result, details, renderer):
    if not details or not details.get("profiles"):
        return {}
    try:
        saved = await asyncio.to_thread(store.save_scene, message.guild.id, message.author.id,
                                        result.id, dict(details, renderer=renderer))
        return {"view": SceneView()} if saved else {}
    except Exception as exc:
        logger.warning("Scene record unavailable (%s)", type(exc).__name__)
        return {}
