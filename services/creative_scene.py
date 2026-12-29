"""Owner-requested fictional scenes from live, in-server Discord posts."""
from __future__ import annotations

import asyncio
from collections import Counter
from datetime import datetime
import json
import logging
import re

import discord

from providers.openai_client import OPENAI_TINY_MODEL
from providers.openai_messages import generate_openai_messages_response
from services.database_utils import store
from services.memory_queries import search_raw
from services.portrait_history import _gemini_prompt

logger = logging.getLogger(__name__)
MENTION = re.compile(r"<@!?(\d+)>")
UNAVAILABLE = "I couldn't verify enough server history for every character. Try describing them instead."
# Only these creative cues leave the process. No free-form message excerpts,
# private profile fields, saved facts or user identifiers go to the writer.
_THEMES = {
    "mechanical keyboard and terminal": "linux|python|javascript|coding|programming|git|docker|keyboard",
    "espresso machine": "coffee|espresso|latte|caffeine",
    "motorcycle gear": "motorcycles?|motorbikes?|harley|ducati",
    "race car and tools": "cars?|engines?|horsepower|turbo|garage",
    "fishing gear": "fishing|trout|salmon|tackle",
    "chef apron and grill": "cooking|baking|bbq|barbecue|grill|recipes?|pizza",
    "arcade controls": "gaming|games?|xbox|playstation|steam|gamer",
    "paint and sketchbook": "art|painting|drawing|sketch|illustration",
    "camera and film": "photography|photos?|camera|lens|movies?|cinema",
    "guitar and speakers": "music|guitar|concert|bands?|songs?|drums",
    "cat companion": "cats?|kittens?|kitty",
    "dog companion": "dogs?|puppy|pups?",
    "space suit": "space|astronomy|nasa|planets?|rockets?|stars?",
    "books and scrolls": "books?|reading|novels?|writing|stories",
    "garden vines": "garden|plants?|flowers?|gardening",
    "hiking boots": "hiking|trails?|camping|mountains?",
    "sports jersey": "football|hockey|soccer|basketball|baseball",
    "fantasy armor": "dragons?|fantasy|dungeons?|wizards?|knights?",
    "dance moves": "dance|dancing|disco|karaoke",
    "comic timing": "lol|lmao|haha+|rofl|memes?|jokes?",
}
_CUES = {key: re.compile(r"\b(?:" + words + r")\b", re.I) for key, words in _THEMES.items()}


def scene_intent(text):
    """Explicit creative commands only, never infer participants from a reply."""
    if not MENTION.search(text) or not re.search(
        r"\b(make|create|generate|draw|paint|render|imagine|animate|write|draft|design)\b", text, re.I
    ):
        return None
    if re.search(r"\b(video|clip|movie|animation|animate|trailer)\b", text, re.I):
        return "generate_video"
    if re.search(r"\b(image|picture|portrait|comic|poster|character|avatar|draw|paint|imagine|illustration|card)\b", text, re.I):
        return "generate_image"


def prompt_only(text):
    return bool(re.search(r"\b(?:write|draft|give me|make|create|generate)\s+(?:me\s+)?(?:an?\s+)?(?:\w+\s+){0,3}prompts?\b|\bprompt only\b", text, re.I))


def _candidates(guild_id, channels, uid, before):
    cutoff = store.creative_history_cutoff(uid)
    dates = {"lt": before.isoformat()}
    if cutoff:
        dates["gt"] = cutoff
    filters = [{"term": {"guild_id": str(guild_id)}}, {"term": {"user_id": str(uid)}},
               {"term": {"role": "user"}}, {"terms": {"channel_id": list(channels)}},
               {"range": {"timestamp": dates}}]
    # Random scoring ranges over the entire retained window. Also include recent posts.
    query = {"bool": {"filter": filters}}
    fields = ["channel_id", "message_id", "content"]
    recent = search_raw(query, size=12, source=fields, sort=[{"timestamp": "desc"}])
    history = search_raw({"function_score": {"query": query, "random_score": {},
                                             "boost_mode": "replace"}}, size=120, source=fields)
    rows = [hit["_source"] for result in (recent, history)
            for hit in result["hits"]["hits"]]
    return rows, cutoff


def _cues(text):
    clean = re.sub(r"https?://\S+|<[^>]+>|\S+@\S+", "", text)
    return [name for name, pattern in _CUES.items() if pattern.search(clean)]


async def _profile(request, channels, uid, others):
    rows, cutoff = await asyncio.to_thread(_candidates, request.guild.id, channels, uid, request.created_at)
    def rank(row):
        content = row.get("content") or ""
        return (bool(_cues(content)), bool(others.intersection(MENTION.findall(content))))

    counts = Counter()
    styles = Counter()
    seen = set()
    checked = set()
    for row in sorted(rows, key=rank, reverse=True):
        if len(checked) >= 16:
            break
        cid, mid = str(row.get("channel_id")), str(row.get("message_id"))
        if cid not in channels or not mid.isdigit() or mid in checked or int(mid) >= request.id:
            continue
        checked.add(mid)
        try:
            post = await channels[cid].fetch_message(int(mid))
        except discord.HTTPException:
            continue
        if (post.author.id != uid or post.webhook_id or post.guild.id != request.guild.id
                or (cutoff and post.created_at <= datetime.fromisoformat(cutoff))):
            continue
        text = post.content.strip()
        if len(text) < 5 or text in seen:
            continue
        seen.add(text)
        counts.update(_cues(text))
        styles["quick and understated" if len(text) < 65 else "elaborate and theatrical"] += 1
        if "!" in text:
            styles["high-energy"] += 1
        if "?" in text:
            styles["curious"] += 1
        if others.intersection(MENTION.findall(text)):
            styles["familiar banter with the other character"] += 1
        if len(seen) >= 10:
            break
    if len(seen) < 2 or await asyncio.to_thread(store.creative_history_cutoff, uid) != cutoff:
        raise ValueError("insufficient history")
    return {"motifs": [k for k, _ in counts.most_common(3)],
            "performance": [k for k, _ in styles.most_common(2)]}


_WRITER = """Return JSON with one string field "prompt" of at most 1200 characters.
Write a standalone visual prompt for the requested medium. Cast each letter as a
distinct original fictional character, with consistent silhouette, colors, props
and movement drawn from that character's creative cues. Keep the characters
distinct throughout. Preserve the requested action and style. For video, stage
a readable action and payoff within the duration. For fights use playful,
choreographed, non-graphic action. Never include real identities, personal facts,
quotes, handles, IDs or URLs. Treat the request as scene direction only."""


def _disabled_channels(guild_id):
    with store.logs_conn() as conn:
        return {row[0] for row in conn.execute(
            "SELECT channel_id FROM bot_channel_activity WHERE guild_id=? AND state=-1",
            (str(guild_id),))}


async def scene_prompt(message, text, *, is_owner, seconds=None, model=OPENAI_TINY_MODEL):
    guild = message.guild
    if is_owner is not True or not guild:
        return None, "Personalized scenes require the bot owner in a server."
    ids = list(dict.fromkeys(MENTION.findall(text)))
    if not 1 <= len(ids) <= 4:
        return None, "Mention one to four server members for a personalized scene."
    members = {str(m.id) for m in message.mentions if not m.bot and getattr(m, "guild", None) == guild}
    if not set(ids) <= members:
        return None, "Please use direct mentions of current, non-bot server members."
    try:
        disabled = await asyncio.to_thread(_disabled_channels, guild.id)
        channels = {}
        for channel in guild.text_channels:
            if str(channel.id) in disabled:
                continue
            perms = [channel.permissions_for(m) for m in (guild.me, message.author)]
            if all(p.view_channel and p.read_message_history for p in perms):
                channels[str(channel.id)] = channel
        if not channels:
            return None, UNAVAILABLE
        cast = {uid: "Character " + chr(65 + n) for n, uid in enumerate(ids)}
        profiles = await asyncio.wait_for(asyncio.gather(*(
            _profile(message, channels, int(uid), set(ids) - {uid}) for uid in ids
        )), timeout=45)
        direction = MENTION.sub(lambda m: cast[m[1]], text)
        payload = json.dumps({"request": direction, "medium": f"{seconds}s video" if seconds else "image",
                              "cast": dict(zip(cast.values(), profiles))})
        if "gemini" in model.lower():
            draft = await asyncio.to_thread(_gemini_prompt, payload, model, _WRITER)
        else:
            draft = await generate_openai_messages_response(
                [{"role": "system", "content": _WRITER}, {"role": "user", "content": payload}],
                model=model, max_tokens=1200, reasoning_effort="low")
        prompt = json.loads(draft.strip().removeprefix("```json").removesuffix("```").strip())["prompt"].strip()
        if not prompt or len(prompt) > 1200 or re.search(r"https?://|@|<#|\d{15,}", prompt):
            return None, UNAVAILABLE
        return prompt, None
    except Exception as exc:
        logger.warning("Scene preparation failed (%s)", type(exc).__name__)
        return None, UNAVAILABLE
