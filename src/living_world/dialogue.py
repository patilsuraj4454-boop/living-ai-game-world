"""Template dialogue generation grounded in memory, emotion and role.

Replies are assembled from per-intent templates, the NPC's personality
traits (an honest guard reacts to a bribe very differently from a
merchant), their current mood, and the most relevant memory they hold.
Selection is deterministic per (npc, message) so behaviour is testable.
"""
from __future__ import annotations

import hashlib


def _pick(options: list[str], seed: str) -> str:
    index = int(hashlib.sha256(seed.encode()).hexdigest(), 16) % len(options)
    return options[index]


def generate_reply(npc, intent: str, message: str, tick: int,
                   quests: list[dict]) -> str:
    name, role, mood = npc.name, npc.role, npc.mood()
    seed = f"{npc.id}:{intent}:{message.lower()}"
    relevant = npc.memory.retrieve(message, tick, limit=1)
    memory_line = ""
    if relevant and intent in ("question_town", "unknown", "greeting"):
        memory_line = f" Still thinking about this: {relevant[0].text}"

    if intent == "greeting":
        return _pick([
            f"{npc.catchphrase} I'm {name}, the {role}. Feeling {mood} today.",
            f"Well met, traveller. {name}, {role} of Emberfall, at your service.",
        ], seed) + memory_line
    if intent == "secret":
        if npc.gossipiness >= 0.8:
            return (f"{name} leans in, eyes bright. \"Your secret is safe "
                    f"with me... probably.\" ({name} is famously talkative.)")
        return (f"{name} nods slowly. \"I will keep that to myself. "
                f"You have my word as {role}.\"")
    if intent == "bribe":
        if npc.honesty >= 0.8:
            return (f"{name}'s face hardens. \"Keep your coins. I don't "
                    f"sell my duty — and I'll remember you offered.\"")
        return (f"{name} glances around and pockets the coins. "
                f"\"Pleasure doing business. We never spoke.\"")
    if intent == "challenge":
        if npc.bravery >= 0.7:
            return (f"{name} grins and cracks their knuckles. "
                    f"\"A challenge? Fountain, at dusk. Don't be late.\"")
        return (f"{name} steps back, hands up. \"Fight you? I'm a {role}, "
                f"not a duellist!\"")
    if intent == "quest_ask":
        available = [q for q in quests if q["status"] == "available"]
        if available:
            q = available[0]
            return (f"\"Work? Try '{q['title']}' — {q['description']} "
                    f"Reward: {q['reward']}.\" (see the quest board)")
        return f"\"No work from me today, but ask around town.\""
    if intent == "trade":
        if role in ("merchant", "baker", "innkeeper"):
            return (f"\"As {role} I can sell you plenty — bread, silk, a "
                    f"warm bed. What are you after?\"")
        return f"\"I'm a {role}, not a shopkeeper. Try Sable at the market.\""
    if intent == "question_town":
        return (f"\"Emberfall? Small town, big mouths. Everyone knows "
                f"everything by supper.\"{memory_line}")
    if intent == "compliment":
        return _pick([
            f"{name} beams. \"Kind words! You're welcome here any time.\"",
            f"\"Flattery, traveller? ...It's working. Thank you.\"",
        ], seed)
    if intent == "insult":
        return (f"{name} scowls, {mood} and turning away. "
                f"\"Watch your tongue in my town.\"")
    if intent == "farewell":
        return f"\"Farewell, traveller. Mind what you say around here.\""
    if intent == "help":
        return ("\"Walk with WASD or arrow keys, or click to move. "
                "Press E near someone to talk. Try telling a secret, "
                "offering a bribe, or challenging someone — then watch "
                "the gossip spread and the quest board change.\"")
    return (f"{name} tilts their head, {mood}. \"Hmm. Say more — "
            f"I'm listening.\"{memory_line}")
