"""The living world: town state, ticking, gossip and player chat."""
from __future__ import annotations

import json
import random
from pathlib import Path

from .dialogue import generate_reply
from .intent import INTENT_IMPORTANCE, NaiveBayesIntent
from .npc import NPC
from .providers import OpenAIProvider, ProviderError
from .quests import QuestEngine

DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "town.json"
GOSSIP_RADIUS = 130.0     # NPCs this close (px) may exchange gossip
MAX_EVENTS = 120


class World:
    """In-memory world state. One instance per server; resettable."""

    def __init__(self, data_path: Path | None = None, seed: int = 7,
                 provider=None):
        """provider: None = build from env (OPENAI_API_KEY); False =
        force local fallback; or an injected provider (tests/mocks)."""
        self.data_path = data_path or DATA_PATH
        self.seed = seed
        self.classifier = NaiveBayesIntent()
        if provider is False:
            self.provider = OpenAIProvider(api_key="")
        elif provider is None:
            self.provider = OpenAIProvider.from_env()
        else:
            self.provider = provider
        self.reset()

    def provider_status(self) -> dict:
        return self.provider.status()

    def reset(self) -> dict:
        raw = json.loads(Path(self.data_path).read_text(encoding="utf-8"))
        self.town = raw["town"]
        self.width, self.height = raw["width"], raw["height"]
        self.buildings = raw["buildings"]
        self.tick_count = 0
        self.rng = random.Random(self.seed)
        self.events: list[dict] = [{
            "tick": 0, "type": "world",
            "text": f"Welcome to {self.town}. Talk to people — what you "
                    f"say will travel."}]
        self.quests = QuestEngine()
        self.npcs: dict[str, NPC] = {}
        for spec in raw["npcs"]:
            npc = NPC(id=spec["id"], name=spec["name"], role=spec["role"],
                      x=float(spec["x"]), y=float(spec["y"]),
                      color=spec["color"], gossipiness=spec["gossipiness"],
                      honesty=spec["honesty"], bravery=spec["bravery"],
                      home=spec["home"], catchphrase=spec["catchphrase"])
            npc.remember(spec["seed_memory"], importance=0.55, tick=0,
                         source="self", tags=("town",))
            self.npcs[npc.id] = npc
        return self.state()

    # -- simulation ----------------------------------------------------
    def tick(self, steps: int = 1) -> dict:
        """Advance the world: NPCs wander, meet, gossip; quests emerge."""
        steps = max(1, min(int(steps), 50))
        for _ in range(steps):
            self.tick_count += 1
            for npc in self.npcs.values():
                npc.wander(self.rng, self.width, self.height)
                npc.decay_emotions()
            self._gossip_round()
            self._log(self.quests.evaluate(
                list(self.npcs.values()), self.tick_count))
        return self.state()

    def _gossip_round(self) -> None:
        npcs = list(self.npcs.values())
        for i, a in enumerate(npcs):
            for b in npcs[i + 1:]:
                if a.distance_to(b) <= GOSSIP_RADIUS:
                    # The more talkative one speaks first.
                    speaker, listener = (a, b) if \
                        a.gossipiness >= b.gossipiness else (b, a)
                    event = speaker.gossip_with(
                        listener, self.tick_count, self.rng)
                    if event:
                        event["text"] = (f"{event['from']} told "
                                         f"{event['to']}: \"{event['text']}\"")
                        self._log([event])

    def _log(self, events: list[dict]) -> None:
        self.events.extend(events)
        self.events = self.events[-MAX_EVENTS:]

    # -- player interaction --------------------------------------------
    def chat(self, npc_id: str, message: str) -> dict:
        if npc_id not in self.npcs:
            raise KeyError(f"unknown npc: {npc_id}")
        message = (message or "").strip()
        if not message:
            raise ValueError("message must not be empty")
        npc = self.npcs[npc_id]
        prediction = self.classifier.predict(message)
        intent = prediction["intent"]
        importance = INTENT_IMPORTANCE.get(intent, 0.25)
        # Memorable player actions become tagged, gossipable memories.
        tag = intent if intent in ("secret", "bribe", "challenge") else "chat"
        if intent == "secret":
            text = f"The traveller confided a secret: \"{message}\""
        elif intent == "bribe":
            text = f"The traveller offered {npc.name} a bribe: \"{message}\""
        elif intent == "challenge":
            text = f"The traveller challenged {npc.name}: \"{message}\""
        else:
            text = f"The traveller said to {npc.name}: \"{message}\""
        npc.remember(text, importance=importance, tick=self.tick_count,
                     source="player", tags=(tag,))
        npc.feel(intent)
        # A public challenge is heard immediately; secrets/bribes must
        # gossip to a second person before a quest appears.
        new_events = self.quests.evaluate(
            list(self.npcs.values()), self.tick_count)
        self._enrich_new_quests(new_events, rumour=text)
        self._log(new_events)
        self._log([{"tick": self.tick_count, "type": "chat",
                    "text": f"You ({intent}) → {npc.name}: \"{message}\""}])
        reply, reply_source = self._reply(npc, intent, message)
        return {
            "npc": npc.id, "name": npc.name, "reply": reply,
            "intent": intent, "confidence": prediction["confidence"],
            "intent_scores": prediction["scores"],
            "mood": npc.mood(), "emotion": dict(npc.emotion),
            "relationship_player": npc.relationships.get("player", 0.0),
            "memory_stored": {"text": text, "importance": importance,
                              "tag": tag},
            "new_quests": [e for e in new_events if e["type"] == "quest"],
            "quests": self.quests.list(),
            "tick": self.tick_count,
            "reply_source": reply_source,
            "llm_configured": self.provider.configured,
        }

    def _reply(self, npc, intent: str, message: str) -> tuple[str, str]:
        """LLM dialogue when a key is configured, else local templates.

        Any provider failure falls back to templates so chat never breaks.
        """
        if self.provider.configured:
            memories = [m.text for m in npc.memory.retrieve(
                message, self.tick_count, limit=4)]
            if not memories:
                salient = npc.memory.most_salient(self.tick_count)
                memories = [salient.text] if salient else []
            try:
                llm_reply = self.provider.generate_dialogue(
                    npc, message, intent, memories, self.quests.list())
                if llm_reply:
                    return llm_reply, "openai"
            except ProviderError:
                pass  # fall through to local templates
        return generate_reply(npc, intent, message, self.tick_count,
                              self.quests.list()), "local"

    def _enrich_new_quests(self, events: list[dict], rumour: str) -> None:
        """Let the LLM rewrite freshly emerged rumour quests, if present."""
        if not self.provider.configured:
            return
        for event in events:
            if event.get("type") != "quest":
                continue
            quest = self.quests.quests.get(event.get("quest_id", ""))
            if quest is None:
                continue
            try:
                generated = self.provider.generate_quest(
                    quest.trigger, rumour, quest.giver)
            except ProviderError:
                continue
            if generated:
                quest.title = generated["title"]
                quest.description = generated["description"]
                quest.reward = generated["reward"]
                event["text"] = f"New quest: {quest.title} ({quest.trigger})"

    def state(self) -> dict:
        return {
            "town": self.town, "width": self.width, "height": self.height,
            "buildings": self.buildings, "tick": self.tick_count,
            "npcs": [npc.to_dict(self.tick_count)
                     for npc in self.npcs.values()],
            "quests": self.quests.list(),
            "events": list(reversed(self.events[-40:])),
            "llm_configured": self.provider.configured,
        }
