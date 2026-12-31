"""NPC state: personality, emotion, wandering and gossip behaviour."""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

from .memory import Memory, MemoryStore

EMOTIONS = ("joy", "anger", "fear", "trust", "curiosity")

# intent -> emotion deltas applied when the player does that to this NPC.
EMOTION_EFFECTS: dict[str, dict[str, float]] = {
    "greeting": {"joy": 0.08, "trust": 0.05},
    "secret": {"curiosity": 0.25, "trust": 0.15, "fear": 0.05},
    "bribe": {"anger": 0.1, "curiosity": 0.1, "trust": -0.08},
    "challenge": {"anger": 0.3, "fear": 0.15, "joy": -0.1},
    "quest_ask": {"joy": 0.05, "curiosity": 0.08},
    "trade": {"joy": 0.06},
    "question_town": {"curiosity": 0.1, "joy": 0.04},
    "compliment": {"joy": 0.25, "trust": 0.12, "anger": -0.1},
    "insult": {"anger": 0.35, "joy": -0.2, "trust": -0.2},
    "farewell": {"joy": 0.02},
    "help": {"trust": 0.06, "joy": 0.04},
    "unknown": {"curiosity": 0.05},
}


@dataclass
class NPC:
    id: str
    name: str
    role: str
    x: float
    y: float
    color: str = "#888888"
    gossipiness: float = 0.5     # probability of passing a rumour on
    honesty: float = 0.7         # resists bribes, reports them instead
    bravery: float = 0.5         # accepts challenges when high
    home: str = ""
    catchphrase: str = ""
    emotion: dict[str, float] = field(
        default_factory=lambda: {e: 0.3 for e in EMOTIONS})
    memory: MemoryStore = field(default_factory=MemoryStore)
    target: tuple[float, float] | None = None
    relationships: dict[str, float] = field(default_factory=dict)

    def __post_init__(self):
        self.emotion.setdefault("trust", 0.3)
        self.relationships.setdefault("player", 0.0)

    # -- emotion -------------------------------------------------------
    def feel(self, intent: str) -> None:
        for name, delta in EMOTION_EFFECTS.get(intent, {}).items():
            self.emotion[name] = round(
                min(1.0, max(0.0, self.emotion.get(name, 0.3) + delta)), 3)
        if intent in ("compliment", "greeting", "secret"):
            self.relationships["player"] = round(
                self.relationships.get("player", 0.0) + 0.1, 3)
        if intent in ("insult", "challenge"):
            self.relationships["player"] = round(
                self.relationships.get("player", 0.0) - 0.15, 3)

    def mood(self) -> str:
        dominant = max(self.emotion, key=self.emotion.get)
        return {"joy": "cheerful", "anger": "irritated", "fear": "nervous",
                "trust": "warm", "curiosity": "intrigued"}[dominant]

    def decay_emotions(self, rate: float = 0.01) -> None:
        """Emotions drift back toward a neutral 0.3 baseline."""
        for name in self.emotion:
            value = self.emotion[name]
            self.emotion[name] = round(value + (0.3 - value) * rate, 4)

    # -- movement ------------------------------------------------------
    def wander(self, rng: random.Random, width: int, height: int,
               speed: float = 14.0) -> None:
        """One tick of wandering toward a waypoint, then pick a new one."""
        if self.target is None or self._distance_to(*self.target) < speed:
            self.target = (rng.uniform(50, width - 50),
                           rng.uniform(50, height - 50))
        tx, ty = self.target
        dist = self._distance_to(tx, ty) or 1.0
        self.x = round(min(width - 20, max(20,
                       self.x + (tx - self.x) / dist * speed)), 1)
        self.y = round(min(height - 20, max(20,
                       self.y + (ty - self.y) / dist * speed)), 1)

    def _distance_to(self, x: float, y: float) -> float:
        return math.hypot(self.x - x, self.y - y)

    def distance_to(self, other: "NPC") -> float:
        return self._distance_to(other.x, other.y)

    # -- gossip --------------------------------------------------------
    def gossip_with(self, other: "NPC", now_tick: int,
                    rng: random.Random) -> dict | None:
        """Share the most salient memory the other NPC has not heard.

        Returns an event dict when gossip actually spreads, else None.
        Gossipiness gates sharing; importance slightly decays in retelling.
        """
        if rng.random() > self.gossipiness:
            return None
        known = {m.text.lower() for m in other.memory.memories}
        memory = self.memory.most_salient(now_tick, exclude_texts=known)
        if memory is None or memory.effective_importance(now_tick) < 0.2:
            return None
        retold = Memory(
            text=memory.text,
            importance=round(memory.importance * 0.92, 3),
            tick_created=now_tick, source=self.id, tags=memory.tags)
        other.memory.add(retold, now_tick)
        memory.times_shared += 1
        other.emotion["curiosity"] = round(
            min(1.0, other.emotion.get("curiosity", 0.3) + 0.08), 3)
        return {"tick": now_tick, "type": "gossip",
                "from": self.name, "to": other.name,
                "text": memory.text, "tags": list(memory.tags)}

    def remember(self, text: str, importance: float, tick: int,
                 source: str = "player", tags: tuple[str, ...] = ()) -> Memory:
        return self.memory.add(Memory(text=text, importance=importance,
                                      tick_created=tick, source=source,
                                      tags=tags), tick)

    def to_dict(self, now_tick: int) -> dict:
        return {
            "id": self.id, "name": self.name, "role": self.role,
            "x": self.x, "y": self.y, "color": self.color,
            "home": self.home, "catchphrase": self.catchphrase,
            "mood": self.mood(), "emotion": dict(self.emotion),
            "gossipiness": self.gossipiness, "honesty": self.honesty,
            "bravery": self.bravery,
            "relationship_player": self.relationships.get("player", 0.0),
            "memories": [m.to_dict(now_tick) for m in
                         sorted(self.memory.memories,
                                key=lambda m: -m.effective_importance(now_tick))[:8]],
        }
