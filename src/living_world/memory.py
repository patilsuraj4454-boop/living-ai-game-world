"""NPC episodic memory: importance scoring, decay and retrieval.

Each memory carries an importance in [0, 1]. Its *effective* importance
decays exponentially with age (in world ticks), so trivial small talk is
forgotten quickly while a bribe or a secret stays salient for a long time.
Retrieval scores memories by keyword overlap with a query plus effective
importance, mirroring the recency/relevance/importance idea used by
generative-agent research, implemented with plain arithmetic.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

_WORD = re.compile(r"[a-z0-9']+")
STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "i", "you", "me", "my",
    "to", "of", "and", "it", "that", "this", "in", "on", "for", "with",
    "have", "has", "do", "did", "will", "would", "can", "could", "please",
}


def tokenize(text: str) -> list[str]:
    return [t for t in _WORD.findall(text.lower()) if t not in STOPWORDS]


@dataclass
class Memory:
    text: str
    importance: float                 # 0..1 at creation time
    tick_created: int
    source: str = "self"              # "player", an NPC id, or "self"
    tags: tuple[str, ...] = ()
    times_shared: int = 0
    decay_rate: float = 0.02          # per tick

    def effective_importance(self, now_tick: int) -> float:
        age = max(0, now_tick - self.tick_created)
        return round(self.importance * math.exp(-self.decay_rate * age), 4)

    def relevance(self, query: str) -> float:
        q, mine = set(tokenize(query)), set(tokenize(self.text))
        if not q or not mine:
            return 0.0
        return len(q & mine) / len(q)

    def score(self, query: str, now_tick: int) -> float:
        """Retrieval score: relevance dominates, importance breaks ties."""
        return round(0.65 * self.relevance(query)
                     + 0.35 * self.effective_importance(now_tick), 4)

    def to_dict(self, now_tick: int) -> dict:
        return {
            "text": self.text,
            "importance": self.importance,
            "effective_importance": self.effective_importance(now_tick),
            "tick_created": self.tick_created,
            "source": self.source,
            "tags": list(self.tags),
            "times_shared": self.times_shared,
        }


@dataclass
class MemoryStore:
    """Bounded memory list; the least salient memories are pruned first."""
    capacity: int = 40
    memories: list[Memory] = field(default_factory=list)

    def add(self, memory: Memory, now_tick: int) -> Memory:
        # De-duplicate near-identical gossip so one rumour cannot flood
        # an NPC's head: refresh importance instead of adding a copy.
        for existing in self.memories:
            if existing.text.lower() == memory.text.lower():
                existing.importance = max(existing.importance, memory.importance)
                existing.times_shared += 1
                return existing
        self.memories.append(memory)
        if len(self.memories) > self.capacity:
            self.memories.sort(
                key=lambda m: m.effective_importance(now_tick), reverse=True)
            self.memories = self.memories[: self.capacity]
        return memory

    def retrieve(self, query: str, now_tick: int, limit: int = 3) -> list[Memory]:
        ranked = sorted(self.memories,
                        key=lambda m: m.score(query, now_tick), reverse=True)
        return [m for m in ranked if m.score(query, now_tick) > 0.05][:limit]

    def most_salient(self, now_tick: int, exclude_texts: set[str] | None = None):
        exclude_texts = exclude_texts or set()
        candidates = [m for m in self.memories
                      if m.text.lower() not in exclude_texts]
        if not candidates:
            return None
        return max(candidates, key=lambda m: m.effective_importance(now_tick))

    def has_tag(self, tag: str) -> bool:
        return any(tag in m.tags for m in self.memories)

    def __len__(self) -> int:
        return len(self.memories)
