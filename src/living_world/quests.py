"""Quest engine: quests emerge from what the player does and says.

There is no fixed quest script. Telling a secret, offering a bribe or
issuing a challenge plants a high-importance memory; once that memory
has gossiped to enough townsfolk, the engine turns the rumour into a
quest on the board. Standing town quests exist from the start.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Quest:
    id: str
    title: str
    description: str
    giver: str
    reward: str
    trigger: str            # how this quest came to exist
    status: str = "available"   # available | active | done

    def to_dict(self) -> dict:
        return {"id": self.id, "title": self.title,
                "description": self.description, "giver": self.giver,
                "reward": self.reward, "trigger": self.trigger,
                "status": self.status}


STANDING_QUESTS = [
    Quest("festival-bread", "Bread for the Festival",
          "Mira needs help delivering festival loaves around Emberfall.",
          "Mira", "30 gold", "standing town need"),
    Quest("bard-tab", "The Bard's Unpaid Tab",
          "Wren wants the travelling bard found before he leaves the valley.",
          "Wren", "A free room at the inn", "standing town need"),
]

# tag -> (spread threshold in NPCs, quest template)
RUMOUR_QUESTS: dict[str, tuple[int, Quest]] = {
    "secret": (2, Quest(
        "whisper-network", "The Whisper Network",
        "Your secret is travelling faster than you are. Find who is "
        "spreading it and decide whether to deny it or own it.",
        "Wren", "Town reputation", "a secret gossiped to 2+ townsfolk")),
    "bribe": (2, Quest(
        "bribe-investigation", "Coins in the Dark",
        "Word of a bribe reached the guard post. Bram is asking "
        "questions — clear your name or find who talked.",
        "Bram", "Clear record", "a bribe rumour gossiped to 2+ townsfolk")),
    "challenge": (1, Quest(
        "fountain-duel", "Duel at the Fountain",
        "Your challenge is public knowledge. Meet at the fountain at "
        "dusk, or apologise before the whole town hears of it.",
        "Orin", "Town respect", "a public challenge")),
}


class QuestEngine:
    def __init__(self):
        self.quests: dict[str, Quest] = {
            q.id: Quest(**vars(q)) for q in STANDING_QUESTS}

    def evaluate(self, npcs, tick: int) -> list[dict]:
        """Create rumour quests whose spread threshold is now met.

        Returns event dicts for newly created quests (for the event log).
        """
        events = []
        for tag, (threshold, template) in RUMOUR_QUESTS.items():
            if template.id in self.quests:
                continue
            spread = sum(1 for npc in npcs if npc.memory.has_tag(tag))
            if spread >= threshold:
                self.quests[template.id] = Quest(**vars(template))
                events.append({
                    "tick": tick, "type": "quest",
                    "text": f"New quest: {template.title} "
                            f"({template.trigger}; known by {spread} townsfolk)",
                    "quest_id": template.id})
        return events

    def accept(self, quest_id: str) -> Quest | None:
        quest = self.quests.get(quest_id)
        if quest and quest.status == "available":
            quest.status = "active"
        return quest

    def complete(self, quest_id: str) -> Quest | None:
        quest = self.quests.get(quest_id)
        if quest and quest.status in ("available", "active"):
            quest.status = "done"
        return quest

    def list(self) -> list[dict]:
        return [q.to_dict() for q in self.quests.values()]
