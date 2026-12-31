"""Engine tests: intent NB, memory decay, gossip, quests, emotion."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from living_world import Memory, MemoryStore, NaiveBayesIntent, World


def fresh_world():
    return World(provider=False)  # force local fallback, no network


# -- intent classifier ---------------------------------------------------
def test_intent_classifier_core_intents():
    clf = NaiveBayesIntent()
    cases = {
        "hello there friend": "greeting",
        "can i tell you a secret, do not tell anyone": "secret",
        "take this gold coins bribe and look the other way": "bribe",
        "i challenge you to a duel, fight me": "challenge",
        "do you have any quest work for me": "quest_ask",
        "goodbye see you later": "farewell",
    }
    for text, expected in cases.items():
        result = clf.predict(text)
        assert result["intent"] == expected, (text, result)
        assert 0 < result["confidence"] <= 1


def test_intent_classifier_empty_is_unknown():
    assert NaiveBayesIntent().predict("   ")["intent"] == "unknown"


# -- memory ---------------------------------------------------------------
def test_memory_importance_decays_with_age():
    memory = Memory("a secret", importance=0.95, tick_created=0)
    assert memory.effective_importance(0) == 0.95
    assert memory.effective_importance(50) < memory.effective_importance(10)
    assert memory.effective_importance(500) < 0.05


def test_memory_retrieval_prefers_relevant_and_important():
    store = MemoryStore()
    store.add(Memory("the mayor hides gold under the fountain", 0.9, 0), 0)
    store.add(Memory("bread prices rose again", 0.3, 0), 0)
    hits = store.retrieve("where is the gold fountain", now_tick=0)
    assert hits and "gold" in hits[0].text


def test_memory_store_deduplicates_gossip():
    store = MemoryStore()
    store.add(Memory("same rumour", 0.8, 0), 0)
    store.add(Memory("same rumour", 0.7, 1), 1)
    assert len(store) == 1


# -- world / chat ----------------------------------------------------------
def test_world_starts_with_five_npcs_and_standing_quests():
    state = fresh_world().state()
    assert len(state["npcs"]) == 5
    assert {n["role"] for n in state["npcs"]} >= {"baker", "town guard"}
    assert len(state["quests"]) == 2
    assert state["llm_configured"] is False


def test_chat_stores_memory_and_changes_emotion():
    world = fresh_world()
    before = world.npcs["mira"].emotion["curiosity"]
    result = world.chat("mira", "Can I tell you a secret? Do not tell anyone.")
    assert result["intent"] == "secret"
    assert result["reply_source"] == "local"
    assert result["memory_stored"]["importance"] >= 0.9
    assert world.npcs["mira"].memory.has_tag("secret")
    assert world.npcs["mira"].emotion["curiosity"] > before
    assert result["reply"]


def test_honest_guard_rejects_bribe_merchant_accepts():
    world = fresh_world()
    guard = world.chat("bram", "Take this gold coins bribe, look the other way")
    merchant = world.chat("sable", "Take this gold coins bribe, look the other way")
    assert "Keep your coins" in guard["reply"]
    assert "pockets the coins" in merchant["reply"]


def test_challenge_creates_duel_quest_immediately():
    world = fresh_world()
    result = world.chat("orin", "I challenge you to a duel, fight me!")
    ids = {q["id"] for q in result["quests"]}
    assert "fountain-duel" in ids
    assert result["new_quests"]


def test_secret_quest_appears_after_gossip_spreads():
    world = fresh_world()
    world.chat("mira", "Secret: the mayor hides gold under the fountain, "
                       "do not tell anyone, keep this secret")
    assert "whisper-network" not in {q["id"] for q in world.quests.list()}
    # Mira is the town gossip; ticking lets her meet people and spread it.
    for _ in range(60):
        world.tick(1)
        if "whisper-network" in {q["id"] for q in world.quests.list()}:
            break
    assert "whisper-network" in {q["id"] for q in world.quests.list()}
    knowers = [n.name for n in world.npcs.values()
               if n.memory.has_tag("secret")]
    assert len(knowers) >= 2
    assert any(e["type"] == "gossip" for e in world.events)


def test_tick_moves_npcs_within_town_bounds():
    world = fresh_world()
    world.tick(10)
    for npc in world.npcs.values():
        assert 0 <= npc.x <= world.width
        assert 0 <= npc.y <= world.height
    assert world.tick_count == 10


def test_reset_clears_memories_and_quests():
    world = fresh_world()
    world.chat("orin", "I challenge you to a duel, fight me!")
    world.tick(5)
    state = world.reset()
    assert state["tick"] == 0
    assert len(state["quests"]) == 2
    assert all(len(n["memories"]) == 1 for n in state["npcs"])


def test_chat_validation():
    world = fresh_world()
    for npc_id, message in [("nobody", "hi"), ("mira", "  ")]:
        try:
            world.chat(npc_id, message)
            raise AssertionError("expected an error")
        except (KeyError, ValueError):
            pass
