"""Provider tests: mocked HTTP parsing + no-key local fallback.

No test touches the network: the HTTP layer is injected as a fake
opener, and the no-key path asserts the local engine still answers.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from living_world import OpenAIProvider, ProviderError, World
from living_world.providers import (build_dialogue_messages,
                                    parse_chat_response, parse_quest_json)


def fake_opener_factory(reply_text, captured):
    def opener(url, body, headers):
        captured["url"] = url
        captured["payload"] = json.loads(body.decode("utf-8"))
        captured["headers"] = headers
        return {"choices": [{"message": {"content": reply_text}}]}
    return opener


def test_parse_chat_response_and_bad_shape():
    payload = {"choices": [{"message": {"content": "  Well met!  "}}]}
    assert parse_chat_response(payload) == "Well met!"
    for bad in [{}, {"choices": []}, {"choices": [{"message": {}}]}]:
        try:
            parse_chat_response(bad)
            raise AssertionError("expected ProviderError")
        except ProviderError:
            pass


def test_parse_quest_json_fenced_and_bounded():
    quest = parse_quest_json(
        '```json\n{"title": "Gold Under Stone", '
        '"description": "Dig at the fountain.", "reward": "50 gold"}\n```')
    assert quest == {"title": "Gold Under Stone",
                     "description": "Dig at the fountain.",
                     "reward": "50 gold"}
    try:
        parse_quest_json("not json at all")
        raise AssertionError("expected ProviderError")
    except ProviderError:
        pass


def test_mocked_llm_dialogue_uses_memory_context():
    captured = {}
    provider = OpenAIProvider(
        api_key="test-key", model="test-model",
        opener=fake_opener_factory("Aye, I remember the fountain gold.",
                                   captured))
    world = World(provider=provider)
    result = world.chat("mira", "Any news or gossip in town?")
    assert result["reply_source"] == "openai"
    assert "fountain gold" in result["reply"]
    assert captured["url"].endswith("/chat/completions")
    assert captured["payload"]["model"] == "test-model"
    system = captured["payload"]["messages"][0]["content"]
    assert "Mira" in system and "baker" in system
    assert "memories" in system.lower()  # memory context in the prompt
    assert captured["headers"]["Authorization"] == "Bearer test-key"


def test_mocked_llm_quest_generation_on_challenge():
    # Quest enrichment runs when the quest emerges, before the reply.
    replies = iter([
        '{"title": "Dusk at the Fountain", "description": '
        '"Face Orin before the town.", "reward": "Respect"}',  # quest
        "Ha! Fountain at dusk, then.",  # dialogue reply
    ])
    captured = {}

    def opener(url, body, headers):
        captured.setdefault("calls", 0)
        captured["calls"] += 1
        return {"choices": [{"message": {"content": next(replies)}}]}

    provider = OpenAIProvider(api_key="test-key", opener=opener)
    world = World(provider=provider)
    result = world.chat("orin", "I challenge you to a duel, fight me!")
    quest = {q["id"]: q for q in result["quests"]}["fountain-duel"]
    assert quest["title"] == "Dusk at the Fountain"
    assert quest["reward"] == "Respect"
    assert captured["calls"] == 2


def test_no_key_fallback_is_local_and_status_hides_key():
    provider = OpenAIProvider(api_key="")
    assert provider.configured is False
    assert provider.generate_dialogue(None, "hi", "greeting", [], []) is None
    status = provider.status()
    assert status["llm_configured"] is False
    assert "test-key" not in json.dumps(status)
    world = World(provider=provider)
    result = world.chat("wren", "Hello there, how are you?")
    assert result["reply_source"] == "local"
    assert result["llm_configured"] is False
    assert result["reply"]


def test_provider_failure_falls_back_to_templates():
    def broken_opener(url, body, headers):
        raise ProviderError("provider HTTP 500")

    provider = OpenAIProvider(api_key="test-key", opener=broken_opener)
    world = World(provider=provider)
    result = world.chat("mira", "Hello there, how are you?")
    assert result["reply_source"] == "local"
    assert result["reply"]


def test_dialogue_prompt_contains_emotion_and_quests():
    world = World(provider=False)
    npc = world.npcs["bram"]
    messages = build_dialogue_messages(
        npc, "hello", "greeting", ["Someone climbed the north wall."],
        world.quests.list())
    system = messages[0]["content"]
    assert "town guard" in system
    assert "north wall" in system
    assert "Bread for the Festival" in system
