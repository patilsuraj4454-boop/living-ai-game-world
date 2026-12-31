"""Local Naive Bayes intent classifier for player chat.

A multinomial Naive Bayes model (pure standard library) trained on the
bundled example phrases below. It classifies what the player is *doing*
(greeting, confiding a secret, offering a bribe, issuing a challenge...)
so the NPC engine can react with memory, emotion and quest changes
instead of canned keyword replies. No external model or API is used.
"""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict

_WORD = re.compile(r"[a-z0-9']+")

# Bundled training examples: intent -> example player messages.
TRAINING: dict[str, list[str]] = {
    "greeting": [
        "hello there", "hi how are you", "good morning friend",
        "hey greetings traveller", "hello nice to meet you",
        "hi there how is your day", "good evening",
    ],
    "secret": [
        "can i tell you a secret", "keep this between us secret",
        "promise not to tell anyone this secret",
        "i have a secret nobody must know",
        "whisper this is confidential do not tell",
        "secretly the mayor hides gold under the fountain",
        "do not tell anyone what i am about to say",
    ],
    "bribe": [
        "here is gold coins for you bribe",
        "take this money and look the other way",
        "i will pay you coins to keep quiet",
        "accept this bribe gold and help me",
        "fifty coins if you let me pass pay",
        "money for you if you forget you saw me",
    ],
    "challenge": [
        "i challenge you to a duel fight me",
        "fight me coward duel at dawn",
        "i dare you challenge battle me now",
        "come on fight duel prove your strength",
        "challenge you race me to the fountain dare",
    ],
    "quest_ask": [
        "do you have any work quest for me",
        "any tasks jobs quests available",
        "i am looking for a quest mission work",
        "can i help you with anything task",
        "give me a job quest reward",
    ],
    "trade": [
        "what do you sell buy trade goods",
        "i want to buy bread price shop",
        "show me your wares sell me items",
        "how much does this cost buy",
    ],
    "question_town": [
        "what is happening in town news",
        "tell me about this village town",
        "any news rumours gossip in town",
        "who lives here tell me about people",
        "what happened here recently news",
    ],
    "compliment": [
        "you are wonderful great kind person",
        "nice work you are amazing brave",
        "you look lovely today beautiful",
        "thank you you are the best helpful",
    ],
    "insult": [
        "you are stupid idiot fool",
        "shut up you useless coward",
        "i hate you pathetic loser",
    ],
    "farewell": [
        "goodbye see you later bye",
        "farewell i must go now",
        "bye take care see you soon",
    ],
    "help": [
        "help me please i am lost",
        "how do i play controls help",
        "what should i do help guide",
    ],
}

# How memorable / emotionally charged each intent is by default.
INTENT_IMPORTANCE = {
    "greeting": 0.15, "secret": 0.95, "bribe": 0.9, "challenge": 0.85,
    "quest_ask": 0.4, "trade": 0.3, "question_town": 0.35,
    "compliment": 0.45, "insult": 0.7, "farewell": 0.1, "help": 0.3,
    "unknown": 0.25,
}


def _tokens(text: str) -> list[str]:
    return _WORD.findall(text.lower())


class NaiveBayesIntent:
    """Multinomial Naive Bayes with Laplace smoothing."""

    def __init__(self, training: dict[str, list[str]] | None = None):
        training = training or TRAINING
        self.classes = sorted(training)
        self.doc_counts: Counter = Counter()
        self.word_counts: dict[str, Counter] = defaultdict(Counter)
        self.class_word_totals: Counter = Counter()
        vocab: set[str] = set()
        for label, examples in training.items():
            for example in examples:
                self.doc_counts[label] += 1
                for token in _tokens(example):
                    self.word_counts[label][token] += 1
                    self.class_word_totals[label] += 1
                    vocab.add(token)
        self.vocab = vocab
        self.total_docs = sum(self.doc_counts.values())

    def _log_prob(self, label: str, tokens: list[str]) -> float:
        log_p = math.log(self.doc_counts[label] / self.total_docs)
        denom = self.class_word_totals[label] + len(self.vocab)
        for token in tokens:
            count = self.word_counts[label].get(token, 0)
            log_p += math.log((count + 1) / denom)
        return log_p

    def predict(self, text: str) -> dict:
        """Return {intent, confidence, scores} for a player message."""
        tokens = _tokens(text)
        if not tokens:
            return {"intent": "unknown", "confidence": 0.0, "scores": {}}
        log_probs = {label: self._log_prob(label, tokens)
                     for label in self.classes}
        best = max(log_probs, key=log_probs.get)
        # Softmax over log-probabilities for a readable confidence.
        peak = max(log_probs.values())
        exps = {k: math.exp(v - peak) for k, v in log_probs.items()}
        total = sum(exps.values()) or 1.0
        scores = {k: round(v / total, 4) for k, v in
                  sorted(exps.items(), key=lambda kv: -kv[1])}
        confidence = scores[best]
        # Very flat distributions mean we genuinely do not know.
        intent = best if confidence >= 0.18 else "unknown"
        return {"intent": intent, "confidence": confidence, "scores": scores}
