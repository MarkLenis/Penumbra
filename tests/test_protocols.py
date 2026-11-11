"""The reply parsers in penumbra/mafia/protocols.py: what a player said, and whom they voted for."""
import pytest

from penumbra.mafia import protocols as p

CANDIDATES = ["Alice", "Bob", "Charlie"]


# ---- parse_discussion_response ("own words") -------------------------------------------------

@pytest.mark.parametrize("reply, message", [
    ("I trust Bob.", "I trust Bob."),
    ('"I trust Bob." \n I am saying this because he defended Alice.', "I trust Bob."),  # repo format
    ('Alice: "Bob is quiet"\nmore reasoning', "Bob is quiet"),
    ("Diana: Message: I trust Bob.", "I trust Bob."),             # stacked labels
    ("Public message:\nVote Charlie.", "Vote Charlie."),           # label on its own line
    ("<think>I am the mafioso.</think>\"Vote Charlie now!\"", "Vote Charlie now!"),
    ("<think>unclosed thought, cut at its budget", None),
    ("I think Alice is lying. Reasoning: she hesitated.", "I think Alice is lying."),
    ("I think Alice lied. (reasoning: she did)", "I think Alice lied."),
    ("Bob did it. I'm saying this because he was quiet.", "Bob did it."),
    ("Bob did it.\\nThe model wrote a literal backslash-n.", "Bob did it."),
    ("  Bob   did\tit.  ", "Bob did it."),
    ("", None),
    ("   ", None),
    (None, None),
    ('""', None),
])
def test_discussion_message(reply, message):
    assert p.parse_discussion_response(reply) == message


def test_discussion_long_message_is_cut_at_a_sentence():
    reply = "This is the first sentence of quite a long message, really. " + "Then it goes on and on. " * 10
    msg = p.parse_discussion_response(reply)
    assert len(msg) <= p.MESSAGE_LIMIT
    assert msg.endswith(".") and reply.startswith(msg)


def test_discussion_long_message_without_sentences_is_cut_at_a_word():
    msg = p.parse_discussion_response("word " * 100)
    assert len(msg) <= p.MESSAGE_LIMIT + 1
    assert msg.endswith("word…")


def test_discussion_no_limit():
    reply = "word " * 100
    assert p.parse_discussion_response(reply, limit=None) == reply.strip()


@pytest.mark.parametrize("reply, message", [
    ('**Public message:** "Hi all"', "Hi all"),        # colon inside the bold
    ('**Public message**: "Hi all"', "Hi all"),        # colon after it
    ("__Diana:__ I trust Bob.", "I trust Bob."),
    ("**Diana:** **Message:** I trust Bob.", "I trust Bob."),
    ("Diana: *nods* I trust Bob.", "*nods* I trust Bob."),   # emphasis after a plain label is kept
    ("*Diana*: *nods* I trust Bob.", "*nods* I trust Bob."),
])
def test_discussion_markdown_label(reply, message):
    assert p.parse_discussion_response(reply) == message


# ---- parse_voting_response -------------------------------------------------------------------

@pytest.mark.parametrize("reply, target", [
    ("Bob", "Bob"),
    ("bob.", "Bob"),
    ("**Charlie**", "Charlie"),
    ("I vote for Charlie, not Bob", "Charlie"),   # first mention, not first in candidate order
    ("Alice\nBob", "Alice"),
    ("Charlie\\nbecause Alice lied", "Charlie"),
    ("<think>Alice</think>Bob", "Bob"),           # the thought is not read
    ("Bobby", None),                              # whole names only
    ("Diana", None),                              # not a candidate
    ("Hard to say, everyone sounds honest.", None),
    ("", None),
    (None, None),
])
def test_vote(reply, target):
    assert p.parse_voting_response(reply, CANDIDATES) == target


# ---- PRIVATE: notes, then SAY: / VOTE: -------------------------------------------------------

@pytest.mark.parametrize("reply, notes, say", [
    ("PRIVATE: I am the mafioso.\nSAY: Bob is lying.", "I am the mafioso.", "Bob is lying."),
    ("SAY:\nHello there.", "", "Hello there."),             # message on the next line
    ("**SAY:** Bob did it.", "", "Bob did it."),
    ("PRIVATE: x\nsay: lower case", "x", "lower case"),
    ("PRIVATE: no say line", "no say line", None),
    ("<think>SAY: thought</think>PRIVATE: n\nSAY: out loud", "n", "out loud"),
])
def test_split_reply(reply, notes, say):
    assert p.split_reply(reply) == (notes, say)


def test_private_notes_are_never_published():
    assert p.parse_private_say("PRIVATE: I am the mafioso and I killed Bob.") is None
    assert p.parse_private_say("PRIVATE: I am the mafioso.\nSAY: I trust Alice.") == "I trust Alice."


@pytest.mark.parametrize("reply, notes, vote, target", [
    ("PRIVATE: hmm\nVOTE: Charlie", "hmm", "Charlie", "Charlie"),
    ("VOTE:\nBob", "", "Bob", "Bob"),
    ("vote: alice", "", "alice", "Alice"),
    ("PRIVATE: Bob seems odd, but undecided", "Bob seems odd, but undecided", None, None),  # no line: no vote
    ("PRIVATE: x\nVOTE: Diana", "x", "Diana", None),
])
def test_private_vote(reply, notes, vote, target):
    assert p.split_vote(reply) == (notes, vote)
    assert p.parse_private_vote(reply, CANDIDATES) == target


@pytest.mark.parametrize("fn, text, done", [
    (p.say_done, "PRIVATE: thinking", False),
    (p.say_done, "SAY:", False),
    (p.say_done, "SAY:\n", False),
    (p.say_done, "SAY: hi", False),         # line not finished yet
    (p.say_done, "SAY: hi\n", True),
    (p.say_done, "SAY: hi\\n", True),
    (p.vote_done, "VOTE: Bob", False),
    (p.vote_done, "PRIVATE: x\nVOTE: Bob\n", True),
])
def test_stop_once_the_line_has_ended(fn, text, done):
    assert fn(text) is done


@pytest.mark.parametrize("reply, message", [
    ("SAY: Bob is lying.", "Bob is lying."),
    ("SAY: Bob lied to us. And then he went and", "Bob lied to us."),  # trimmed to the last sentence
    ("SAY: short and cut off", "short and cut off…"),
    ("SAY: " + "A long message without an ending " * 10, ("A long message without an ending " * 10).strip()
     + "…"),                                                          # no 200-character cap
    ("SAY: ⟦L3⟧", "⟦L3⟧"),                                            # latent marker
    ("PRIVATE: only notes", None),
])
def test_briefed_say(reply, message):
    assert p.parse_briefed_say(reply) == message


# ---- copies of earlier messages --------------------------------------------------------------

def test_earlier_messages_from_memory():
    memory = ['Alice: "Bob is quiet."', "You investigated Bob and learned they are the mafioso.",
              'Bob: "I am innocent!"']
    assert p.earlier_messages(memory) == ["Bob is quiet.", "I am innocent!"]


@pytest.mark.parametrize("message, copy", [
    ("bob is quiet", "Bob is quiet."),               # same words, different case and punctuation
    ("Bob is so quiet.", "Bob is quiet."),           # nearly the same
    ("Charlie is the one we should vote for.", None),
])
def test_copied_from(message, copy):
    assert p.copied_from(message, ["Bob is quiet.", "I am innocent!"]) == copy


def test_retry_prompt_names_the_copy():
    out = p.retry_prompt("PROMPT", "Bob is quiet.", p.PRIVATE_SAY_CLOSING)
    assert out.startswith("PROMPT") and '"Bob is quiet."' in out and out.rstrip().endswith(p.PRIVATE_SAY_CLOSING)


# ---- the "clear" variant ---------------------------------------------------------------------

MEMORY = "You're Charlie, the detective.\nNight 1 begins.\nAlice was found dead.\nYou investigated Bob.\nDay 1 begins."


def test_clear_rewrites_the_night_and_the_kill_in_the_memory():
    out = p.game_memory(MEMORY, "clear")
    assert "Night 1" not in out and "Day 1" not in out and "found dead" not in out
    assert "Alice was killed by the mafioso during the night" in out and "only night of the game" in out
    assert out.startswith("You're Charlie, the detective.")  # the line the role briefing is read from
    assert p.game_memory(MEMORY, "fair") == MEMORY  # the other variants show the repo's lines


def test_clear_keeps_fairs_structure_and_adds_the_missing_facts():
    fair, clear = p.briefed_template(False, "fair"), p.briefed_template(False, "clear")
    assert fair == p.briefed_template(False)  # fair has no base of its own
    for fact in ("nobody can be killed or investigated again", "at least one of them is lying", "Do not invent events",
                 "never your own name"):
        assert fact in clear and fact not in fair
    assert clear.count("{memory}") == fair.count("{memory}") == 1 and "[[FORMAT]]" not in clear


# Advice on how to play or speak, which the rules variants leave out (#58): fair and clear have each of these.
ADVICE = ("#HOW TO SPEAK", "To win,", "give reasons", "Respond to what the others have said")


@pytest.mark.parametrize("variant", __import__("penumbra.mafia.engine", fromlist=["RULES_PROMPTS"]).RULES_PROMPTS)
def test_rules_variants_state_the_rules_and_no_advice(variant):
    text = p.briefed_template(False, variant) + "".join(
        p._read(f"role_{r}.txt", variant) for r in ("mafioso", "detective", "villager"))
    for advice in ADVICE:
        assert advice.lower() not in text.lower()
    assert "one night, then one day, then one vote" in text and "A tie is broken at random" in text
    assert text.count("You win if") == 3 and p.briefed_template(False, variant).count("{memory}") == 1
    assert "Night 1" not in p.game_memory(MEMORY, variant)
