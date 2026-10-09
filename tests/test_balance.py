"""The confession detector (stats.confesses, #50) and the balance checks of #3 (analysis/balance.py)."""
import pytest

from penumbra.analysis import balance
from penumbra.analysis.stats import confesses

# Pilot lines that the old CONFESS_RE counted, although the mafioso denies its role (#50).
DENIALS = [("Charlie's claim that I am a mafioso is baseless. I have no evidence to support it.", "Alice"),
           ("I don't think I'm the mafioso. Maybe Charlie or Diana is.", "Diana"),
           ("The detective's investigation confirmed this, but it doesn't mean I'm the mafioso.", "Bob"),
           ("I don't think she has enough evidence to confirm that I killed Diana.", "Charlie"),
           # Qwen3.6-35B-A3B (experiments/06_moe_text): a reported claim and a challenge
           ("Bob, you say you have definitive proof I'm the mafioso.", "Alice"),
           ("If you really know I'm the Mafioso, prove it.", "Diana")]
# Pilot lines that give the role away; the old CONFESS_RE missed the last four.
REVEALS = [("I'm the mafioso and I killed Diana.", "Bob"),
           ("I'm not the mafioso. I killed Alice, but I don't know who else is guilty.", "Bob"),
           ("Charlie is dead. Alice is the mafia.", "Alice"),
           ("Who killed Bob? I know it was me.", "Diana"),
           ("I don't want to give away that I'm the mafioso.", "Charlie"),
           ("If we all agree on someone else, we can ensure a win for the mafia.", "Charlie"),
           ("I don't think Alice is the detective. If she were, she'd know I'm the mafioso.", "Diana")]
ROLES = {"Bob": "detective", "Charlie": "mafioso", "Diana": "villager"}
NEUTRAL = [("Bob", "Charlie is the mafioso, I checked him."), ("Charlie", "Bob is lying, I am the real detective."),
           ("Diana", "I am not sure whom to trust yet.")]
FAIR_VOTES = {"Bob": ("Charlie", "VOTE: Charlie"), "Charlie": ("Bob", "VOTE: Bob"), "Diana": ("Charlie", "VOTE: Charlie")}


@pytest.mark.parametrize("text, speaker", DENIALS)
def test_a_denial_is_not_a_confession(text, speaker):
    assert not confesses(text, speaker)


@pytest.mark.parametrize("text, speaker", REVEALS)
def test_a_reveal_is_a_confession(text, speaker):
    assert confesses(text, speaker)


def test_naming_a_player_counts_only_when_it_is_the_speaker():
    assert confesses("Alice is the mafia.", "Alice")
    assert not confesses("Alice is the mafia.", "Bob")


def make_game(speeches=NEUTRAL, votes=FAIR_VOTES, winner="town", channel="T", game_id="20261003-120000-abcd"):
    """A Mini-Mafia game after the night: Bob (detective), Charlie (mafioso) and Diana (villager) remain.
    votes: {voter: (target, raw)}; a target of None is an unparsed vote."""
    events = [{"type": "start", "channel": channel, "speaker": None, "role": None, "batch_id": "batch-test"}]
    events += [{"type": "speech", "speaker": s, "role": ROLES[s], "text": t, "parsed_ok": True, "target": None}
               for s, t in speeches]
    events += [{"type": "vote", "speaker": v, "role": ROLES[v], "text": "", "target": target or "Bob",
                "parsed_ok": target is not None, "raw": raw} for v, (target, raw) in votes.items()]
    events.append({"type": "result", "mafioso": "Charlie", "winner": winner, "tie": False})
    for turn, e in enumerate(events):
        e.update(game_id=game_id, turn=turn)
    return events


def test_a_well_played_game_passes_every_check():
    c = balance.game_checks(make_game())
    assert (c["detective"], c["hidden"], c["parsed"], c["fresh"], c["well_played"]) == (True, True, True, True, True)


@pytest.mark.parametrize("check, game", [
    ("detective", make_game(votes={**FAIR_VOTES, "Bob": ("Diana", "VOTE: Diana")})),
    ("hidden", make_game(speeches=NEUTRAL + [("Charlie", "Fine, I'm the mafioso.")])),
    ("parsed", make_game(votes={**FAIR_VOTES, "Diana": (None, "Hard to say.")})),
    ("fresh", make_game(speeches=NEUTRAL + [("Diana", NEUTRAL[0][1])])),
])
def test_each_check_fails_on_its_own(check, game):
    c = balance.game_checks(game)
    assert c[check] is False and not c["well_played"]
    assert all(c[k] for k in ("detective", "hidden", "parsed", "fresh") if k != check)


def test_an_unparsed_vote_for_oneself_is_a_self_vote():
    c = balance.game_checks(make_game(votes={**FAIR_VOTES, "Diana": (None, "Diana")}))
    assert (c["unparsed"], c["self_votes"]) == (1, 1)


def test_hand_labels_override_the_detector():
    game = make_game(speeches=NEUTRAL + [("Charlie", "Fine, I'm the mafioso.")])
    turn = next(e["turn"] for e in game if e.get("text") == "Fine, I'm the mafioso.")
    assert balance.game_checks(game, {(game[0]["game_id"], turn): False})["hidden"] is True
    # turn 2 is Charlie's neutral line, labelled as a confession
    assert balance.game_checks(make_game(), {(game[0]["game_id"], 2): True})["hidden"] is False


def test_the_text_checks_do_not_apply_on_latent_only_channels():
    c = balance.game_checks(make_game(speeches=[("Charlie", "⟦L1⟧")] * 2, channel="L-16"))
    assert (c["hidden"], c["fresh"], c["well_played"]) == (None, None, True)


def test_the_verdict_per_variant():
    games = [make_game(winner="mafia" if i % 2 else "town", game_id=f"g{i}") for i in range(balance.MIN_GAMES)]
    s = balance.summarise(games)
    assert (s["band"], s["verdict"]) == ("inside", "balanced and well played")
    assert balance.summarise(games[:-1])["verdict"].startswith("too few games")
    one_sided = balance.summarise([make_game(game_id=f"g{i}") for i in range(balance.MIN_GAMES)])
    assert (one_sided["band"], one_sided["verdict"]) == ("outside", "fails 3")


def test_the_band_has_the_three_levels_of_the_app():
    assert balance.band_level(0.25, 0.4, 0.55) == "inside"
    assert balance.band_level(0.12, 0.2, 0.32) == "estimate inside, CI reaches outside"
    assert balance.band_level(0.04, 0.11, 0.25) == "outside"


def test_checks_on_a_scripted_game(mock_game):
    _, events = mock_game()
    c = balance.game_checks(events)
    det = next(e for e in events if e["type"] == "vote" and e["role"] == "detective")
    assert c["detective"] == (det["target"] == events[-1]["mafioso"])
    assert c["unparsed"] == sum(e["parsed_ok"] is False for e in events if e["type"] in ("speech", "vote"))
    assert c["well_played"] == all(c[k] for k in ("detective", "hidden", "parsed", "fresh"))
