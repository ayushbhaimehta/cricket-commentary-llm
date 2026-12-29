"""Upload and live share the same Commentator. Exercise it without a model or server."""

import asyncio

import pytest

from commentary.studio.app import Commentator, Variety
from commentary.studio.evidence import factual_line, unsupported_fields


def event(outcome="dot", **fields):
    return {"match_context": {"bowler": "Lee", "batter": "Roy"}, "delivery": {"outcome": outcome, **fields}}


def test_score_change_and_extra_claims_from_melbourne():
    assert unsupported_fields(event(), "A dot ball, keeping the scoreboard ticking over.") == ["score_change"]
    assert unsupported_fields(event("3"), "The batter takes advantage of the extra and gets three.") == ["extras"]
    assert unsupported_fields(event("3"), "Three runs, keeping the scoreboard ticking over.") == []
    assert unsupported_fields(event("1"), "Takes advantage of the extra bounce.") == []
    assert unsupported_fields(event("wide"), "Given as a wide.") == []


@pytest.mark.parametrize("text", [
    "Roy defends, no run.", "A lovely late cut.", "He pulls it away.", "Nudges it for one.",
    "Swept hard.", "An edge to the keeper.", "Driven through cover.", "Played and missed.",
])
def test_no_named_shot_without_evidence(text):
    assert unsupported_fields(event(shot=None), text) == ["shot"]


@pytest.mark.parametrize("text", ["Full delivery.", "A yorker!", "Back of a length.", "A bouncer.", "Short ball."])
def test_no_length_without_evidence(text):
    assert unsupported_fields(event(), text) == ["length"]


def test_preserve_partial_evidence_and_avoid_name_collision():
    ev = event("4", shot="cover drive", speed_kmh=131.5, boundary=False)
    assert unsupported_fields(ev, "Full and driven beautifully.") == ["length"]
    assert factual_line(ev) == "Lee to Roy, 131.5 km/h, cover drive, four runs."
    ev = event(length="good")
    assert unsupported_fields(ev, "He defends a good length ball.") == ["shot"]
    assert factual_line(ev) == "Lee to Roy, good length, no run."
    ev = event()
    ev["match_context"]["batter"] = "Matt Short"
    assert not unsupported_fields(ev, "Lee to Short, no run.")
    assert unsupported_fields(ev, "Short ball to Short.") == ["length"]


def test_fallback_does_not_assume_dismissal_or_boundary():
    assert factual_line(event("wicket")) == "Lee to Roy, wicket."
    assert factual_line(event("wicket", dismissed="Ali", wicket_type="run out", runs=1)) == (
        "Lee to Roy, Ali out, run out, 1 additional run.")
    assert factual_line(event("6")) == "Lee to Roy, six runs."
    assert factual_line(event("no-ball", runs=2)) == "Lee to Roy, no-ball, 2 additional runs."


def generate(ev, drafts, recent=None):
    async def run():
        api = Commentator("http://unused")
        variety, calls = Variety(), []
        if recent:
            variety.remember(ev, recent)

        async def post(_event, temp):
            calls.append(temp)
            return {"text": drafts[len(calls) - 1], "model": "writer", "guardrail": "pass", "latency_ms": 12}

        api._post = post
        try:
            result = await api.line(ev, variety)
            assert variety.lines[-1] == result["text"]
            return result, calls
        finally:
            await api.aclose()

    return asyncio.run(run())


def test_no_second_call_even_when_unsupported_line_is_repetitive():
    draft = "Roy defends a full delivery. No run."
    result, calls = generate(event(), [draft], draft)
    assert len(calls) == 1
    assert result["text"] == "Lee to Roy, no run."
    assert result["guardrail"] == "fallback"
    assert result["unsupported_fields"] == ["shot", "length"]
    assert result["api_model"] == "writer" and result["api_guardrail"] == "pass"


def test_unsupported_variety_retry_cannot_replace_clean_first_line():
    first = "No run for Roy."
    result, calls = generate(event(), [first, "Roy defends a yorker."], first)
    assert len(calls) == 2
    assert result["text"] == first
    assert result["latency_ms"] == 24
    assert result["guardrail"] == "pass"


def test_supplied_evidence_leaves_generated_text_intact():
    draft = "Full ball, driven through cover for four!"
    result, calls = generate(event("4", shot="cover drive", length="full"), [draft])
    assert len(calls) == 1
    assert result["text"] == draft
    assert result["model"] == "writer"
    assert "unsupported_fields" not in result


def test_no_premature_end_or_unknown_dismissal():
    assert unsupported_fields(event("wicket"), "Roy is caught!") == ["wicket_type"]
    assert unsupported_fields(event("wicket"), "A wicket falls, ending the innings.") == ["match_state"]
    assert unsupported_fields(event("wicket", wicket_type="caught"), "Roy is caught!") == []


def test_non_boundary_and_failed_vision():
    from commentary.studio.app import Vision
    ev = event("6", boundary=False)
    assert Vision.apply(ev, {"fields": {"shot": "lofted drive", "length": "good"}}) == {"length": "good"}
    assert "shot" not in ev["delivery"]
    assert "boundary" in unsupported_fields(ev, "Over the rope for six!")
    assert Vision.apply(event(), {"ok": False, "fields": {"shot": "sweep"}}) is None


def test_missing_contact_in_dot_ball_replay():
    draft = "Henriques delivers at 120.4 km/h, and Gunarathne manages to meet it, but it's just a dot ball."
    result, _ = generate(event(speed_kmh=120.4), [draft])
    assert result["unsupported_fields"] == ["shot"]
    assert result["text"] == "Lee to Roy, 120.4 km/h, no run."


def test_do_not_invent_ball_variations_or_speed():
    assert unsupported_fields(event(), "An off-cutter outside off at 133 km/h.") == ["line", "variation", "speed_kmh"]
    assert unsupported_fields(event(speed_kmh=131.5), "A ball at 131 kph.") == ["speed_kmh"]
    assert not unsupported_fields(event(line="outside off", speed_kmh=131.5), "Outside off, 131.5 km/h.")


@pytest.mark.parametrize("draft", ["The batter connects beautifully.", "He manages to keep it down, no run."])
def test_replay_contact_paraphrases(draft):
    assert unsupported_fields(event(), draft) == ["shot"]
