"""Shot labels from text commentary: the rules, on made-up lines in the style of written ball-by-ball commentary."""

from commentary.data.shot_labels import labels


def test_a_plain_stroke_gives_length_shot_contact_and_where_it_went():
    assert labels("back of a length outside off, cut hard to deep point") == {
        "length": "short", "shot": "cut", "contact": "hit", "in_air": None, "side": "off", "where": "point"}
    assert labels("full on the pads, flicked away to deep midwicket")["side"] == "leg"
    assert labels("overpitched, and driven firmly down the ground")["side"] == "straight"


def test_the_leftmost_length_word_is_the_delivery_not_a_fielding_position():
    assert labels("length ball, pushed to short midwicket")["length"] == "good"
    assert labels("he shortens his length and the pull goes to fine leg")["length"] == "short"
    assert labels("a low full toss, slapped to long-off")["length"] == "full"


def test_a_specific_stroke_wins_over_a_generic_word_and_attempts_count():
    assert labels("clubs the cut away through point")["shot"] == "cut"
    assert labels("lofted drive over mid-off")["shot"] == "drive"
    l = labels("short and wide, goes for the cut but misses")
    assert (l["shot"], l["contact"], l["side"]) == ("cut", "missed", None)


def test_misses_edges_and_leaves_are_told_apart():
    assert labels("good length, beats the outside edge as he pokes at it")["contact"] == "missed"
    assert labels("beaten on the inside edge and hit on the pad")["contact"] == "missed"
    assert labels("prods forward and gets a thick edge to third man")["contact"] == "edged"
    assert labels("length outside off, shoulders arms")["contact"] == "left"
    assert labels("misses the yorker and it's a full toss, pushed to cover")["contact"] == "hit"
    assert labels("keeps it full in search of an edge, and beaten again")["contact"] == "missed"
    l = labels("a wild swing at the slower ball, no connection")
    assert (l["shot"], l["contact"]) == ("slog", "missed")
    l = labels("short and wide, chopped hard to backward point")
    assert (l["shot"], l["side"]) == ("cut", "off")


def test_fielding_words_are_not_strokes_and_line_words_are_not_directions():
    assert labels("pushed to mid-off, and mid-on cuts it off")["shot"] == "defend"
    assert labels("outside off, defended into the leg side")["side"] == "leg"
    l = labels("steps across to the off side and nudged to leg")
    assert (l["side"], l["where"]) == ("leg", "leg")
    assert labels("the spinner turns it a touch, defended")["shot"] == "defend"


def test_in_the_air_comes_from_the_words_or_from_the_record():
    assert labels("goes for the pull but fails to keep it down, falls short of square leg")["in_air"] is True
    assert labels("cut, and kept down nicely through point")["in_air"] is False
    assert labels("driven straight down the ground", outcome="6")["in_air"] is True
    assert labels("pushed to cover", outcome="wicket", wicket_type="caught")["in_air"] is True
    assert labels("a quiet ball, no comment on the shot")["in_air"] is None
