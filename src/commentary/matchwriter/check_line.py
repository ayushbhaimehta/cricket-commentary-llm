"""Reads a finished line back, without looking at how it was made, and asks of every cricket word in it: is that a fact of this ball? A word of doubt is a fault: what the models think is said plainly.
check(text, main, r, v, c, before, before_len, names) -> faults.  main: the part of the text about the ball itself (the rest is the score's story)."""
import re
DOUBT = r"\b(?:perhaps|maybe|probabl[ey]|possibl[ey]|presumably|apparently|likely|(?:may|might|could) (?:well )?(?:have|be)|look(?:s|ed)? like|(?:look|sound)s? of it|(?:it|that|what) look(?:s|ed)|seem(?:s|ed|ingly)?|appear(?:s|ed)? to|thereabouts|more or less|fairly|fullish|shortish|(?:about|around|near) a (?:good )?length)\b"
OFFS, LEGS = {"off side", "front off", "behind off"}, {"leg side", "front leg", "behind leg"}
STROKE = [(r"\bdefensive shot\b|\bdefensively\b", {"defend", "quiet"}), (r"\bpushed or driven\b", {"drive or push", "drive", "push"}),  # words -> strokes they may stand for
 (r"\bcover drive\b", {"cover drive"}), (r"\bstraight drive\b", {"straight drive"}), (r"\bsquare cut\b|\bcuts?(?: it)?,? square\b", {"square cut"}), (r"\bdriv(?:e|es|en)\b", {"drive"}), (r"\bflick(?:s|ed)?\b|\bclip(?:s|ped)?\b|\btuck(?:s|ed)?\b|\bturn(?:s|ed)?\b|\bwhipped\b|\bwork(?:s|ed)?\b", {"flick"}), (r"\bcuts?\b", {"cut"}), (r"\bpull(?:s|ed)?\b", {"pull"}), (r"\bsweeps?\b|\bswept\b", {"sweep"}),
 (r"\bsteer(?:s|ed)?\b|\bguide[sd]?\b", {"steer"}), (r"\bslog(?:s|ged)?\b", {"slog"}), (r"\bpushed or driven\b", {"drive or push", "drive", "push"}), (r"\bdefen[ds]\w*|\bblock(?:s|ed)?\b|\bdead-bats\b|\bkept out\b|\bkeeps it out\b", {"defend"}), (r"\bleaves?\b|\bleft\b|\blets\b.*\bgo\b|\blet it go\b|\bshoulders arms\b|\bno stroke\b|\bno shot\b|\bwithout a stroke\b|\bdoesn't (?:play at|need to play)|\bdrawn into\b|\bnot played at\b|\bwatch it go\b", {"leave"}),
 (r"\bstraight[- ]bat(?:ted)?\b|\bplays straight\b|\bplayed straight\b", {"straight bat", "defend", "push", "drive", "quiet", "drive or push"}), (r"\bstrokes\b|\bstroked\b", {"drive or push", "drive", "push"}), (r"\bpush(?:es|ed)?\b", {"push"}), (r"\bpunch(?:es|ed)?\b", {"punch"}), (r"\bsoft(?:ly)?\b|\bgently\b", {"quiet", "defend", "push"})]
PLACE = [(r"\bcovers?\b", "cover"), (r"\bmidwicket\b", "midwicket"), (r"\bpoint\b", "point"), (r"\bsquare[- ]leg\b", "square leg"), (r"\bthird[- ]man\b", "third man"), (r"\bmid-off\b", "mid-off"), (r"\bmid-on\b", "mid-on"), (r"\bfine[- ]leg\b", "fine leg")]
NUM = {w: i for i, w in enumerate("no one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split())}

def check(text, main, r, v, c, before, before_len, names):
    s = r.scoring; bad = []; t = main.lower(); has = lambda p: re.search(p, t); fault = lambda w: bad.append(w); wk = s.outcome == "wicket"; val = lambda f: f[0] if f else None
    if d := re.search(DOUBT, text.lower()): fault(f"a word of doubt: {d[0]}")
    # ---- the ball
    L, K = val(v.length), val(v.line); u = re.sub(r"short of (?:a hundred|fifty|a fifty)|full four|full toss", " ", t)
    if has(r"\btoss\b") and L != "full toss": fault("a full toss")
    if re.search(r"\bfull\b|\bpitched up\b|\bfuller\b", u) and L != "full": fault("full")
    if re.search(r"(?:short|back)(?:-| )of(?:-| )a(?:-| )length", u) and L != "short of a length": fault("short of a length")
    if re.search(r"\bshort\b(?! of a length)", u) and L != "short": fault("short")
    if re.search(r"\bshorter\b", u) and L not in ("short", "short of a length"): fault("shorter")
    if re.search(r"(?<!of a )(?<!of-a-)\blength\b", u) and L not in ("good length", "on a length") or re.search(r"good[- ]length", u) and L != "good length": fault("length ball")
    if re.search(r"\bslot\b", u) and not (getattr(v, "slot", False) and L == "full"): fault("the slot")
    if has(r"\b(?:full|short|(?:short of a|good) length) again\b") and before_len != L: fault("the same length again?")
    if has("fuller this time") and before_len not in ("good length", "short", "short of a length") or has("shorter this time") and before_len not in ("full", "good length"): fault("fuller or shorter than what?")
    if has(r"\boff stump\b|outside off") and K != "outside off": fault("outside off")
    if has(r"the stumps") and "hits the stumps" not in t and K != "stumps": fault("the stumps")
    if has(r"leg stump|\bpads\b") and K != "leg": fault("on the pads")
    # ---- the stroke
    q = re.sub(r"is played|be driven|for the drive, and", lambda m: m[0] if "play" not in m[0] else " ", t); told = set()
    for p, ok in STROKE:
        if re.search(p, q):
            names2 = ok & {"cover drive", "straight drive", "square cut"}
            if names2:
                if not v.name2 or v.name2[0] not in names2: fault(f"{p}: full name of the stroke")
                q = re.sub(p, " ", q); told |= {"drive", "cut"}; continue
            if ok & told and p.startswith(r"\bdriv"): continue
            f = v.shot
            if val(f) in ok or v.name2 and ok & {"drive"} and "drive" in v.name2[0]: pass
            elif ok == {"flick"} and has(r"works a run"): pass
            else: fault(f"stroke word {re.search(p, q)[0]!r}, known {f}")
            q = re.sub(p, " ", q)
    # ---- where it went
    a, p2 = v.area, val(v.place2); g = re.sub(r"cover drive|straight drive|straight[- ]bat\w*|plays? straight|played straight|outside off|leg stump|off stump|clear the|plays straight", " ", t); name2_place = {"cover drive": "cover", "square cut": "point"}.get(val(v.name2))
    for p, w in PLACE:
        if re.search(p, g):
            if w not in (p2, name2_place): fault(f"{w} is not known")
    if re.search(r"off side", g) and not (val(a) in OFFS or SIDE_OF.get(p2) == "off"): fault("off side")
    if re.search(r"leg side|\bto leg\b", g) and not (val(a) in LEGS or SIDE_OF.get(p2) == "leg" or val(v.shot) == "flick"): fault("leg side")
    if re.search(r"front of square", g) and val(a) not in ("front off", "front leg"): fault("in front of square")
    if re.search(r"behind square", g) and val(a) not in ("behind off", "behind leg"): fault("behind square")
    if re.search(r"down the (?:ground|pitch)|\bstraight\b", g) and val(a) != "down the ground" and val(v.name2) != "straight drive": fault("straight")
    # ---- contact and control
    if has(r"\bbeaten\b|\bmisses\b|\bmissed\b|past the bat|past \\w+'s bat|no bat on|beats the bat|doesn't connect|nothing on it|beats \w+, who|no contact") and val(v.touch) != "missed" and s.wicket_type != "lbw" and not (s.extras or s.inferred): fault("a miss")
    if has(r"\bedge[sd]?\b") and val(v.touch) != "edge": fault("an edge")
    if has(r"false shot|control|not cleanly|contact \w+ wanted|come off as planned|in trouble|get hold of") and v.asmeant != ("no", "say"): fault("control")
    if has(r"\battack(?:s|ing)?\b|goes after it") and "the attack" not in t and v.intent != ("attack", "say"): fault("intent")
    # ---- the result
    n = s.runs_bat if s.runs_bat is not None else s.total; ex = bool(s.extras) or s.outcome in ("wide", "no-ball") or s.inferred
    if has(r"\bno run\b|\bdot\b|without scoring|can't score|can't get it away|nothing from|without finding a run|no reward|doesn't score") and (s.outcome != "dot"): fault("it was not a dot")
    if not wk and not ex:
        if has(r"\bsix\b|clears the") and n != 6: fault("six")
        if (has(r"\bboundary\b") or has(r"for four|^four!") and not has("all run")) and s.boundary is False: fault("it did not reach the rope")
        if has(r"\bfour\b|\bboundary\b") and not (n == 4 or n == 6 and has("clears the boundary|over the straight boundary")): fault("four")
        if has(r"\bsingle\b|\bone run\b|\btake one\b|\btakes one\b|for one\b|run one\b") and n != 1: fault("a single")
        if has(r"\btwo\b") and n != 2 or has(r"\bthree\b") and n != 3: fault("the runs")
    if has(r"^wide|\bwides?\b(?! of)") and s.outcome != "wide" or has("no-ball") and s.outcome != "no-ball" or has(r"leg byes?") and not (s.extras or {}).get("legbyes") or has(r"(?<!leg )\bbyes?\b") and not (s.extras or {}).get("byes") and not has("go by|goes by"): fault("the extra")
    for w, k in (("bowled!|is bowled|and bowled", ("bowled", "caught and bowled")), ("caught", ("caught", "caught and bowled")), ("lbw", ("lbw",)), ("stumped", ("stumped",)), ("run out!|is run out", ("run out",))):
        if has(w) and not (wk and s.wicket_type in k): fault("how out")
    if wk and s.wicket_type is None and s.bowler and re.search(r"\bout to\b|\bgets\b|has the wicket|wicket (?:for|of)\b", t): fault("nobody said the bowler took it")
    # ---- names and numbers, in the whole text
    dots, prev, stroke, due, who, stand0, counted = before; pair = None if stand0 is None else c.team_runs - stand0
    true = {str(z) for z in (c.bat_after, c.bat_balls, c.out_runs, c.team_runs, c.team_wickets, c.over_runs, dots + (s.outcome == "dot"), c.team_mark, s.total, c.bat_mark, pair, None if pair is None else pair // 50 * 50, None if c.out_runs is None else 100 - c.out_runs, None if c.out_runs is None else 50 - c.out_runs) if z is not None}
    for x in re.findall(r"\d+", text):
        if x not in true: fault(f"the number {x}")
    rest = text[len(main):] if text.startswith(main) else text.replace(main, " ")
    if re.search(r"dots|balls now without", rest) and not any(NUM.get(w) == dots + 1 for w in re.findall(r"[a-z]+", rest.lower())): fault("count of dots")
    if re.search(r"(?<!No runs )off the over|concedes|from \w+'s over", rest) and not any(NUM.get(w, w) == c.over_runs or w == str(c.over_runs) for w in re.findall(r"[a-z]+|\d+", rest.lower())): fault("runs in the over")
    if re.search(r"end of the over|That's the over|off the over", rest) and not c.over_end: fault("the over is not done")
    if re.search(r"Wicket maiden", rest) and not c.over_wickets: fault("a wicket maiden?")
    if re.search(r"[Mm]aiden", rest) and not (c.over_end and c.over_runs == 0): fault("a maiden?")
    if re.search(r"off the mark|gets started", rest) and not (c.bat_before == 0 and c.bat_after): fault("off the mark")
    if re.search(r"Fifty for|That's fifty", rest) and c.bat_mark != 50 or re.search(r"hundred for|century!", rest) and c.bat_mark != 100: fault("the milestone")
    if re.search(r"two boundaries in a row|[Bb]ack-to-back|straight after the last", rest) and "boundary" not in prev: fault("two boundaries?")
    if re.search(r"nineties", rest) and not 90 <= (c.bat_after or 0) < 100: fault("nineties")
    if re.search(r"\b(?:another|again|goes back to)\b", t) and not has(r"(?:full|short|length) again") and (stroke != val(v.shot)) and not has("lose another"): fault("again?")
    known = {w for nm in names if nm for w in re.split(r"[\s-]+", nm.replace("'s", ""))}      # Coulter-Nile is read as two words
    for w in set(re.findall(r"(?<=[a-z,] )([A-Z][a-z']+[A-Z]?[a-z]*)", text)):
        if w.removesuffix("'s") not in known: fault(f"who is {w}?")
    return bad
SIDE_OF = {"cover": "off", "point": "off", "third man": "off", "mid-off": "off", "midwicket": "leg", "square leg": "leg", "fine leg": "leg", "mid-on": "leg"}
