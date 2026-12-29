#!/usr/bin/env python3
"""Contracts for the founders' law: a clock with room, cold that lets flower, a lone load, colours apart, no choice.

  * FL1 -- the clock beats for every genome of its box. At the box's extremes
    (production, decay, steepness, light gain) the free period stays between
    80 and 112 fast steps with a steady swing, light holds it to 96, and no
    level ever reaches the ceiling.
  * FL2 -- founders' clocks differ and none touches the ceiling, in the dark
    or in the light: the swing says something of the genes.
  * FL3 -- cold and rest let the bulb flower: the cold repressor is raised by
    warmth and lowered by the dormancy keeper, and it holds the flowering
    signal down.
  * FL4 -- a harmful allele left alone by a lost homolog shows, one beside a
    clean allele stays hidden, in both engines (succeeds GN9 and AE15).
  * FL5 -- the skin's colour genes do not travel together: L on the fourth
    pair, R and G on the seventh, I and C on the fifth. Red takes both R and
    L; a lost L never reads red, and a law without L reads as before.
  * FL6 -- the colours a cohort draws are the pool's, counted by an
    enumeration written apart: no colour leaves the odds.
  * FL7 -- a sowing takes a name and a place, and no trait: neither the card,
    the sowing nor the route's request names a colour, a shape, a seed or a
    draw to make again.
  * FL8 -- the law these replaced is named as retired, and is not carried.
  * FL9 -- each locus draws from its own stream, with the extra allele inside
    the clock's new box (succeeds GN5).
  * FL10 -- a cohort's beards and moustaches come at the odds the pool implies,
    a moustache's form being read from its three rules of growth (succeeds
    GN12).
  * FL11 -- the beard's loci and the growth's sit after every other of their
    pair, one to a trait, and what is missing invents nothing (succeeds GN14).
  * FL12 -- a gene sets a rule of growth, never a shape: one locus a rule, with
    room for every value; whatever a genome says, a rule stays within its
    bounds, and a lost gene leaves it in the middle.
  * FL13 -- a plait is rare, at the odds an enumeration of the pool gives.
  * FL14 -- no two founders grow by the same rules, and a cohort reaches both
    halves of every one.

Local-only. FL4 and FL6 need the native artefact ``scripts/build_oo_core.sh`` builds.
"""

import inspect
import itertools
import re
import sys
from fractions import Fraction
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_allium_equivalence_contracts as _ae  # noqa: E402
import test_allium_genome_contracts as _gn  # noqa: E402
import test_sheet_style_contracts as _st  # noqa: E402
from _allium_window import open_allium  # noqa: E402
from _isolation import REPO  # noqa: E402

ref = _gn.ref

ONE = 1 << 16
DAY_STEPS = 96
GROWTH = "opti_oignon.allium.growth"
OLD_LAW = "5d5589b3dab61835907c2d895c4fd59b7d44b529556efa33427943cedf87de15"

BUDGET_S = {
    "test_fl1_every_genome_of_the_box_beats_within_the_day_and_under_the_ceiling": 4.0,
    "test_fl2_founders_clocks_differ_and_none_touches_the_ceiling": 4.0,
    "test_fl3_cold_and_rest_let_the_bulb_flower": 2.0,
    "test_fl4_a_load_left_alone_shows_and_one_beside_a_clean_allele_does_not[reference]": 2.0,
    "test_fl4_a_load_left_alone_shows_and_one_beside_a_clean_allele_does_not[both]": 4.0,
    "test_fl5_the_colour_genes_do_not_travel_together_and_red_takes_two": 2.0,
    "test_fl6_a_cohort_draws_the_colours_the_pool_implies": 4.0,
    "test_fl7_a_sowing_takes_a_place_and_no_trait": 2.0,
    "test_fl8_the_replaced_law_is_retired_and_not_carried": 2.0,
    "test_fl9_each_locus_draws_from_its_own_stream_inside_the_new_box": 2.0,
    "test_fl10_beards_and_moustaches_come_at_the_odds_the_pool_implies": 4.0,
    "test_fl11_beard_and_growth_loci_sit_last_and_absence_invents_nothing": 2.0,
    "test_fl12_a_gene_sets_a_bounded_rule_of_growth_never_a_shape": 2.0,
    "test_fl13_a_plait_is_rare": 4.0,
    "test_fl14_no_two_founders_grow_by_the_same_rules": 2.0,
}


class _Cx:
    """The little of a step the clock reads."""

    def __init__(self, fx):
        self.dormant = False
        self.work = fx.Work()
        self.clips = 0
        self.sun = 0


def _beat(ref, constants, k, days, lit):
    """``(period in steps or None, swing, swing early on, clips)`` of one clock over ``days``."""
    clock = ref.loaded["opti_oignon.allium.ref.organs.clock"]
    org, cx, levels = clock.init(constants, k), _Cx(ref.fx), []
    for step in range(days * DAY_STEPS):
        cx.sun = ONE if lit and 32 <= step % DAY_STEPS < 80 else 0
        clock.fast(org, cx)
        levels.append(org["p"][0])
    late, early = levels[-7 * DAY_STEPS:], levels[2 * DAY_STEPS:5 * DAY_STEPS]
    middle = (max(late) + min(late)) / 2
    ups = [i for i in range(1, len(late)) if late[i - 1] < middle <= late[i]]
    period = (ups[-1] - ups[0]) / (len(ups) - 1) if len(ups) > 2 else None
    return period, max(late) - min(late), max(early) - min(early), cx.clips


def _box(law, name, field):
    entry = next(e for e in law["genome"]["loci"] if e["name"] == name)
    found = next(b for b in entry["box"] if b["field"] == field)
    return found["lo"], found["hi"]


def _held(period, swing, early):
    assert period is not None and 80 <= period <= 112, period
    assert swing >= ONE // 4 and swing >= early * 0.98, ("the swing dies out", early, swing)


def test_fl1_every_genome_of_the_box_beats_within_the_day_and_under_the_ceiling(ref):
    law = ref.lawfiles.law("v0_1")
    names = ("clock_m", "clock_d", "clock_e")
    prods, degs = {_box(law, n, "prod") for n in names}, {_box(law, n, "deg") for n in names}
    assert len(prods) == len(degs) == 1, "one box for the three genes"
    (prod,), (deg,) = prods, degs
    steep = _box(law, "cis_clock_m_by_e", "n")
    gain = tuple(value * 16 for value in _box(law, "rec_clock_light", "gain"))
    cases = [((p,) * 3, (d,) * 3, (n,) * 3, g) for p, d, n, g in itertools.product(prod, deg, steep, gain)]
    low, high = prod
    cases += [((low, high, low), (deg[0], deg[1], deg[0]), (steep[0], steep[1], steep[1]), gain[0]),
              ((high, low, high), (deg[1], deg[0], deg[1]), (steep[1], steep[0], steep[0]), gain[1])]
    constants = law["constants"]["clock"]
    for alpha, beta, n, light in cases:
        k = {"alpha": list(alpha), "beta": list(beta), "k": [ONE] * 3, "light": light, "n": list(n)}
        period, swing, early, clips = _beat(ref, constants, k, 12, False)
        _held(period, swing, early)
        lit = _beat(ref, constants, k, 14, True)
        assert clips == lit[3] == 0, ("a level reached the ceiling", k, clips, lit[3])
        assert lit[0] is not None and abs(lit[0] - DAY_STEPS) <= 0.6, ("light does not hold it", k, lit[0])


def test_fl2_founders_clocks_differ_and_none_touches_the_ceiling(ref):
    lawdata = ref.loaded["opti_oignon.allium.ref.lawdata"]
    law, lawview = ref.law("v0_1")
    life, alleles = lawdata.life("v0_1"), ref.pool(law)
    periods, swings = [], []
    for i in range(24):
        data = ref.genome.found(ref.rng.key(bytes(32), "test.fl2", (i,)), lawview, alleles)[0]
        k = lawdata.consts(ref.tables(data, law, lawview), life.law)["clock"]
        period, swing, early, clips = _beat(ref, law["constants"]["clock"], k, 12, False)
        _held(period, swing, early)
        assert clips == 0 and _beat(ref, law["constants"]["clock"], k, 10, True)[3] == 0, i
        periods.append(period)
        swings.append(swing)
    assert max(periods) - min(periods) >= 4, "the founders keep an hour of difference at least"
    assert max(swings) >= min(swings) * 1.05, "the swing is not the same for all"


def test_fl3_cold_and_rest_let_the_bulb_flower(ref):
    law, lawview = ref.law("v0_1")
    species = {entry["name"]: entry["code"] for entry in law["genome"]["species"]}
    named = {entry["name"]: entry["id"] for entry in law["genome"]["loci"]}
    data = ref.genome.found(bytes(32), lawview, ref.pool(law))[0]
    tables = ref.tables(data, law, lawview)
    loci, starts = ref.column(tables, "genes", "locus"), ref.column(tables, "genes", "edge_start")
    src, mode, weight = (ref.column(tables, "edges", name) for name in ("src", "mode", "w"))

    def inputs(gene):
        row = loci.index(named[gene])
        return {src[i]: (mode[i], weight[i] > 0) for i in range(starts[row], starts[row + 1])}

    raises, lowers = (0, True), (1, True)
    assert inputs("cold_repressor") == {species["temperature"]: raises, species["dormancy_keeper"]: lowers}
    assert inputs("flower_signal")[species["cold_repressor"]] == lowers


@pytest.mark.parametrize("engine", ["reference", "both"])
def test_fl4_a_load_left_alone_shows_and_one_beside_a_clean_allele_does_not(ref, engine):
    if engine == "reference":
        _st._again(_gn, "test_gn9_dominance_follows_each_mode_and_ignores_which_homolog_carries_what", {
            'assert ref.column(tables, "loads", "gene") == [], "a load at dose 1 is not expressed"':
            'assert ref.column(tables, "loads", "effect") == [16384], "a load left alone shows"\n'
            '    tables = compiled(_drop(_edit(base, 0, 18, effect=0), 1, 18))\n'
            '    assert ref.column(tables, "loads", "gene") == [], "a clean allele left alone carries no load"',
            "deg=4600), 1, 4, out=14, deg=4600)": "deg=3700), 1, 4, out=14, deg=3700)",
            "deg=3700), 1, 2, deg=3700)": "deg=3400), 1, 2, deg=3400)",
            "species_deg[14] == 4600": "species_deg[14] == 3700",
        })(ref)
        return
    ref.loaded  # noqa: B018 - the fixture's window is closed by the equivalence suite's own
    cases = _st._again(_ae, "_cases", {"deg=3700), 1, 2, deg=4600)": "deg=3400), 1, 2, deg=3700)"})
    test = _st._again(_ae, "test_ae15_both_engines_answer_every_genome_request_with_the_same_bytes_for_each_enzyme_locus", {
        "in _cases(": "in _again_cases(",
        "== 4150": "== 3550",
        'assert column(t["load dose 1"], "loads", "gene") == []': 'assert column(t["load dose 1"], "loads", "effect") == [16384]',
    })
    test.__globals__["_again_cases"] = cases
    test()


def _greenhouse():
    return _gn._load_script("allium_greenhouse.py", "_fl_greenhouse")


def test_fl5_the_colour_genes_do_not_travel_together_and_red_takes_two(ref):
    law = ref.lawfiles.law("v0_1")
    pairs = {e["name"]: e["id"] >> 8 for e in law["genome"]["loci"] if e["kind"] == "pig"}
    assert pairs == {"pig_l": 3, "pig_i": 4, "pig_c": 4, "pig_r": 6, "pig_g": 6}
    colour = _greenhouse()._colour
    skin = {0: 0, 1: 1, 2: 1, 3: 1, 4: 1}
    assert colour(skin, True) == "red"
    for lost in ({**skin, 4: 0}, {k: v for k, v in skin.items() if k != 4}, {**skin, 2: 0}):
        assert colour(lost, True) == "golden", lost
        assert colour({**lost, 3: 0}, True) == "shallot", lost
    assert colour({k: v for k, v in skin.items() if k != 4}, False) == "red", "a law without L reads as before"
    assert colour({**skin, 0: 1}, True) == colour({**skin, 1: 0}, True) == "white"


def _recessive(pool, locus, value):
    """The odds a founder is homozygous for the alleles of ``locus`` whose reading is ``value``."""
    alleles = next(e["alleles"] for e in pool["loci"] if e["locus"] == locus)
    share = Fraction(sum(a["freq"] for a in alleles if a["body"][1] == value), sum(a["freq"] for a in alleles))
    return share * share


def test_fl6_a_cohort_draws_the_colours_the_pool_implies(ref):
    law = ref.lawfiles.law("v0_1")
    pool = ref.lawfiles.founders(law["founders"]["name"])
    ident = {e["name"]: e["id"] for e in law["genome"]["loci"] if e["kind"] == "pig"}
    lost = {name: _recessive(pool, ident[f"pig_{name}"], 0) for name in "icrgl"}
    dyed = lost["i"] * (1 - lost["c"])
    red = dyed * (1 - lost["r"]) * (1 - lost["l"])
    expected = {"white": 1 - dyed, "red": red, "golden": (dyed - red) * (1 - lost["g"]), "shallot": (dyed - red) * lost["g"]}
    assert sum(expected.values()) == 1 and all(value > Fraction(1, 40) for value in expected.values()), expected
    count = 200
    seen = _greenhouse().report("v0_1", count, bytes(range(32)), native=True)["colour_potential"]
    assert set(seen) == set(expected) and sum(seen.values()) == count
    for name, share in expected.items():
        assert _gn._within(seen[name], count, float(share)), (name, seen[name], float(share * count))


def test_fl7_a_sowing_takes_a_place_and_no_trait():
    import ast

    tree = ast.parse((REPO / "opti_oignon" / "allium" / "service.py").read_text(encoding="utf-8"))
    taken = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in ("sow", "sow_card"):
            assert node.args.kwarg is None and node.args.vararg is None, node.name
            taken[node.name] = {arg.arg for arg in node.args.args + node.args.kwonlyargs} - {"self", "caller"}
    place = {"band", "hemisphere", "weather"}
    assert taken == {"sow": place | {"name"}, "sow_card": place}
    asked = []
    served = sorted((REPO / "opti_oignon" / "api").glob("*allium*.py"))
    assert {path.name for path in served} >= {"routes_allium.py", "schemas_allium.py"}, "nothing was looked at"
    for path in served:
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                asked += [(path.name, node.func.attr)] if node.func.attr in ("sow", "sow_card", "post", "put", "patch") else []
    assert asked == [], "a route sows now: say here which fields its request holds, a place and a name alone"


def test_fl8_the_replaced_law_is_retired_and_not_carried(ref):
    assert {"name": "v0_1", "sha256": OLD_LAW} in ref.lawfiles.retired()
    assert OLD_LAW not in {ref.lawfiles.digest(ref.lawfiles.law(name)) for name in ref.lawfiles.LAWS}


def test_fl9_each_locus_draws_from_its_own_stream_inside_the_new_box(ref):
    _st._again(_gn, "test_gn5_each_locus_draws_from_its_own_stream",
               {"[14, 49152, 4200, -8192, 16384]": "[14, 25600, 3600, -8192, 16384]"})(ref)


def _below(alleles, cut):
    """The odds the mean of two drawn copies falls under ``cut``: every pair of alleles, every jitter, counted."""
    total, under = sum(a["freq"] for a in alleles), Fraction(0)
    for one, two in itertools.product(alleles, alleles):
        wide, other = one["window"][1], two["window"][1]
        assert wide == other, "the count below takes one jitter for both copies"
        for a in (one, two):
            assert a["body"][1] - wide >= 0 and a["body"][1] + wide <= 65535, "no jitter is cut by the box"
        side = 2 * wide + 1
        # The two jitters' sum, from 0 to 2 * (side - 1), must stay under this; it is one of ``side`` squared.
        room = 2 * cut - (one["body"][1] + two["body"][1] - 2 * wide)
        if room <= 0:
            pairs = 0
        elif room <= side:
            pairs = room * (room + 1) // 2
        else:
            left = max(0, 2 * side - 1 - room)
            pairs = side * side - left * (left + 1) // 2
        under += Fraction(one["freq"] * two["freq"] * pairs, total * total * side * side)
    return under


def test_fl10_beards_and_moustaches_come_at_the_odds_the_pool_implies(tmp_path, monkeypatch):
    def shares_of(by_trait):
        bare = {**by_trait, 22: [{"body": [22, 0, 0], "freq": 1, "window": [0, 0, 0]}]}
        shares = {key: p for key, p in _gn._beard_shares(bare).items() if key[0] != "moustache"}
        has = 1 - _recessive({"loci": [{"alleles": by_trait[22], "locus": 0}]}, 0, 0)
        brush = _below(by_trait[24], 16384)
        down, up = _below(by_trait[23], 21845), 1 - _below(by_trait[23], 43691)
        shares.update({("moustache", "none"): 1 - has, ("moustache", "brush"): has * brush,
                       ("moustache", "droopy"): has * (1 - brush) * down, ("moustache", "curled"): has * (1 - brush) * up,
                       ("moustache", "straight"): has * (1 - brush) * (1 - down - up)})
        small, large = _below(by_trait[24], 21845), 1 - _below(by_trait[24], 43691)
        shares.update({("size", 1): has * small, ("size", 2): has * (1 - small - large), ("size", 3): has * large,
                       ("thick",): has * (1 - _below(by_trait[25], 39322))})
        assert all(p > Fraction(1, 100) for key, p in shares.items() if key[0] in ("moustache", "size", "thick")), shares
        return shares

    body = _st._again(_gn, "_gn12_body", {"shares = _beard_shares(by_trait)": "shares = _grown_shares(by_trait)"})
    body.__globals__["_grown_shares"] = shares_of
    monkeypatch.setattr(_gn, "_gn12_body", body)
    _gn.test_gn12_the_greenhouse_draws_beards_and_moustaches_at_the_pools_frequencies(tmp_path, monkeypatch)
    read, long = _greenhouse().beard_potential, {22: 1, 24: 60000, 25: 0}
    seen = [read({**long, 23: curl})["moustache"] for curl in (0, 32768, 65535)]
    assert [one["form"] for one in seen] == ["droopy", "straight", "curled"], "the ends go down, stay, or go up"
    assert {one["size"] for one in seen} == {3} and not any(one["thick"] for one in seen)
    assert read({**long, 23: 0, 24: 5000, 25: 65535})["moustache"] == {"form": "brush", "size": 1, "thick": True}


def _growth_loci(ref, law):
    """``{trait: id}`` of the loci that set a rule of growth, moustache's apart."""
    traits = {trait for part, held in ref.loaded[GROWTH].RULES.items() if part != "moustache" for trait, _lo, _hi in held.values()}
    return {_gn._trait_of(e): e["id"] for e in law["genome"]["loci"] if e["kind"] == "shape" and _gn._trait_of(e) in traits}


def test_fl11_beard_and_growth_loci_sit_last_and_absence_invents_nothing(ref, tmp_path, monkeypatch):
    law = ref.lawfiles.law("v0_1")
    grown = _growth_loci(ref, law)
    late = set(grown.values()) | set(_gn._beard_loci(law))
    ids = [e["id"] for e in law["genome"]["loci"]]
    for ident in grown.values():
        assert ident > max(i for i in ids if i >> 8 == ident >> 8 and i not in late), hex(ident)
    dealt = [ident >> 8 for ident in grown.values()]
    assert max(dealt.count(pair) for pair in range(8)) - min(dealt.count(pair) for pair in range(8)) <= 1, "dealt to every pair"
    again = _st._again(_gn, "test_gn14_one_locus_per_beard_trait_each_last_on_its_pair_and_absence_reads_as_cream",
                       {"and i not in _beard_loci(law))": "and i not in _late)"})
    again.__globals__["_late"] = late
    again(ref, tmp_path, monkeypatch)


def test_fl12_a_gene_sets_a_bounded_rule_of_growth_never_a_shape(ref):
    growth = ref.loaded[GROWTH]
    law, pool = ref.lawfiles.law("v0_1"), ref.lawfiles.founders("v1")
    loci = {_gn._trait_of(e): e for e in law["genome"]["loci"] if e["kind"] == "shape"}
    drawn = {e["locus"]: e["alleles"] for e in pool["loci"]}
    set_by = [(trait, floor, ceiling, 0, 65535) for held in growth.RULES.values() for trait, floor, ceiling in held.values()]
    assert len({row[0] for row in set_by}) == len(set_by) == 29, "one gene a rule"
    for trait, floor, ceiling, _lo, _hi in set_by:
        entry = loci[trait]
        assert floor < ceiling and all((b["lo"], b["hi"]) == (0, 65535) for b in entry["box"] if b["field"] == "value"), (trait, "room")
        alleles = drawn[entry["id"]]
        assert len(alleles) >= 3 and max(a["freq"] for a in alleles) * 2 <= sum(a["freq"] for a in alleles), "no value is the rule"
        assert min(a["body"][1] - a["window"][1] for a in alleles) < 2000 < 63500 < max(a["body"][1] + a["window"][1] for a in alleles)
    for held in growth.FROM_BODY.values():
        for trait, first, last, _floor, _ceiling in held.values():
            values = [a["body"][1] + s * a["window"][1] for a in drawn[loci[trait]["id"]] for s in (-1, 1)]
            assert min(first, last) <= min(values) and max(values) <= max(first, last), (trait, values)
    parts = {"beard": 14, "bulb": 7, "hat": 7, "leaves": 3, "moustache": 3}
    ends = {}
    for value in (0, 1, 32767, 65534, 65535, -9, 1 << 40):
        rules = growth.rules({trait: value for trait in range(64)})
        assert {part: len(held) for part, held in rules.items()} == parts
        for part, held in rules.items():
            for name, got in held.items():
                bounds = growth.RULES[part].get(name) or growth.FROM_BODY[part][name]
                floor, ceiling = bounds[-2:]
                assert type(got) is int and floor <= got <= ceiling, (part, name, value, got)
                ends.setdefault((part, name), set()).add(got)
    assert all(len(seen) >= 2 for seen in ends.values()), "every rule moves"
    lost = growth.rules({})
    for part, held in lost.items():
        for name, got in held.items():
            floor, ceiling = (growth.RULES[part].get(name) or growth.FROM_BODY[part][name])[-2:]
            assert abs(2 * got - floor - ceiling) <= (ceiling - floor) // 100 + 2, (part, name, "a lost gene leaves the middle")
    limp = growth.FROM_BODY["hat"]["limp"][0]
    assert growth.rules({limp: 0})["hat"]["limp"] == 1000 and growth.rules({limp: 65535})["hat"]["limp"] == 50, "a stiff leaf stands"


def test_fl13_a_plait_is_rare(ref):
    growth = ref.loaded[GROWTH]
    law, pool = ref.lawfiles.law("v0_1"), ref.lawfiles.founders("v1")
    named = {e["name"]: e["id"] for e in law["genome"]["loci"]}
    drawn = {e["locus"]: e["alleles"] for e in pool["loci"]}
    turned = next(v for v in range(65536) if v * 1000 // 65535 > growth.PLAITS)
    several = next(v for v in range(65536) if 600 + 3800 * v // 65535 >= 1500)
    odds = (1 - _below(drawn[named["shape_beard_twist"]], turned)) * (1 - _below(drawn[named["shape_beard_locks"]], several))
    assert Fraction(2, 100) <= odds <= Fraction(6, 100), float(odds)
    count = 200
    seen = _greenhouse().report("v0_1", count, bytes(range(32)), native=True)["beard_potential"]["plaited"]
    assert _gn._within(seen, count, odds), (seen, float(odds * count))
    calm = {**growth.rules({})["beard"], "locks": 3000}
    assert growth.bundles(calm) == 3 and not growth.plaited(calm)
    assert growth.plaited({**calm, "twist": 1000}) and not growth.plaited({**calm, "twist": 1000, "locks": 700}), "one bundle turns around nothing"


def test_fl14_no_two_founders_grow_by_the_same_rules(ref):
    growth = ref.loaded[GROWTH]
    law, lawview = ref.law("v0_1")
    alleles, shape_of = ref.pool(law), _greenhouse().shape_traits
    grown = []
    for i in range(60):
        data = ref.genome.found(ref.rng.key(bytes(32), "test.fl14", (i,)), lawview, alleles)[0]
        rules = growth.rules(shape_of(ref.tables(data, law, lawview)))
        grown.append({(part, name): got for part, held in rules.items() for name, got in held.items()})
    assert len({tuple(sorted(one.items())) for one in grown}) == len(grown)
    for part, held in growth.RULES.items():
        for name, (_trait, floor, ceiling) in held.items():
            seen = [one[(part, name)] for one in grown]
            assert min(seen) < floor + (ceiling - floor) * 3 // 10 and max(seen) > ceiling - (ceiling - floor) * 3 // 10, (part, name)
