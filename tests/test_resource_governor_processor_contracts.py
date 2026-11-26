"""What the governor promises when a model may run on the processor (block 277a).

On a card of 8 GB, a 27B answer model is split between the card and the RAM, and every other model the turn asks --
the encoder of the question, the bridge that rewrites it -- evicted it at each call when it loaded on the card
(measured: ~18 s a deep search instead of ~8 s). A caller may now let its model run on the processor: the governor
places it on the card only when it fits there beside the answer model's room, and on the processor otherwise.

  * PL1 -- a permitted model that fits beside the reserve goes on the card: no num_gpu, no eviction.
  * PL2 -- a permitted model that does not fit goes on the processor (num_gpu 0): nothing is evicted for it; the
    answer model the turn declared, not resident, keeps its room.
  * PL3 -- a resident the processor decision loaded is told num_gpu 0 by every caller, of every class; a resident
    in RAM the governor did not load that way is told nothing.
  * PL4 -- a call that names no context gets the resident's; a fresh load the largest of each caller's latest
    request (G4), never a context only inherited, and lower when a caller asks lower.
  * PL5 -- a processor the RAM cannot hold leaves today's decision, said in the log.
  * PL6 -- the answer model is never permitted, whoever names it (E: a judge naming it).
  * PL7 -- a permitted model keeps the warm-up's residence from every caller (G5).
  * PL8 -- the real Ollama heads send num_gpu 0 and the residence: embed_many and generate, down to the request
    body, the engine doubled at the HTTP boundary.
  * PL9 -- bridge, librarian, bridge: the three request bodies carry one set of load options (C).
  * PL10 -- a background call on the processor waits while an interactive call runs, the background gate off (G6).
  * PL11 -- a model resident on the processor is never an eviction candidate (G7).
  * PL12 -- a permitted model the card lost before its expiry, unordered, goes to the processor; an ordered
    eviction or an expiry does not (G8, D).
  * PL13 -- a pass of at most ``processor_texts`` texts is sent text by text under the processor scope; a larger
    one keeps its batches and no scope; the question and the bridge ask under it (G9, A).
  * PL14 -- the answer model takes the card back from a permitted model and waits until the engine no longer
    shows it (G9).
  * PL15 -- a large pass moves a processor resident to the card only when the card holds it, else waits (G9).
  * PL16 -- the turn loads its answer model first, at its last context, when it is not resident (G10).
  * PL17 -- an interactive call is admitted beside a background call on the processor, said in the log (B).
  * PL18 -- the reserve follows the declared answer model: a titles call between turns moves nothing, a new
    declaration moves it (E).
  * PL19 -- processor.enabled false gives today's decisions, field for field.
  * PL20 -- the processor block parses, out of range keeps its default; the shipped files carry the decided
    values, and the CHANGELOG says them.

  After the first review (section 13 of the design):
  * PL21 -- a model whose cost passes processor.max_cost_gb, or cannot be told, is never permitted (A).
  * PL22 -- the reserve, exact: the answer model away, cost <= 0.8 x free AND cost <= free - answer / 0.8; resident,
    the first alone, on the free room of the moment; the VRAM margin is not the engine's rule.
  * PL23 -- declaring a name the answer model drops its processor pin; resident on the processor, the governor
    unloads it and waits before its load.
  * PL24 -- a permitted model never evicts the answer model, on any path (the RAM-short fallback included).
  * PL25 -- a resident in RAM alone that no pin of this process names is on the processor: a large pass on it waits
    for the interactive calls, then moves to the card or waits (G6, G9).
  * PL26 -- after a restart, a call to a resident on the processor sends the options its load sent (no num_thread).
  * PL27 -- a move to the card whose load fails falls back to the request without a layer count, said.
  * PL28 -- a ticketless call that names no context gets the resident's, and num_gpu 0, on the processor.
  * PL29 -- the review's surviving mutants: the hold of a new background load (M2), G4 never on a resident (M3),
    an answer of unknown cost reserves the whole room (M4), the move to the card without the margin (M5), the
    class of _last_interactive_ctx (M7), the card taken back for the answer model only (M14).

  After the second review:
  * PL30 -- the answer model in RAM alone is unloaded only when the 277 rule put it there and the card has room for
    its split; Ollama's own placement, or a full card, never (Q1).
  * PL31 -- the take-back: an unreadable view waits about a second, said; the room it frees is claimed for the
    answer model's load, so a background load cannot take it meanwhile.
  * PL32 -- a model never permitted, found in RAM alone, is told nothing (Q2).
  * PL33 -- max_cost_gb reads the model's whole cost, never the VRAM part of a split (Q3); a cost that cannot be
    told refuses that call only.
  * PL34 -- the retry without a layer count follows a load failure only, within the call's own deadline (Q5).
  * PL35 -- the map's cards and the judge follow the resident's placement: G9 is for the encoder's passes (Q4).
  * PL36 -- a permitted model the card and the processor cannot hold, the answer model resident, is held: never a
    split the engine would place itself (P3).
  * PL37 -- a ticketless call to a permitted model gets the resident's context on the card too (Q6).
  * PL38 -- the second review's mutants: N15, N14, N5, N4, N7, N10, N11.

  After the mutant pass (each closes surviving mutants of the block's own code):
  * PL39 -- a processor block that is no mapping is said, an absent one is not.
  * PL40 -- a thread that never asked inside a scope is no embedding pass.
  * PL41 -- the room a take-back claimed goes back when no load follows; no ticket is kept.
  * PL42 -- the turn beside a background call on the card is not said to run beside the processor.
  * PL43 -- a background call of the answer model takes nothing back.
  * PL44 -- a permitted model placed or resident on the card keeps the foreground's residence; another does not.
  * PL45 -- a resident on the processor whose context the view does not give loads nothing again.
  * PL46 -- an embedding pass of an encoder not loaded is never placed on the processor.
  * PL47 -- the bounds are "at most": card_share, the answer model's room, max_cost_gb, the RAM; a cost of 0 is none.
  * PL48 -- a decision on the processor reports no layer and no VRAM on the card, its cost to the third decimal.
  * PL49 -- a placement whose load another claim overtook is refused by name; every placement is in the ring.
  * PL50 -- only a permitted model spares the answer model: any other may still evict it when idle.
  * PL51 -- the whole cost: an estimate from the file, the resident's whole size, a row that has no size yet.
  * PL52 -- a name whose cost passed the bound loses its permission.
  * PL53 -- the answer model's room is priced at its own interactive context, not another model's.
  * PL54 -- no answer model, or one resident, keeps no room; one away keeps it whatever else is resident; its cost
    unreadable, or card_share 0, reserves the whole card without failing.
  * PL55 -- a load failure is the engine's 500 that says so: nothing else.
  * PL56 -- a ticketless call keeps its own options and gets the resident's context, whatever else it names.
  * PL57 -- the retry: twice refused, the engine's own error; no deadline at all; a deadline already spent.
  * PL58 -- a bridge given its asker keeps it as it is.
  * PL59 -- the indexer's bound: none named, nothing on the processor; one text under it, on the scope.
  * PL60 -- vectors.processor_texts: 32 when unnamed, 0 to its bound accepted, outside refused by name.
  * PL61 -- the scope through the package: a question asks, a pass embeds, the cards and the judge do neither.
  * PL62 -- the rules price the whole cost, its KV included, against the card and against the RAM.
  * PL63 -- a resident whose total the engine does not say is priced by no VRAM part.
  * PL64 -- an answer model admitted before keeps a finite room.
  * PL65 -- an answer model pinned there but not loaded is not unloaded.
  * PL66 -- a split's pin of one layer is not the processor's.
  * PL67 -- a permitted model the card held with no expiry, then lost: no failure, not moved for good.
  * PL68 -- the wait for a departure: as soon as it is seen; never seen, said after the wait, polled at its pace.
  * PL69 -- the move to the card: capacity unknown, or another program's memory on it, waits; at the bound, moves.
  * PL70 -- the move to the card: its layer count from the file, its cost, the ring and the log; overtaken, refused.
  * PL71 -- a split's layer count is no placement of the processor's.
  * PL72 -- a take-back followed by no load gives its claim back.
  * PL73 -- a permitted model resident on the card keeps the residence for a call of the foreground too.
  * PL74 -- the ring unreadable: a permitted model is loaded at no context, and nothing fails.
  * PL75 -- no residence of the warm-up's, or a blank one: none sent, nothing fails.
  * PL76 -- the take-back never evicts a permitted model on the processor.
  * PL77 -- the answer model's own unload needs room: another program's memory counts, and no room is no room.
  * PL78 -- a take-back's claim is seen by a background decision taken before it.
  * PL79 -- the RAM unreadable: no model, however small, goes on the processor.
  * PL80 -- a permitted model that left the card for the processor, then left, was not pushed off the card.
  * PL81 -- an ordered departure is spent once: the same model pushed off later is moved.
  * PL82 -- the wait for a departure: other residents do not hold it; a slow departure is awaited past a second.
  * PL83 -- a hold beside the interactive calls is in the ring.

Proven in the container on scripted loaded views and fakes; the governor, the Ollama head and the executor are
loaded through the shared isolation window, the Mycelium's vectors and bridge through the package. What the engine
does with these options on the machine is owed there.
"""

import inspect
import logging
import re
import sqlite3
import sys
import tempfile
import time
import types
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _isolation import isolate, source  # noqa: E402

from opti_oignon.mycelium import vectors  # noqa: E402
from opti_oignon.mycelium.index import Indexer  # noqa: E402
from opti_oignon.mycelium.store import Store  # noqa: E402

_RG = "opti_oignon.resource_governor"
_BACKEND = "opti_oignon.inference_backend"
_EXECUTOR = "opti_oignon.executor"
_SEAMS = ("opti_oignon.context_manager", "opti_oignon.emergency_stop")
_GIB = 1024 ** 3
_CLOSERS = []
WEIGHTS = {"bridge": 3.3, "enc": 4.6, "answer": 6.0, "big": 14.0, "old": 4.0, "other": 1.0, "answer2": 1.0,
           "mid": 5.5, "enc62": 6.2, "enc65": 6.5, "ans7": 7.0, "bridge34": 3.4, "bridge32": 3.2,
           "ans15": 1.5, "m31": 3.1, "m35": 3.5, "odd": 3.1416, "zero": 0.0, "enc64": 6.4, "old75": 7.5}


# Each contract's time budget, in seconds, read back from the junit file by the ladder's budget reader.
BUDGET_S = {
    "test_pl1_a_permitted_model_that_fits_beside_the_reserve_goes_on_the_card_with_no_eviction": 1.0,
    "test_pl2_a_permitted_model_that_does_not_fit_goes_on_the_processor_and_evicts_nothing": 1.0,
    "test_pl3_a_resident_the_processor_loaded_is_told_num_gpu_zero_by_every_caller": 1.0,
    "test_pl4_a_call_without_context_takes_the_residents_and_a_fresh_load_the_largest_latest_request": 1.0,
    "test_pl5_a_processor_the_ram_cannot_hold_leaves_todays_decision_said_in_the_log": 1.0,
    "test_pl6_the_answer_model_is_never_permitted_whoever_names_it": 1.0,
    "test_pl7_a_permitted_model_keeps_the_warmups_residence_from_every_caller": 1.0,
    "test_pl8_the_real_heads_send_num_gpu_zero_and_the_residence_to_the_engine": 2.0,
    "test_pl9_bridge_librarian_bridge_send_one_set_of_load_options": 1.0,
    "test_pl10_a_background_call_on_the_processor_waits_while_an_interactive_call_runs": 1.0,
    "test_pl11_a_model_resident_on_the_processor_is_never_an_eviction_candidate": 1.0,
    "test_pl12_a_permitted_model_the_card_lost_unordered_goes_to_the_processor": 1.0,
    "test_pl13_a_pass_of_at_most_processor_texts_is_sent_text_by_text_under_the_processor_scope": 1.0,
    "test_pl13b_only_the_bridges_asker_asks_under_the_processor_scope": 1.0,
    "test_pl14_the_answer_models_load_first_takes_the_card_back_split_or_not_then_prices": 2.0,
    "test_pl15_a_large_pass_moves_a_processor_resident_to_the_card_only_when_the_card_holds_it": 1.0,
    "test_pl16_the_turn_declares_its_answer_model_and_loads_nothing": 1.0,
    "test_pl16b_the_declaration_drops_the_names_permission_and_its_processor_pin": 1.0,
    "test_pl17_an_interactive_call_is_admitted_beside_a_background_call_on_the_processor_said": 1.0,
    "test_pl18_the_reserve_follows_the_declared_answer_model_only": 1.0,
    "test_pl19_processor_disabled_gives_todays_decisions_field_for_field": 1.0,
    "test_pl19b_processor_disabled_sends_todays_request_bodies_and_keeps_the_batch": 1.0,
    "test_pl20_the_processor_block_parses_and_the_shipped_files_carry_it": 1.0,
    "test_pl21_a_model_past_max_cost_or_of_unknown_cost_is_never_permitted": 1.0,
    "test_pl22_the_reserve_is_exact_and_the_margin_is_not_the_engines_rule": 1.0,
    "test_pl23_an_answer_model_resident_on_the_processor_is_unloaded_before_its_load": 1.0,
    "test_pl24_a_permitted_model_never_evicts_the_answer_model": 1.0,
    "test_pl25_a_large_pass_on_an_encoder_another_process_left_on_the_processor_waits_then_moves": 1.0,
    "test_pl26_after_a_restart_a_call_sends_the_options_the_load_sent": 1.0,
    "test_pl27_a_move_to_the_card_whose_load_fails_falls_back_to_the_request_without_layers": 1.0,
    "test_pl28_a_ticketless_call_gets_the_residents_context_and_num_gpu_zero": 1.0,
    "test_pl29a_m2_a_new_background_load_on_the_processor_waits_for_the_interactive_calls": 1.0,
    "test_pl29b_m3_g4_never_reloads_a_resident": 1.0,
    "test_pl29c_m4_an_answer_model_of_unknown_cost_reserves_the_whole_room": 1.0,
    "test_pl29d_m5_the_move_to_the_card_weighs_the_engines_rule_without_the_margin": 1.0,
    "test_pl29e_m7_the_answer_models_context_is_the_interactive_class_s": 1.0,
    "test_pl29f_m14_only_the_answer_models_load_takes_the_card_back": 1.0,
    "test_pl30_the_answer_model_in_ram_alone_is_unloaded_only_when_the_rule_put_it_there_with_room": 1.0,
    "test_pl31_the_take_back_claims_the_room_it_frees_and_an_unreadable_view_waits_a_second": 3.0,
    "test_pl32_a_model_never_permitted_in_ram_alone_is_told_nothing": 1.0,
    "test_pl33_max_cost_reads_the_whole_cost_and_an_unknown_cost_refuses_that_call_only": 1.0,
    "test_pl34_the_retry_without_layers_follows_a_load_failure_only_within_the_calls_deadline": 2.0,
    "test_pl35_the_cards_and_the_judge_follow_the_residents_placement": 1.0,
    "test_pl36_a_permitted_model_neither_the_card_nor_the_processor_holds_is_held_beside_the_answer_model": 1.0,
    "test_pl37_a_ticketless_call_to_a_permitted_model_on_the_card_gets_the_residents_context": 1.0,
    "test_pl38a_n15_an_answer_model_already_on_the_card_takes_nothing_back": 1.0,
    "test_pl38b_n14_no_card_on_the_machine_takes_nothing_back": 1.0,
    "test_pl38c_n5_on_a_machine_without_a_card_nothing_reads_as_on_the_processor": 1.0,
    "test_pl38d_n4_a_view_row_with_no_size_is_not_on_the_processor": 1.0,
    "test_pl38e_n7_a_load_on_the_processor_that_fails_is_never_sent_again_at_the_engines_placement": 1.0,
    "test_pl38f_n10_the_answer_model_is_never_treated_as_placed_on_the_processor": 1.0,
    "test_pl38g_n11_a_decision_on_the_processor_carries_no_thread_count": 1.0,
    "test_pl39_a_processor_block_that_is_no_mapping_is_said_an_absent_one_is_not": 1.0,
    "test_pl40_a_thread_that_never_asked_inside_a_scope_is_no_embedding_pass": 1.0,
    "test_pl41_the_room_a_take_back_claimed_goes_back_when_no_load_follows": 2.0,
    "test_pl42_the_turn_beside_a_background_call_on_the_card_is_not_said_beside_the_processor": 1.0,
    "test_pl43_a_background_call_of_the_answer_model_takes_nothing_back": 1.0,
    "test_pl44_a_permitted_model_on_the_card_keeps_the_foregrounds_residence_another_does_not": 1.0,
    "test_pl45_a_resident_on_the_processor_whose_context_the_view_does_not_give_loads_nothing_again": 1.0,
    "test_pl46_an_embedding_pass_of_an_encoder_not_loaded_is_never_placed_on_the_processor": 1.0,
    "test_pl47_the_bounds_are_at_most_and_a_cost_of_zero_is_none": 1.0,
    "test_pl48_a_decision_on_the_processor_reports_no_layer_and_its_cost": 1.0,
    "test_pl49_a_placement_another_claim_overtook_is_refused_and_every_placement_is_in_the_ring": 1.0,
    "test_pl50_only_a_permitted_model_spares_the_answer_model": 1.0,
    "test_pl51_the_whole_cost_from_the_file_the_residents_size_or_past_a_row_with_no_size": 1.0,
    "test_pl52_a_name_whose_cost_passed_the_bound_loses_its_permission": 1.0,
    "test_pl53_the_answer_models_room_is_priced_at_its_own_interactive_context": 1.0,
    "test_pl54_the_answer_models_room_none_resident_away_unreadable_or_card_share_zero": 1.0,
    "test_pl55_a_load_failure_is_the_engines_500_that_says_so": 1.0,
    "test_pl56_a_ticketless_call_keeps_its_options_and_gets_the_residents_context": 1.0,
    "test_pl57_the_retry_twice_refused_with_no_deadline_or_a_deadline_already_spent": 2.0,
    "test_pl58_a_bridge_given_its_asker_keeps_it_as_it_is": 1.0,
    "test_pl59_the_indexers_bound_none_named_nothing_on_the_processor_one_text_under_it_on_the_scope": 1.0,
    "test_pl60_processor_texts_32_when_unnamed_its_range_accepted_outside_refused": 1.0,
    "test_pl61_through_the_package_a_question_asks_a_pass_embeds_the_cards_and_the_judge_do_neither": 1.0,
    "test_pl62_the_rules_price_the_whole_cost_its_kv_included": 1.0,
    "test_pl63_a_resident_whose_total_the_engine_does_not_say_is_priced_by_no_vram_part": 1.0,
    "test_pl64_an_answer_model_admitted_before_keeps_a_finite_room": 1.0,
    "test_pl65_an_answer_model_pinned_there_but_not_loaded_is_not_unloaded": 1.0,
    "test_pl66_a_splits_pin_of_one_layer_is_not_the_processors": 1.0,
    "test_pl67_a_permitted_model_the_card_held_with_no_expiry_then_lost": 1.0,
    "test_pl68_the_wait_for_a_departure_as_soon_as_seen_or_said_after_it_at_its_pace": 2.0,
    "test_pl69_the_move_to_the_card_waits_without_a_capacity_or_beside_another_program_and_moves_at_the_bound": 1.0,
    "test_pl70_the_move_to_the_card_its_layers_cost_ring_and_log_and_overtaken_refused": 1.0,
    "test_pl71_a_splits_layer_count_is_no_placement_of_the_processors": 1.0,
    "test_pl72_a_take_back_followed_by_no_load_gives_its_claim_back": 1.0,
    "test_pl73_a_permitted_model_on_the_card_keeps_the_residence_for_the_foreground_too": 1.0,
    "test_pl74_the_ring_unreadable_a_permitted_model_is_loaded_at_no_context": 1.0,
    "test_pl75_no_residence_of_the_warmups_or_a_blank_one_none_sent": 1.0,
    "test_pl76_the_take_back_never_evicts_a_permitted_model_on_the_processor": 1.0,
    "test_pl77_the_answer_models_own_unload_needs_room": 1.0,
    "test_pl78_a_take_backs_claim_is_seen_by_a_background_decision_taken_before_it": 1.0,
    "test_pl79_the_ram_unreadable_no_model_however_small_goes_on_the_processor": 1.0,
    "test_pl80_a_permitted_model_that_left_the_card_for_the_processor_then_left_was_not_pushed_off": 1.0,
    "test_pl81_an_ordered_departure_is_spent_once": 1.0,
    "test_pl82_the_wait_for_a_departure_other_residents_do_not_hold_it_a_slow_one_is_awaited": 5.0,
    "test_pl83_a_hold_beside_the_interactive_calls_is_in_the_ring": 1.0,
}


def _db_utils():
    db = types.ModuleType("opti_oignon.db_utils")
    db.safe_connect = lambda p, **kw: sqlite3.connect(str(p), check_same_thread=kw.get("check_same_thread", False))
    return db


def _open(*extra):
    targets = {_RG: source("resource_governor.py")}
    for name, path in extra:
        targets[name] = path
    loaded, restore = isolate(targets=targets, blocked=_SEAMS, seeded={"opti_oignon.db_utils": _db_utils()})
    _CLOSERS.append(restore)
    return loaded


@pytest.fixture(autouse=True)
def _closed():
    yield
    while _CLOSERS:
        _CLOSERS.pop()()


class _Clock:
    def __call__(self):
        return 1000.0


class _Warmup:
    """The loaded view as Ollama's ps gives it, and the warm-up's keep_alive."""

    def __init__(self, loaded=None, keep_alive="30m"):
        self.keep_alive = keep_alive
        self.loaded = list(loaded or [])
        self.polls = 0
        self.leaving = {}

    def get_loaded_models(self):
        self.polls += 1
        for name, left in list(self.leaving.items()):
            if left <= 0:
                self.loaded = [m for m in self.loaded if m.name != name]
                del self.leaving[name]
            else:
                self.leaving[name] = left - 1
        return list(self.loaded)


def _ps(name, vram_gb, total_gb=None, ctx=None, expires_in=600.0):
    total = vram_gb if total_gb is None else total_gb
    return types.SimpleNamespace(name=name, size_vram=int(vram_gb * _GIB), size=int(total * _GIB),
                                 expires_at=time.time() + expires_in, context_length=ctx, digest=None)


class _Engine:
    name = "ollama"

    def __init__(self, warmup=None, polls_to_leave=2):
        self.unloaded = []
        self.warmup, self.polls_to_leave = warmup, polls_to_leave

    def model_info(self, model):
        return None

    def unload_model(self, model):
        self.unloaded.append(model)
        if self.warmup is not None:
            self.warmup.leaving[model] = self.polls_to_leave
        return True


class _Registry:
    def __init__(self, engine):
        self.engine = engine

    def backends(self):
        return [self.engine]

    def cached_backend(self, model):
        return self.engine


def _meminfo(directory, ram_mb):
    path = directory / "meminfo"
    path.write_text(f"MemTotal:       {int(64000 * 1024)} kB\nMemAvailable:   {int(ram_mb * 1024)} kB\n",
                    encoding="utf-8")
    return str(path)


def _config(rg, capacity=8.0, **fields):
    """8 GiB card, 0.5 GiB margin: 7.5 GiB free on an empty card; weights named, no KV."""
    cfg = rg.GovernorConfig(total_vram_gb=capacity, safety_margin_gb=0.5, kv_coefficient=0.0,
                            ctx_ladder=[16384, 8192, 4096], ctx_floor={"chat": 4096})
    cfg.weights_override_models = dict(WEIGHTS)
    cfg.offload_ram_reserve_gb = 4.0
    # The background gate off unless a contract switches it on: an interactive decision no thread holds would hold
    # every background call for its grace on this fixed clock.
    cfg.background_gate_enabled = False
    for name, value in fields.items():
        setattr(cfg, name, value)
    return cfg


def _governor(rg, loaded=(), *, ram_mb=48000.0, config=None, engine=None, keep_alive="30m"):
    tmp = Path(tempfile.mkdtemp(prefix="pl-"))
    warmup = _Warmup(loaded, keep_alive)
    engine = engine or _Engine(warmup)
    engine.warmup = warmup
    gov = rg.ResourceGovernor(config_path=str(tmp / "missing.yaml"), db_path=str(tmp / "governor.db"),
                              warmup=warmup, registry=_Registry(engine), clock=_Clock(),
                              meminfo_path=_meminfo(tmp, ram_mb), vram_probe=None)
    gov._config = config or _config(rg)
    gov.refresh(force=True)
    return gov, warmup, engine


def _view(gov, warmup, *models):
    warmup.loaded = list(models)
    gov.refresh(force=True)


def _pass(rg, gov, model):
    """An embedding pass of the encoder larger than the processor takes: no permission, the embedding said."""
    with rg.processor_scope(False, embedding=True):
        return gov.admit(model, None, caller="index")


def _ask(rg, gov, model, ctx=None, caller="chat", permitted=False):
    if permitted:
        with rg.processor_scope():
            return gov.admit(model, ctx, caller=caller)
    return gov.admit(model, ctx, caller=caller)


def _load(rg, gov, decision, options=None):
    """The engine's gate on the admitted call: the load accounted (its pins) under the call's ticket."""
    rg._governor = gov
    try:
        with rg.ticket_scope(decision):
            return rg.backend_admission_gate(decision.model, dict(options or {}))
    finally:
        rg._governor = None


def _fields(decision):
    out = dict(vars(decision))
    out.pop("ticket_id", None)
    return out


# ---------------------------------------------------------------------------
# PL1-PL7 -- the decision
# ---------------------------------------------------------------------------


def test_pl1_a_permitted_model_that_fits_beside_the_reserve_goes_on_the_card_with_no_eviction():
    rg = _open()[_RG]
    gov, _w, _e = _governor(rg, [_ps("old", 2.0, expires_in=-1.0)])
    decision = _ask(rg, gov, "bridge", permitted=True)
    assert decision.admitted and decision.num_gpu is None and decision.placement is None
    assert not decision.conditional_on_eviction and decision.ollama_layers({}) is None


def test_pl2_a_permitted_model_that_does_not_fit_goes_on_the_processor_and_evicts_nothing():
    rg = _open()[_RG]
    # An idle resident of 4.5 GiB: today the bridge is granted on condition of evicting it.
    gov, _w, engine = _governor(rg, [_ps("old", 4.5, expires_in=-4000.0)])
    today = _ask(rg, gov, "bridge")
    assert today.admitted and today.conditional_on_eviction
    decision = _ask(rg, gov, "bridge", permitted=True)
    assert decision.admitted and decision.num_gpu == 0 and decision.placement == "cpu"
    assert not decision.conditional_on_eviction and decision.load_expected
    assert decision.ollama_layers({}) == 0 and decision.ollama_layers({"num_gpu": 3}) is None
    _load(rg, gov, decision)
    assert engine.unloaded == []
    # The answer model the turn declared, not resident, keeps its room on an empty card.
    gov, warmup, _e = _governor(rg)
    assert _ask(rg, gov, "bridge", permitted=True).num_gpu is None
    gov.note_answer_model("big")
    assert _ask(rg, gov, "bridge", permitted=True).num_gpu == 0


def test_pl3_a_resident_the_processor_loaded_is_told_num_gpu_zero_by_every_caller():
    rg = _open()[_RG]
    gov, warmup, _e = _governor(rg, [_ps("big", 6.6, 14.0, ctx=16384)])
    gov.plan_threads = lambda *a, **k: (8, 8, "plan")          # a plan that would name a thread count
    decision = _ask(rg, gov, "bridge", 8192, permitted=True)
    assert decision.num_gpu == 0 and decision.threads is None   # Ollama's default, the same in every process
    _load(rg, gov, decision, {"num_ctx": 8192})
    _view(gov, warmup, _ps("big", 6.6, 14.0, ctx=16384), _ps("bridge", 0.0, 3.3, ctx=8192))
    for caller, permitted in (("librarian", False), ("chat", False), ("chat", True), ("titler", False)):
        held = _ask(rg, gov, "bridge", 8192, caller=caller, permitted=permitted)
        assert held.admitted and held.num_gpu == 0 and held.threads is None, caller
        assert held.ollama_layers({"num_ctx": 8192}) == 0 and held.ollama_layers({}) == 0
    # A permitted model in RAM alone that another process loaded (no pin here) is on the processor too.
    gov, warmup, _e = _governor(rg, [_ps("enc", 0.0, 4.6, ctx=1024)])
    assert _ask(rg, gov, "enc", permitted=True).num_gpu == 0       # the question names it
    for caller in ("librarian", "chat", "direct"):
        held = _ask(rg, gov, "enc", caller=caller)
        assert held.admitted and held.num_gpu == 0 and held.threads is None and held.ollama_layers({}) == 0


def test_pl4_a_call_without_context_takes_the_residents_and_a_fresh_load_the_largest_latest_request():
    rg = _open()[_RG]
    gov, warmup, _e = _governor(rg, [_ps("big", 6.6, 14.0, ctx=16384)])
    assert _ask(rg, gov, "bridge", permitted=True).num_ctx is None       # nobody asked a context yet
    # The librarian asks 8 192 of the bridge's model: the bridge, asking none, is loaded at 8 192.
    _ask(rg, gov, "bridge", 8192, caller="librarian")
    assert _ask(rg, gov, "bridge", permitted=True).num_ctx == 8192
    # An inherited context is no request: the bridge's own admissions do not keep 8 192 up.
    _ask(rg, gov, "bridge", 4096, caller="librarian")
    assert _ask(rg, gov, "bridge", permitted=True).num_ctx == 4096
    # Resident, a call that names none gets the resident's.
    _view(gov, warmup, _ps("big", 6.6, 14.0, ctx=16384), _ps("bridge", 0.0, 3.3, ctx=8192))
    assert _ask(rg, gov, "bridge", permitted=True).num_ctx == 8192


def test_pl5_a_processor_the_ram_cannot_hold_leaves_todays_decision_said_in_the_log(caplog):
    rg = _open()[_RG]
    gov, _w, _e = _governor(rg, [_ps("old", 4.5, expires_in=-4000.0)], ram_mb=6000.0)
    today = _fields(_ask(rg, gov, "bridge"))
    with caplog.at_level(logging.INFO):
        decision = _ask(rg, gov, "bridge", permitted=True)
    assert decision.num_gpu is None and decision.conditional_on_eviction
    mine = _fields(decision)
    mine.pop("keep_alive"), today.pop("keep_alive")
    assert mine == today
    assert any("bridge" in r.getMessage() and "processor" in r.getMessage() for r in caplog.records)


def test_pl6_the_answer_model_is_never_permitted_whoever_names_it():
    rg = _open()[_RG]
    gov, _w, _e = _governor(rg, [_ps("old", 4.0, expires_in=-4000.0)])
    gov.note_answer_model("answer")
    today = _fields(_ask(rg, gov, "answer"))
    judged = _ask(rg, gov, "answer", permitted=True)
    assert judged.num_gpu != 0 and judged.placement != "cpu"
    assert _fields(judged) == today
    # Permitted first, then declared: the declaration wins.
    gov, _w, _e = _governor(rg, [_ps("old", 4.0, expires_in=-4000.0)])
    assert _ask(rg, gov, "bridge", permitted=True).num_gpu == 0
    gov.note_answer_model("bridge")
    assert _ask(rg, gov, "bridge", permitted=True).num_gpu is None


def test_pl7_a_permitted_model_keeps_the_warmups_residence_from_every_caller():
    rg = _open()[_RG]
    gov, warmup, _e = _governor(rg, [_ps("big", 6.6, 14.0, ctx=16384)], keep_alive="45m")
    decision = _ask(rg, gov, "bridge", 8192, permitted=True)
    assert decision.keep_alive == "45m"
    _load(rg, gov, decision, {"num_ctx": 8192})
    _view(gov, warmup, _ps("big", 6.6, 14.0, ctx=16384), _ps("bridge", 0.0, 3.3, ctx=8192))
    assert _ask(rg, gov, "bridge", 8192, caller="librarian").keep_alive == "45m"
    assert _ask(rg, gov, "bridge", 8192, caller="chat").keep_alive == "45m"
    # A model nobody permitted keeps today's.
    assert _ask(rg, gov, "big", 16384, caller="chat").keep_alive is None


# ---------------------------------------------------------------------------
# PL8-PL9 -- the real Ollama heads, the engine doubled at the HTTP boundary
# ---------------------------------------------------------------------------


class _Http:
    """The Ollama HTTP API as a transport answers it: every request body kept."""

    def __init__(self, fail=None):
        import httpx

        self.bodies, self.fail = [], fail
        self.transport = httpx.MockTransport(self._answer)

    def _answer(self, request):
        import json

        import httpx

        body = json.loads(request.content or b"{}")
        self.bodies.append((request.url.path, body))
        if self.fail is not None and self.fail(request.url.path, body):
            return httpx.Response(500, json={"error": "llama runner process has terminated: cudaMalloc failed"})
        if request.url.path == "/api/embed":
            return httpx.Response(200, json={"model": body.get("model"),
                                             "embeddings": [[0.5, 0.5] for _ in body.get("input", [])]})
        if request.url.path == "/api/chat":
            return httpx.Response(200, json={"model": body.get("model"), "created_at": "2026-11-19T00:00:00Z",
                                             "message": {"role": "assistant", "content": "OK"}, "done": True})
        return httpx.Response(200, json={"model": body.get("model"), "done": True})

    def module(self):
        import ollama

        client = ollama.Client(host="http://127.0.0.1:11434", transport=self.transport)
        mod = types.ModuleType("ollama")
        for name in dir(ollama):
            if not name.startswith("__"):
                setattr(mod, name, getattr(ollama, name))
        mod.Client = lambda **kw: ollama.Client(**{**kw, "transport": self.transport})
        mod.chat, mod.embed, mod.generate = client.chat, client.embed, client.generate
        return mod


def _heads(fail=None):
    loaded = _open((_BACKEND, source("inference_backend.py")))
    rg, ib = loaded[_RG], loaded[_BACKEND]
    ib._live_mode = lambda: "daily"
    http = _Http(fail)
    ib.OLLAMA_AVAILABLE = True
    ib._ollama_module = http.module()
    return rg, ib, http


def _sent(rg, gov, backend, decision, call):
    rg._governor = gov
    try:
        with rg.ticket_scope(decision):
            return call(backend)
    finally:
        rg._governor = None


def test_pl8_the_real_heads_send_num_gpu_zero_and_the_residence_to_the_engine():
    rg, ib, http = _heads()
    gov, warmup, _e = _governor(rg, [_ps("big", 6.6, 14.0, ctx=16384)])
    backend = ib.OllamaBackend(host="http://127.0.0.1:11434")
    question = _ask(rg, gov, "enc", permitted=True)
    assert question.num_gpu == 0
    _sent(rg, gov, backend, question, lambda b: b.embed_many("enc", ["where"], timeout=5))
    path, body = http.bodies[-1]
    assert path == "/api/embed" and body["options"]["num_gpu"] == 0 and body["keep_alive"] == "30m"
    bridge = _ask(rg, gov, "bridge", 8192, permitted=True)
    _sent(rg, gov, backend, bridge, lambda b: b.generate(
        "bridge", [{"role": "user", "content": "q"}], options={"num_ctx": bridge.num_ctx}, keep_alive="30m"))
    path, body = http.bodies[-1]
    assert path == "/api/chat" and body["options"]["num_gpu"] == 0 and body["options"]["num_ctx"] == 8192
    # A model nobody permitted is sent no num_gpu, as before.
    answer = _ask(rg, gov, "big", 16384)
    _sent(rg, gov, backend, answer, lambda b: b.generate(
        "big", [{"role": "user", "content": "q"}], options={"num_ctx": 16384}))
    assert "num_gpu" not in http.bodies[-1][1].get("options", {})


def test_pl9_bridge_librarian_bridge_send_one_set_of_load_options():
    rg, ib, http = _heads()
    gov, warmup, _e = _governor(rg, [_ps("big", 6.6, 14.0, ctx=16384)])
    backend = ib.OllamaBackend(host="http://127.0.0.1:11434")
    messages = [{"role": "user", "content": "q"}]

    def bridge():
        decision = _ask(rg, gov, "bridge", permitted=True)
        _sent(rg, gov, backend, decision, lambda b: b.generate(
            "bridge", messages, options={"num_ctx": decision.num_ctx} if decision.num_ctx else {}))

    def librarian():
        decision = _ask(rg, gov, "bridge", 8192, caller="librarian")
        assert decision.admitted, decision.reason
        _sent(rg, gov, backend, decision, lambda b: b.generate("bridge", messages, options={"num_ctx": 8192}))

    _ask(rg, gov, "bridge", 8192, caller="librarian")      # the librarian's request, recorded (refused: no room)
    bridge()
    _view(gov, warmup, _ps("big", 6.6, 14.0, ctx=16384), _ps("bridge", 0.0, 3.3, ctx=8192))
    librarian()
    bridge()
    load = ("num_gpu", "num_ctx", "num_thread", "num_batch")
    sets = [{k: body["options"].get(k) for k in load} for path, body in http.bodies if path == "/api/chat"]
    assert len(sets) == 3 and sets[0] == sets[1] == sets[2] and sets[0]["num_gpu"] == 0, sets


# ---------------------------------------------------------------------------
# PL10-PL12 -- the shared processor, the eviction candidates, the card lost
# ---------------------------------------------------------------------------


def _processor_resident(rg, ram_mb=48000.0, **fields):
    gov, warmup, engine = _governor(rg, [_ps("big", 6.6, 14.0, ctx=16384)], ram_mb=ram_mb,
                                    config=_config(rg, **fields))
    decision = _ask(rg, gov, "bridge", 8192, permitted=True)
    assert decision.num_gpu == 0
    _load(rg, gov, decision, {"num_ctx": 8192})
    _view(gov, warmup, _ps("big", 6.6, 14.0, ctx=16384), _ps("bridge", 0.0, 3.3, ctx=8192))
    return gov, warmup, engine


def test_pl10_a_background_call_on_the_processor_waits_while_an_interactive_call_runs():
    rg = _open()[_RG]
    gov, _w, _e = _processor_resident(rg, background_gate_enabled=False)
    answer = _ask(rg, gov, "big", 16384)
    rg._governor = gov
    try:
        with rg.ticket_scope(answer):
            held = _ask(rg, gov, "bridge", 8192, caller="librarian")
            assert not held.admitted and held.reason.startswith("background_held:processor")
            assert not rg.refusal_is_final(held)
        assert _ask(rg, gov, "bridge", 8192, caller="librarian").admitted
    finally:
        rg._governor = None


def test_pl11_a_model_resident_on_the_processor_is_never_an_eviction_candidate():
    rg = _open()[_RG]
    gov, warmup, _e = _governor(rg, [_ps("old", 2.0, expires_in=-4000.0), _ps("bridge", 0.0, 3.3,
                                                                                expires_in=-4000.0)])
    snapshot = gov.get_snapshot_fast()
    assert [name for name, _i, _s in gov._evictable_candidates(snapshot)] == ["old"]
    assert [name for name, _i, _s in gov._evictable_candidates(snapshot, "other")] == ["old"]


def test_pl12_a_permitted_model_the_card_lost_unordered_goes_to_the_processor(caplog):
    rg = _open()[_RG]
    gov, warmup, engine = _governor(rg)
    first = _ask(rg, gov, "other", permitted=True)
    assert first.num_gpu is None
    _load(rg, gov, first)
    _view(gov, warmup, _ps("other", 1.0, ctx=1024))
    with caplog.at_level(logging.WARNING):
        _view(gov, warmup)                                    # gone before its expiry, nobody asked
    assert any("other" in r.getMessage() for r in caplog.records)
    assert _ask(rg, gov, "other", permitted=True).num_gpu == 0
    # D: an eviction the governor ordered, or an expiry, moves nothing.
    gov, warmup, engine = _governor(rg)
    for name in ("other", "answer2"):
        _load(rg, gov, _ask(rg, gov, name, permitted=True))
    _view(gov, warmup, _ps("other", 1.0, ctx=1024), _ps("answer2", 1.0, ctx=1024, expires_in=-5.0))
    assert gov.evict_model("other")
    _view(gov, warmup)
    assert _ask(rg, gov, "other", permitted=True).num_gpu is None
    assert _ask(rg, gov, "answer2", permitted=True).num_gpu is None


# ---------------------------------------------------------------------------
# PL13 -- the Mycelium's passes and questions, through the package
# ---------------------------------------------------------------------------


class _Decision:
    def __init__(self, admitted=True, reason=""):
        self.admitted, self.reason = admitted, reason


class _ScopeGovernor:
    """Admits everything; records, per admission, the caller and whether it was asked under the processor scope."""

    def __init__(self, processor_enabled=True):
        self.asked = []
        self.config = types.SimpleNamespace(enabled=True, processor_enabled=processor_enabled)

    def admit(self, model, requested_ctx=None, caller="chat", **_kw):
        from opti_oignon import resource_governor

        self.asked.append((caller, resource_governor._processor_asked()))
        return _Decision()


class _Encoder:
    forwards_requests = False

    def __init__(self):
        self.calls = []

    def endpoint(self):
        return "http://127.0.0.1:11434"

    def embed_many(self, model, texts, timeout=None):
        self.calls.append(list(texts))
        return [[1.0, float(len(t) % 7), 0.5, 0.25] for t in texts]


def _corpus(tmp_path, files):
    tmp_path.mkdir(parents=True, exist_ok=True)
    root = tmp_path / "src"
    root.mkdir()
    for index in range(files):
        (root / f"m{index}.py").write_text(f"def f{index}(x):\n    return x + {index}\n", encoding="utf-8")
    store = Store(tmp_path / "c.myc", sqlite3.connect)
    Indexer(store).index("oo", root)
    return store


def test_pl13_a_pass_of_at_most_processor_texts_is_sent_text_by_text_under_the_processor_scope(tmp_path,
                                                                                                monkeypatch):
    encoder = vectors.Encoder("enc", 4)
    engine, governor = _Encoder(), _ScopeGovernor()
    monkeypatch.setattr(vectors, "_registry", lambda: types.SimpleNamespace(resolve_backend=lambda m: engine))
    monkeypatch.setattr(vectors, "_governor", lambda: governor)
    small = _corpus(tmp_path / "a", 3)
    counts = Indexer(small).embed(vectors.Embedder(encoder), batch=32, processor_texts=3)
    assert counts["embedded"] == 3 and [len(c) for c in engine.calls] == [1, 1, 1]
    assert governor.asked == [("index", True)] * 3
    engine.calls.clear(), governor.asked.clear()
    large = _corpus(tmp_path / "b", 4)
    counts = Indexer(large).embed(vectors.Embedder(encoder), batch=32, processor_texts=3)
    assert counts["embedded"] == 4 and [len(c) for c in engine.calls] == [4]
    assert governor.asked == [("index", False)]
    governor.asked.clear()
    vectors.Embedder(encoder).query("where")
    assert governor.asked == [("chat", True)]
    # The settings name the bound; the shipped file says 32.
    assert vectors.load_settings().processor_texts == 32


def test_pl13b_only_the_bridges_asker_asks_under_the_processor_scope(monkeypatch):
    from opti_oignon.mycelium import bridge, cards, rerank

    governor = _ScopeGovernor()
    said = types.SimpleNamespace(content="words")
    backend = types.SimpleNamespace(name="ollama", forwards_requests=False,
                                    endpoint=lambda: "http://127.0.0.1:11434",
                                    generate=lambda *a, **k: said)
    monkeypatch.setattr(vectors, "_registry", lambda: types.SimpleNamespace(resolve_backend=lambda m: backend))
    monkeypatch.setattr(vectors, "_governor", lambda: governor)
    settings = types.SimpleNamespace(model="m", timeout_s=5.0)
    assert bridge.Bridge(settings).asker.ask("q", 8) == "words"
    assert rerank.Reranker(settings).asker.ask("q", 8) == "words"
    assert bridge.Asker("m", 5.0).ask("q", 8) == "words"
    # The bridge declares the permission; the judge and a plain asker (the map's cards') do not.
    assert governor.asked == [("chat", True), ("chat", False), ("chat", False)]
    assert "processor" not in inspect.getsource(cards.write)


# ---------------------------------------------------------------------------
# PL14-PL15 -- the card taken back, a large pass moved
# ---------------------------------------------------------------------------


def test_pl14_the_answer_models_load_first_takes_the_card_back_split_or_not_then_prices(caplog):
    rg = _open()[_RG]
    gov, warmup, engine = _governor(rg)
    enc = _ask(rg, gov, "enc", permitted=True)
    assert enc.num_gpu is None                                 # the card was free: it went there
    _load(rg, gov, enc)
    _load(rg, gov, _ask(rg, gov, "other", 1024, caller="librarian"))        # a background guest
    _load(rg, gov, _ask(rg, gov, "answer2", 1024))                          # a model of the foreground
    recent = 1790.0                                            # used just now: none of them idle
    _view(gov, warmup, _ps("enc", 4.6, ctx=1024, expires_in=recent), _ps("other", 1.0, ctx=1024, expires_in=recent),
          _ps("answer2", 1.0, ctx=1024, expires_in=recent))
    gov.note_answer_model("big")                               # it never fits whole: a split
    before = warmup.polls
    answer = _ask(rg, gov, "big", 16384)
    # The permitted model and the guest left first, and only they; the engine's view no longer showed them before
    # the split was priced, on the card they left.
    assert engine.unloaded == ["enc", "other"]
    assert warmup.polls - before >= 3
    assert [m.name for m in warmup.loaded] == ["answer2"]
    assert answer.admitted and answer.partial_offload and answer.vram_cost_gb == pytest.approx(6.5)
    with caplog.at_level(logging.WARNING):
        _view(gov, warmup, _ps("answer2", 1.0, ctx=1024), _ps("big", 6.5, 14.0, ctx=16384))
        _view(gov, warmup)
    assert not caplog.records                                  # departures it ordered: not the engine's push
    with gov._cache_lock:
        assert not gov._processor_state.forced                 # not moved to the processor for good


def test_pl15_a_large_pass_moves_a_processor_resident_to_the_card_only_when_the_card_holds_it():
    rg = _open()[_RG]
    gov, warmup, _e = _governor(rg, [_ps("big", 6.6, 14.0, ctx=16384)])
    decision = _ask(rg, gov, "enc", permitted=True)
    assert decision.num_gpu == 0
    _load(rg, gov, decision)
    _view(gov, warmup, _ps("big", 6.6, 14.0, ctx=16384), _ps("enc", 0.0, 4.6, ctx=1024))
    waits = _pass(rg, gov, "enc")
    assert not waits.admitted and waits.reason == "processor_index_waits_card"
    assert not rg.refusal_is_final(waits)
    _view(gov, warmup, _ps("enc", 0.0, 4.6, ctx=1024))         # the answer model left
    moved = _pass(rg, gov, "enc")
    assert moved.admitted and moved.placement == "card" and moved.load_expected
    assert moved.ollama_layers({}) == moved.num_gpu and moved.num_gpu > 0


# ---------------------------------------------------------------------------
# PL16 -- the answer model first (the executor)
# ---------------------------------------------------------------------------


def _executor():
    registry = types.SimpleNamespace(active=None, resolve_backend=lambda model: None)
    cfg = types.ModuleType("opti_oignon.config")
    cfg.config = types.SimpleNamespace(get_model=lambda *a, **k: "m", get_temperature=lambda *a, **k: 0.2)
    router = types.ModuleType("opti_oignon.router")
    router.RoutingResult = type("RoutingResult", (), {})
    backends = types.ModuleType("opti_oignon.inference_backend")
    backends.get_backend_registry = lambda: registry
    loaded, restore = isolate(
        targets={"opti_oignon.context_optimizer": source("context_optimizer.py"),
                 "opti_oignon.context_dedup": source("context_dedup.py"),
                 _EXECUTOR: source("executor.py")},
        seeded={"opti_oignon.config": cfg, "opti_oignon.router": router, "opti_oignon.inference_backend": backends},
        packages=("opti_oignon",),
    )
    _CLOSERS.append(restore)
    return loaded[_EXECUTOR], registry


class _AnswerGovernor:
    def __init__(self, fails=False):
        self.fails, self.noted, self.asked = fails, [], []
        self.config = types.SimpleNamespace(enabled=True)

    def note_answer_model(self, model):
        self.noted.append(model)
        if self.fails:
            raise RuntimeError("the governor's store is locked")

    def admit(self, *a, **k):
        self.asked.append((a, k))
        raise AssertionError("the declaration admits nothing")


def test_pl16_the_turn_declares_its_answer_model_and_loads_nothing():
    mod, registry = _executor()
    sent, tickets = [], []
    registry.resolve_backend = lambda model: sent.append(model)
    mod.INFERENCE_BACKEND_AVAILABLE, mod.get_backend_registry = True, lambda: registry
    mod.RESOURCE_GOVERNOR_AVAILABLE = True
    mod._governor_set_ticket, mod._governor_clear_ticket = tickets.append, lambda: tickets.append(None)
    for fails in (False, True):
        governor = _AnswerGovernor(fails)
        mod._get_resource_governor = lambda: governor
        mod._declare_answer_model("big")                       # never raises
        assert governor.noted == ["big"] and governor.asked == [] and sent == [] and tickets == []
    assert not hasattr(mod, "_answer_model_first")
    # execute declares the routed model before it refines or composes any context.
    body = inspect.getsource(mod.Executor.execute)
    first = body.index("_declare_answer_model(routing.model)")
    assert first < body.index("self.refine_question(") and first < body.index("self._compose_project_context(")


def test_pl16b_the_declaration_drops_the_names_permission_and_its_processor_pin():
    rg = _open()[_RG]
    gov, warmup, _e = _governor(rg, [_ps("big", 6.6, 14.0, ctx=16384)])
    decision = _ask(rg, gov, "bridge", 8192, permitted=True)
    _load(rg, gov, decision, {"num_ctx": 8192})
    assert gov.pinned_layers("bridge", None) == 0
    assert gov.note_answer_model("bridge") is None
    assert gov.pinned_layers("bridge", None) is None
    assert _ask(rg, gov, "bridge", 8192, permitted=True).num_gpu is None


# ---------------------------------------------------------------------------
# PL17-PL20 -- beside the background, the declaration, the rollback, the files
# ---------------------------------------------------------------------------


def test_pl17_an_interactive_call_is_admitted_beside_a_background_call_on_the_processor_said(caplog):
    rg = _open()[_RG]
    gov, _w, _e = _processor_resident(rg)
    librarian = _ask(rg, gov, "bridge", 8192, caller="librarian")
    assert librarian.admitted
    rg._governor = gov
    try:
        with rg.ticket_scope(librarian), caplog.at_level(logging.INFO):
            answer = _ask(rg, gov, "big", 16384)
        assert answer.admitted and answer.action == "admit"
        assert any("bridge" in r.getMessage() and "processor" in r.getMessage() for r in caplog.records)
    finally:
        rg._governor = None


def test_pl18_the_reserve_follows_the_declared_answer_model_only():
    rg = _open()[_RG]
    gov, _w, _e = _governor(rg)
    gov.note_answer_model("big")
    assert _ask(rg, gov, "other", 1024, caller="titler").admitted          # a titles call between turns
    assert _ask(rg, gov, "bridge", permitted=True).num_gpu == 0           # the reserve is still the big one's
    gov.note_answer_model("answer2")                                      # a new answer model, small
    assert _ask(rg, gov, "bridge", permitted=True).num_gpu is None


def test_pl19_processor_disabled_gives_todays_decisions_field_for_field():
    rg = _open()[_RG]
    cases = (
        ([_ps("old", 4.0, expires_in=-4000.0)], "bridge", None),
        ([], "bridge", None),
        ([_ps("big", 6.6, 14.0, ctx=16384)], "enc", None),
        ([_ps("big", 6.6, 14.0, ctx=16384)], "bridge", 8192),
    )
    for loaded, model, ctx in cases:
        off = _config(rg, processor_enabled=False)
        today, _w, _e = _governor(rg, loaded, config=_config(rg, processor_enabled=False))
        expected = _fields(_ask(rg, today, model, ctx))
        gov, _w, _e = _governor(rg, loaded, config=off)
        gov.note_answer_model("big")
        assert _fields(_ask(rg, gov, model, ctx, permitted=True)) == expected, (model, loaded)


def test_pl19b_processor_disabled_sends_todays_request_bodies_and_keeps_the_batch(tmp_path, monkeypatch):
    rg, ib, http = _heads()
    gov, warmup, _e = _governor(rg, [_ps("enc", 0.6, ctx=2048)], config=_config(rg, processor_enabled=False))
    backend = ib.OllamaBackend(host="http://127.0.0.1:11434")
    decision = _ask(rg, gov, "enc", caller="index")            # a pass on an encoder the chat loaded
    _sent(rg, gov, backend, decision, lambda b: b.embed_many("enc", ["x"], timeout=5))
    body = http.bodies[-1][1]
    assert "keep_alive" not in body and "num_gpu" not in body.get("options", {})
    encoder = vectors.Encoder("enc", 4)
    engine, governor = _Encoder(), _ScopeGovernor(processor_enabled=False)
    monkeypatch.setattr(vectors, "_registry", lambda: types.SimpleNamespace(resolve_backend=lambda m: engine))
    monkeypatch.setattr(vectors, "_governor", lambda: governor)
    Indexer(_corpus(tmp_path / "c", 3)).embed(vectors.Embedder(encoder), batch=32, processor_texts=32)
    assert [len(c) for c in engine.calls] == [3] and governor.asked == [("index", False)]


def test_pl20_the_processor_block_parses_and_the_shipped_files_carry_it(tmp_path):
    rg = _open()[_RG]
    shipped = rg.load_config(source("config", "resource_governor.yaml"))
    assert shipped.processor_enabled is True and shipped.processor_card_share == 0.8
    raw = yaml.safe_load(Path(source("config", "resource_governor.yaml")).read_text(encoding="utf-8"))
    assert raw["processor"] == {"enabled": True, "card_share": 0.8, "max_cost_gb": 6.0}
    assert shipped.processor_max_cost_gb == 6.0
    bad = tmp_path / "rg.yaml"
    bad.write_text("processor:\n  enabled: false\n  card_share: 1.5\n  max_cost_gb: -1\n", encoding="utf-8")
    cfg = rg.load_config(bad)
    assert cfg.processor_enabled is False and cfg.processor_card_share == 0.8 and cfg.processor_max_cost_gb == 6.0
    myc = yaml.safe_load(Path(source("config", "mycelium.yaml")).read_text(encoding="utf-8"))
    assert myc["vectors"]["processor_texts"] == 32
    # The CHANGELOG says it, in the Added section, under these contracts.
    changelog = (Path(source("config")).parent.parent / "CHANGELOG.md").read_text(encoding="utf-8")
    added = changelog.split("### Added\n", 1)[1].split("\n### ", 1)[0]
    entry = " ".join(next((e for e in added.split("\n- ") if "PL1-PL83" in e), "").split())
    for said in ("processor", "num_gpu", "answer model", "processor.enabled: false", "owed",
                 "processor.max_cost_gb", "the bridge and the encoder", "after each pause", "one user",
                 "it is held", "the judge and the map's cards follow"):
        assert said in entry, (said, entry[:300])
    assert re.search(r"more than 32 texts waits", entry)
    for false in ("loads it first", "the judge, the map's cards"):
        assert false not in entry, false


# ---------------------------------------------------------------------------
# PL21-PL29 -- after the first review
# ---------------------------------------------------------------------------


def test_pl21_a_model_past_max_cost_or_of_unknown_cost_is_never_permitted():
    rg = _open()[_RG]
    gov, _w, _e = _governor(rg, [_ps("old", 4.5, expires_in=-4000.0)])
    for model in ("big", "unknown27"):
        today = _fields(_ask(rg, gov, model, 16384))
        asked = _ask(rg, gov, model, 16384, permitted=True)
        assert asked.num_gpu != 0 and _fields(asked) == today, model
        with gov._cache_lock:
            assert model not in gov._processor_state.names
    assert _ask(rg, gov, "bridge", permitted=True).num_gpu == 0      # 3.3 GiB: under 6


def test_pl22_the_reserve_is_exact_and_the_margin_is_not_the_engines_rule():
    rg = _open()[_RG]
    # 12 GiB free, a 7 GiB answer model away, a bridge of 3.4: 3.4 > 12 - 7 / 0.8 = 3.25: refused on the card.
    gov, warmup, _e = _governor(rg, config=_config(rg, capacity=12.0))
    gov.note_answer_model("ans7")
    assert _ask(rg, gov, "bridge34", permitted=True).num_gpu == 0
    assert _ask(rg, gov, "bridge32", permitted=True).num_gpu is None     # 3.2 <= 3.25 and <= 0.8 x 12
    # Resident, the first rule alone on the free room of the moment: 3.4 <= 0.8 x (12 - 7) = 4.0.
    _view(gov, warmup, _ps("ans7", 7.0, ctx=16384))
    assert _ask(rg, gov, "bridge34", permitted=True).num_gpu is None
    # The card's 0.5 GiB margin is the governor's, not the engine's: 4.6 <= 0.8 x 6.0 on 6 GiB free.
    gov, warmup, _e = _governor(rg, [_ps("other", 2.0, ctx=1024)])
    assert _ask(rg, gov, "enc", permitted=True).num_gpu is None


def test_pl23_an_answer_model_resident_on_the_processor_is_unloaded_before_its_load():
    rg = _open()[_RG]
    gov, warmup, engine = _governor(rg, [_ps("big", 6.6, 14.0, ctx=16384)])
    decision = _ask(rg, gov, "bridge", 8192, permitted=True)
    _load(rg, gov, decision, {"num_ctx": 8192})
    _view(gov, warmup, _ps("big", 6.6, 14.0, ctx=16384), _ps("bridge", 0.0, 3.3, ctx=8192))
    gov.note_answer_model("bridge")
    before = warmup.polls
    answer = _ask(rg, gov, "bridge", 8192)
    assert engine.unloaded == ["bridge"] and warmup.polls - before >= 3
    assert answer.admitted and answer.num_gpu is None and answer.load_expected
    assert answer.ollama_layers({"num_ctx": 8192}) is None


def test_pl24_a_permitted_model_never_evicts_the_answer_model():
    rg = _open()[_RG]
    gov, warmup, engine = _governor(rg, [_ps("answer", 6.0, ctx=16384, expires_in=-4000.0)], ram_mb=6000.0)
    gov.note_answer_model("answer")
    snapshot = gov.get_snapshot_fast()
    assert [n for n, _i, _s in gov._evictable_candidates(snapshot)] == ["answer"]       # idle: today's candidate
    decision = _ask(rg, gov, "bridge", permitted=True)                   # neither the card nor the processor
    assert "answer" not in [n for n, _i, _s in gov._evictable_candidates(snapshot, "bridge")]
    assert not decision.admitted and not decision.conditional_on_eviction
    assert engine.unloaded == []


def test_pl25_a_large_pass_on_an_encoder_another_process_left_on_the_processor_waits_then_moves():
    rg = _open()[_RG]
    gov, warmup, _e = _governor(rg, [_ps("big", 6.6, 14.0, ctx=16384), _ps("enc", 0.0, 4.6, ctx=1024)])
    assert _ask(rg, gov, "enc", permitted=True).num_gpu == 0       # this process's question names it
    answer = _ask(rg, gov, "big", 16384)
    rg._governor = gov
    try:
        with rg.ticket_scope(answer):
            held = _pass(rg, gov, "enc")
        assert not held.admitted and held.reason == "background_held:processor_interactive"
    finally:
        rg._governor = None
    waits = _pass(rg, gov, "enc")
    assert not waits.admitted and waits.reason == "processor_index_waits_card"
    _view(gov, warmup, _ps("enc", 0.0, 4.6, ctx=1024))
    moved = _pass(rg, gov, "enc")
    assert moved.admitted and moved.placement == "card" and moved.ollama_layers({}) == moved.num_gpu > 0


def test_pl26_after_a_restart_a_call_sends_the_options_the_load_sent():
    rg, ib, http = _heads()
    backend = ib.OllamaBackend(host="http://127.0.0.1:11434")
    first, warmup, _e = _governor(rg, [_ps("big", 6.6, 14.0, ctx=16384)])
    first.plan_threads = lambda *a, **k: (8, 8, "plan")
    load = _ask(rg, first, "enc", permitted=True)
    _sent(rg, first, backend, load, lambda b: b.embed_many("enc", ["where"], timeout=5))
    # Another process (the command line), its governor new: no pin, no permitted name; the view alone says it.
    again, _w, _e = _governor(rg, [_ps("big", 6.6, 14.0, ctx=16384), _ps("enc", 0.0, 4.6, ctx=1024)])
    again.plan_threads = lambda *a, **k: (6, 6, "plan")
    call = _ask(rg, again, "enc", permitted=True)                  # the command line's question
    _sent(rg, again, backend, call, lambda b: b.embed_many("enc", ["where"], timeout=5))
    (_p1, loaded), (_p2, called) = http.bodies[-2:]
    assert loaded["options"] == called["options"] == {"num_gpu": 0}
    assert loaded.get("keep_alive") == called.get("keep_alive") == "30m"


def test_pl27_a_move_to_the_card_whose_load_fails_falls_back_to_the_request_without_layers(caplog):
    rg, ib, http = _heads(fail=lambda path, body: body.get("options", {}).get("num_gpu", 0) > 0)
    gov, warmup, _e = _governor(rg, [_ps("enc", 0.0, 4.6, ctx=1024)])
    backend = ib.OllamaBackend(host="http://127.0.0.1:11434")
    _ask(rg, gov, "enc", permitted=True)
    moved = _pass(rg, gov, "enc")
    assert moved.placement == "card"
    with caplog.at_level(logging.INFO):
        out = _sent(rg, gov, backend, moved, lambda b: b.embed_many("enc", ["a", "b"], timeout=5))
    assert out == [[0.5, 0.5], [0.5, 0.5]]
    sent = [body.get("options", {}).get("num_gpu") for path, body in http.bodies]
    assert sent == [moved.num_gpu, None]
    assert any("enc" in r.getMessage() and "layers" in r.getMessage() for r in caplog.records)


def test_pl28_a_ticketless_call_gets_the_residents_context_and_num_gpu_zero():
    rg, ib, http = _heads()
    gov, warmup, _e = _processor_resident(rg)
    backend = ib.OllamaBackend(host="http://127.0.0.1:11434")
    rg._governor = gov
    try:
        backend.generate("bridge", [{"role": "user", "content": "q"}], options={})
        backend.generate("bridge", [{"role": "user", "content": "q"}], options={"num_ctx": 4096})
    finally:
        rg._governor = None
    (_p, bare), (_q, named) = http.bodies[-2:]
    assert bare["options"]["num_ctx"] == 8192 and bare["options"]["num_gpu"] == 0
    assert named["options"]["num_ctx"] == 4096                   # a context the call names stays its own


def test_pl29a_m2_a_new_background_load_on_the_processor_waits_for_the_interactive_calls():
    rg = _open()[_RG]
    gov, warmup, _e = _governor(rg, [_ps("big", 6.6, 14.0, ctx=16384)])
    named = _ask(rg, gov, "bridge", permitted=True)                  # the bridge declared the name
    assert named.num_gpu == 0
    gov.end_pending_load(named.ticket_id)                          # its call never left
    answer = _ask(rg, gov, "big", 16384)
    rg._governor = gov
    try:
        with rg.ticket_scope(answer):
            held = _ask(rg, gov, "bridge", 8192, caller="librarian")
        assert not held.admitted and held.reason == "background_held:processor_interactive"
    finally:
        rg._governor = None
    assert _ask(rg, gov, "bridge", 8192, caller="librarian").num_gpu == 0


def test_pl29b_m3_g4_never_reloads_a_resident():
    rg = _open()[_RG]
    gov, warmup, _e = _governor(rg, [_ps("big", 6.6, 14.0, ctx=16384)])
    _ask(rg, gov, "bridge", permitted=True)
    _ask(rg, gov, "bridge", 16384, caller="librarian")             # asked once, larger than what is loaded
    _view(gov, warmup, _ps("big", 6.6, 14.0, ctx=16384), _ps("bridge", 0.0, 3.3, ctx=8192))
    held = _ask(rg, gov, "bridge", permitted=True)
    assert held.num_ctx == 8192 and not held.load_expected


def test_pl29c_m4_an_answer_model_of_unknown_cost_reserves_the_whole_room():
    rg = _open()[_RG]
    gov, _w, _e = _governor(rg)
    assert _ask(rg, gov, "bridge", permitted=True).num_gpu is None
    gov.note_answer_model("unknown27")
    assert _ask(rg, gov, "bridge", permitted=True).num_gpu == 0


def test_pl29d_m5_the_move_to_the_card_weighs_the_engines_rule_without_the_margin():
    rg = _open()[_RG]
    for model, moves in (("enc62", True), ("enc65", False)):        # 0.8 x 8 = 6.4; with the margin, 6.0
        gov, _w, _e = _governor(rg, [_ps(model, 0.0, 6.4, ctx=1024)], config=_config(rg, processor_max_cost_gb=8.0))
        _ask(rg, gov, model, permitted=True)
        decision = _pass(rg, gov, model)
        assert decision.admitted is moves and (decision.placement == "card") is moves, model


def test_pl29e_m7_the_answer_models_context_is_the_interactive_class_s():
    rg = _open()[_RG]
    gov, _w, _e = _governor(rg, config=_config(rg, kv_coefficient=0.1))
    turn = _ask(rg, gov, "answer2", 16384)                         # the turn's: 1.0 + 1.6 GiB of KV
    assert turn.admitted
    gov.end_pending_load(turn.ticket_id)                           # the background loads on its own after it
    titles = _ask(rg, gov, "answer2", 4096, caller="titler")       # a background call's: 1.0 + 0.4
    assert titles.admitted and titles.num_ctx == 4096
    gov.note_answer_model("answer2")
    # 2.6 / 0.8 = 3.25 reserved: 5.5 > 8 - 3.25; at the background's context it would fit (5.5 <= 6.25).
    assert _ask(rg, gov, "mid", permitted=True).num_gpu == 0


def test_pl29f_m14_only_the_answer_models_load_takes_the_card_back():
    rg = _open()[_RG]
    gov, warmup, engine = _governor(rg)
    _load(rg, gov, _ask(rg, gov, "enc", permitted=True))
    _load(rg, gov, _ask(rg, gov, "other", 1024, caller="librarian"))
    _view(gov, warmup, _ps("enc", 4.6, ctx=1024, expires_in=1790.0), _ps("other", 1.0, ctx=1024, expires_in=1790.0))
    gov.note_answer_model("big")
    decision = _ask(rg, gov, "mid", 4096)                          # not the answer model
    assert engine.unloaded == [] and not decision.conditional_on_eviction


# ---------------------------------------------------------------------------
# PL30-PL38 -- after the second review
# ---------------------------------------------------------------------------


def test_pl30_the_answer_model_in_ram_alone_is_unloaded_only_when_the_rule_put_it_there_with_room():
    rg = _open()[_RG]
    # Ollama left the 27B in RAM alone (the card full of another program's memory): never unloaded, turn after turn.
    gov, warmup, engine = _governor(rg, [_ps("big", 0.0, 14.0, ctx=16384)])
    gov.note_answer_model("big")
    for _turn in (1, 2):
        decision = _ask(rg, gov, "big", 16384)
        assert decision.admitted and not decision.load_expected and engine.unloaded == []
    # The rule put the bridge on the processor, then a turn declared it; the card full: it stays where it is.
    gov, warmup, engine = _governor(rg, [_ps("old", 7.6, ctx=4096)])
    placed = _ask(rg, gov, "bridge", 8192, permitted=True)
    assert placed.num_gpu == 0
    _load(rg, gov, placed, {"num_ctx": 8192})
    _view(gov, warmup, _ps("old", 7.6, ctx=4096), _ps("bridge", 0.0, 3.3, ctx=8192))
    gov.note_answer_model("bridge")
    held = _ask(rg, gov, "bridge", 8192)
    assert engine.unloaded == [] and held.admitted and not held.load_expected and held.num_gpu is None


def test_pl31_the_take_back_claims_the_room_it_frees_and_an_unreadable_view_waits_a_second(caplog):
    rg = _open()[_RG]
    gov, warmup, engine = _governor(rg)
    _load(rg, gov, _ask(rg, gov, "enc", permitted=True))
    _view(gov, warmup, _ps("enc", 4.6, ctx=1024, expires_in=1790.0))
    gov.note_answer_model("big")
    seen, real = {}, warmup.get_loaded_models

    def poll():
        models = real()
        if "mid" not in seen and all(m.name != "enc" for m in models):
            seen["mid"] = None                     # set first: the admission below reads the view again
            seen["mid"] = gov.admit("mid", 4096, caller="librarian")
        return models

    warmup.get_loaded_models = poll
    answer = _ask(rg, gov, "big", 16384)
    assert engine.unloaded == ["enc"] and answer.admitted
    assert seen["mid"] is not None and not seen["mid"].admitted       # the room it freed was the answer model's
    # The engine's ps cannot be read: about a second, said, not the whole wait.
    gov, warmup, engine = _governor(rg)
    _load(rg, gov, _ask(rg, gov, "enc", permitted=True))
    _view(gov, warmup, _ps("enc", 4.6, ctx=1024, expires_in=1790.0))
    gov.note_answer_model("big")
    warmup.get_loaded_models = lambda: None
    started = time.monotonic()
    with caplog.at_level(logging.INFO):
        _ask(rg, gov, "big", 16384)
    assert time.monotonic() - started < 3.0
    assert any("enc" in r.getMessage() and "cannot be read" in r.getMessage() for r in caplog.records)


def test_pl32_a_model_never_permitted_in_ram_alone_is_told_nothing():
    rg = _open()[_RG]
    gov, _w, _e = _governor(rg, [_ps("big", 6.6, 14.0, ctx=16384), _ps("other", 0.0, 1.0, ctx=2048)])
    decision = _ask(rg, gov, "other", 2048, caller="direct")
    assert decision.admitted and decision.num_gpu is None and decision.keep_alive is None
    assert decision.ollama_layers({"num_ctx": 2048}) is None


def test_pl33_max_cost_reads_the_whole_cost_and_an_unknown_cost_refuses_that_call_only():
    rg = _open()[_RG]
    gov, _w, _e = _governor(rg, [_ps("huge", 4.0, 14.0, ctx=16384)])      # split: 4 of its 14 GiB on the card
    assert gov._processor_permitted("huge", True) is False
    gov, _w, _e = _governor(rg)
    assert gov._processor_permitted("bridge", True) is True
    gov.resolve_weights_override = lambda model: None
    gov.estimate_model_vram_gb = lambda *a, **k: (None, "unknown")
    assert gov._processor_permitted("bridge", True) is False
    with gov._cache_lock:
        assert "bridge" in gov._processor_state.names                     # the bridge declared it before


def test_pl34_the_retry_without_layers_follows_a_load_failure_only_within_the_calls_deadline():
    import httpx

    failures = (
        ("timeout", lambda request: (_ for _ in ()).throw(httpx.ReadTimeout("read timed out", request=request))),
        ("connection", lambda request: (_ for _ in ()).throw(httpx.ConnectError("refused", request=request))),
        ("bad request", lambda request: httpx.Response(400, json={"error": "invalid options"})),
        ("busy", lambda request: httpx.Response(503, json={"error": "server busy"})),
    )
    for name, first in failures:
        rg, ib, http = _heads()
        answer, calls = http._answer, []

        def handler(request, first=first, answer=answer, calls=calls):
            calls.append(request)
            return first(request) if len(calls) == 1 else answer(request)

        http.transport.handler = handler
        gov, warmup, _e = _governor(rg, [_ps("enc", 0.0, 4.6, ctx=1024)])
        _ask(rg, gov, "enc", permitted=True)
        backend = ib.OllamaBackend(host="http://127.0.0.1:11434")
        moved = _pass(rg, gov, "enc")
        assert moved.placement == "card"
        with pytest.raises(Exception):
            _sent(rg, gov, backend, moved, lambda b: b.embed_many("enc", ["a"], timeout=5))
        assert len(calls) == 1, name
    # A load failure: once more without the count, within what is left of the call's deadline.
    rg, ib, http = _heads(fail=lambda path, body: body.get("options", {}).get("num_gpu", 0) > 0)
    gov, warmup, _e = _governor(rg, [_ps("enc", 0.0, 4.6, ctx=1024)])
    _ask(rg, gov, "enc", permitted=True)
    backend = ib.OllamaBackend(host="http://127.0.0.1:11434")
    asked, client = [], backend._embed_client
    backend._embed_client = lambda timeout: (asked.append(timeout), client(timeout))[1]
    _sent(rg, gov, backend, _pass(rg, gov, "enc"), lambda b: b.embed_many("enc", ["a"], timeout=5))
    assert len(asked) == 2 and asked[0] == 5 and 0 < asked[1] < 5


def test_pl35_the_cards_and_the_judge_follow_the_residents_placement():
    rg = _open()[_RG]
    gov, warmup, _e = _processor_resident(rg)                  # the 27B on the card, the bridge on the processor
    for loaded in ((_ps("big", 6.6, 14.0, ctx=16384), _ps("bridge", 0.0, 3.3, ctx=8192)),
                   (_ps("bridge", 0.0, 3.3, ctx=8192),)):
        _view(gov, warmup, *loaded)
        cards = _ask(rg, gov, "bridge", caller="index")          # the map's cards: a chat call by the caller index
        assert cards.admitted and cards.num_gpu == 0 and cards.placement == "cpu", loaded


def test_pl36_a_permitted_model_neither_the_card_nor_the_processor_holds_is_held_beside_the_answer_model():
    rg = _open()[_RG]
    gov, _w, engine = _governor(rg, [_ps("answer", 6.0, ctx=16384)], ram_mb=6000.0)
    gov.note_answer_model("answer")
    decision = _ask(rg, gov, "bridge", permitted=True)
    assert not decision.admitted and decision.reason == "processor_held_no_room"
    assert not rg.refusal_is_final(decision)
    assert decision.num_gpu is None and not decision.partial_offload and engine.unloaded == []
    # The answer model away, the fallback is today's.
    gov, _w, _e = _governor(rg, [_ps("old", 4.5, expires_in=-4000.0)], ram_mb=6000.0)
    gov.note_answer_model("answer")
    assert _ask(rg, gov, "bridge", permitted=True).admitted


def test_pl37_a_ticketless_call_to_a_permitted_model_on_the_card_gets_the_residents_context():
    rg, ib, http = _heads()
    gov, warmup, _e = _governor(rg)
    decision = _ask(rg, gov, "bridge", 8192, permitted=True)
    assert decision.num_gpu is None                            # the card held it
    _load(rg, gov, decision, {"num_ctx": 8192})
    _view(gov, warmup, _ps("bridge", 3.3, ctx=8192))
    backend = ib.OllamaBackend(host="http://127.0.0.1:11434")
    rg._governor = gov
    try:
        backend.generate("bridge", [{"role": "user", "content": "q"}], options={})
    finally:
        rg._governor = None
    options = http.bodies[-1][1]["options"]
    assert options["num_ctx"] == 8192 and "num_gpu" not in options


def test_pl38a_n15_an_answer_model_already_on_the_card_takes_nothing_back():
    rg = _open()[_RG]
    gov, warmup, engine = _governor(rg)
    _load(rg, gov, _ask(rg, gov, "enc", permitted=True))
    _view(gov, warmup, _ps("enc", 4.6, ctx=1024, expires_in=1790.0), _ps("answer2", 1.0, ctx=1024))
    gov.note_answer_model("answer2")
    assert _ask(rg, gov, "answer2", 1024).admitted and engine.unloaded == []


def test_pl38b_n14_no_card_on_the_machine_takes_nothing_back():
    rg = _open()[_RG]
    gov, warmup, engine = _governor(rg, [_ps("bridge", 0.0, 3.3, ctx=8192)])
    gov.pin_layers("bridge", 0, 8192)                          # the rule had put it there
    gov.note_answer_model("bridge")
    gov.get_snapshot_fast().cards_absent = True                # the profile knows the machine has no card
    _ask(rg, gov, "bridge", 8192)
    assert engine.unloaded == []


def test_pl38c_n5_on_a_machine_without_a_card_nothing_reads_as_on_the_processor():
    rg = _open()[_RG]
    gov, warmup, _e = _governor(rg, [_ps("bridge", 0.0, 3.3, ctx=8192)], config=_config(rg, capacity=None))
    _ask(rg, gov, "bridge", 8192, permitted=True)
    held = _ask(rg, gov, "bridge", 8192, caller="librarian")
    assert held.admitted and held.num_gpu is None


def test_pl38d_n4_a_view_row_with_no_size_is_not_on_the_processor():
    rg = _open()[_RG]
    gov, warmup, _e = _governor(rg, [_ps("enc", 0.0, 0.0, ctx=1024)])  # a load the view shows with no size yet
    _ask(rg, gov, "enc", permitted=True)
    other = _ask(rg, gov, "answer2", 1024)
    rg._governor = gov
    try:
        with rg.ticket_scope(other):
            passed = _pass(rg, gov, "enc")
    finally:
        rg._governor = None
    assert passed.reason != "background_held:processor_interactive"


def test_pl38e_n7_a_load_on_the_processor_that_fails_is_never_sent_again_at_the_engines_placement():
    rg, ib, http = _heads(fail=lambda path, body: body.get("options", {}).get("num_gpu") == 0)
    gov, warmup, _e = _governor(rg, [_ps("big", 6.6, 14.0, ctx=16384)])
    backend = ib.OllamaBackend(host="http://127.0.0.1:11434")
    placed = _ask(rg, gov, "enc", permitted=True)
    assert placed.num_gpu == 0
    with pytest.raises(Exception):
        _sent(rg, gov, backend, placed, lambda b: b.embed_many("enc", ["a"], timeout=5))
    assert len(http.bodies) == 1


def test_pl38f_n10_the_answer_model_is_never_treated_as_placed_on_the_processor():
    rg = _open()[_RG]
    gov, warmup, _e = _governor(rg, [_ps("old", 7.6, ctx=4096)])
    placed = _ask(rg, gov, "bridge", 8192, permitted=True)
    _load(rg, gov, placed, {"num_ctx": 8192})
    _view(gov, warmup, _ps("old", 7.6, ctx=4096), _ps("bridge", 0.0, 3.3, ctx=8192))
    gov.note_answer_model("bridge")                            # still pinned there; the card has no room for it
    for caller in ("chat", "librarian"):
        held = _ask(rg, gov, "bridge", 8192, caller=caller)
        assert held.num_gpu is None and held.ollama_layers({"num_ctx": 8192}) is None, caller


def test_pl38g_n11_a_decision_on_the_processor_carries_no_thread_count():
    rg = _open()[_RG]
    gov, _w, _e = _processor_resident(rg)
    gov.pin_threads("bridge", 8, 8)                            # a count a call once sent of its own
    held = _ask(rg, gov, "bridge", 8192, caller="librarian")
    assert held.num_gpu == 0 and held.threads is None and held.threads_batch is None


# ---------------------------------------------------------------------------
# PL39-PL54 -- the mutant pass
# ---------------------------------------------------------------------------


def test_pl39_a_processor_block_that_is_no_mapping_is_said_an_absent_one_is_not(tmp_path, caplog):
    rg = _open()[_RG]
    bad, none = tmp_path / "bad.yaml", tmp_path / "none.yaml"
    bad.write_text("processor: 3\n", encoding="utf-8")
    none.write_text("offload:\n  enabled: true\n", encoding="utf-8")
    with caplog.at_level(logging.WARNING):
        assert rg.load_config(none).processor_enabled is True
    assert not [r for r in caplog.records if "processor is not a mapping" in r.getMessage()]
    with caplog.at_level(logging.WARNING):
        assert rg.load_config(bad).processor_card_share == 0.8
    assert [r for r in caplog.records if "processor is not a mapping" in r.getMessage()]


def test_pl40_a_thread_that_never_asked_inside_a_scope_is_no_embedding_pass():
    import threading

    rg = _open()[_RG]
    gov, _w, _e = _governor(rg, [_ps("big", 6.6, 14.0, ctx=16384)])
    named = _ask(rg, gov, "bridge", permitted=True)
    gov.end_pending_load(named.ticket_id)
    out = {}
    worker = threading.Thread(target=lambda: out.update(d=gov.admit("bridge", 8192, caller="librarian")))
    worker.start()
    worker.join()
    assert out["d"].admitted and out["d"].num_gpu == 0


def test_pl41_the_room_a_take_back_claimed_goes_back_when_no_load_follows():
    rg = _open()[_RG]
    gov, warmup, engine = _governor(rg, ram_mb=4500.0)        # no RAM for the answer model's split
    _load(rg, gov, _ask(rg, gov, "enc", permitted=True))
    _view(gov, warmup, _ps("enc", 4.6, ctx=1024, expires_in=1790.0))
    gov.note_answer_model("big")
    refused = _ask(rg, gov, "big", 16384)
    assert engine.unloaded == ["enc"] and not refused.admitted
    assert [p for p in gov.pending_loads() if p["model"] == "big"] == []
    with gov._cache_lock:
        assert not gov._processor_state.provisional
    # Admitted: its own load stands, the claim's ticket no longer kept.
    gov, warmup, engine = _governor(rg)
    _load(rg, gov, _ask(rg, gov, "enc", permitted=True))
    _view(gov, warmup, _ps("enc", 4.6, ctx=1024, expires_in=1790.0))
    gov.note_answer_model("big")
    assert _ask(rg, gov, "big", 16384).admitted
    assert [p["model"] for p in gov.pending_loads()] == ["big"]
    with gov._cache_lock:
        assert not gov._processor_state.provisional


def test_pl42_the_turn_beside_a_background_call_on_the_card_is_not_said_beside_the_processor(caplog):
    rg = _open()[_RG]
    gov, warmup, _e = _governor(rg, [_ps("other", 1.0, ctx=1024)])
    titles = _ask(rg, gov, "other", 1024, caller="titler")
    assert titles.admitted and titles.num_gpu is None
    rg._governor = gov
    try:
        with rg.ticket_scope(titles), caplog.at_level(logging.INFO):
            assert _ask(rg, gov, "answer2", 1024).admitted
    finally:
        rg._governor = None
    assert not [r for r in caplog.records if "beside a background call" in r.getMessage()]


def test_pl43_a_background_call_of_the_answer_model_takes_nothing_back():
    rg = _open()[_RG]
    gov, warmup, engine = _governor(rg)
    _load(rg, gov, _ask(rg, gov, "enc", permitted=True))
    _view(gov, warmup, _ps("enc", 4.6, ctx=1024, expires_in=1790.0))
    gov.note_answer_model("answer2")
    _ask(rg, gov, "answer2", 1024, caller="titler")
    assert engine.unloaded == []


def test_pl44_a_permitted_model_on_the_card_keeps_the_foregrounds_residence_another_does_not():
    rg = _open()[_RG]
    gov, warmup, _e = _governor(rg, keep_alive="45m")
    placed = _ask(rg, gov, "bridge", 8192, permitted=True)
    assert placed.num_gpu is None and placed.keep_alive == "45m"            # on the card, by the loop
    assert _ask(rg, gov, "other", 1024).keep_alive is None                  # nobody permitted it
    _load(rg, gov, placed, {"num_ctx": 8192})
    _view(gov, warmup, _ps("bridge", 3.3, ctx=8192))
    assert _ask(rg, gov, "bridge", 8192, caller="librarian").keep_alive == "45m"


def test_pl45_a_resident_on_the_processor_whose_context_the_view_does_not_give_loads_nothing_again():
    rg = _open()[_RG]
    gov, warmup, _e = _processor_resident(rg)
    _view(gov, warmup, _ps("big", 6.6, 14.0, ctx=16384), _ps("bridge", 0.0, 3.3, ctx=None))
    gov.note_answer_model("ans7")                              # away: its room leaves the card none
    held = _ask(rg, gov, "bridge", permitted=True)
    assert held.admitted and not held.load_expected


def test_pl46_an_embedding_pass_of_an_encoder_not_loaded_is_never_placed_on_the_processor():
    rg = _open()[_RG]
    gov, warmup, _e = _governor(rg, [_ps("big", 6.6, 14.0, ctx=16384)])
    named = _ask(rg, gov, "enc", permitted=True)
    gov.end_pending_load(named.ticket_id)
    passed = _pass(rg, gov, "enc")
    assert not passed.admitted and passed.num_gpu != 0


def test_pl47_the_bounds_are_at_most_and_a_cost_of_zero_is_none():
    rg = _open()[_RG]
    # 6.0 = 0.75 x 8 free and = 8 - 1.5 / 0.75: on the card at both bounds at once.
    gov, _w, _e = _governor(rg, config=_config(rg, processor_card_share=0.75))
    gov.note_answer_model("ans15")
    assert _ask(rg, gov, "answer", permitted=True).num_gpu is None
    with gov._cache_lock:
        assert "answer" in gov._processor_state.names                     # 6.0 GiB: at the cost bound itself
    assert gov._processor_permitted("zero", True) is False
    # The RAM: 3.5 GiB free above the 4 GiB reserve holds a model of 3.5 on the processor.
    gov, _w, _e = _governor(rg, [_ps("old", 7.0, ctx=1024)], ram_mb=7680.0)
    assert _ask(rg, gov, "m35", permitted=True).num_gpu == 0


def test_pl48_a_decision_on_the_processor_reports_no_layer_and_its_cost():
    rg = _open()[_RG]
    gov, _w, _e = _governor(rg, [_ps("big", 6.6, 14.0, ctx=16384)])
    placed = _ask(rg, gov, "odd", permitted=True)
    assert placed.num_gpu == 0 and placed.gpu_layers == 0 and placed.vram_cost_gb == 0.0
    assert placed.cost_gb == placed.ram_cost_gb == 3.142


def test_pl49_a_placement_another_claim_overtook_is_refused_and_every_placement_is_in_the_ring():
    rg = _open()[_RG]
    gov, _w, _e = _governor(rg, [_ps("big", 6.6, 14.0, ctx=16384)])
    placed = _ask(rg, gov, "bridge", 8192, permitted=True)
    assert placed.num_gpu == 0
    row = gov._store.recent_decisions(1)[0]
    assert row["model"] == "bridge" and row["decision"] == "admit" and row["admitted_ctx"] == 8192
    gov.end_pending_load(placed.ticket_id)
    gov._claim_load = lambda *a, **k: False
    overtaken = _ask(rg, gov, "bridge", 8192, caller="librarian")
    assert not overtaken.admitted and overtaken.reason == "background_pending_changed"


def test_pl50_only_a_permitted_model_spares_the_answer_model():
    rg = _open()[_RG]
    gov, _w, _e = _governor(rg, [_ps("answer", 6.0, ctx=16384, expires_in=-4000.0)])
    gov.note_answer_model("answer")
    _ask(rg, gov, "bridge", permitted=True)
    snapshot = gov.get_snapshot_fast()
    assert [n for n, _i, _s in gov._evictable_candidates(snapshot, "other")] == ["answer"]
    assert [n for n, _i, _s in gov._evictable_candidates(snapshot, "bridge")] == []


def test_pl51_the_whole_cost_from_the_file_the_residents_size_or_past_a_row_with_no_size():
    rg = _open()[_RG]
    for loaded, estimate in (((), (3.0, "file")),                          # not resident: the file's figure
                             ((_ps("lite", 0.5, 3.3),), (0.5, "observed")),  # split: its whole size, not its VRAM
                             ((_ps("lite", 0.0, 0.0),), (3.0, "file"))):     # a row with no size yet: the file's
        gov, _w, _e = _governor(rg, list(loaded))
        gov.estimate_model_vram_gb = lambda *a, estimate=estimate, **k: estimate
        assert gov._processor_permitted("lite", True) is True, loaded


def test_pl52_a_name_whose_cost_passed_the_bound_loses_its_permission():
    rg = _open()[_RG]
    gov, _w, _e = _governor(rg, [_ps("old", 4.5, expires_in=-4000.0)])
    assert gov._processor_permitted("bridge", True) is True
    gov._config.weights_override_models["bridge"] = 14.0
    assert gov._processor_permitted("bridge", True) is False
    assert gov._processor_permitted("bridge", False) is False


def test_pl53_the_answer_models_room_is_priced_at_its_own_interactive_context():
    rg = _open()[_RG]
    gov, _w, _e = _governor(rg, config=_config(rg, kv_coefficient=0.1))
    turn = _ask(rg, gov, "answer2", 16384)                          # 1.0 + 1.6 GiB of KV
    gov.end_pending_load(turn.ticket_id)
    other = _ask(rg, gov, "other", 4096)                            # another model's turn, later
    gov.end_pending_load(other.ticket_id)
    gov.note_answer_model("answer2")
    assert _ask(rg, gov, "mid", permitted=True).num_gpu == 0        # 5.5 > 8 - 2.6 / 0.8


def test_pl54_the_answer_models_room_none_resident_away_unreadable_or_card_share_zero():
    rg = _open()[_RG]
    # No answer model: 3.1 <= 0.8 x 4 on the 4 GiB a busy resident leaves.
    gov, warmup, _e = _governor(rg, [_ps("old", 4.0, ctx=1024, expires_in=1790.0)])
    assert _ask(rg, gov, "m31", permitted=True).num_gpu is None
    # The answer model resident: the same room, nothing more kept.
    gov.note_answer_model("old")
    assert _ask(rg, gov, "m31", permitted=True).num_gpu is None
    # Away, whatever else is resident: 3.3 > 6 - 7 / 0.8.
    gov, _w, _e = _governor(rg, [_ps("other", 2.0, ctx=1024, expires_in=1790.0)])
    gov.note_answer_model("ans7")
    assert _ask(rg, gov, "bridge", permitted=True).num_gpu == 0
    # Its cost unreadable: the whole card kept.
    gov, _w, _e = _governor(rg)
    gov.note_answer_model("answer2")

    def unreadable(*_a, **_k):
        raise OSError("the model's file is gone")

    gov._load_cost_gb = unreadable
    assert _ask(rg, gov, "bridge", permitted=True).num_gpu == 0
    # card_share 0: nothing goes on the card, and nothing fails.
    gov, _w, _e = _governor(rg, config=_config(rg, processor_card_share=0.0))
    gov.note_answer_model("answer2")
    assert _ask(rg, gov, "bridge", permitted=True).num_gpu == 0


def test_pl55_a_load_failure_is_the_engines_500_that_says_so():
    _rg, ib, _http = _heads()

    def failure(status, error):
        exc = RuntimeError(error)
        exc.status_code, exc.error = status, error
        return exc

    assert ib._load_failure(failure(500, "llama runner process has terminated: cudaMalloc failed")) is True
    assert ib._load_failure(failure(500, "template: chat:1: unexpected EOF")) is False
    assert ib._load_failure(failure(400, "model requires more system memory than is available")) is False
    assert ib._load_failure(RuntimeError("out of memory")) is False


def test_pl56_a_ticketless_call_keeps_its_options_and_gets_the_residents_context():
    rg, ib, http = _heads()
    gov, warmup, _e = _processor_resident(rg)
    backend = ib.OllamaBackend(host="http://127.0.0.1:11434")
    rg._governor = gov
    try:
        backend.generate("bridge", [{"role": "user", "content": "q"}], options={"temperature": 0.0})
        backend.generate("bridge", [{"role": "user", "content": "q"}], options=None)
    finally:
        rg._governor = None
    (_p, named), (_q, bare) = http.bodies[-2:]
    assert named["options"]["temperature"] == 0.0 and named["options"]["num_ctx"] == 8192
    assert bare["options"]["num_ctx"] == 8192
    assert ib._with_resident_ctx({"temperature": 0.0}, types.SimpleNamespace(resident_ctx=True, num_ctx=None)) == {
        "temperature": 0.0}


def test_pl57_the_retry_twice_refused_with_no_deadline_or_a_deadline_already_spent():
    import httpx

    # Refused twice: the engine's own error comes back.
    rg, ib, http = _heads(fail=lambda path, body: True)
    gov, warmup, _e = _governor(rg, [_ps("enc", 0.0, 4.6, ctx=1024)])
    _ask(rg, gov, "enc", permitted=True)
    backend = ib.OllamaBackend(host="http://127.0.0.1:11434")
    with pytest.raises(Exception) as raised:
        _sent(rg, gov, backend, _pass(rg, gov, "enc"), lambda b: b.embed_many("enc", ["a"], timeout=5))
    assert "cudaMalloc" in str(raised.value) and len(http.bodies) == 2
    # No deadline: retried all the same.
    rg, ib, http = _heads(fail=lambda path, body: body.get("options", {}).get("num_gpu", 0) > 0)
    gov, warmup, _e = _governor(rg, [_ps("enc", 0.0, 4.6, ctx=1024)])
    _ask(rg, gov, "enc", permitted=True)
    backend = ib.OllamaBackend(host="http://127.0.0.1:11434")
    assert _sent(rg, gov, backend, _pass(rg, gov, "enc"), lambda b: b.embed_many("enc", ["a"])) == [[0.5, 0.5]]
    # The deadline spent by the failed load: not sent again.
    rg, ib, http = _heads()
    answer = http._answer

    def slow(request):
        time.sleep(0.15)
        http.bodies.append(("/api/embed", {}))
        return httpx.Response(500, json={"error": "llama runner process has terminated: cudaMalloc failed"})

    http.transport.handler = slow
    gov, warmup, _e = _governor(rg, [_ps("enc", 0.0, 4.6, ctx=1024)])
    _ask(rg, gov, "enc", permitted=True)
    backend = ib.OllamaBackend(host="http://127.0.0.1:11434")
    with pytest.raises(Exception):
        _sent(rg, gov, backend, _pass(rg, gov, "enc"), lambda b: b.embed_many("enc", ["a"], timeout=0.1))
    assert len(http.bodies) == 1 and answer is not None


def test_pl58_a_bridge_given_its_asker_keeps_it_as_it_is():
    from opti_oignon.mycelium import bridge

    own = types.SimpleNamespace(ask=lambda *a, **k: "words")
    made = bridge.Bridge(types.SimpleNamespace(model="m", timeout_s=5.0), asker=own)
    assert made.asker is own and not hasattr(own, "processor")


def test_pl59_the_indexers_bound_none_named_nothing_on_the_processor_one_text_under_it_on_the_scope(tmp_path,
                                                                                                    monkeypatch):
    encoder = vectors.Encoder("enc", 4)
    engine, governor = _Encoder(), _ScopeGovernor()
    monkeypatch.setattr(vectors, "_registry", lambda: types.SimpleNamespace(resolve_backend=lambda m: engine))
    monkeypatch.setattr(vectors, "_governor", lambda: governor)
    Indexer(_corpus(tmp_path / "a", 1)).embed(vectors.Embedder(encoder), batch=32)
    assert governor.asked == [("index", False)]
    governor.asked.clear()
    Indexer(_corpus(tmp_path / "b", 1)).embed(vectors.Embedder(encoder), batch=32, processor_texts=32)
    assert governor.asked == [("index", True)]


def test_pl60_processor_texts_32_when_unnamed_its_range_accepted_outside_refused(tmp_path):
    shipped = yaml.safe_load(Path(source("config", "mycelium.yaml")).read_text(encoding="utf-8"))

    def settings(value):
        raw = dict(shipped)
        raw["vectors"] = {k: v for k, v in shipped["vectors"].items() if k != "processor_texts"}
        if value is not None:
            raw["vectors"]["processor_texts"] = value
        path = tmp_path / f"m{value}.yaml"
        path.write_text(yaml.safe_dump(raw), encoding="utf-8")
        return vectors.load_settings(path)

    assert settings(None).processor_texts == 32
    for value in (0, vectors.MAX_PROCESSOR_TEXTS):
        assert settings(value).processor_texts == value
    for value in (-1, vectors.MAX_PROCESSOR_TEXTS + 1):
        with pytest.raises(vectors.VectorError, match="processor_texts is a count from 0 to 100000"):
            settings(value)


class _FlagGovernor(_ScopeGovernor):
    def admit(self, model, requested_ctx=None, caller="chat", **_kw):
        from opti_oignon import resource_governor

        self.asked.append((caller, resource_governor._processor_asked(), resource_governor._processor_embedding()))
        return _Decision()


def test_pl61_through_the_package_a_question_asks_a_pass_embeds_the_cards_and_the_judge_do_neither(tmp_path,
                                                                                                  monkeypatch):
    from opti_oignon.mycelium import rerank

    encoder = vectors.Encoder("enc", 4)
    engine, governor = _Encoder(), _FlagGovernor()
    said = types.SimpleNamespace(content="yes")
    chat = types.SimpleNamespace(name="ollama", forwards_requests=False, endpoint=lambda: "http://127.0.0.1:11434",
                                 generate=lambda *a, **k: said, embed_many=engine.embed_many)
    monkeypatch.setattr(vectors, "_registry", lambda: types.SimpleNamespace(resolve_backend=lambda m: chat))
    monkeypatch.setattr(vectors, "_governor", lambda: governor)
    Indexer(_corpus(tmp_path / "a", 2)).embed(vectors.Embedder(encoder), batch=32, processor_texts=1)
    vectors.Embedder(encoder).query("where")
    rerank.Reranker(types.SimpleNamespace(model="m", timeout_s=5.0)).asker.ask("q", 4)
    from opti_oignon.mycelium import bridge

    bridge.Asker("m", 5.0, caller="index").ask("q", 4)          # the map's cards' asker
    assert governor.asked == [("index", False, True), ("chat", True, False), ("chat", False, False),
                              ("index", False, False)]


def test_pl62_the_rules_price_the_whole_cost_its_kv_included():
    rg = _open()[_RG]
    kv = _config(rg, kv_coefficient=0.5)                        # 0.5 GiB per 1 024 tokens
    # The card: 3.3 + 3.0 of KV = 6.3 <= 0.8 x 8, but > 8 - 1.5 / 0.8.
    gov, _w, _e = _governor(rg, config=kv)
    gov.note_answer_model("ans15")
    assert _ask(rg, gov, "bridge", 6144, permitted=True).num_gpu == 0
    # The card's first rule alone, nothing evictable: 3.3 <= 0.8 x 5, but 3.3 + 1.0 > 4.0: the processor.
    gov, _w, _e = _governor(rg, [_ps("old", 3.0, ctx=1024, expires_in=1790.0)], config=_config(rg, kv_coefficient=0.5))
    assert _ask(rg, gov, "bridge", 2048, permitted=True).num_gpu == 0
    # The RAM: 3.3 + 2.0 > 4.0 free above the reserve: not on the processor.
    gov, _w, _e = _governor(rg, [_ps("old", 7.0, ctx=1024, expires_in=1790.0)], ram_mb=8192.0,
                            config=_config(rg, kv_coefficient=0.5))
    assert _ask(rg, gov, "bridge", 4096, permitted=True).num_gpu != 0
    # The RAM unreadable: no placement on the processor, and no failure.
    gov, _w, _e = _governor(rg, [_ps("old", 7.0, ctx=1024, expires_in=1790.0)], ram_mb=0.0)
    assert _ask(rg, gov, "bridge", permitted=True).num_gpu != 0


def test_pl63_a_resident_whose_total_the_engine_does_not_say_is_priced_by_no_vram_part():
    rg = _open()[_RG]
    gov, _w, _e = _governor(rg, [_ps("lite", 2.0, total_gb=0.0)])
    gov.resolve_weights_override = lambda model: None
    gov.estimate_model_vram_gb = lambda *a, **k: (2.0, "observed")
    assert gov._processor_permitted("lite", True) is False


def test_pl64_an_answer_model_admitted_before_keeps_a_finite_room():
    rg = _open()[_RG]
    gov, _w, _e = _governor(rg)
    turn = _ask(rg, gov, "answer2", 1024)
    gov.end_pending_load(turn.ticket_id)
    gov.note_answer_model("answer2")
    assert _ask(rg, gov, "bridge", permitted=True).num_gpu is None    # 3.3 <= 8 - 1.0 / 0.8


def test_pl65_an_answer_model_pinned_there_but_not_loaded_is_not_unloaded():
    rg = _open()[_RG]
    gov, _w, engine = _governor(rg)
    gov.pin_layers("bridge", 0, 8192)
    gov.note_answer_model("bridge")
    _ask(rg, gov, "bridge", 8192)
    assert engine.unloaded == []


def test_pl66_a_splits_pin_of_one_layer_is_not_the_processors():
    rg = _open()[_RG]
    gov, _w, _e = _governor(rg)
    gov.pin_layers("bridge", 1, 8192)
    assert gov._on_processor("bridge", gov.get_snapshot_fast()) is False
    gov.pin_layers("bridge", 0, 8192)
    assert gov._on_processor("bridge", gov.get_snapshot_fast()) is True


def test_pl67_a_permitted_model_the_card_held_with_no_expiry_then_lost(caplog):
    rg = _open()[_RG]
    gov, warmup, _e = _governor(rg)
    _load(rg, gov, _ask(rg, gov, "other", permitted=True))
    unknown = _ps("other", 1.0, ctx=1024)
    unknown.expires_at = None
    _view(gov, warmup, unknown)
    with caplog.at_level(logging.WARNING):
        _view(gov, warmup)
    with gov._cache_lock:
        assert not gov._processor_state.forced
    assert not caplog.records


def test_pl68_the_wait_for_a_departure_as_soon_as_seen_or_said_after_it_at_its_pace(caplog):
    rg = _open()[_RG]
    gov, warmup, engine = _governor(rg)
    _load(rg, gov, _ask(rg, gov, "enc", permitted=True))
    _view(gov, warmup, _ps("enc", 4.6, ctx=1024, expires_in=1790.0))
    gov.note_answer_model("big")
    started = time.monotonic()
    _ask(rg, gov, "big", 16384)
    assert engine.unloaded == ["enc"] and time.monotonic() - started < 2.0
    # Never seen gone: the wait ends at its bound, said, the view read at its pace.
    rg._DEPARTURE_WAIT_S = 0.3
    gov, warmup, engine = _governor(rg)
    _load(rg, gov, _ask(rg, gov, "enc", permitted=True))
    _view(gov, warmup, _ps("enc", 4.6, ctx=1024, expires_in=1790.0))
    engine.warmup = None                                       # the engine answers, the model stays
    gov.note_answer_model("big")
    before = warmup.polls
    with caplog.at_level(logging.INFO):
        _ask(rg, gov, "big", 16384)
    assert warmup.polls - before <= 20
    assert any("still shown loaded" in r.getMessage() for r in caplog.records)


def test_pl69_the_move_to_the_card_waits_without_a_capacity_or_beside_another_program_and_moves_at_the_bound():
    rg = _open()[_RG]
    gov, warmup, _e = _governor(rg, [_ps("enc", 0.0, 4.6, ctx=1024)], config=_config(rg, capacity=None))
    gov.pin_layers("enc", 0, 1024)
    waits = _pass(rg, gov, "enc")
    assert not waits.admitted and waits.reason == "processor_index_waits_card"
    gov, warmup, _e = _governor(rg, [_ps("enc", 0.0, 4.6, ctx=1024)])
    _ask(rg, gov, "enc", permitted=True)
    gov.get_snapshot_fast().vram_others_gb = 4.0               # another program's memory on the card
    assert _pass(rg, gov, "enc").reason == "processor_index_waits_card"
    gov, warmup, _e = _governor(rg, [_ps("enc64", 0.0, 6.4, ctx=1024)], config=_config(rg, processor_max_cost_gb=8.0))
    _ask(rg, gov, "enc64", permitted=True)
    assert _pass(rg, gov, "enc64").placement == "card"           # 6.4 = 0.8 x 8


def test_pl70_the_move_to_the_card_its_layers_cost_ring_and_log_and_overtaken_refused(caplog):
    rg = _open()[_RG]
    gov, warmup, _e = _governor(rg, [_ps("big", 6.6, 14.0, ctx=16384), _ps("odd", 0.0, 3.1416, ctx=1024)])
    _ask(rg, gov, "odd", permitted=True)
    waits = _pass(rg, gov, "odd")
    assert waits.cost_gb == 3.142 and gov._store.recent_decisions(1)[0]["reason"] == "processor_index_waits_card"
    _view(gov, warmup, _ps("odd", 0.0, 3.1416, ctx=1024))
    gov.tensor_table = lambda model, engine=None: types.SimpleNamespace(blocks=list(range(36)))
    with caplog.at_level(logging.INFO):
        moved = _pass(rg, gov, "odd")
    assert moved.num_gpu == 37 and moved.cost_gb == 3.142
    assert gov._store.recent_decisions(1)[0]["reason"] == "processor_to_card"
    assert any("moves from the processor to the card" in r.getMessage() for r in caplog.records)
    gov.end_pending_load(moved.ticket_id)
    gov._claim_load = lambda *a, **k: False
    overtaken = _pass(rg, gov, "odd")
    assert overtaken.admitted is False and overtaken.reason == "background_pending_changed"
    assert gov._store.recent_decisions(1)[0]["reason"] == "background_pending_changed"


def test_pl71_a_splits_layer_count_is_no_placement_of_the_processors():
    rg, ib, _http = _heads()
    split = rg.AdmissionDecision(admitted=True, model="m", num_ctx=4096, num_gpu=12, num_parallel=1)
    split.gpu_share, split.placement = 0.4, "split:12"
    assert ib._placed(split) is False
    assert ib._placed(types.SimpleNamespace(num_gpu=True, placement=None)) is False
    assert ib._placed(types.SimpleNamespace(num_gpu=0, placement="cpu")) is True


def test_pl72_a_take_back_followed_by_no_load_gives_its_claim_back():
    rg = _open()[_RG]
    gov, warmup, engine = _governor(rg, [_ps("big", 0.0, 14.0, ctx=16384)])   # Ollama left it in RAM
    _load(rg, gov, _ask(rg, gov, "other", 1024, caller="librarian"))          # a background guest on the card
    _view(gov, warmup, _ps("big", 0.0, 14.0, ctx=16384), _ps("other", 1.0, ctx=1024))
    gov.note_answer_model("big")
    held = _ask(rg, gov, "big", 16384)
    assert engine.unloaded == ["other"] and held.admitted and not held.load_expected
    assert [p for p in gov.pending_loads() if p["model"] == "big"] == []


def test_pl73_a_permitted_model_on_the_card_keeps_the_residence_for_the_foreground_too():
    rg = _open()[_RG]
    gov, warmup, _e = _governor(rg, keep_alive="45m")
    placed = _ask(rg, gov, "bridge", 8192, permitted=True)
    _load(rg, gov, placed, {"num_ctx": 8192})
    _view(gov, warmup, _ps("bridge", 3.3, ctx=8192))
    assert _ask(rg, gov, "bridge", 8192, caller="chat").keep_alive == "45m"


def test_pl74_the_ring_unreadable_a_permitted_model_is_loaded_at_no_context():
    rg = _open()[_RG]
    gov, _w, _e = _governor(rg, [_ps("big", 6.6, 14.0, ctx=16384)])

    def unreadable(*_a, **_k):
        raise sqlite3.OperationalError("database is locked")

    gov._store.recent_decisions = unreadable
    placed = _ask(rg, gov, "bridge", permitted=True)
    assert placed.admitted and placed.num_gpu == 0 and placed.num_ctx is None


def test_pl75_no_residence_of_the_warmups_or_a_blank_one_none_sent():
    rg = _open()[_RG]
    for residence in (None, "  "):
        gov, _w, _e = _governor(rg, [_ps("big", 6.6, 14.0, ctx=16384)], keep_alive=residence)
        placed = _ask(rg, gov, "bridge", permitted=True)
        assert placed.num_gpu == 0 and placed.keep_alive is None, residence


def test_pl76_the_take_back_never_evicts_a_permitted_model_on_the_processor():
    rg = _open()[_RG]
    gov, warmup, engine = _governor(rg, [_ps("big", 6.6, 14.0, ctx=16384)])
    _load(rg, gov, _ask(rg, gov, "bridge", 8192, permitted=True), {"num_ctx": 8192})
    _view(gov, warmup, _ps("bridge", 0.0, 3.3, ctx=8192))
    gov.note_answer_model("big")
    _ask(rg, gov, "big", 16384)
    assert engine.unloaded == []


def test_pl77_the_answer_models_own_unload_needs_room():
    rg = _open()[_RG]
    for room_taken in ("others", "exactly none"):
        gov, warmup, engine = _governor(rg, [_ps("big", 6.6, 14.0, ctx=16384)])
        placed = _ask(rg, gov, "bridge", 8192, permitted=True)
        _load(rg, gov, placed, {"num_ctx": 8192})
        if room_taken == "others":
            _view(gov, warmup, _ps("bridge", 0.0, 3.3, ctx=8192))
            gov.get_snapshot_fast().vram_others_gb = 7.6              # another program's memory on the card
        else:
            _view(gov, warmup, _ps("bridge", 0.0, 3.3, ctx=8192), _ps("old75", 7.5, ctx=1024))   # 8 - 7.5 - 0.5
        gov.note_answer_model("bridge")
        _ask(rg, gov, "bridge", 8192)
        assert engine.unloaded == [], room_taken


def test_pl78_a_take_backs_claim_is_seen_by_a_background_decision_taken_before_it():
    rg = _open()[_RG]
    gov, warmup, engine = _governor(rg)
    _load(rg, gov, _ask(rg, gov, "enc", permitted=True))
    _view(gov, warmup, _ps("enc", 4.6, ctx=1024, expires_in=1790.0))
    gov.note_answer_model("big")
    before = gov._pending_view()
    gov._take_card_back("big", "t-claim")
    other = rg.AdmissionDecision(admitted=True, model="other", load_expected=True, admission_class="background")
    assert gov._claim_load(other, before, 1.0, 0.0, []) is False


def test_pl79_the_ram_unreadable_no_model_however_small_goes_on_the_processor():
    rg = _open()[_RG]
    gov, _w, _e = _governor(rg, [_ps("old", 7.6, ctx=1024, expires_in=1790.0)], ram_mb=0.0)
    assert _ask(rg, gov, "other", permitted=True).num_gpu != 0


def test_pl80_a_permitted_model_that_left_the_card_for_the_processor_then_left_was_not_pushed_off():
    rg = _open()[_RG]
    gov, warmup, _e = _governor(rg)
    _load(rg, gov, _ask(rg, gov, "other", permitted=True))
    _view(gov, warmup, _ps("other", 1.0, ctx=1024))
    _view(gov, warmup, _ps("other", 0.0, 1.0, ctx=1024))           # now in RAM alone
    _view(gov, warmup)                                              # then gone, before its expiry
    with gov._cache_lock:
        assert not gov._processor_state.forced


def test_pl81_an_ordered_departure_is_spent_once():
    rg = _open()[_RG]
    gov, warmup, engine = _governor(rg)
    _load(rg, gov, _ask(rg, gov, "other", permitted=True))
    _view(gov, warmup, _ps("other", 1.0, ctx=1024))
    assert gov.evict_model("other")
    _view(gov, warmup)                                              # gone as ordered
    _view(gov, warmup, _ps("other", 1.0, ctx=1024))                 # back on the card
    _view(gov, warmup)                                              # pushed off, nobody asked
    with gov._cache_lock:
        assert "other" in gov._processor_state.forced


def test_pl82_the_wait_for_a_departure_other_residents_do_not_hold_it_a_slow_one_is_awaited():
    rg = _open()[_RG]
    gov, warmup, engine = _governor(rg)
    _load(rg, gov, _ask(rg, gov, "enc", permitted=True))
    _load(rg, gov, _ask(rg, gov, "answer2", 1024))
    _view(gov, warmup, _ps("enc", 4.6, ctx=1024, expires_in=1790.0), _ps("answer2", 1.0, ctx=1024))
    gov.note_answer_model("big")
    started = time.monotonic()
    _ask(rg, gov, "big", 16384)
    assert time.monotonic() - started < 2.0                          # answer2 stays: no reason to wait on
    # A departure the engine takes 1.5 s to show: awaited.
    gov, warmup, engine = _governor(rg)
    engine.polls_to_leave = 30
    _load(rg, gov, _ask(rg, gov, "enc", permitted=True))
    _view(gov, warmup, _ps("enc", 4.6, ctx=1024, expires_in=1790.0))
    gov.note_answer_model("big")
    _ask(rg, gov, "big", 16384)
    assert [m.name for m in warmup.loaded] == []


def test_pl83_a_hold_beside_the_interactive_calls_is_in_the_ring():
    rg = _open()[_RG]
    gov, _w, _e = _processor_resident(rg)
    answer = _ask(rg, gov, "big", 16384)
    rg._governor = gov
    try:
        with rg.ticket_scope(answer):
            assert not _ask(rg, gov, "bridge", 8192, caller="librarian").admitted
    finally:
        rg._governor = None
    assert gov._store.recent_decisions(1)[0]["reason"] == "background_held:processor_interactive"
