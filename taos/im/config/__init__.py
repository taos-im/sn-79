# SPDX-FileCopyrightText: 2025 Rayleigh Research <to@rayleigh.re>
# SPDX-License-Identifier: MIT
# The MIT License (MIT)
# Copyright © 2023 Yuma Rao
# Copyright © 2025 Rayleigh Research

# Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
# documentation files (the “Software”), to deal in the Software without restriction, including without limitation
# the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software,
# and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

# The above copyright notice and this permission notice shall be included in all copies or substantial portions of
# the Software.

# THE SOFTWARE IS PROVIDED “AS IS”, WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO
# THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
# THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION
# OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
# DEALINGS IN THE SOFTWARE.

import sys
import torch
import argparse
import bittensor as bt
from loguru import logger

from taos.common.config import add_validator_args
from taos.im.config.simulation import add_simulation_args
# taos.im.config.exchange is loaded lazily inside add_im_validator_args when
# engine='exchange' is requested. Not part of this tree; import is guarded.


def _detect_engine_mode() -> str:
    """Pre-scan sys.argv to detect --engine value before the full argparse pass."""
    args = sys.argv[1:]
    for i, arg in enumerate(args):
        if arg == '--engine' and i + 1 < len(args):
            return args[i + 1]
        if arg.startswith('--engine='):
            return arg.split('=', 1)[1]
    return 'simulation'


def _flag(value) -> bool:
    """Boolean option that can be turned OFF on the command line: `--x`, `--x true` and the default are
    on, `--x false|0|no|off` is off. A store_true flag with default=True has no off switch."""
    return str(value).strip().lower() not in ('0', 'false', 'no', 'off')


def add_im_validator_args(cls, parser):
    """Add validator specific arguments to the parser."""
    add_validator_args(cls, parser)

    parser.add_argument(
        "--repo.remote",
        type=str,
        help="Repository remote name.",
        default="origin",
    )

    parser.add_argument(
        "--repo.auto_update",
        type=str,
        choices=["signed", "branch", "off"],
        help="How the validator updates its own tree (hourly, at startup, at the run end). branch (default): the "
             "tracked branch's tip. signed: only to the newest release tag on the tracked branch whose SSH signature "
             "verifies against .github/allowed_signers of the running tree; opt-in until a release signing key "
             "ships in that file. off: no self-update. The launchers read the same choice from AUTO_UPDATE.",
        default="branch",
    )

    parser.add_argument(
        '--benchmark.enabled',
        type=_flag,
        nargs="?",
        const=True,
        default=False,
        help='Enable benchmark agents'
    )

    parser.add_argument(
        '--benchmark.agents',
        type=str,
        default='../config/benchmark_agents.json',
        help='JSON file path with benchmark agent configurations'
    )

    parser.add_argument(
        "--port",
        type=int,
        help="Port number on which to serve validator listener.",
        default=8000,
    )

    parser.add_argument(
        "--api.host",
        type=str,
        help="Address the validator listener binds. The simulator and the SL/TP service call it on this host, so "
             "the default is loopback; name another address only for a caller on another host.",
        default="127.0.0.1",
    )

    parser.add_argument(
        "--compression.engine",
        choices=['zlib', 'lz4', 'zstd'],
        help="Compression engine to apply, either `zlib` or `lz4` or `zstd`.",
        default="lz4",
    )
    
    parser.add_argument(
        "--compression.level",
        type=int,
        help="Compression level.",
        default=1,
    )

    parser.add_argument(
        "--compression.parallel_workers",
        type=int,
        help="Number of parallel workers to use in synapse compression. (0 => no parallelization, the default: the "
             "workers are threads and contend for the GIL, so at 256 miners one thread builds the payloads faster; "
             "-1 => auto [half available cores])",
        default=0,
    )
    
    parser.add_argument(
        "--scoring.interval",
        type=int,
        help="The simulation time interval at which reward calculation is executed.",
        default=5_000_000_000,
    )
    
    parser.add_argument(
        "--scoring.score_ema_halflife",
        type=int,
        help="Half-life in simulation nanoseconds of the per-UID track-record EMA applied to the "
             "trading score BEFORE the reward floor + Pareto allocation. Standing is earned across "
             "multiple windows rather than from one: a single strong window converts into standing "
             "only gradually, and later weak windows forfeit unearned standing — the market "
             "analogue of multi-period track records / deferred compensation. Expressed as sim-time "
             "so it is independent of the scoring cadence; 0 disables. Default equals "
             "scoring.kappa.lookback (the 3h assessment window): the standing's memory horizon "
             "matches the evidence horizon it is built on. Distinct from "
             "neuron.moving_average_alpha, which smooths the POST-Pareto weight signal at the "
             "scoring-cycle scale and does not affect rankings.",
        default=10_800_000_000_000,
    )

    parser.add_argument(
        "--scoring.max_instructions_per_book",
        type=int,
        help="Maximum number of instructions that can be submitted by miners for each book in a single response.",
        default=5,
    )
    
    parser.add_argument(
        "--scoring.max_inactive_books",
        type=float,
        help="Maximum ratio of books that can be neglected without affecting score.  This number of books will be excluded from the scoring calculation (selected as lowest performing).",
        default=0.375,
    )

    # The three trading weights below are the paid blend, set as defaults so a deployment is a file
    # copy: (0, 0, 1), de-beta alone. At kappa weight 0 the kappa-3 batch is not computed (its
    # carrier is a stub) and an empty de-beta cycle carries the previous map rather than scoring
    # every miner 0. They must sum to 1, checked at validator init.
    parser.add_argument(
        "--scoring.kappa.weight",
        type=float,
        help="Weight applied to Kappa evaluation in final score calculation",
        default=0.0,
    )

    parser.add_argument(
        "--scoring.kappa.parallel_workers",
        type=int,
        help="Number of parallel workers to use in Kappa-3 calculation. (0 => no parallelization, -1 => auto [half available cores])",
        default=-1,
    )

    parser.add_argument(
        "--scoring.kappa.min_lookback",
        type=int,
        help="Minimum period of observations in simulation nanoseconds required for Kappa calculation.",
        default=5400_000_000_000,
    )

    parser.add_argument(
        "--scoring.kappa.lookback",
        type=int,
        help="Window in simulation nanoseconds of realized P&L observations to use for Kappa-3 ratio calculation.",
        default=10800_000_000_000,
    )

    parser.add_argument(
        "--scoring.kappa.tau",
        type=float,
        help="Threshold return parameter for Kappa-3 calculation (minimum acceptable return per period).",
        default=0.0,
    )
    
    parser.add_argument(
        "--scoring.kappa.min_realized_observations",
        type=int,
        help="The minimum number of realized P&L observations (round-trips) required in the assessment window for Kappa-3 score to be assigned.",
        default=3,
    )

    parser.add_argument(
        "--scoring.kappa.normalization_min",
        type=float,
        help="Kappa-3 values are normalized to fall within a range so as to produce non-negative value and facilitate scoring calculations. This is the minimum value in the normalization range.",
        default=-2.5,
    )

    parser.add_argument(
        "--scoring.kappa.normalization_max",
        type=float,
        help="Kappa-3 values are normalized to fall within a range so as to produce non-negative value and facilitate scoring calculations. This is the maximum value in the normalization range.",
        default=2.5,
    )
    
    parser.add_argument(
        "--scoring.kappa.pnl.impact",
        type=float,
        help="Multiplied onto normalized Kappa-3 values to modify the impact of realized PnL in scoring calculations.",
        default=0.0,
    )

    parser.add_argument(
        "--scoring.pnl.weight",
        type=float,
        help="Weight applied to Realized PnL evaluation in final score calculation",
        default=0.0,
    )

    parser.add_argument(
        "--scoring.debeta.enabled",
        action="store_true",
        help="DEPRECATED and ignored since scoring.debeta.weight became the only dial (weight 0 == the old disabled, plus the decomposition stays published). Parsed so existing launch lines do not crash; removed in 0.6.2",
        default=False,
    )

    parser.add_argument(
        "--scoring.debeta.weight",
        type=float,
        default=1.0,
        help="The de-beta component's share of the FLAT trading score: trading = kappa.weight*kappa + "
             "pnl.weight*pnl + debeta.weight*debeta, the three weights validated to sum to 1 at init. "
             "Default is the current ladder rung (see the kappa.weight comment). At 0.0 emissions are "
             "legacy with the de-beta decomposition always computed and published "
             "(permanent rehearsal visibility). (0, 0, 1) is the characterized full replacement; a "
             "component is computed only when its own weight is nonzero, so that rung also ends the "
             "kappa-3 compute. Migration curve (front-loaded reallocation, no floor-zeroing "
             "below ~0.5): step 0.1 -> 0.25 -> 0.5 -> 1.0, scaling kappa/pnl down proportionally, each "
             "step reversible",
    )
    parser.add_argument(
        "--scoring.debeta.publish_book_gauges",
        type=_flag,
        nargs="?",
        const=True,
        help="Publish the PER-BOOK de-beta gauges (debeta_capture_buy/sell, debeta_book_making, "
             "debeta_alpha) for dashboard drill-down. Default ON: the per-UID gauges say WHAT a miner "
             "scored, these say on WHICH book and WHY (one-sided capture, alpha under the floor). The "
             "cost is cardinality uid x book: each gauge carries one series per uid and book, which "
             "grows every /metrics scrape. Pass `false` to turn them off where the scrape body is the "
             "binding constraint.",
        default=True,
    )

    parser.add_argument(
        "--scoring.debeta.making_pool",
        type=str,
        choices=["rank", "proportional", "proportional_blended", "proportional_both"],
        default="proportional_both",
        help="How the trading pool pays the two de-beta legs. 'proportional_both' (the default): both halves "
             "are paid in proportion. The making half in proportion to each uid's making credit after its counterparty "
             "factor and tether; the skill half in proportion to each uid's net alpha over the books it filled, times "
             "its skill counterparty factor (skill_p11_strength), among uids with positive skill on at least the skill "
             "bar of qualifying books. Proportional pay makes an operator's total equal its share of what it provides, "
             "so splitting a strategy across more uids gains nothing. If no uid qualifies for the skill half, that "
             "half is paid through the Pareto ladder. 'proportional': the making half as above, the skill half through "
             "the ladder. 'proportional_blended': the making half as above, the ladder ranking the full blended score. "
             "'rank': the blended rank score through the ladder, the rule through 0.6.1. Every setting publishes "
             "debeta_making_share and debeta_ladder_input per uid."
    )

    parser.add_argument(
        "--scoring.debeta.w_make",
        type=float,
        help="De-beta operator dial: weight on the making (liquidity) rank vs (1-w_make) on the "
             "drift-stripped skill rank. Launched at 0.30 (skill-led); 0.50 from the second rung of the "
             "ladder so the liquidity leg carries the weight added at that rung.",
        default=0.50,
    )

    parser.add_argument(
        "--scoring.debeta.centered_window",
        type=int,
        help="Half-window (in trades) for the non-lagging centered mid used by the making "
             "spread-capture component.",
        default=15,
    )

    parser.add_argument(
        "--scoring.debeta.floor_scale",
        type=float,
        help="E5 magnitude floor for kappa-of-alpha: a per-book |alpha| must clear "
             "floor_scale*median(|alpha|) to count (kappa is magnitude-blind; kills tiny-consistent "
             "spam). 0 (the default) disables the pool-relative floor in favour of the "
             "size-neutral hurdle (skill_hurdle_bps).",
        default=0.0,
    )

    parser.add_argument(
        "--scoring.debeta.min_books",
        type=int,
        help="Activation guard ONLY: if fewer than this many miners receive a positive de-beta score "
             "in a cycle, that cycle scores on the legacy path (warmup / cold-accumulator safety). "
             "It does NOT set the per-miner qualifying-book requirement: the skill leg's own minimum "
             "book count is fixed at 4 inside kappa_of_alpha/kappa_floored and is not configurable.",
        default=4,
    )

    parser.add_argument(
        "--scoring.debeta.p11_strength",
        type=float,
        help="Counterparty-diversity discount on the making leg: making *= (1 - strength * max(0, "
             "excess_concentration)), where excess_concentration is how much of a maker's fills come from its largest "
             "takers beyond those takers' share of everyone else's flow. 0 disables; 1.0, the default, removes the "
             "making credit of a maker served by a dedicated taker and leaves a maker served by the market at large "
             "untouched.",
        default=1.0,
    )

    parser.add_argument(
        "--scoring.debeta.p11_topk",
        type=int,
        help="How many of a maker's largest takers the counterparty concentration measure reads, for both the making "
             "discount and the skill-leg factor. 10, the default. The measure subtracts the same takers' share of "
             "everyone else's flow, so takers common to the whole market cancel and only concentration particular to "
             "the maker counts.",
        default=10,  # 0.6.2 launch value: a many-taker ring is exposed at 10 (2 caught only a dedicated feeder)
    )

    parser.add_argument(
        "--scoring.debeta.s3_k",
        type=float,
        help="Tether on miner-sourced making credit: on the counterparty volumes the P11 factor reads, a maker's "
             "making credit is scaled by (background + min(miner-sourced, k x background)) / total, after the P11 "
             "factor. 4, the default, leaves every maker with at least a fifth of its "
             "maker volume against the background market untouched; a maker served mostly by other miners keeps at "
             "most k times its background share. 0 disables. Market analogue: liquidity programmes pay for liquidity "
             "provided to public order flow, not for flow arranged among participants.",
        default=4.0,
    )

    parser.add_argument(
        "--scoring.debeta.making_basis",
        type=str,
        choices=["captured", "realized"],
        help="Which basis the making pool pays on. captured: the two-sided spread of a uid's maker fills against the "
             "centred mid at the moment of each fill. realized (the default): the same captured credit "
             "multiplied by the uid's markout quality, the share of that spread its maker fills still hold "
             "making_horizon_s of simulation time later, summed over all its fills and held between 0 and 1. Only the "
             "maker's side of a fill is judged, so taking never earns making credit, and nobody is paid more than on "
             "the captured basis. The mark at the horizon is the size-weighted average of the prints with the "
             "background market on at least one side. Both bases are accumulated and published at every setting; this "
             "dial selects which one pays. Market analogue: maker programmes graded on markout.",
        default="realized",
    )

    parser.add_argument(
        "--scoring.debeta.making_horizon_s",
        type=float,
        help="Simulation seconds after a fill at which its realized spread is read for markout quality (the market's "
             "own clock; real time in exchange mode). 20, the default: past about 20 seconds the mark mostly measures "
             "the trend, which the skill half already prices with the drift removed.",
        default=20.0,
    )

    parser.add_argument(
        "--scoring.debeta.making_floor_scale",
        type=float,
        help="Magnitude floor for the MAKING rank, the making-side twin of floor_scale: a uid's "
             "two-sided capture must clear making_floor_scale*median(positive making) to enter the "
             "making rank, otherwise it ranks as 0 (rank is magnitude-blind; a negligible two-sided "
             "quoter ranks beside the field's real makers). 0, the default, disables it: removing "
             "small makers from the rank concentrates the combined pay, so it stays off until observed. "
             "Skill is always clamped at 0 before ranking, so only positive directional skill earns skill rank.",
        default=0.0,
    )

    parser.add_argument(
        "--scoring.debeta.making_otr_threshold",
        type=float,
        help="Order-to-trade discount on the MAKING leg: a uid whose messages per fill over the making window "
             "(placements and cancels the engine applied, over its fills) exceed this threshold keeps "
             "min(1, (threshold / messages_per_fill) ** making_otr_power) of its making credit before ranking, "
             "the order-to-trade ratio limit a venue sets. 200, the default, sits well above the messages per maker "
             "fill most makers send and below the noisiest slots'; 0 disables it.",
        default=200.0,
    )

    parser.add_argument(
        "--scoring.debeta.making_otr_power",
        type=float,
        help="The exponent of the order-to-trade discount: 1 scales the making credit by threshold over messages per "
             "fill, 0.5 by its square root. Read only when making_otr_threshold is above 0.",
        default=1.0,
    )

    parser.add_argument(
        "--scoring.debeta.block_min_uids",
        type=int,
        help="A synchronous block: this many or more uids of one coldkey taking on the same side within one state "
             "across the books. The block's members earn nothing on the block's own impact: the inventory their block "
             "fills open enters their marked position block_impact_window_s later, at the mark then, so the move the "
             "block makes in between is not their alpha. A single uid is never a block. 0 disables it.",
        default=8,
    )
    parser.add_argument(
        "--scoring.debeta.block_min_notional",
        type=float,
        help="A synchronous block also needs this much aggressor notional (quote) across its fills in the state; 0 "
             "takes any size.",
        default=1_000_000.0,
    )
    parser.add_argument(
        "--scoring.debeta.block_window_s",
        type=float,
        help="The block is read over this many simulated seconds of states, the group's uids and notional carried "
             "across them, so a wave spread over seconds is one block; its members are the uids with fills in the "
             "state being read. Ships at 10; 0 reads one state alone.",
        default=10.0,
    )
    parser.add_argument(
        "--scoring.debeta.block_netting",
        type=str,
        choices=["none", "opening"],
        help="'opening': a block member's fill that closes against its own fills still waiting out the impact window "
             "cancels them, so only a position-opening fill waits and a round trip inside the window earns nothing; "
             "'none' books every block fill as a waiting row, closing legs included. Ships at 'opening'.",
        default="opening",
    )
    parser.add_argument(
        "--scoring.debeta.block_impact_window_s",
        type=float,
        help="How long after a synchronous block its members' block fills stay out of their marked inventory, in "
             "simulated seconds.",
        default=120.0,
    )

    parser.add_argument(
        "--scoring.debeta.taker_impact_window_s",
        type=float,
        help="Every taker fill's inventory enters the taker's marked position this many simulated seconds later, at "
             "the mark then, so no taker earns the move its own fill makes while it settles; the maker side is marked "
             "at once as before. The broad form of the synchronous-block rule. 0 (the default) disables it.",
        default=0.0,
    )

    parser.add_argument(
        "--scoring.debeta.making_alpha_offset",
        type=float,
        help="Offset of negative inventory alpha against MAKING credit: in each class a uid's making credit becomes "
             "max(0, credit + offset * min(0, net alpha)), its net alpha in that class, before the making pool is "
             "shared. Small weights already move a large share of the pool. 0 (the default) disables it.",
        default=0.0,
    )

    parser.add_argument(
        "--scoring.debeta.making_alpha_offset_classes",
        type=str,
        help="Comma-separated class names the making_alpha_offset applies to (for example simulation_2); empty (the "
             "default) applies it in every class. Read only when making_alpha_offset is above 0.",
        default="",
    )

    parser.add_argument(
        "--scoring.debeta.making_pnl_penalty",
        type=float,
        help="Penalty of negative mark-to-market on MAKING credit: in each class a uid's making credit becomes "
             "max(0, credit + penalty * min(0, mark-to-market)), the mark-to-market being the sum of its inventory's "
             "marked change in value over the class's books in the de-beta window, market drift included (the "
             "de-beta accumulator, not realized pnl). Applied after making_alpha_offset. 0 (the default) disables it.",
        default=0.0,
    )

    parser.add_argument(
        "--scoring.debeta.making_quality_floor",
        type=float,
        help="Markout-quality floor on MAKING credit: a uid whose realized spread over its captured spread, over all "
             "its books, is below the floor keeps no making credit in any class: the quoter whose fills are marked "
             "against it keeps the gross spread it never earned. 0 disables it.",
        default=0.15,
    )

    parser.add_argument(
        "--scoring.debeta.skill_shrink",
        type=str,
        choices=["off", "eb", "self"],
        help="Shrink each uid's paid SKILL weight by the noise of its estimate, per class: its weight is multiplied by "
             "(shrunk mean per-book alpha / mean per-book alpha) ** skill_shrink_power, clamped to [0, 1], with "
             "'eb' the empirical Bayes shrink toward zero by the class's between-uid variance and 'self' the "
             "self-normalising shrink by the uid's own standard error (the skill_shrunk_eb and skill_shrunk_self "
             "values the validator already publishes). Every uid is read alone; 'self' is the shrink the skill_min_t "
             "gate reads from. 'off' pays net alpha as before.",
        default="self",
    )

    parser.add_argument(
        "--scoring.debeta.skill_shrink_power",
        type=float,
        help="The exponent on the skill_shrink factor: 1 applies it once, 2 squares it, 0.5 halves its effect in log "
             "terms. Read only when skill_shrink is not 'off'.",
        default=1.0,
    )

    parser.add_argument(
        "--scoring.debeta.skill_min_t",
        type=float,
        help="Pay a uid's SKILL in a class only when its mean per-book alpha there is at least this many standard "
             "errors above zero (t read from the self-normalising shrink: se^2 = mean^3 / shrunk - mean^2). Every "
             "uid is read alone. 0 disables it.",
        default=2.0,
    )


    parser.add_argument(
        "--scoring.debeta.skill_persist_windows",
        type=int,
        help="Pay a uid's SKILL in a class only when its net alpha there was positive at the last state of each of "
             "the previous skill_persist_windows - 1 simulated hours, kept in memory per uid and class (a restart, a "
             "new owner or a new run starts the count again). 0 or 1 (the default 0) disables it.",
        default=0,
    )

    parser.add_argument(
        "--scoring.debeta.skill_rank_scope",
        type=str,
        choices=["positives", "whole"],
        help="How the skill leg is ranked. 'positives' (default): the positive skills are ranked among "
             "themselves, lowest positive 0, highest 1, non-positive 0. 'whole': the clamped skills are "
             "ranked over the whole pool (the earlier rule, kept for rollback), under which the smallest "
             "positive skill inherits the rank of the whole non-positive block, so a negligible skill "
             "collects a mid score and near-zero skills square-wave as their sign flips.",
        default="positives",
    )

    parser.add_argument(
        "--scoring.debeta.making_rank_scope",
        type=str,
        choices=["positives", "whole"],
        help="How the making leg is ranked, the twin of skill_rank_scope. 'positives' (default): the "
             "positive makings are ranked among themselves, lowest positive 0, highest 1, zero making 0. "
             "'whole': ranked over the whole pool (the rule shipped previously, kept for rollback), "
             "under which the smallest positive making inherits the rank of the whole zero-maker block. "
             "Most of the pool makes nothing, so negligible two-sided capture is materially overpaid.",
        default="positives",
    )

    parser.add_argument(
        "--scoring.debeta.presence_gate",
        type=int,
        choices=[0, 1],
        help="De-beta presence gate. 1 (default): a uid whose last presence_window queries all failed "
             "(no HTTP 200) is not scorable that cycle; its legs stay published with present 0 and its "
             "accumulators keep running, so it resumes at full standing when it answers again. 0: off. "
             "Without it, an agent that has stopped answering keeps earning on the timing of resting "
             "fills already inside the scoring window.",
        default=1,
    )

    parser.add_argument(
        "--scoring.debeta.presence_window",
        type=int,
        help="Number of most recent validator queries a uid must have failed in a row to count as absent "
             "for the presence gate; fewer outcomes than this (fresh restart) count as present.",
        default=50,
    )

    # Skill-leg forms. Every default is the plain leg; the quantities are published as gauges at
    # every setting so they can be read live before they score.
    parser.add_argument(
        "--scoring.debeta.skill_variant",
        type=str,
        choices=["drift", "held"],
        help="Which drift strip the skill leg's alpha uses. drift (default): the window's whole drift, "
             "so a position closed inside the window keeps being re-marked by later prints. held: the "
             "drift over the prints on which the agent held inventory, so a closed round trip is scored "
             "once and a single constant position scores exactly zero. Only the chosen variant is "
             "computed.",
        default="drift",
    )
    parser.add_argument(
        "--scoring.debeta.skill_subwindows",
        type=int,
        help="Temporal consistency: split the skill window into this many equal sub-windows and assess "
             "skill with skill_subwindow_form. 1 (default) is the plain windowed leg, and no sub-window is "
             "computed.",
        default=1,
    )
    parser.add_argument(
        "--scoring.debeta.skill_subwindow_form",
        type=str,
        choices=["weakest", "sign_gated"],
        help="weakest: skill is the smallest floored kappa across the sub-windows. sign_gated (default): "
             "a book enters the full-window kappa only when its sub-window alphas agree in sign with its "
             "full-window alpha on at least skill_subwindow_min_agree sub-windows.",
        default="sign_gated",
    )
    parser.add_argument(
        "--scoring.debeta.skill_subwindow_min_agree",
        type=int,
        help="Sub-windows whose alpha sign must agree with the full-window alpha for a book to count under "
             "sign_gated.",
        default=2,
    )
    parser.add_argument(
        "--scoring.debeta.skill_hurdle_bps",
        type=float,
        help="Absolute skill hurdle in basis points of the agent's filled notional on a book: a book's "
             "alpha counts toward skill only above it. 2.3 (the default) gives the membership a "
             "pool-relative floor of 0.5 gives, on both a young and a mature field, and cannot be moved "
             "by anyone else's size; 0 keeps the pool-relative floor alone.",
        default=2.3,
    )
    parser.add_argument(
        "--scoring.debeta.skill_hurdle_books",
        type=int,
        help="Books an agent must clear the hurdle on to stay in the skill pool used by skill_pool_scaling.",
        default=4,
    )
    parser.add_argument(
        "--scoring.debeta.skill_min_books",
        type=int,
        help="Qualifying books the skill leg needs before kappa is computed at all; below it skill is "
             "0. The shipped value 4 was chosen to stop single-book scoring and carries more weight "
             "than that: kappa divides by the median absolute deviation of the per-book alphas, so it "
             "is maximised at its smallest admissible sample, and an agent whose magnitude floor "
             "leaves four survivors out of a hundred-odd traded books scores a consistency ratio on "
             "three per cent of its own evidence. Raising it is a statement about statistical "
             "validity, not about size. Never falls below 4. From 0.6.3 the count is 0 by default and "
             "derives from scoring.debeta.skill_min_books_share against the books being scored; a "
             "positive value here is an explicit override.",
        default=0,  # 0.6.2 launched at 20 on 128 books; 0.6.3 derives it from the share below (0.15625 x 128 = 20)
    )
    parser.add_argument(
        "--scoring.debeta.class_weights",
        type=str,
        help="Per-asset-class emission weights under a multi-asset layout: 'books' (the default) weighs each class by "
             "its share of the layout's books, 64, 32 and 32 giving 0.50, 0.25 and 0.25; or one weight per "
             "background in document "
             "order, comma separated, normalised to sum 1. Each class's making and skill shares are normalised within the "
             "class and mixed at these weights. Empty is the flat rule: a class weighs whatever share of the field's "
             "credit and alpha it produces. Ignored on a single market; on a layout whose background count differs from "
             "an explicit dial's length the scorer uses the flat rule for the round and warns.",
        default="books",
    )
    parser.add_argument(
        "--scoring.debeta.capture_market_votes",
        type=int,
        help="Capture mid votes (default off): with 1 only prints with the background market on one side vote in a "
             "fill's capture mid, over the same span (the 15 nearest prints a side that clear the fill's dust floor), "
             "reaching on until 5 such prints a side vote. Two miners trading with each other then cannot move a "
             "competitor's capture mid at any size. Off by default: turning it on moves captured credit between "
             "makers in every window, and switching it on is a validator restart.",
        default=0,
    )
    parser.add_argument(
        "--scoring.debeta.making_fee_weight",
        type=float,
        help="Fee-aware making credit: the share of each maker fee netted from the maker's captured and realized "
             "spread on that fill (a rebate, a negative fee, adds), so the making pool pays the spread a maker earns after "
             "the venue's charge. Held at 0.005 while class 2's maker rate stays at 0.015 (the netting then three "
             "quarters of a basis point of notional at the policy's extreme, under one basis point); raised in steps "
             "with the fee rates as each is read live; 0 books the gross spread.",
        default=0.005,
    )
    parser.add_argument(
        "--scoring.debeta.skill_fee_weight",
        type=float,
        help="Fee-aware skill: the share of each taker fee booked into the taker's mark-to-market on that fill (a "
             "rebate, a negative fee, adds), so the skill half reads a taker's position net of the venue's charge, as "
             "making_fee_weight reads a maker net of its fee: each side's fee in the half that judges that side, the "
             "venue's maker-taker target reaching the pay on both sides. Held at 0 while the fee rates differ by class; "
             "raised in steps with the fee rates as each is read live; 0 books the gross mark-to-market.",
        default=0.0,
    )
    parser.add_argument(
        "--scoring.debeta.skill_min_books_share",
        type=float,
        help="The skill bar as a share of the books the validator scores (the canonical ids under "
             "multi-asset), rounded up and never below the four-book floor. 0.15625 is the 0.6.2 launch "
             "bar of 20 on 128 books; the same count would be 71 per cent of a 28-book layout and "
             "unreachable for a four-book asset class, which is why it is a share. An unknown layout "
             "keeps the launch count of 20.",
        default=20 / 128,
    )

    parser.add_argument(
        "--scoring.debeta.skill_max_inactive_books",
        type=float,
        help="The share of the field's books an agent may carry no qualifying alpha on without penalty: beyond it the "
             "skill leg is scaled by min(1, books filled / ((1 - this) x field books)). 0.375, the default, mirrors "
             "scoring.max_inactive_books; 0 disables. The skill bar (skill_min_books_share) remains the main "
             "constraint; this bounds narrowness, not activity. debeta_skill_coverage_factor publishes the multiplier "
             "per agent.",
        default=0.375,  # 0.6.2 launch value: coverage scaling below 62.5% of the field's books
    )

    parser.add_argument(
        "--scoring.debeta.skill_p11_strength",
        type=float,
        help="The counterparty factor applied to the skill leg: skill *= max(0, 1 - strength x EC+), with EC+ the same "
             "excess counterparty concentration p11_strength applies to making, taken at unit strength so it does not "
             "depend on the making discount. Alpha earned against a concentrated counterparty is discounted as making "
             "credit is; a uid whose fills come from the market at large keeps 1.0. 1.0, the default; 0 disables. "
             "debeta_skill_p11_factor publishes the multiplier per agent.",
        default=1.0,  # 0.6.2 launch value: the counterparty factor reaches the skill leg at full strength
    )

    parser.add_argument(
        "--scoring.debeta.skill_pool_scaling",
        type=int,
        choices=[0, 1],
        help="1: scale the skill leg's rank by the share of the skill pool that clears the hurdle on "
             "skill_hurdle_books books, so an emptying pool pays less rather than the same to fewer. "
             "0 (default): off. Published as debeta_skill_pool_factor either way.",
        default=0,
    )
    parser.add_argument(
        "--scoring.debeta.skill_share_ema",
        type=int,
        choices=[0, 1],
        help="1: under the proportional_both pool, the skill half's share passes the same track-record EMA as the "
             "making term and share before allocation, so standing in the skill half is earned over several "
             "windows as it is in the making half. 0 (default): the skill half is allocated from the round's "
             "share and smoothed only after allocation.",
        default=0,
    )
    parser.add_argument(
        "--scoring.debeta.presence_share_weighting",
        type=int,
        choices=[0, 1],
        help="1: multiply the de-beta score by the agent's share of successful responses over the presence "
             "window. 0 (default): the absent set alone gates. The share is published as "
             "debeta_presence_share either way.",
        default=0,
    )
    parser.add_argument(
        "--scoring.debeta.presence_min_share",
        type=float,
        help="Agents whose success share over the presence window is below this are absent outright. "
             "0 (default): off.",
        default=0.0,
    )

    parser.add_argument(
        "--scoring.debeta.mark_mode",
        type=str,
        choices=["last", "vwap", "median", "mid"],
        help="M1 settlement-style marking: value inventory MTM on a rolling reference over the "
             "last mark_window prints instead of the last trade (the settlement-window analogue "
             "used by real venues), so a single manufactured print cannot revalue a position. "
             "'vwap' = volume-weighted mean (movable by one large wash print - measured); "
             "'median' = window median (robust: moving it needs a sustained majority of prints); "
             "'mid' = the book's mid-quote from each state (no bounce, one state of lag, no window, so a "
             "sparse book marks as well as a dense one). Default 'mid': the last-trade "
             "mark pays the bid-ask bounce to makers as skill; the mid paid a taker for its own price impact, the "
             "mid moving with its multi-level orders, which fill_charge now takes at the fill. The window median, "
             "movable only by a sustained majority of prints, lags the price in a trend, and a fill charged against "
             "that lag can flip a taker's alpha with the book's drift, so it is published beside the mid, not paid. "
             "'last' marks on the last trade.",
        default="mid",
    )

    parser.add_argument(
        "--scoring.debeta.mark_window",
        type=int,
        help="Window length in prints for the rolling settlement mark (mark_mode vwap/median). "
             "Inert while mark_mode=last.",
        default=200,
    )

    parser.add_argument(
        "--scoring.debeta.mark_floor_k",
        type=float,
        help="Depth floor on the mid-quote mark (mark_mode mid): each side is read at the first level whose "
             "cumulative size reaches mark_floor_k minimum order sizes (the book's class minOrderSize). A side whose "
             "published levels never reach it is floored at its deepest level; a book with no known minimum keeps "
             "its raw mid. 0 (the default) marks at the best bid and ask.",
        default=0.0,
    )

    parser.add_argument(
        "--scoring.debeta.mark_closeout",
        type=str,
        choices=["off", "publish"],
        help="A third mark, each position valued at its close-out against the book's levels (a long walked down "
             "the bids and a short up the asks for its size); its skill is published per uid "
             "(debeta_skill_mark_closeout, debeta_skill_net_alpha_mark_closeout) and not paid. 'off' skips the leg. "
             "Default 'publish'.",
        default="publish",
    )
    parser.add_argument(
        "--scoring.debeta.mark_mode_alt",
        type=str,
        choices=["none", "last", "vwap", "median", "mid"],
        help="A second mark accumulated beside the paid one, its skill published per uid "
             "(debeta_skill_mark_alt, debeta_skill_net_alpha_mark_alt) so a change of mark is judged on live data "
             "before it pays; 'none', or the paid mark's own name, skips the leg. Pay reads mark_mode alone. "
             "Default 'median', the window median over mark_window prints, read on live data beside the paid mid.",
        default="median",
    )

    parser.add_argument(
        "--scoring.debeta.fill_charge",
        type=str,
        choices=["none", "taker", "both"],
        help="Charge each fill its price against the mark at the fill, in the skill leg under both marks. "
             "'taker' (the default) charges the aggressor: a buyer (mark - fill) x q, a seller the "
             "reverse, so a sweep through a thin book pays what it paid over the mark instead of being scored at "
             "the mark; the resting side stays "
             "marked, its spread being the making leg's. 'both' credits the resting side at its fill price too. "
             "'none' values every fill at the mark. Nothing under mark_mode=last, where the mark is "
             "the fill.",
        default="taker",
    )

    parser.add_argument(
        "--scoring.debeta.seam_split",
        type=int,
        choices=[0, 1],
        help="1 (the default): while the skill window still holds the previous run's entries after a run "
             "change, the drift strip runs on each run's own entries and sums the two, so the old run's mean "
             "inventory never meets the new run's price move (one strip over the seam pays a position held in the "
             "old run the new run's first move, from no trade, until the old entries leave the window). 0: one "
             "strip over the window.",
        default=1,
    )

    parser.add_argument(
        "--scoring.debeta.charge_ref",
        type=str,
        choices=["mark", "prev"],
        help="The reference a taker fill is charged against under fill_charge: 'mark', the state's mark at the fill "
             "(under mark_mode mid, the book's mid after the interval's trades, so a taker's own batch's move is "
             "credited to it inside the interval); 'prev', the book's mid as it stood at the end of the previous state, "
             "before any of the interval's trades, the quote the taker crossed, so its own move is charged to it in "
             "full. 'mark' is the default: with the inventory marked from the state's mark, 'prev' leaves the "
             "interval's move after the fill out of the taker's result, which pays momentum takers the move and takes "
             "from the makers' share of the skill half; the dial stays for a pre-trade quote the engine may carry.",
        default="mark",
    )

    parser.add_argument(
        "--scoring.debeta.conjunction_bounds",
        type=str,
        help="The conjunction's band per asset class as name:bound pairs: a miner's resting volume counts within "
             "this many times the book's spread reference (its median quoted spread over the trailing simulated "
             "hour) of the mid, on each side. A class the list does not name takes 5. Published per miner and class, "
             "never paid.",
        default="simulation_0:5,simulation_1:2,simulation_2:5",
    )

    parser.add_argument(
        "--scoring.debeta.conjunction_min_size_frac",
        type=float,
        help="The conjunction's size gate: both sides of a miner's resting volume within the band must reach this "
             "share of the book's size reference (its median fill size over the trailing simulated hour).",
        default=0.25,
    )

    parser.add_argument(
        "--scoring.pnl.lookback",
        type=int,
        help="Window in simulation nanoseconds of realized P&L observations used for the "
             "PnL-score component. Independent of scoring.kappa.lookback; defaults to the "
             "same 3h so behaviour is unchanged unless explicitly tuned.",
        default=10800_000_000_000,
    )

    parser.add_argument(
        "--scoring.pnl.normalization.method",
        type=str,
        help="Method for normalizing P&L: 'daily_return'",
        default="daily_return",
    )

    parser.add_argument(
        "--scoring.pnl.normalization.min_daily_return",
        type=float,
        help="Floor for daily return ratio.",
        default=-1.0,
    )

    parser.add_argument(
        "--scoring.pnl.normalization.max_daily_return",
        type=float,
        help="Cap for daily return ratio.",
        default=1.0,
    )

    parser.add_argument(
        "--scoring.venue_share",
        type=float,
        help="One mechanism for the simulation and the venues: the share s of the trading weights taken from the "
             "exchange validator's per-uid venue scores, final = (1 - s) x simulation + s x venue, each half "
             "normalised and the blend scaled back to the simulation's mass. 0 (the default) sets the simulation's "
             "weights alone; above 0 pays only once the validators holding most of the stake combine the same "
             "venue scores.",
        default=0.0,
    )
    parser.add_argument(
        "--scoring.venue_scores_url",
        type=str,
        help="The exchange validator's /metrics endpoint (every family) the venue scores are read from (the venue_score miner gauge per "
             "uid with its round, block and time stamps). Empty (the default) reads nothing.",
        default="",
    )
    parser.add_argument(
        "--scoring.venue_max_age_s",
        type=float,
        help="A venue vector older than this many seconds is not used: the validator keeps its own weights and "
             "flags the fallback, so a stopped exchange validator neither zeroes nor freezes the venue's miners.",
        default=900.0,
    )
    parser.add_argument(
        "--scoring.gentrx.simulation_share",
        type=float,
        help="Share of miner rewards reserved for GenTRX gradient submitters. The default 0.05 means rewards split "
             "95%% to trading (the de-beta trading score) and up to 5%% to training, scaled by participation (N_active "
             "/ N_registered_miners). The unused training portion returns to trading. When GenTRX is not running, no "
             "gradients are submitted and 100%% of rewards go to trading regardless of this setting.",
        default=0.05,
    )

    parser.add_argument(
        "--scoring.gentrx.ema_alpha",
        type=float,
        help="Per-UID EMA alpha applied inside score_uid to smooth the "
             "rank-normalized gentrx score across rounds before the slow "
             "validator-level moving average. Smaller = more smoothing.",
        default=0.1,
    )

    # ---- GenTRX distributed training ----
    # GenTRX is now HTTP-only — the gradient server runs as a separate process
    # (typically a sibling on the same host for single-machine setups, talking
    # over loopback). All aggregator / scoring / book-distribution tunables
    # live on the standalone gradient server's CLI; the validator side just
    # configures how to reach it.
    parser.add_argument(
        "--gentrx.enabled",
        action="store_true",
        help="Enable GenTRX: push sim state to the gradient server, deliver "
             "assignments to miners via dendrite, expose scores to weight calc.",
        default=False,
    )
    parser.add_argument(
        "--gentrx.gradient_server_url",
        type=str,
        help="Gradient server base URL (e.g. http://127.0.0.1:8100/gentrx for "
             "single-machine setups). REQUIRED when --gentrx.enabled is set.",
        default="",
    )
    parser.add_argument(
        "--gentrx.api_key",
        type=str,
        help="Shared secret for validator↔gradient server auth (also "
             "GENTRX_API_KEY env var). Required when the gradient server "
             "binds to a non-loopback interface.",
        default="",
    )
    parser.add_argument(
        "--gentrx.interval",
        type=int,
        help="Poll interval in seconds for score polls and round cadence in "
             "timer mode (blocks_per_round=0). In block-synced mode, round "
             "cadence is driven by the chain.",
        default=30,
    )
    parser.add_argument(
        "--gentrx.blocks_per_round",
        type=int,
        help="Block-synced round cadence: round = block // blocks_per_round. "
             "The validator derives the round from the chain and pushes "
             "POST /gentrx/round to the gradient server — the server itself "
             "has no block-sync config. Default 25 ≈ 5min at mainnet 12s/block, "
             "matches the 5min training window. Pass 0 for timer mode (proxy only).",
        default=25,
    )
    parser.add_argument(
        "--gentrx.books_per_miner",
        type=int,
        help="Books (pages) assigned per miner per round. More pages = more "
             "data per window (a bigger one-pass batch), less overfit.",
        default=3,
    )
    parser.add_argument(
        "--scoring.activity.trade_volume_sampling_interval",
        type=int,
        help="The simulation time interval at which miner agent trading volume history is sampled.",
        default=600_000_000_000,
    )
    
    parser.add_argument(
        "--scoring.activity.trade_volume_assessment_period",
        type=int,
        help="The period in simulation timesteps over which agent trading volumes are aggregated when evaluating activity.",
        default=86400_000_000_000,
    )
    
    parser.add_argument(
        "--scoring.activity.impact",
        type=float,
        help="Multiplied onto activity factors to modify the impact of volume weighting in scoring calculations.",
        default=0.0,
    )
    
    parser.add_argument(
        "--scoring.activity.decay_grace_period",
        type=int,
        help="The period in simulation timesteps for which the decay factor is unaccelerated. After this duration of not trading/round-tripping, activity factor decay accelerates.",
        default=600_000_000_000,
    )
    
    parser.add_argument(
        "--scoring.activity.decay_rate",
        type=float,
        help="Rate of the decay applied to activity factor when no trading has occurred.",
        default=0.0,
    )

    parser.add_argument(
        "--scoring.activity.capital_turnover_cap",
        type=float,
        help="The number of times within each `trade_volume_assessment_period` that miner agents are able to trade the equivalent in volume to their initial capital allocation value before they are restricted from further activity.",
        default=10.0,
    )

    parser.add_argument(
        "--scoring.inventory.min_balance_ratio_multiplier",
        type=float,
        help="The minimum value for the multiplier applied to Kappa-3 scores to penalize holding of small ratio of BASE currency.",
        default=0.5,
    )

    parser.add_argument(
        "--scoring.inventory.max_balance_ratio_multiplier",
        type=float,
        help="The maximum value for the multiplier applied to Kappa-3 scores to reward holding larger ratio of BASE currency.",
        default=1.2,
    )

    parser.add_argument(
        "--scoring.min_delay",
        type=int,
        help="Minimum simulation timestamp delay that may be applied to miner responses.",
        default=10_000_000,
    )

    parser.add_argument(
        "--scoring.max_delay",
        type=int,
        help="Maximum simulation timestamp delay to may be applied to miner responses.",
        default=1000_000_000,
    )

    parser.add_argument(
        "--scoring.min_instruction_delay",
        type=int,
        help="Minimum additive simulation timestamp delay to be applied to subsequent instructions sent in the same response.",
        default=5_000_000,
    )

    parser.add_argument(
        "--scoring.max_instruction_delay",
        type=int,
        help="Maximum additive simulation timestamp delay to be applied to subsequent instructions sent in the same response.",
        default=25_000_000,
    )

    parser.add_argument(
        "--scoring.delay_policy",
        type=str,
        choices=["curve", "flat", "jitter", "measured"],
        help="How a response's process time maps to its base delay; unset, the simulation runs the curve and the "
             "exchange the measured time (delays.resolve_delay_policy), an explicit choice winning. curve: the exponential mapping from min_delay to "
             "max_delay over the timeout. flat: min_delay for every response within the timeout, the responses "
             "submitted in a random order (the engine keeps insertion order among equal timestamps). jitter: min_delay "
             "plus a uniform draw up to delay_jitter for a response within delay_prompt_cutoff seconds, the curve "
             "beyond it. measured: the response's own process time, every instruction at that delay with the "
             "response's cancels before its placements and no random per-instruction spread (the venue's time, "
             "exchange mode). A response at or over the timeout follows the curve under every policy.",
        default=None,
    )

    parser.add_argument(
        "--scoring.delay_jitter",
        type=int,
        help="Width of the uniform base delay draw under the jitter policy, in simulation time units.",
        default=40_000_000,
    )

    parser.add_argument(
        "--scoring.delay_prompt_cutoff",
        type=float,
        help="Process time in seconds at or under which the jitter policy draws its base delay; above it the curve applies.",
        default=0.5,
    )

    parser.add_argument(
        "--scoring.latency_profile",
        type=str,
        help="Path of a JSON file mapping uid to a process time in seconds that replaces the measured one when the base "
             "delay is computed; uids absent from the file keep their measured time. Read once at first use. Empty "
             "disables it.",
        default="",
    )

    parser.add_argument(
        "--rewarding.seed",
        type=int,
        help="Seed to use in generating distribution for rewards.",
        default=898746039182,
    )

    parser.add_argument(
        "--rewarding.pareto.scale",
        type=float,
        help="Scale parameter for Pareto distribution used in allocating rewards.",
        default=1.0,
    )

    parser.add_argument(
        "--rewarding.pareto.shape",
        type=float,
        help="Shape parameter for Pareto distribution used in allocating rewards. Lower "
             "= steeper payout curve concentrated on top performers. 1.0 concentrated ~51%% of "
             "reward on the top-5 UIDs, over-amplifying whichever strategy currently tops Kappa; "
             "the default spreads that to about a third and restores mid-tier reward at negligible "
             "cost to the highest genuine earners. Sharpen it again once the top of the board is "
             "reliably skill-driven.",
             
        default=1.42,
    )

    parser.add_argument(
        "--rewarding.floor.enabled",
        type=_flag,
        nargs="?",
        const=True,
        help="Enable the soft score floor: taper below-percentile trading scores toward "
             "zero before Pareto allocation, so merely-adequate UID fleets stop earning "
             "and rewards concentrate on genuine performers. Enabled by default; the "
             "taper is gentle enough that a genuinely-improving newcomer clears it well "
             "inside the 24 h immunity window.",
        default=True,
    )

    parser.add_argument(
        "--rewarding.floor.percentile",
        type=float,
        help="Percentile of active (positive) trading scores below which the soft floor "
             "tapers rewards toward zero. Default 50 (median).",
        default=50.0,
    )

    parser.add_argument(
        "--rewarding.floor.softness",
        type=float,
        help="Soft-floor taper width in (0, 1]: scores ramp linearly from 0 at "
             "threshold*(1-softness) up to full at the threshold. Smaller = sharper "
             "(→ hard cliff); 1.0 = gentlest. Default 0.5.",
        default=0.5,
    )

    parser.add_argument(
        "--reporting.disabled",
        action="store_true",
        help="If set, the validator will not publish metrics.",
        default=False,
    )

    parser.add_argument(
        "--neuron.mechid",
        type=int,
        help="Bittensor submechanism ID for weight submission. Defaults to 0 for simulation engine, 1 for exchange engine.",
        default=None,
    )

    parser.add_argument(
        "--neuron.drop_notices",
        type=int,
        help="Tell each owner of an instruction dropped at admission with an EDA notice on the next state update. "
             "0 (the default) records, counts and ingests the drops but sends no notice, since a miner whose state "
             "model does not list the EDA kind rejects the whole state that carries one; 1 sends it.",
        default=0,
    )

    parser.add_argument(
        "--neuron.unbacked_notices",
        type=int,
        help="Exchange mode: tell each owner of an order the exchange cancelled because the chain no longer backed "
             "it with an EUB notice naming the currency and the shortfall. 1 (the default) sends it; an exchange "
             "state carries notices as a plain dict, so a miner that does not know the kind receives it as one. 0 "
             "sends none; the order's own cancellation notice is sent either way.",
        default=1,
    )

    parser.add_argument(
        "--neuron.ship_unknown_verdicts",
        type=int,
        help="Exchange mode: ship a correction marked unknown for a settlement the validator cannot decide.",
        default=1,
    )

    parser.add_argument(
        "--engine",
        type=str,
        choices=["simulation", "exchange"],
        help="Validator engine mode: 'simulation' (default) or 'exchange'.",
        default="simulation",
    )

    parser.add_argument(
        "--neuron.fill_notice_window_seconds",
        type=float,
        default=900.0,
        help=(
            "Exchange mode: how long a settled-fill notice is re-sent on every state update, so a miner "
            "that was unreachable when its fill settled still learns of it. There is no acknowledgement, "
            "so a reachable miner receives each fill on every update inside the window; the agent base "
            "drops the repeats by trade id."
        ),
    )

    parser.add_argument(
        "--neuron.fill_notice_max_per_uid",
        type=int,
        default=500,
        help="Exchange mode: cap on parked settled-fill notices per miner inside the redelivery window.",
    )

    parser.add_argument(
        "--neuron.save_every_intervals",
        type=int,
        default=24,
        help=(
            "Scoring intervals between two saves of the validator state (24: two simulated minutes at the "
            "five-second interval, the 0.6.9 default for four classes of 96 books; 12 was 0.6.8's at 256). A larger "
            "value saves less often, so a restart loses more simulated time and each save's write costs the scoring "
            "service less of its day; the save is asked on a scoring boundary either way. 0 or unset reads "
            "SAVE_EVERY_INTERVALS from the environment, as before."
        ),
    )

    parser.add_argument(
        "--neuron.proxy_min_balance_tao",
        type=float,
        default=0.003,
        help=(
            "Exchange mode: the free TAO a miner's settlement proxy wallet must hold for the miner's "
            "placements to be included in a batch at all. A proxy below it has every placement refused "
            "with a notice naming the proxy, its balance and this requirement; cancels still pass. The "
            "default covers one settlement fee (about 0.002) plus the executor's 0.001 reserve. The "
            "executor still checks the exact fee at settlement, so this is the gate, not the ledger. With "
            "PROXY_AUTOFUND_TAO set (testbeds) a proxy closes the gate only after the executor reports a "
            "failed fee pre-flight, since an empty proxy is funded at its first settlement there."
        ),
    )

    parser.add_argument(
        "--neuron.proxy_funding_refresh_seconds",
        type=float,
        default=30.0,
        help=(
            "Exchange mode: how often the validator re-reads every proxy wallet's free balance for the "
            "placement gate. A settlement that fails for want of fee balance marks the proxy unfunded "
            "at once, without waiting for the next read."
        ),
    )

    parser.add_argument(
        "--neuron.observe",
        action="store_true",
        default=False,
        help=(
            "Observe mode: collect chain state and push to the data service for UI display, "
            "but skip all miner queries and weight submission. "
            "Useful for connecting to mainnet/testnet to preview the UI without any chain interaction."
        ),
    )

    parser.add_argument(
        "--neuron.skip_repeated_state",
        action="store_true",
        help="Leave unanswered the first copy of a state the engine sends again after a late answer. Off: every "
             "state is answered; the engine drains both queues before each send, so a duplicate answer is "
             "harmless.",
        default=False,
    )

    parser.add_argument(
        "--neuron.query_prebuilt",
        action="store_true",
        help="Build and sign each round's requests before the first is sent. Off by default; "
             "--neuron.query_prebuilt turns it on.",
        default=False,
    )

    parser.add_argument(
        "--neuron.no_query_prebuilt",
        action="store_false",
        dest="neuron.query_prebuilt",
        help="Build and sign each request as it is sent.",
        default=False,
    )

    parser.add_argument(
        "--neuron.query_binary",
        action="store_true",
        help="With --neuron.query_prebuilt, simulation mode: a miner whose replies say it reads the binary wire gets "
             "its request as one msgpack body on the binary route instead of base64 inside JSON, and JSON again in "
             "the same round if that route answers 404. Off by default; --neuron.query_binary turns it on.",
        default=False,
    )

    parser.add_argument(
        "--neuron.no_query_binary",
        action="store_false",
        dest="neuron.query_binary",
        help="Send every miner the JSON route's request.",
        default=False,
    )

    parser.add_argument(
        "--neuron.query_window",
        type=float,
        help="Seconds each miner's call is waited for in its own round, from its own request's start. A call still "
             "pending then is kept open, not cancelled: its uid gets no request in the next round, and its answer is "
             "taken there as a late answer, whose orders land in the step it is delivered with, past the minimum "
             "delay by how far past the window it came. Fan-out path, simulation mode. On by default at 2.5. 0 "
             "turns it off: each call is cut at --neuron.timeout and the round's wait at "
             "--neuron.global_query_timeout.",
        default=2.5,
    )

    parser.add_argument(
        "--neuron.query_hard_cap",
        type=float,
        help="With --neuron.query_window: the timeout each call is sent with, in seconds. A call kept open that "
             "reaches it without an answer is a miss.",
        default=4.0,
    )

    parser.add_argument(
        "--neuron.query_prepayload",
        action="store_true",
        help="Simulation mode: build every queried miner's compressed request in the main process, so the query "
             "process receives the requests rather than the decoded state. On by default; "
             "--neuron.no_query_prepayload turns it off.",
        default=True,
    )

    parser.add_argument(
        "--neuron.no_query_prepayload",
        action="store_false",
        dest="neuron.query_prepayload",
        help="Build the miners' requests in the query process.",
        default=True,
    )

    parser.add_argument(
        "--neuron.orders_packed",
        action="store_true",
        help="Simulation mode: the query process delays the checked orders and encodes them for the simulator. On by "
             "default; --neuron.no_orders_packed turns it off.",
        default=True,
    )

    parser.add_argument(
        "--neuron.no_orders_packed",
        action="store_false",
        dest="neuron.orders_packed",
        help="Delay and encode the miners' orders in the main process.",
        default=True,
    )

    parser.add_argument(
        "--neuron.max_instruction_delay_s",
        type=float,
        help="The longest delay (simulated seconds) a miner's instruction may ask for; a longer one is refused at "
             "acceptance, beside the protocol's ceiling. The engine holds the same bound (maxInstructionDelay) and "
             "refuses on arrival. Default 600, long at first.",
        default=600.0,
    )

    parser.add_argument(
        "--neuron.gc_freeze",
        action="store_true",
        help="After startup, leave every object that exists out of the garbage collector's scans, so full collections "
             "over the validator's long-lived state no longer run on the step. On by default; --neuron.no_gc_freeze "
             "turns it off.",
        default=True,
    )

    parser.add_argument(
        "--neuron.no_gc_freeze",
        action="store_false",
        dest="neuron.gc_freeze",
        help="Keep the garbage collector scanning the whole heap.",
        default=True,
    )

    parser.add_argument(
        "--neuron.gc_threshold",
        type=str,
        help="Garbage collector thresholds 'young,middle,old'. The default '50000,20,100' gives fewer, larger young "
             "collections; an empty value keeps Python's.",
        default="50000,20,100",
    )

    # ── Engine-specific arguments (loaded conditionally) ──────────────────────
    engine_mode = _detect_engine_mode()
    if engine_mode == 'exchange':
        try:
            from taos.im.config.exchange import add_exchange_args
        except ImportError as e:
            raise RuntimeError(
                "engine='exchange' requested but taos.im.config.exchange is not "
                "available: exchange-mode engine runs require components that are "
                "not part of this repository."
            ) from e
        add_exchange_args(cls, parser)
    else:
        add_simulation_args(cls, parser)


_DEBETA_PREFIX = "--scoring.debeta."
_DEBETA_DEFAULTS = None


def debeta_defaults() -> dict:
    """The parser's default for every scoring.debeta dial, keyed by the dial's short name. Read once per process."""
    global _DEBETA_DEFAULTS
    if _DEBETA_DEFAULTS is None:
        p = argparse.ArgumentParser(add_help=False)
        add_im_validator_args(None, p)
        _DEBETA_DEFAULTS = {
            o[len(_DEBETA_PREFIX):]: a.default
            for a in p._actions
            for o in a.option_strings
            if o.startswith(_DEBETA_PREFIX)
        }
    return _DEBETA_DEFAULTS


def debeta_dial(cfg, name: str):
    """A de-beta dial's configured value, or the parser's default when the config does not set it. An explicit
    falsy value (0, '') is kept: only an absent dial or None falls back."""
    value = cfg.get(name) if isinstance(cfg, dict) else getattr(cfg, name, None)
    return debeta_defaults()[name] if value is None else value
