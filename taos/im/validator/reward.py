# SPDX-FileCopyrightText: 2025 Rayleigh Research <to@rayleigh.re>
# SPDX-License-Identifier: MIT
# The MIT License (MIT)
# Copyright © 2023 Yuma Rao
# Copyright © 2025 Rayleigh Research

# Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
# documentation files (the "Software"), to deal in the Software without restriction, including without limitation
# the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software,
# and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

# The above copyright notice and this permission notice shall be included in all copies or substantial portions of
# the Software.

# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO
# THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
# THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION
# OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
# DEALINGS IN THE SOFTWARE.
"""
Per-UID reward computation: Kappa-3, P&L, and GenTRX scores combined into
two-pool (trading + training) reward tensors.
"""

import collections
import math
import time
import torch
import bittensor as bt
import numpy as np
from typing import TYPE_CHECKING, Dict, Tuple

from taos.im.validator.block_stats import dust_fill_shares, messages_per_fill
from taos.im.validator.debeta import (markout_quality, absent_uids, book_alphas_by_book, book_alphas_by_subwindow,
                                      book_alphas_held_by_book, book_alphas_split, book_alphas_held_split, seam_inside,
                                      hurdle_filter, hurdle_skill, kappa_floored, median_abs_floor,
                                      presence_shares, skill_pool_factor, subwindow_skill, traded_book_alphas, balanced_reward_per_book,
                                      debeta_scores, shrunk_skill_eb, shrunk_skill_self)
from taos.im.utils.kappa import kappa_3, batch_kappa_3, _get_pnl_fingerprint
from taos.im.config import debeta_dial
from taos.im.validator.delays import set_delays  # noqa: F401  (moved; imported from here too)

if TYPE_CHECKING:
    from taos.im.neurons.validator import Validator


def _aggregate_roundtrip_volumes(uid, roundtrip_volumes, book_ids, lookback_threshold, sampled_timestamp, sampling_interval):
    """STEP 3 helper: per-book lookback / latest roundtrip volumes for one miner.

    Pure extraction from calculate_kappa_score; logic unchanged.
    """
    miner_roundtrip_volumes = {}
    latest_roundtrip_volumes = {}
    latest_roundtrip_timestamps = {}

    if uid in roundtrip_volumes:
        uid_rt_volumes = roundtrip_volumes[uid]

        for book_id in book_ids:
            if book_id in uid_rt_volumes:
                rt_volumes = uid_rt_volumes[book_id]

                if rt_volumes:
                    lookback_volume = 0.0
                    latest_time = 0
                    latest_volume = 0.0

                    # Sum all volumes within lookback period
                    # Find the most recent trading timestamp
                    for ts, vol in rt_volumes.items():
                        if ts >= lookback_threshold:
                            lookback_volume += vol
                        if vol > 0 and ts <= sampled_timestamp and ts > latest_time:
                            latest_time = ts

                    # Check if there was recent activity (within sampling interval)
                    if latest_time > 0 and latest_time >= sampled_timestamp - sampling_interval:
                        latest_volume = rt_volumes[latest_time]

                    miner_roundtrip_volumes[book_id] = lookback_volume
                    latest_roundtrip_volumes[book_id] = latest_volume
                    latest_roundtrip_timestamps[book_id] = latest_time
                else:
                    # No volume history for this book
                    miner_roundtrip_volumes[book_id] = 0.0
                    latest_roundtrip_volumes[book_id] = 0.0
                    latest_roundtrip_timestamps[book_id] = 0
            else:
                # Book not in roundtrip volumes
                miner_roundtrip_volumes[book_id] = 0.0
                latest_roundtrip_volumes[book_id] = 0.0
                latest_roundtrip_timestamps[book_id] = 0
    else:
        # UID not in roundtrip_volumes, initialize all books to zero
        for book_id in book_ids:
            miner_roundtrip_volumes[book_id] = 0.0
            latest_roundtrip_volumes[book_id] = 0.0
            latest_roundtrip_timestamps[book_id] = 0

    return miner_roundtrip_volumes, latest_roundtrip_volumes, latest_roundtrip_timestamps


def _outlier_penalty(data):
    """STEP 8 helper: 1.5×IQR left-tail outlier penalty. Pure extraction."""
    if len(data) == 0:
        return 0.0
    q1, q3 = np.percentile(data, [25, 75])
    iqr = q3 - q1

    # Apply minimum IQR to prevent division issues and scale penalty appropriately
    min_iqr = 0.01
    effective_iqr = max(iqr, min_iqr)
    lower_threshold = q1 - 1.5 * effective_iqr
    outliers = data[data < lower_threshold]

    if len(outliers) > 0 and np.median(outliers) < 0.5:
        base_penalty = (0.5 - np.median(outliers)) / 1.5
        consistency_bonus = 1.0 - np.exp(-5 * iqr)  # Sigmoid-like scaling
        outlier_penalty = base_penalty * consistency_bonus
    else:
        outlier_penalty = 0
    return outlier_penalty


def _compute_pnl_factors(uid, pnl_factors, normalized_kappas, config, lookback, simulation_config, realized_pnl_history, lookback_threshold):
    """STEP 5 helper: per-book P&L multipliers. Pure extraction; logic unchanged."""
    pnl_factors_uid = pnl_factors.get(uid, {b: 1.0 for b in normalized_kappas})
    pnl_impact = float(config.get('kappa', {}).get('pnl_impact', 0.0) or 0.0)

    if pnl_impact > 0:
        # Normalization: 100% DAILY return is the baseline for max boost
        # This makes P&L factors comparable across different assessment windows
        DAILY_NS = 86400_000_000_000  # 24 hours in nanoseconds
        assessment_window_ns = lookback  # already simulation ns
        window_fraction = assessment_window_ns / DAILY_NS
        pnl_reference = simulation_config['miner_wealth'] * window_fraction

        # Compute realized P&L per book over lookback window
        # Only counts completed trades (realized gains/losses)
        book_realized_pnl = {}
        if uid in realized_pnl_history:
            for timestamp, books_dict in realized_pnl_history[uid].items():
                if timestamp >= lookback_threshold:
                    for book_id, pnl in books_dict.items():
                        if book_id not in book_realized_pnl:
                            book_realized_pnl[book_id] = 0.0
                        book_realized_pnl[book_id] += pnl

        # Calculate P&L factor per book
        for book_id in normalized_kappas.keys():
            realized_pnl_book = book_realized_pnl.get(book_id, 0.0)

            # Normalize by daily-scaled reference
            # pnl_ratio = 1.0 means they earned enough to imply 100% daily return
            pnl_ratio = realized_pnl_book / pnl_reference

            # Raw P&L factor calculation:
            #   0% daily return → 1.0x (neutral)
            #   +100% daily return → (1+impact)x
            #   -100% daily return → (1+impact)x
            raw_pnl_factor = max(1.0 + pnl_ratio, 0.0)

            # Apply impact scaling: controls how much P&L affects final score
            pnl_factor = 1.0 + ((raw_pnl_factor - 1.0) * pnl_impact)

            # Cap at 2x boost
            pnl_factor = min(pnl_factor, 2.0)

            pnl_factors_uid[book_id] = pnl_factor
    else:
        # P&L weighting disabled - set all to neutral (1.0 = no effect)
        for book_id in normalized_kappas.keys():
            pnl_factors_uid[book_id] = 1.0

    return pnl_factors_uid


def _apply_activity_factors(uid, activity_factors, normalized_kappas, miner_roundtrip_volumes,
                            latest_roundtrip_volumes, latest_roundtrip_timestamps, config,
                            volume_cap_inv, activity_impact, simulation_timestamp,
                            decay_grace_period, decay_window_ns_inv, base_decay_factor,
                            time_acceleration_power):
    """STEP 4 helper: per-book activity boost / inactivity decay. Pure extraction.

    Mutates and returns the uid's activity-factor dict (same object semantics as
    the original `activity_factors.get(uid, ...)` in-place update).
    """
    activity_factors_uid = activity_factors.get(uid, {b: 0.0 for b in normalized_kappas})
    decay_rate = config['activity'].get('decay_rate', 1.0)

    for book_id, roundtrip_volume in miner_roundtrip_volumes.items():
        if latest_roundtrip_volumes[book_id] > 0:
            # ACTIVE BOOK: Calculate activity boost based on volume
            # Formula: 1 + (volume/volume_cap × activity_impact)
            activity_factors_uid[book_id] = min(
                1 + ((roundtrip_volume * volume_cap_inv) * activity_impact),
                2.0
            )
        else:
            # INACTIVE BOOK: Apply exponential decay
            if decay_rate == 0.0:
                # Decay disabled, skip this book
                continue

            latest_time = latest_roundtrip_timestamps[book_id]

            if latest_time > 0:
                # Calculate time since last activity
                inactive_time = max(0, simulation_timestamp - latest_time)
            else:
                # Never traded on this book, use full simulation time
                inactive_time = simulation_timestamp

            current_factor = activity_factors_uid[book_id]
            activity_multiplier = max(current_factor, 1.0)

            # Time acceleration: Decay accelerates based on how long inactive
            if inactive_time <= decay_grace_period:
                # Within grace period: no decay acceleration
                time_acceleration = 1.0
            else:
                # Beyond grace period: accelerated decay
                # The longer inactive, the faster the decay
                time_beyond_grace = inactive_time - decay_grace_period
                time_ratio = time_beyond_grace * decay_window_ns_inv
                # Quadratic acceleration (time_acceleration_power = 2.0)
                time_acceleration = 1 + (time_ratio ** time_acceleration_power) * decay_rate

            # Total acceleration combines current factor with time acceleration
            # Higher current factors decay faster (to prevent "coasting" on past activity)
            total_acceleration = activity_multiplier * time_acceleration
            total_acceleration = min(total_acceleration, 100.0)  # Safety cap

            # Apply exponential decay: factor *= base_decay_factor^acceleration
            try:
                decay_factor = base_decay_factor ** total_acceleration
                if not np.isfinite(decay_factor):
                    bt.logging.error(f"UID {uid} book {book_id}: Non-finite decay_factor")
                    decay_factor = 0.0
            except (OverflowError, ValueError) as e:
                bt.logging.error(f"UID {uid} book {book_id}: Decay overflow - {e}")
                decay_factor = 0.0

            # Update activity factor with decay
            activity_factors_uid[book_id] *= decay_factor

    return activity_factors_uid


def calculate_kappa_score(
    uid: int,
    kappa_values: Dict,
    activity_factors: Dict,
    pnl_factors: Dict,
    roundtrip_volumes: Dict,
    realized_pnl_history: Dict,
    config: Dict,
    simulation_config: Dict,
    simulation_timestamp: int
) -> float:
    """
    Calculate Kappa-based score with activity and P&L factor weighting.
    
    This function measures risk-adjusted trading quality (Kappa-3 metric) and weights it by:
    1. Trading activity (volume-based): Rewards active participation
    2. Profitability (P&L-based): Boosts scores for profitable trading
    
    The Kappa score component represents "quality of trading WHERE the miner traded."
    Activity and P&L factors are applied per-book to weight the quality measure.
    
    Scoring Flow:
    1. Normalize raw Kappa values per book to [0, 1] range
    2. Calculate volume-based activity factors per book (decay for inactivity)
    3. Calculate P&L-based multipliers per book (if enabled via config)
    4. Combine activity × P&L factors and apply to normalized Kappa per book
    5. Aggregate weighted Kappas across books with outlier penalty
    6. Return final Kappa score in [0, 1] range
    
    Args:
        uid: UID of miner being scored
        kappa_values: Kappa calculation results from kappa_3() {uid: {books: {book_id: kappa_value}}}
        activity_factors: Activity factor storage (updated in-place) {uid: {book_id: factor}}
        pnl_factors: P&L factor storage (updated in-place) {uid: {book_id: factor}}
        roundtrip_volumes: Trading volume history {uid: {book_id: {timestamp: volume}}}
        realized_pnl_history: Realized P&L from completed trades {uid: {timestamp: {book_id: pnl}}}
        config: Scoring configuration dict
        simulation_config: Simulation parameters (miner_wealth, publish_interval, etc)
        simulation_timestamp: Current simulation timestamp in nanoseconds
        
    Returns:
        float: Kappa score in [0, 1] range
    """
    # Early exit if no Kappa data for this miner (also guards new UIDs not yet in the dict)
    if not kappa_values.get(uid):
        return 0.0

    uid_kappa = kappa_values[uid]
    kappas = uid_kappa['books']  # Raw Kappa values per book from kappa_3()

    # ===== STEP 1: NORMALIZE KAPPA VALUES =====
    # Maps raw Kappa values to [0, 1] range for fair comparison
    # Normalization allows combining Kappas from different books on a common scale
    norm_min = config['kappa']['normalization_min']
    norm_max = config['kappa']['normalization_max']
    norm_range = norm_max - norm_min
    norm_range_inv = 1.0 / norm_range if norm_range != 0 else 0.0

    # Normalize kappas per book - keep None for books with insufficient data
    # None indicates the miner hasn't traded enough on that book to calculate reliable Kappa
    normalized_kappas = {book_id: None for book_id in activity_factors.get(uid, {}).keys()}
    
    for book_id, kappa_val in kappas.items():
        if kappa_val is not None:
            # Clamp to [0, 1] range: (kappa - min) / (max - min)
            normalized_kappas[book_id] = max(0.0, min(1.0, (kappa_val - norm_min) * norm_range_inv))

    # ===== STEP 2: CALCULATE ACTIVITY FACTOR PARAMETERS =====
    # Activity factors reward miners for trading volume relative to their capital
    # Volume cap together with impact parameter defines the threshold for maximum activity boost
    volume_cap = round(
        config['activity']['capital_turnover_cap'] * simulation_config['miner_wealth'],
        simulation_config['volumeDecimals']
    )
    volume_cap_inv = 1.0 / volume_cap if volume_cap > 0 else 0.0

    lookback = config['kappa']['lookback']  # simulation nanoseconds
    lookback_threshold = simulation_timestamp - lookback
    
    # Decay parameters: Activity factors decay for inactive books to incentivize consistent trading
    decay_grace_period = config['activity'].get('decay_grace_period', 600_000_000_000)
    activity_impact = config['activity'].get('impact', 0.33)  # Max boost from activity
    time_acceleration_power = 2.0  # Exponential decay acceleration
    
    # Calculate decay parameters
    # The decay window is the lookback period minus the grace period
    # During grace period: no decay (allows brief pauses without penalty)
    # After grace period: exponential decay kicks in
    # lookback and interval are both simulation ns -> number of scoring intervals
    total_intervals = lookback / config['interval']
    grace_intervals = decay_grace_period / config['interval']
    decay_window_intervals = total_intervals - grace_intervals
    
    # Safety check for decay window
    if decay_window_intervals <= 0:
        bt.logging.warning(f"UID {uid}: Invalid decay window (total={total_intervals}, grace={grace_intervals})")
        base_decay_factor = 0.999  # Fallback to very slow decay
    else:
        # Calculate base decay factor: 2^(-1/decay_window_intervals)
        # This creates exponential decay that reaches ~0.5 after decay_window_intervals periods
        base_decay_factor = 2 ** (-1 / decay_window_intervals)
        base_decay_factor = max(0.5, min(0.9999, base_decay_factor))  # Clamp to safe range
    
    decay_window_ns = lookback - decay_grace_period
    decay_window_ns_inv = 1.0 / decay_window_ns if decay_window_ns > 0 else 0.0

    # ===== STEP 3: COMPUTE ROUNDTRIP VOLUMES PER BOOK =====
    # Roundtrip volume = sum of trade sizes for completed buy-sell cycles
    # This measures actual trading activity, not just open positions
    sampling_interval = config['activity']['trade_volume_sampling_interval']
    sampled_timestamp = (simulation_timestamp // sampling_interval) * sampling_interval
    
    # The actual traded book-id set for this UID (netuids, e.g. [1..128] with
    # root excluded). Iterating this instead of range(len) is what stops the
    # top netuid being dropped and a phantom book 0 being invented / KeyError'd.
    book_ids = list(normalized_kappas.keys())

    # Compute compact roundtrip volumes for this UID
    miner_roundtrip_volumes, latest_roundtrip_volumes, latest_roundtrip_timestamps = (
        _aggregate_roundtrip_volumes(
            uid, roundtrip_volumes, book_ids, lookback_threshold, sampled_timestamp, sampling_interval
        )
    )

    # ===== STEP 4: CALCULATE VOLUME-BASED ACTIVITY FACTORS =====
    # Activity factors range from 0 to 2.0:
    # - 1.0 = neutral (no boost or penalty)
    # - <1.0 = penalty for inactivity (via exponential decay)
    # - >1.0 = boost for high volume (up to 2.0x at volume_cap)
    activity_factors_uid = _apply_activity_factors(
        uid, activity_factors, normalized_kappas, miner_roundtrip_volumes,
        latest_roundtrip_volumes, latest_roundtrip_timestamps, config,
        volume_cap_inv, activity_impact, simulation_timestamp,
        decay_grace_period, decay_window_ns_inv, base_decay_factor,
        time_acceleration_power,
    )

    # ===== STEP 5: CALCULATE P&L-BASED MULTIPLIERS =====
    # P&L factors boost/penalize Kappa scores based on realized profitability per book
    # This rewards miners who achieve good risk-adjusted returns AND make money
    # Range: 0.0 to (1 + config.kappa.pnl.impact)
    pnl_factors_uid = _compute_pnl_factors(
        uid, pnl_factors, normalized_kappas, config, lookback, simulation_config, realized_pnl_history, lookback_threshold
    )

    # ===== STEP 6: COMBINE ACTIVITY AND P&L FACTORS, APPLY TO KAPPA =====
    # Both factors are multiplicative: combined_factor = activity × pnl
    # This means miners need BOTH good activity AND good profitability for max boost
    # Asymmetric weighting is applied based on factor magnitude and Kappa value
    activity_weighted_normalized_kappas = {}
    
    for book_id in normalized_kappas.keys():
        activity_factor = activity_factors_uid[book_id]
        pnl_factor = pnl_factors_uid[book_id]
        norm_kappa = normalized_kappas[book_id]

        # A factor of exactly 0.0 is the never-observed marker a book keeps until one of its round
        # trips is seen inside the latest sampling bucket at a scoring tick. A book that carries a
        # kappa has realized round trips inside the lookback, so it is active by definition; the
        # marker survives only when scoring paused across a bucket (a validator restart), and left
        # in place it would weight a real kappa to the worst possible value. Seed it at neutral and
        # persist it, so the book is scored on its kappa and later ticks treat it like any other.
        if norm_kappa is not None and activity_factor == 0.0:
            activity_factor = 1.0
            activity_factors_uid[book_id] = 1.0

        combined_factor = activity_factor * pnl_factor
        
        if norm_kappa is None:
            # No Kappa data for this book (insufficient trading history)
            activity_weighted_normalized_kappas[book_id] = None
        else:
            # Apply combined factor with asymmetric weighting
            if combined_factor < 1 or norm_kappa > 0.5:
                weighted = combined_factor * norm_kappa
            else:
                weighted = (2 - combined_factor) * norm_kappa
            
            # Cap at 1.0 (normalized Kappa range)
            activity_weighted_normalized_kappas[book_id] = min(weighted, 1)

    uid_kappa['books_weighted'] = activity_weighted_normalized_kappas
    
    # ===== STEP 7: HANDLE INACTIVE BOOKS =====
    # Miners are allowed a certain number of inactive books without penalty
    max_inactive_books_ratio = config['max_inactive_books_ratio']
    total_books = len(normalized_kappas)
    max_inactive_books = int(max_inactive_books_ratio * total_books)
    
    # Separate books into: valid kappa vs no kappa (None)
    books_with_scores = []
    books_with_no_kappa = []
    
    for book_id, score in activity_weighted_normalized_kappas.items():
        if score is None:
            books_with_no_kappa.append(book_id)
        else:
            books_with_scores.append(score)
    
    num_books_no_kappa = len(books_with_no_kappa)
    
    # Determine scoring data
    if num_books_no_kappa <= max_inactive_books:
        # Can ignore all books with no kappa (within allowed limit)
        data = np.array(books_with_scores)
        
        uid_kappa['inactive_books'] = books_with_no_kappa
        uid_kappa['penalty_books'] = []
        
        bt.logging.trace(
            f"UID {uid}: Ignoring {num_books_no_kappa} books with no kappa "
            f"(≤ max_inactive_books={max_inactive_books}, {max_inactive_books_ratio*100:.1f}% of {total_books} books)"
        )
    else:
        # More than max_inactive_books have no kappa - excess contribute 0.0
        excess_inactive = num_books_no_kappa - max_inactive_books
        
        # Include valid scores + zeros for excess inactive books
        data = np.array(books_with_scores + [0.0] * excess_inactive)
        
        uid_kappa['inactive_books'] = books_with_no_kappa[:max_inactive_books]
        uid_kappa['penalty_books'] = books_with_no_kappa[max_inactive_books:]
        
        bt.logging.debug(
            f"UID {uid}: {num_books_no_kappa} books with no kappa "
            f"(> max_inactive_books={max_inactive_books}, {max_inactive_books_ratio*100:.1f}% of {total_books} books). "
            f"Ignoring {max_inactive_books}, penalizing {excess_inactive} as 0.0"
        )
    
    # A uid with no books at all leaves data empty: total_books==0 makes max_inactive_books
    # 0, so the branch above ignores zero inactive books and keeps an empty books_with_scores.
    # np.percentile raises on that, and guarding only the penalty would leave np.median([])
    # as nan to propagate into the weights, which is worse than the raise.
    if len(data) == 0:
        uid_kappa['activity_weighted_normalized_median'] = 0.0
        uid_kappa['penalty'] = 0.0
        uid_kappa['score'] = 0.0
        uid_kappa['num_scored_books'] = 0
        uid_kappa['scorable'] = False
        return 0.0

    # ===== STEP 8: CALCULATE OUTLIER PENALTY =====
    # Use the 1.5×IQR rule to detect left-hand outliers in the activity-weighted Kappas
    # Outliers indicate books where the miner performed significantly worse than their median
    # This penalizes inconsistent performance across books
    outlier_penalty = _outlier_penalty(data)

    # ===== STEP 9: FINAL KAPPA SCORE =====
    # The median of the activity-weighted Kappas provides the base score for the miner
    # Median is robust to outliers and represents "typical" performance across books
    activity_weighted_normalized_median = np.median(data)
    
    # The penalty factor is subtracted from the base score to punish particularly  poor performance on any particular book
    kappa_score = max(activity_weighted_normalized_median - abs(outlier_penalty), 0.0)

    # Store metadata for debugging/reporting
    uid_kappa['activity_weighted_normalized_median'] = activity_weighted_normalized_median
    uid_kappa['penalty'] = abs(outlier_penalty)
    uid_kappa['score'] = kappa_score
    uid_kappa['num_scored_books'] = len(data)
    # Scorable = the miner has a valid Kappa on at least one book this round. Empty
    # books_with_scores means every book is still inside its min_lookback window (raw
    # Kappa None) — not yet scorable, distinct from a scored-but-poor miner whose valid
    # book Kappas normalize to ~0. Consumed by apply_track_record_ema to keep a fresh
    # UID's annealing counter at 0 through warmup.
    uid_kappa['scorable'] = len(books_with_scores) > 0
    
    return kappa_score


def calculate_pnl_score(
    realized_pnl_history: Dict,
    uid: int,
    lookback: int,
    interval: int,
    lookback_threshold: int,
    miner_wealth: float,
    book_count: int,
    max_inactive_books_ratio: float,
    config: Dict,
    book_ids: list = None,
) -> float:
    """
    Calculate normalized P&L score using per-book daily returns with median aggregation.
    
    This function measures absolute profitability per book:
    - Calculates daily return for EACH book independently
    - Uses per-book capital (miner_wealth, which is already per-book) as reference
    - Allows up to max_inactive_books to have zero P&L without penalty
    - Excess inactive books contribute 0.0 to the median calculation
    - Takes MEDIAN across scored books (consistent with Kappa methodology)
    - Maps to [-0.5, 0.5] with 0.0 as neutral (breakeven)
    
    Scoring Philosophy:
    - Per-book calculation: Prevents one profitable book from masking losses elsewhere
    - Inactive book tolerance: Miners can focus on subset of books without penalty
    - Excess inactive penalty: Too many inactive books dilute the score toward 0.0
    - Median aggregation: Robust to outliers, represents "typical" book performance
    - Consistent with Kappa: Both use per-book → median with inactive tolerance
    
    Args:
        realized_pnl_history: P&L history from completed trades
            Format: {uid: {timestamp: {book_id: pnl}}}
        uid: UID to score
        lookback: Lookback assessment window in simulation nanoseconds
        interval: Interval duration in nanoseconds (unused; retained for signature stability)
        lookback_threshold: Minimum timestamp to include (pre-calculated)
        miner_wealth: Total initial capital across all books
        book_count: Number of books in simulation
        max_inactive_books_ratio: Ratio of books allowed to be inactive (e.g., 0.375)
        config: Normalization config with optional keys:
            - min_daily_return: Floor for daily return (default: -1.0 = -100%)
            - max_daily_return: Cap for daily return (default: 1.0 = +100%)
        
    Returns:
        float: P&L score in [-0.5, 0.5] range where:
            -0.5 = worst possible (median book lost 100% daily)
             0.0 = neutral (median book breakeven)
            +0.5 = best possible (median book gained 100% daily)
    """
    # Early exit if no P&L data
    if uid not in realized_pnl_history:
        return 0.0  # Neutral score for no P&L data
    
    # ===== STEP 1: CALCULATE REALIZED P&L PER BOOK =====
    # Aggregate realized P&L per book over lookback window
    book_realized_pnl = {}
    for timestamp, books_dict in realized_pnl_history[uid].items():
        if timestamp >= lookback_threshold:
            for book_id, pnl in books_dict.items():
                if book_id not in book_realized_pnl:
                    book_realized_pnl[book_id] = 0.0
                book_realized_pnl[book_id] += pnl
    
    # If no realized P&L in lookback window, return neutral
    if not book_realized_pnl:
        return 0.0
    
    # ===== STEP 2: CALCULATE DAILY RETURN RATIO PER BOOK =====
    # Per-book capital allocation
    DAILY_NS = 86400_000_000_000  # 24 hours in nanoseconds
    # `lookback` is already the assessment window in simulation nanoseconds
    # (scoring.kappa.lookback). Do NOT multiply by `interval` again — that was a
    # leftover from when lookback was an interval count, and it inflated the
    # daily reference capital by `interval`, driving every return ratio to ~0.
    assessment_window_ns = lookback
    window_fraction = assessment_window_ns / DAILY_NS
    
    # `miner_wealth` is the PER-BOOK initial capital (confirmed against
    # initial_balances: each miner starts with ~miner_wealth on EVERY book),
    # NOT the total across books — so do not divide by book_count. This matches
    # the per-book reference used in _compute_pnl_factors (miner_wealth * window).
    capital_per_book = miner_wealth
    pnl_reference_per_book = capital_per_book * window_fraction
    
    if pnl_reference_per_book == 0:
        bt.logging.warning(
            f"UID {uid}: Per-book P&L reference is zero "
            f"(miner_wealth={miner_wealth}, book_count={book_count})"
        )
        return 0.0
    
    # Get normalization bounds
    min_daily = config.get('min_daily_return', -1.0)
    max_daily = config.get('max_daily_return', 1.0)
    
    # Calculate daily return ratio per book. Iterate the actual traded book-id
    # set (netuids) when provided; fall back to 0-based range for legacy callers.
    _bids = list(range(book_count)) if book_ids is None else list(book_ids)
    books_with_pnl = []  # Books that traded
    books_inactive = []  # Books with no P&L

    for book_id in _bids:
        book_pnl = book_realized_pnl.get(book_id, 0.0)
        
        if book_pnl == 0.0:
            # No P&L on this book (inactive)
            books_inactive.append(book_id)
        else:
            # Normalize to daily return for this book
            daily_return_ratio = book_pnl / pnl_reference_per_book
            
            # Clip to expected bounds
            daily_return_ratio = max(min_daily, min(max_daily, daily_return_ratio))
            
            books_with_pnl.append(daily_return_ratio)
    
    # ===== STEP 3: HANDLE INACTIVE BOOKS =====
    # Calculate max allowed inactive books
    max_inactive_books = int(max_inactive_books_ratio * len(_bids))
    num_inactive = len(books_inactive)
    
    # Determine which books to include in scoring
    if num_inactive <= max_inactive_books:
        # Can ignore all inactive books (within allowed limit)
        scoring_data = books_with_pnl
        
        bt.logging.trace(
            f"UID {uid} P&L: Ignoring {num_inactive} inactive books "
            f"(≤ max_inactive_books={max_inactive_books}, "
            f"{max_inactive_books_ratio*100:.1f}% of {book_count} books)"
        )
    else:
        # More than max_inactive_books are inactive - excess contribute 0.0
        excess_inactive = num_inactive - max_inactive_books
        
        # Include active books + zeros for excess inactive books
        scoring_data = books_with_pnl + [0.0] * excess_inactive
        
        bt.logging.debug(
            f"UID {uid} P&L: {num_inactive} inactive books "
            f"(> max_inactive_books={max_inactive_books}, "
            f"{max_inactive_books_ratio*100:.1f}% of {book_count} books). "
            f"Ignoring {max_inactive_books}, penalizing {excess_inactive} as 0.0"
        )
    
    # ===== STEP 4: TAKE MEDIAN ACROSS SCORED BOOKS =====
    # If no books to score, return neutral
    if not scoring_data:
        return 0.0
    
    # Median is robust to outliers and represents "typical" book performance
    median_daily_return = np.median(scoring_data)
    
    # ===== STEP 5: MAP TO [-0.5, 0.5] SCORE =====
    # Map median daily return to P&L score
    pnl_score = median_daily_return / 2.0
    
    bt.logging.trace(
        f"UID {uid}: P&L score calculation - "
        f"active_books={len(books_with_pnl)}, "
        f"inactive_books={num_inactive}, "
        f"scored_books={len(scoring_data)}, "
        f"median_return={median_daily_return*100:.1f}%, "
        f"pnl_score={pnl_score:.4f}"
    )
    
    return pnl_score


def _gentrx_rank_normalize(gentrx_scores: Dict) -> Dict[int, float]:
    """Rank-normalize raw GenTRX gradient scores to [0, 1].

    Maps raw scores (arbitrary range, often negative) to a uniform [0, 1]
    distribution based on rank among all scored miners this round.
    Ties get the same rank. Miners not in gentrx_scores are absent from output.

    Returns {uid: normalized_score} where 1.0 = best, 0.0 = worst.
    """
    if not gentrx_scores:
        return {}

    scored = {}
    for uid_key, entry in gentrx_scores.items():
        if isinstance(entry, dict) and not entry.get('accepted'):
            continue
        uid_int = int(uid_key) if isinstance(uid_key, str) else uid_key
        if isinstance(entry, dict):
            scored[uid_int] = entry.get('score', 0.0)
        else:
            scored[uid_int] = float(entry) if entry is not None else 0.0

    if not scored:
        return {}
    if len(scored) == 1:
        uid = next(iter(scored))
        # Single miner: 1.0 if positive, 0.0 if negative
        return {uid: 1.0 if scored[uid] > 0 else 0.0}

    # Sort by score ascending — rank 0 = worst, rank N-1 = best
    sorted_uids = sorted(scored.keys(), key=lambda u: scored[u])
    n = len(sorted_uids)
    result = {}
    for rank, uid in enumerate(sorted_uids):
        result[uid] = rank / (n - 1)  # [0.0, 1.0]
    return result


def kappa_stub(skipped: bool = False) -> Dict:
    """A kappa_values entry for a uid whose kappa-3 was not computed this cycle, in the full reporting shape.

    kappa_values doubles as the per-uid reporting carrier, and the report reads it by key. The two stubs
    this replaces were {'books': {}} (a uid kappa-3 could not score while the de-beta weight is nonzero) and
    {'books': {}, 'books_weighted': {}, 'skipped': True} (kappa weight 0): both truthy, neither with a
    median, so report.py's kappa_values['median'] raised and the report worker died every cycle, from
    the first cycle after a fresh registration onwards.
    Same keys as the zeroed slot in trade.py and the init default in validator.py.
    """
    stub = {
        'books': {}, 'books_weighted': {},
        'total': None, 'average': None, 'median': None,
        'normalized_average': 0.0, 'normalized_median': 0.0, 'normalized_total': 0.0,
        'activity_weighted_normalized_median': 0.0,
        'penalty': 0.0, 'score': 0.0,
    }
    if skipped:
        stub['skipped'] = True
    return stub


def score_uid(validator_data: Dict, uid: int) -> Tuple[float, float]:
    """
    Computes the per-UID trading and gentrx scores for the two-pool allocation.

    Two pools, two scores:

    TRADING SCORE = kappa_weight * kappa + pnl_weight * pnl
        - kappa: per-book risk-adjusted returns (Kappa-3 metric), already
          weighted by activity and P&L factors and aggregated across books
        - pnl: aggregate realized P&L normalized to daily return
        - kappa_weight + pnl_weight must equal 1.0 (validated at init)

    GENTRX SCORE = post-EMA rank-normalized gradient quality
        - Rank-normalized to [0, 1] across miners scored this round
        - Per-UID EMA smoothing (alpha=0.1) over rounds
        - 0 for miners that did not submit gradients this round
        - Computed only when --scoring.gentrx.simulation_share > 0

    Pool combination, Pareto multiplication, slow EMA, and burn allocation
    happen downstream in `prepare_weights`. This function returns the raw
    per-UID inputs for both pools.

    Args:
        validator_data (Dict): Snapshot of validator state used for scoring,
            including kappa_values, activity_factors, pnl_factors,
            roundtrip_volumes, realized_pnl_history, config, simulation_config,
            simulation_timestamp, gentrx_scores, and gentrx_ema.
        uid (int): UID of the miner to score.

    Returns:
        Tuple[float, float]: (trading_score, gentrx_score), each in [0, 1].
    """
    # Extract required data from validator state
    kappa_values = validator_data['kappa_values']
    activity_factors = validator_data['activity_factors']
    pnl_factors = validator_data['pnl_factors']
    roundtrip_volumes = validator_data['roundtrip_volumes']
    realized_pnl_history = validator_data['realized_pnl_history']
    config = validator_data['config']['scoring']
    simulation_config = validator_data['simulation_config']
    simulation_timestamp = validator_data['simulation_timestamp']

    # De-beta full-replace: when STEP 4b will overwrite the trading score this cycle, the kappa and
    # PnL components are dead computation (score_uids already skipped the kappa-3 batch under the
    # same condition), so both report 0.0 rather than a value that was never going to be used.
    debeta_cfg = config.get('debeta', {}) or {}
    debeta_map = validator_data.get('debeta_scores') or {}
    # FLAT composition: trading = kappa.weight*kappa + pnl.weight*pnl + debeta.weight*debeta, the
    # three weights validated to sum to 1 at init. A component is computed iff its weight is
    # nonzero; de-beta is always computed (cheap, and the decomposition must stay visible).
    # An empty de-beta map (warming/exception) renormalizes onto the legacy components.
    _debeta_replace = bool(debeta_map)
    _debeta_weight = max(0.0, min(1.0, float(debeta_dial(debeta_cfg, 'weight'))))
    _kappa_dead = float(config['kappa'].get('weight', 0.0)) <= 0.0

    # ===== STEP 1: CALCULATE KAPPA SCORE COMPONENT =====
    # This calculates risk-adjusted returns with activity and P&L weighting
    # The Kappa score already includes:
    # - Per-book activity factors (volume-based participation weighting)
    # - Per-book P&L factors (profitability-based quality weighting)
    # - Outlier penalty (consistency enforcement)
    kappa_score = 0.0 if _kappa_dead else calculate_kappa_score(
        uid=uid,
        kappa_values=kappa_values,
        activity_factors=activity_factors,
        pnl_factors=pnl_factors,
        roundtrip_volumes=roundtrip_volumes,
        realized_pnl_history=realized_pnl_history,
        config=config,
        simulation_config=simulation_config,
        simulation_timestamp=simulation_timestamp
    )

    # ===== STEP 2: P&L COMPONENT =====
    pnl_config = config.get('pnl', {})
    pnl_score_weight = pnl_config.get('weight', 0.0)
    pnl_score = 0.0

    if pnl_score_weight > 0:
        # PnL score has its own explicit assessment window (scoring.pnl.lookback),
        # independent of the kappa window; falls back to kappa.lookback if unset.
        lookback = pnl_config.get('lookback', config['kappa']['lookback'])  # simulation nanoseconds
        lookback_threshold = simulation_timestamp - lookback

        pnl_score = calculate_pnl_score(
            realized_pnl_history=realized_pnl_history,
            uid=uid,
            lookback=lookback,
            interval=config['interval'],
            lookback_threshold=lookback_threshold,
            miner_wealth=simulation_config['miner_wealth'],
            book_count=simulation_config['book_count'],
            max_inactive_books_ratio=config['max_inactive_books_ratio'],
            config=pnl_config.get('normalization', {}),
            book_ids=simulation_config.get('book_ids'),
        )

    # ===== STEP 3: GenTRX COMPONENT =====
    # Computed only when the gentrx pool is funded. Output is the raw
    # rank-normalized + per-UID EMA-smoothed score in [0, 1]. Pool sizing
    # (simulation_pool * gentrx_simulation_share * N/N_target) is applied
    # downstream in prepare_weights.
    gentrx_config = config.get('gentrx', {})
    gentrx_sim_share = gentrx_config.get('simulation_share', 0.0)
    gentrx_score = 0.0

    if gentrx_sim_share > 0:
        gentrx_scores = validator_data.get('gentrx_scores', {})
        gentrx_ranked = _gentrx_rank_normalize(gentrx_scores)
        round_score = gentrx_ranked.get(uid, 0.0)
        gentrx_ema = validator_data.get('gentrx_ema', {})
        alpha = gentrx_config.get('ema_alpha', 0.1)
        # Bootstrap new miners at 0 instead of `round_score`. The previous
        # default seeded the EMA from the first observed score, which gave
        # newly-registered miners their full round score immediately and
        # made multi-round consistency irrelevant for them. With alpha=0.1
        # a new miner now reaches 90% of their steady-state score in ~22
        # rounds; this is closer to the EMA's intended "trust accrues over
        # time" semantics.
        prev = gentrx_ema.get(uid, 0.0)
        # Per-round idempotency: track which (uid, round) pairs we have
        # already applied EMA for so a repeated call to `score_uid` within
        # the same round can't double-apply the smoothing. The round id
        # comes from validator_data['gentrx_round'] when available; absent
        # that key (legacy callers) we fall back to the non-idempotent
        # behaviour with a debug log.
        round_id = validator_data.get('gentrx_round')
        applied: set = validator_data.setdefault('_gentrx_ema_applied', set())
        ema_key = (uid, round_id) if round_id is not None else None
        if ema_key is not None and ema_key in applied:
            # Already applied this round — return the cached EMA without
            # mutating it again.
            gentrx_score = gentrx_ema.get(uid, 0.0)
        else:
            gentrx_score = alpha * round_score + (1.0 - alpha) * prev
            gentrx_ema[uid] = gentrx_score
            if ema_key is not None:
                applied.add(ema_key)

    # ===== STEP 4: TRADING SCORE (kappa + pnl, weighted-sum, clamp) =====
    # kappa_weight + pnl_weight must sum to 1.0 within the trading pool
    # (validated at validator init).
    kappa_weight = config['kappa'].get('weight', 0.0)

    trading_score = (kappa_weight * kappa_score) + (pnl_score_weight * pnl_score)
    trading_score = max(0.0, min(1.0, trading_score))
    # Warming/exception fallback: with no de-beta map, its weight share renormalizes onto the
    # legacy components so the score keeps its scale (the EMA standing must not read a config
    # step or a warmup as a skill change).
    if not _debeta_replace and _debeta_weight > 0.0 and _debeta_weight < 1.0:
        trading_score = min(1.0, trading_score / (1.0 - _debeta_weight))
    gentrx_score = max(0.0, min(1.0, gentrx_score))

    # ===== STEP 4b: DE-BETA (P8) OPTION A — full-replace of the trading score =====
    # When enabled AND the de-beta produced a cycle-wide score map (coverage guard passed upstream),
    # the drift-stripped making+skill rank REPLACES the kappa+pnl trading score. The downstream
    # track-record EMA + floor + Pareto pipeline is applied to it unchanged (so the newcomer-warmup
    # seed and de-concentration guards still hold). A uid absent from the map (never traded) -> 0.
    debeta_applied = False
    if _debeta_replace:
        _deb = max(0.0, min(1.0, float(debeta_map.get(uid, 0.0))))
        # Flat: the legacy terms above already carry their own weights; de-beta adds its share.
        # (0,0,1) is the characterized full replacement; weight 0 publishes without paying.
        trading_score = trading_score + _debeta_weight * _deb
        debeta_applied = True

    # A miner kappa-3 could not score (no realized data -> None entry) must still get a reporting
    # carrier when de-beta applies OR the transition weight is set: warming cycles at a nonzero
    # rung must publish the dial and the raw trading score for every miner, or the live blend
    # invariant (and the dashboards) lose exactly the cycles the ladder gates watch.
    if (debeta_applied or _debeta_weight > 0.0) and not kappa_values.get(uid):
        kappa_values[uid] = kappa_stub()
    if kappa_values.get(uid):
        uid_kappa = kappa_values[uid]
        uid_kappa['pnl_score'] = pnl_score if pnl_score_weight > 0 else None
        uid_kappa['gentrx_score'] = gentrx_score if gentrx_sim_share > 0 else None
        uid_kappa['kappa_weight'] = kappa_weight
        uid_kappa['pnl_score_weight'] = pnl_score_weight
        uid_kappa['gentrx_simulation_share'] = gentrx_sim_share
        uid_kappa['debeta_score'] = float(debeta_map.get(uid, 0.0)) if debeta_applied else None
        # The decomposition the dashboards publish. Without these a miner sees kappa moving
        # while emissions follow a score kappa no longer contributes to.
        _d = (validator_data.get('debeta_detail') or {}).get(uid) if debeta_applied else None
        uid_kappa['making_raw'] = _d['making_raw'] if _d else None
        uid_kappa['making_rank'] = _d['making_rank'] if _d else None
        uid_kappa['skill_raw'] = _d['skill_raw'] if _d else None
        uid_kappa['skill_rank'] = _d['skill_rank'] if _d else None
        uid_kappa['p11_factor'] = _d['p11_factor'] if _d else None
        uid_kappa['s3_factor'] = _d.get('making_s3_factor') if _d else None
        uid_kappa['bg_share'] = _d.get('bg_share') if _d else None
        uid_kappa['making_realized'] = _d.get('making_realized') if _d else None
        uid_kappa['making_captured'] = _d.get('making_captured') if _d else None
        uid_kappa['making_basis'] = _d.get('making_basis') if _d else None
        uid_kappa['present'] = ((1.0 if _d.get('present', True) else 0.0) if _d else None)
        # 0.6.2 skill-leg quantities, published whatever the dials say so a form can be read before it pays.
        for _k in ('making_paid', 'skill_factor',
                   'skill_mark_alt', 'skill_net_alpha_mark_alt', 'skill_mark_closeout', 'skill_net_alpha_mark_closeout', 'maker_notional_two_sided', 'at_best_seconds', 'best_size', 'skill_books_kept', 'skill_pool_factor', 'notional',
                   'presence_share', 'skill_coverage_factor', 'coverage_books',
                   'skill_p11_factor', 'skill_net_alpha', 'skill_shrunk_self', 'skill_shrunk_eb', 'conjunction',
                   'dust_takes', 'dust_makes', 'dust_take_share'):
            uid_kappa[_k] = _d.get(_k) if _d else None
        uid_kappa['debeta_w_make'] = validator_data.get('debeta_w_make') if debeta_applied else None
        uid_kappa['debeta_floor'] = validator_data.get('debeta_floor') if debeta_applied else None
        # The weight is the CONFIG dial, meaningful every cycle (warming included): the live blend
        # invariant needs it to reconstruct the renormalized legacy composition, and a gauge that
        # vanishes during warmup reads as "de-beta off" on the dashboards.
        uid_kappa['debeta_weight'] = _debeta_weight
        if debeta_applied:
            # Under de-beta these carry DE-BETA coverage, not the kappa leg's (whose count is a
            # penalty-floor artifact: a constant for idle miners). Map membership = passed coverage.
            uid_kappa['num_scored_books'] = (_d.get('skill_books', 0) if _d else 0)
            uid_kappa['scorable'] = uid in debeta_map
        uid_kappa['trading_score'] = trading_score
        uid_kappa['final_score'] = trading_score

    bt.logging.trace(
        f"UID {uid}: score - "
        f"kappa={kappa_score:.4f} (w={kappa_weight:.2f}), "
        f"pnl={pnl_score:.4f} (w={pnl_score_weight:.2f}), "
        f"trading={trading_score:.4f}, "
        f"gentrx={gentrx_score:.4f} (sim_share={gentrx_sim_share:.4f})"
    )

    return trading_score, gentrx_score

def score_uids(validator_data: Dict) -> Tuple[Dict[int, float], Dict[int, float]]:
    """
    Computes per-UID trading and gentrx scores for all UIDs in this round.

    Orchestrates the Kappa-3 calculation, then iterates UIDs through
    `score_uid` to produce the two-pool inputs.

    Returns:
        Tuple[Dict[int, float], Dict[int, float]]:
            (trading_scores, gentrx_scores) keyed by UID, each in [0, 1].
    """
    config = validator_data['config']['scoring']
    uids = validator_data['uids']
    deregistered_uids = validator_data['deregistered_uids']
    simulation_config = validator_data['simulation_config']
    kappa_values = validator_data['kappa_values']
    kappa_cache = validator_data['kappa_cache']
    realized_pnl_history = validator_data['realized_pnl_history']
    tau = config['kappa']['tau']

    # De-beta full-replace (STEP 4b) makes the kappa-3 result dead computation (~1s/cycle plus a
    # loky worker pool), so it is skipped whenever the replacement will actually fire. The guard is
    # the SAME condition as STEP 4b: any de-beta fallback (disabled, warming, exception -> empty
    # map) restores kappa scoring in the same cycle with nothing to rebuild (kappa_3 recomputes
    # from realized_pnl_history; the cache is fingerprint-keyed). kappa_values doubles as the
    # per-uid reporting carrier, so skipped uids get explicit stubs rather than absence (reporting
    # would drop them) or stale last-cycle values (dashboards would show kappa that was not
    # computed this cycle).
    # FLAT weights (validated to sum to 1): a component is computed iff its own weight is nonzero.
    # kappa.weight 0 makes the batch dead computation in every path, warming fallback included
    # (renormalization uses the weights as configured, so a zero-weight kappa contributes nothing).
    # Stub entries keep the reporting carrier.
    if float(config['kappa'].get('weight', 0.0)) <= 0.0:
        for uid in uids:
            kappa_values[uid] = kappa_stub(skipped=True)
        bt.logging.debug(f"de-beta replace active: kappa-3 computation skipped for {len(uids)} uids")
    elif config['kappa']['parallel_workers'] == 0:
        cache_updates = {}
        for uid in uids:
            realized_pnl_value = realized_pnl_history.get(uid, {})
            kappa_result = kappa_3(
                uid,
                realized_pnl_value,
                tau,
                config['kappa']['lookback'],
                config['kappa']['normalization_min'],
                config['kappa']['normalization_max'],
                config['kappa']['min_lookback'],
                config['kappa']['min_realized_observations'],
                simulation_config['grace_period'],
                deregistered_uids,
                simulation_config['book_count'],
                cache=kappa_cache,
                book_ids=simulation_config.get('book_ids')
            )
            kappa_values[uid] = kappa_result
            fingerprint = _get_pnl_fingerprint(realized_pnl_value)
            cache_updates[uid] = (fingerprint, kappa_result)
        kappa_cache.update(cache_updates)        
    else:
        if config['kappa']['parallel_workers'] == -1:
            num_processes = len(config['kappa']['reward_cores'])
        else:
            num_processes = config['kappa']['parallel_workers']
        total_uids = len(uids)
        batch_size = max(1, total_uids // num_processes)
        batches = []
        for i in range(0, total_uids, batch_size):
            batch = uids[i:i+batch_size]
            if batch:
                batches.append(batch)
        # Pass ALL reward_cores (not truncated by batch count) so the (cores,)
        # tuple identity into get_reusable_executor stays stable across cycles
        # and loky reuses the warm pool instead of rebuilding it every time.
        # Idle workers when len(batches) < len(cores) are harmless (~KB of RAM).
        actual_cores = config['kappa']['reward_cores']
        bt.logging.debug(
            f"Parallel kappa calculation: {total_uids} UIDs split into {len(batches)} batches "
            f"(batch sizes: {[len(b) for b in batches]}) across {len(actual_cores)} cores"
        )
        
        kappa_results, cache_updates = batch_kappa_3(
            realized_pnl_history,
            tau,
            batches,
            config['kappa']['lookback'],
            config['kappa']['normalization_min'],
            config['kappa']['normalization_max'],
            config['kappa']['min_lookback'],
            config['kappa']['min_realized_observations'],
            simulation_config['grace_period'],
            deregistered_uids,
            simulation_config['book_count'],
            cache=kappa_cache,
            cores=actual_cores,
            book_ids=simulation_config.get('book_ids')
        )
        kappa_values.update(kappa_results)
        kappa_cache.update(cache_updates)

    validator_data['kappa_values'] = kappa_values

    trading_scores: Dict[int, float] = {}
    gentrx_scores: Dict[int, float] = {}
    for uid in uids:
        t, g = score_uid(validator_data, uid)
        trading_scores[uid] = t
        gentrx_scores[uid] = g
    return trading_scores, gentrx_scores

def distribute_rewards(rewards: list, config: Dict) -> torch.FloatTensor:
    """
    Distributes rewards using a Pareto distribution to create variance in reward allocation.

    Args:
        rewards (list): List of raw reward scores for each UID
        config (Dict): Configuration dictionary containing rewarding parameters with keys:
            - rewarding.seed (int): Random seed for reproducibility
            - rewarding.pareto.shape (float): Shape parameter for Pareto distribution
            - rewarding.pareto.scale (float): Scale parameter for Pareto distribution

    Returns:
        torch.FloatTensor: Tensor of distributed rewards maintaining the original order of UIDs
    """
    rng = np.random.default_rng(config['rewarding']['seed'])
    num_uids = len(rewards)
    distribution = torch.FloatTensor(sorted(
        config['rewarding']['pareto']['scale'] *
        rng.pareto(config['rewarding']['pareto']['shape'], num_uids)
    ))
    rewards_tensor = torch.FloatTensor(rewards)
    sorted_rewards, sorted_indices = rewards_tensor.sort()
    distributed_rewards = distribution * sorted_rewards
    return torch.gather(distributed_rewards, 0, sorted_indices.argsort())


def apply_reward_floor(rewards: list, config: Dict) -> list:
    """Soft floor on trading scores: below a percentile of active miners, scores are
    smoothly tapered toward zero so a fleet of merely-adequate UIDs stops earning and
    the payout concentrates on genuine performers (which the existing deregistration
    then culls). A taper — not a cliff — so borderline honest miners are cushioned
    rather than knocked flat.

    Gated by `rewarding.floor.enabled`; a no-op (returns input unchanged) when off,
    so default behaviour is untouched. Ownership-agnostic: it acts on the score
    distribution only, no IP/coldkey/counterparty rules.

    factor(r) ramps linearly from 0 at `lo = thr*(1-softness)` to 1 at `thr`, where
    `thr` is the `percentile`-th percentile of positive scores; softness in (0, 1]
    sets the taper width (→0 approaches a hard cliff, 1 tapers from zero up to thr).
    """
    floor_cfg = (config.get('rewarding') or {}).get('floor') or {}
    if not floor_cfg.get('enabled'):
        return rewards
    arr = np.asarray(rewards, dtype=np.float64)
    active = arr[arr > 0]
    if active.size < 2:
        return rewards
    pct = float(floor_cfg.get('percentile', 50.0))
    softness = min(max(float(floor_cfg.get('softness', 0.5)), 1e-6), 1.0)
    thr = float(np.percentile(active, pct))
    if thr <= 0:
        return rewards
    lo = thr * (1.0 - softness)
    factor = np.clip((arr - lo) / (thr - lo), 0.0, 1.0) if thr > lo else (arr >= thr).astype(float)
    return (arr * factor).tolist()



def making_pool_inputs(detail, all_uids, trading_scores, w, w_make):
    """Split the trading score into what the Pareto ladder ranks and what the making pool pays.

    The making leg's own contribution to the score, w*w_make*making_rank, comes OUT of the ladder
    input; the pool is paid on each uid's share of captured spread (making_raw, post-P11). That is
    what a designated market maker programme pays for: a unit of obligation met, not an account
    holding a rank position. The ladder pays rank positions with a steep top, so an operator whose
    accounts occupy the top positions collects many top-of-curve weights whatever its aggregate
    service. Splitting one uid's capture across k uids
    leaves the operator's pool total unchanged, so cloning gains nothing and no identity rule is
    needed. Skill keeps the ladder: superlinear reward for the best predictors is that leg's
    purpose, and clones of one signal compete for the same fills and split the same alpha.

    Absent uids (presence gate) contribute nothing to the pool and receive nothing from it.

    Args:
        detail: The per-uid de-beta decomposition (``making_rank``, ``making_raw``, ``present``).
        all_uids: Uids in emission order.
        trading_scores: The published trading score per uid.
        w: ``scoring.debeta.weight``.
        w_make: ``scoring.debeta.w_make``.

    Returns:
        (ladder_scores, making_term, making_share) keyed by uid; the share sums to 1 (or to 0 when
        nothing was captured).
    """
    term, raw = {}, {}
    for uid in all_uids:
        d = detail.get(uid) or {}
        term[uid] = w * w_make * float(d.get('making_rank') or 0.0)
        raw[uid] = max(0.0, _making_credit(d)) if d.get('present', True) else 0.0
    tot = sum(raw.values())
    share = {uid: (raw[uid] / tot if tot > 0 else 0.0) for uid in all_uids}
    ladder = {uid: max(0.0, float(trading_scores.get(uid, 0.0)) - term[uid]) for uid in all_uids}
    return ladder, term, share


def pool_ladder_input(mode, ladder_scores, trading_scores, all_uids):
    """Which score the Pareto ladder ranks while a making pool is paying part of emission.

    `proportional` ranks the making-stripped input from `making_pool_inputs`, which at de-beta weight
    1.0 is exactly (1 - w_make) * skill_rank. That is what cures concentration and also what costs:
    the ladder's share of emission becomes a pot decided on skill alone, and an account with no maker
    volume can win it outright.

    `proportional_blended` pays the same pool on the same shares and leaves the ladder on the full
    blended score, so a zero-maker account is capped by its making rank again. The cost is that making
    is then paid on both surfaces. It is a middle setting, not a free one: the largest operator's
    share sits between plain proportional's and the pool off's, and so does what cloning the same
    captured spread across uids gains.

    Args:
        mode: ``scoring.debeta.making_pool``.
        ladder_scores: The making-stripped input from `making_pool_inputs`.
        trading_scores: The published (post-EMA) trading score per uid.
        all_uids: Uids in emission order.
    Returns:
        dict: The ladder input to rank, keyed by uid.
    """
    if mode == "proportional_blended":
        return {uid: float(trading_scores.get(uid, 0.0)) for uid in all_uids}
    return ladder_scores


def skill_pool_share(detail, all_uids, min_books):
    """What a proportional SKILL pool pays each uid: its share of net alpha, times its counterparty
    factor, among uids whose skill is positive on at least `min_books` qualifying books.

    The skill ladder over kappa is a tournament: kappa is magnitude-blind, so one predictor split k
    ways keeps the full kappa on every clone and collects k rank positions (14.03x from one account to
    sixteen, against real alphas). Net alpha is additive, so this share is cloning-invariant by
    construction, and the magnitude floor then penalises the split. The kappa gate is the allocator's
    track record: consistency decides who is in, P&L decides how much. The counterparty factor keeps a
    fed maker's manufactured alpha out, which on a rank ladder it only partly does and here does in
    full. Absent uids take nothing. Returns shares summing to 1, or all zero when nobody is eligible,
    in which case the caller keeps the ladder for that half.

    Args:
        detail: The per-uid de-beta decomposition (``skill_raw``, ``skill_net_alpha``, ``skill_books``,
            ``skill_p11_factor``, ``present``).
        all_uids: Uids in emission order.
        min_books: ``scoring.debeta.skill_min_books``.

    Returns:
        dict: ``{uid: share}``.
    """
    raw = {}
    for uid in all_uids:
        d = detail.get(uid) or {}
        ok = (d.get("present", True) and float(d.get("skill_raw") or 0.0) > 0.0
              and int(d.get("skill_books") or 0) >= int(min_books or 0))
        raw[uid] = (max(0.0, float(d.get("skill_net_alpha") or 0.0)) * float(d.get("skill_p11_factor", 1.0) or 0.0)
                    if ok else 0.0)
        if "skill_factor" in d:
            raw[uid] *= float(d["skill_factor"])
    tot = sum(raw.values())
    return {uid: (raw[uid] / tot if tot > 0 else 0.0) for uid in all_uids}


def _making_credit(d) -> float:
    """The making credit the pool shares: the scoring-rule dials' paid credit when they set one, else making_raw."""
    if "making_paid" in d:
        return float(d["making_paid"])
    return float(d.get('making_raw') or 0.0)


# a persistence window for skill_persist_windows: one simulated hour
RULE_WINDOW_NS = 3600 * 10 ** 9


def making_rule_credit(credit, alpha, mtm, quality, offset=0.0, pnl_penalty=0.0, quality_floor=0.0) -> float:
    """A uid's making credit under the making-side scoring-rule dials, each off at 0: the negative inventory alpha
    offset, max(0, credit + offset * min(0, alpha)); then the mark-to-market penalty, max(0, credit + pnl_penalty *
    min(0, mtm)); then the markout-quality floor, no credit at a quality under it."""
    c = max(0.0, float(credit))
    if offset > 0.0:
        c = max(0.0, c + float(offset) * min(0.0, float(alpha)))
    if pnl_penalty > 0.0:
        c = max(0.0, c + float(pnl_penalty) * min(0.0, float(mtm)))
    if quality_floor > 0.0 and float(quality) < float(quality_floor):
        c = 0.0
    return c


def _mean_book_alpha(net_alpha, books) -> float:
    b = int(books or 0)
    return float(net_alpha or 0.0) / b if b > 0 else 0.0


def skill_t_stat(net_alpha, books, shrunk_self) -> float:
    """A uid's mean per-book alpha in standard errors, read from the self-normalising shrink (shrunk = m^3 / (m^2 +
    se^2), so se^2 = m^3 / shrunk - m^2); 0 for a non-positive mean or shrink, 50 when the books agree exactly."""
    m, sh = _mean_book_alpha(net_alpha, books), float(shrunk_self or 0.0)
    if m <= 0.0 or sh <= 0.0:
        return 0.0
    se2 = m ** 3 / sh - m * m
    return m / math.sqrt(se2) if se2 > 0.0 else 50.0


def skill_rule_factor(net_alpha, books, shrunk_self, shrunk_eb, shrink="off", power=1.0, min_t=0.0) -> float:
    """The factor on a uid's skill pool weight under the skill-side scoring-rule dials, 1 when they are off: the
    noise shrink, (shrunk mean / mean) ** power clamped to [0, 1] and 0 for a non-positive mean; then the t
    threshold, 0 under min_t."""
    g = 1.0
    if shrink in ("eb", "self"):
        m = _mean_book_alpha(net_alpha, books)
        sh = float((shrunk_eb if shrink == "eb" else shrunk_self) or 0.0)
        g *= (max(0.0, min(1.0, sh / m)) if m > 0.0 else 0.0) ** float(power)
    if min_t > 0.0 and skill_t_stat(net_alpha, books, shrunk_self) < float(min_t):
        g = 0.0
    return g


def note_window_alpha(hist, uid, window, alpha) -> None:
    """Keep a uid's net alpha at the latest state of a window ({uid: {window: alpha}}); a later state of the same
    window overwrites it, so the window's last state is what counts."""
    hist.setdefault(uid, {})[int(window)] = float(alpha)


def skill_persist_ok(hist, uid, window, k) -> bool:
    """Whether a uid's alpha was positive at the end of each of the k - 1 windows before `window`; always true when
    k is 0 or 1 (off). A window with no record fails it."""
    if int(k or 0) < 2:
        return True
    h = hist.get(uid) or {}
    return all(h.get(int(window) - j, 0.0) > 0.0 for j in range(1, int(k)))


def rule_dials(dcfg) -> dict:
    """The scoring-rule dials, read once per scoring."""
    return {
        "offset": float(debeta_dial(dcfg, 'making_alpha_offset') or 0.0),
        "offset_classes": [c.strip() for c in str(debeta_dial(dcfg, 'making_alpha_offset_classes') or '').split(',')
                           if c.strip()],
        "pnl_penalty": float(debeta_dial(dcfg, 'making_pnl_penalty') or 0.0),
        "quality_floor": float(debeta_dial(dcfg, 'making_quality_floor') or 0.0),
        "shrink": str(debeta_dial(dcfg, 'skill_shrink') or 'off'),
        "shrink_power": float(debeta_dial(dcfg, 'skill_shrink_power') or 1.0),
        "min_t": float(debeta_dial(dcfg, 'skill_min_t') or 0.0),
        "persist": int(debeta_dial(dcfg, 'skill_persist_windows') or 0),
    }


def apply_rule_dials(self, dials, detail, key, name, books, flat, now) -> None:
    """Set each uid's paid making credit ('making_paid') and skill factor ('skill_factor') in one class's detail (or
    the flat detail) from the scoring-rule dials; with every dial off nothing is set, so the pools pay what they paid
    without the dials. `key` names the persistence history ('flat' or 'class:<name>', so a layout change that moves a
    class keeps its history with it), `name` the class for the offset's class list,
    `books` its books for the mark-to-market (None: every book), `flat` the flat detail whose markout quality is read
    for every class."""
    offset = dials["offset"] if (not dials["offset_classes"] or name in dials["offset_classes"]) else 0.0
    making_on = offset > 0.0 or dials["pnl_penalty"] > 0.0 or dials["quality_floor"] > 0.0
    skill_on = dials["shrink"] in ("eb", "self") or dials["min_t"] > 0.0 or dials["persist"] >= 2
    if not (making_on or skill_on):
        return
    mtm_of = getattr(self, 'debeta_mtm', None) or {}
    window = int((now if now is not None else getattr(self, 'simulation_timestamp', 0) or 0) // RULE_WINDOW_NS)
    hist = None
    if dials["persist"] >= 2:
        store = getattr(self, '_debeta_rule_history', None)
        if not isinstance(store, dict):
            store = {}
            self._debeta_rule_history = store
        hist = store.setdefault(key, {})
        if any(w > window for h in hist.values() for w in h):
            hist.clear()        # a new run: simulated time started again
    for u, d in detail.items():
        if making_on:
            fd = (flat or {}).get(u) or {}
            cap = float(fd.get('making_captured') or 0.0)
            quality = float(fd.get('making_realized') or 0.0) / cap if cap > 0.0 else 0.0
            mtm = sum(float(v or 0.0) for b, v in (mtm_of.get(u) or {}).items() if books is None or b in books)
            d['making_paid'] = making_rule_credit(float(d.get('making_raw') or 0.0),
                                                  float(d.get('skill_net_alpha') or 0.0), mtm, quality,
                                                  offset, dials["pnl_penalty"], dials["quality_floor"])
        if skill_on:
            alpha = float(d.get('skill_net_alpha') or 0.0)
            g = skill_rule_factor(alpha, d.get('skill_books'), d.get('skill_shrunk_self'), d.get('skill_shrunk_eb'),
                                  dials["shrink"], dials["shrink_power"], dials["min_t"])
            if hist is not None:
                if not skill_persist_ok(hist, u, window, dials["persist"]):
                    g = 0.0
                note_window_alpha(hist, u, window, alpha)
                for w in [w for w in hist[u] if w < window - dials["persist"]]:
                    del hist[u][w]
            d['skill_factor'] = g


def allocate_trading(ladder_scores, making_share, pool, all_uids, config, skill_share=None):
    """Emission vector under the proportional making pool: the Pareto ladder over the score with the
    making leg removed, mixed with the captured-spread share at the pool's weight. With `skill_share`
    (proportional_both) the ladder half is itself paid proportionally, on that share, and the ladder
    is kept only as the fallback when nothing is eligible for it.

    Both parts are normalised to sum 1 before the mix, so the split is by share of emission and not
    by the ladder's arbitrary scale. When nothing was captured anywhere the ladder takes the whole
    vector rather than the pool being burned.

    Shared by main (get_rewards) and the scoring shadow so both sides stay in exact parity.

    Args:
        ladder_scores: Per-uid score entering the Pareto ladder (making leg already removed).
        making_share: Per-uid share of captured spread.
        pool: Share of emission paid proportionally, i.e. debeta.weight * debeta.w_make.
        all_uids: Uids in emission order.
        config: Validator config (reward floor and Pareto parameters).
        skill_share: Optional per-uid share for the skill half (skill_pool_share). None keeps the
            Pareto ladder for that half; an all-zero share falls back to it.

    Returns:
        torch.FloatTensor in ``all_uids`` order, summing to 1.
    """
    floored = apply_reward_floor([ladder_scores[uid] for uid in all_uids], config)
    lad = distribute_rewards(floored, config)
    _s = float(lad.sum())
    if _s > 0:
        lad = lad / _s
    if skill_share is not None:
        sk = torch.FloatTensor([float(skill_share.get(uid, 0.0)) for uid in all_uids])
        _sk = float(sk.sum())
        if _sk > 0:
            lad = sk / _sk
    sh = torch.FloatTensor([float(making_share.get(uid, 0.0)) for uid in all_uids])
    _s2 = float(sh.sum())
    if _s2 <= 0:
        return lad
    return (1.0 - pool) * lad + pool * (sh / _s2)


SKILL_MIN_BOOKS_FLOOR = 4      # kappa_floored's own minimum sample
SKILL_MIN_BOOKS_LAUNCH = 20    # the 0.6.2 launch bar, on 128 books
SKILL_MIN_BOOKS_SHARE = 20 / 128


def resolve_skill_min_books(explicit, share, n_books) -> int:
    """The skill bar as a count, from a share of the books being scored.

    Twenty books is 16 per cent of a 128-book layout and 71 per cent of a 28-book one, and a
    four-book asset class could never clear it alone, so the bar is a share of the layout. An explicit
    count still overrides it; a layout the caller cannot size, or an unset share, keeps the launch value
    rather than dropping to the mechanism's floor.

    Args:
        explicit: ``scoring.debeta.skill_min_books``; a positive count overrides the share.
        share: ``scoring.debeta.skill_min_books_share``.
        n_books: Books the validator scores (the canonical ids under multi-asset).

    Returns:
        The bar, never below the four-book floor.
    """
    count = int(explicit or 0)
    if count > 0:
        return max(SKILL_MIN_BOOKS_FLOOR, count)
    n = float(n_books or 0)
    s = float(share or 0.0)
    if n <= 0 or s <= 0.0:
        return SKILL_MIN_BOOKS_LAUNCH
    return max(SKILL_MIN_BOOKS_FLOOR, -(-int(round(s * n * 1e9)) // 10**9))


def class_weights_from(spec) -> list:
    """``scoring.debeta.class_weights`` as normalised weights per background, in document order; an
    empty spec is the flat rule (each class weighs what it captures)."""
    if spec is None:
        return []
    parts = [p for p in str(spec).split(',')] if isinstance(spec, str) else list(spec)
    parts = [p for p in parts if str(p).strip() != '']
    if not parts:
        return []
    weights = [float(p) for p in parts]
    if any(w < 0.0 for w in weights) or sum(weights) <= 0.0:
        raise ValueError(f"class_weights must be non-negative and sum above zero: {spec!r}")
    tot = sum(weights)
    return [w / tot for w in weights]


CLASS_WEIGHTS_BY_BOOKS = "books"


def _by_books(spec) -> bool:
    return isinstance(spec, str) and spec.strip().lower() == CLASS_WEIGHTS_BY_BOOKS


def class_weights_published(spec):
    """The class dial as the validator publishes it: ``books`` as itself, explicit weights normalised."""
    return CLASS_WEIGHTS_BY_BOOKS if _by_books(spec) else class_weights_from(spec)


def class_weights_for_layout(spec, cmap: dict) -> list:
    """The class dial as the layout can use it: the normalised weights when the layout has as many classes as the
    dial has entries, else the flat rule (empty). ``books`` weighs each class by its share of the layout's books
    (96 and 32 give 0.75 and 0.25). A single market has no class map and no dial; a default that fits the
    production two-background wrapper must not index a class on a layout with another count."""
    if _by_books(spec):
        counts = collections.Counter((cmap or {}).values())
        if len(counts) < 2:
            return []
        n = sum(counts.values())
        return [counts.get(c, 0) / n for c in range(max(counts) + 1)]
    weights = class_weights_from(spec)
    n_classes = len(set((cmap or {}).values()))
    if len(weights) < 2 or not cmap:
        return []
    if len(weights) != n_classes:
        bt.logging.warning(
            f"scoring.debeta.class_weights has {len(weights)} entries but the layout has {n_classes} classes: "
            f"using the flat rule for this round"
        )
        return []
    return weights


def class_summary(details_by_class, weights, bars, n_books) -> dict:
    """What the two-class layout needs observed, per class: the dial weight, the skill bar, the book count, how
    many uids carry making credit and skill, the class's credit in each half, and the weight it effectively
    carries after a quiet class hands its weight back (class_pool_shares' renormalisation)."""
    out = {}
    # credit is the positive part: a drift-stripped skill value can be negative, and a class's standing in the
    # pool is what its uids earn, not what they lose
    making_credit = {c: float(sum(max(0.0, float(d.get("making_raw") or 0.0)) for d in det.values())) for c, det in details_by_class.items()}
    skill_credit = {c: float(sum(max(0.0, float(d.get("skill_raw") or 0.0)) for d in det.values())) for c, det in details_by_class.items()}

    def effective(credit):
        live = {c: weights[c] for c in credit if credit[c] > 0.0 and c < len(weights)}
        tot = sum(live.values())
        return {c: (live[c] / tot if c in live and tot > 0 else 0.0) for c in credit}

    eff_m, eff_s = effective(making_credit), effective(skill_credit)
    for c, det in details_by_class.items():
        out[int(c)] = {
            "weight": float(weights[c]) if c < len(weights) else 0.0,
            "bar": int(bars.get(c, 0) or 0),
            "n_books": int(n_books.get(c, 0) or 0),
            "n_makers": sum(1 for d in det.values() if float(d.get("making_raw") or 0.0) > 0.0),
            "n_skilled": sum(1 for d in det.values() if float(d.get("skill_raw") or 0.0) > 0.0),
            "making_credit": making_credit[c],
            "skill_credit": skill_credit[c],
            "making_weight_effective": float(eff_m.get(c, 0.0)),
            "skill_weight_effective": float(eff_s.get(c, 0.0)),
        }
    return out


def class_map(self) -> dict:
    """``{canonical book id: background index}`` for a multi-asset layout: from the validator's own
    MultiAssetSimulationConfig, or from the simulation config main ships the scoring child; empty on a
    single market, which has one class and no dial."""
    sim = getattr(self, 'simulation', None)
    if hasattr(sim, 'realizations') and getattr(sim, 'backgrounds', None):
        out = {}
        names = {bg.name: i for i, bg in enumerate(sim.backgrounds)}
        for (_flat_idx, name, _instance, config), first in zip(sim.realizations(), sim.book_offsets):
            for book in range(first, first + config.book_count):
                out[book] = names[name]
        return out
    sc = getattr(self, 'simulation_config', None)
    if isinstance(sc, dict) and sc.get('class_of_book'):
        return {int(k): int(v) for k, v in sc['class_of_book'].items()}
    return {}


def class_names_by_index(self) -> list:
    """The classes' names in index order: from the validator's own multi-asset configuration, or from the simulation
    config main ships the scoring child; empty on a single market."""
    sim = getattr(self, 'simulation', None)
    if hasattr(sim, 'realizations') and getattr(sim, 'backgrounds', None):
        return [str(bg.name) for bg in sim.backgrounds]
    sc = getattr(self, 'simulation_config', None)
    if isinstance(sc, dict) and sc.get('class_names'):
        return [str(n) for n in sc['class_names']]
    return []


def class_handover_now(self, now=None, end=True):
    """The run-boundary handover as it stands at the scorer's clock: ``{'w', 'carried', 'new'}`` with the carried
    shares and the new classes keyed by this layout's class indices, w the carried shares' weight falling linearly
    from 1 at the boundary to 0 one lookback later; None once it has run out or when there is none.

    now is the timestamp the cycle scores at (the one it pins for the scoring child), the scorer's clock when not
    given. end=False reads the handover without ending it, so a scoring outside the cycle (the reporting snapshot)
    cannot end it at a clock the cycle has not reached."""
    h = getattr(self, '_debeta_handover', None)
    if not h:
        return None
    span = int(h.get('span') or 0)
    now = int(now if now is not None else (getattr(self, 'simulation_timestamp', 0) or 0))
    w = 1.0 - (now - int(h.get('start') or 0)) / span if span > 0 else 0.0
    if w <= 0.0:
        if end:
            self._debeta_handover = {}
            bt.logging.info("[DEBETA-HANDOVER] done: the carried shares and the new classes' ramp ran out")
        return None
    idx = {name: i for i, name in enumerate(class_names_by_index(self))}
    return {'w': min(1.0, w),
            'carried': {idx[n]: v for n, v in (h.get('carried') or {}).items() if n in idx},
            'new': [idx[n] for n in (h.get('new') or []) if n in idx]}


def handover_log_line(handover, weights, names) -> str:
    """One line per scoring inside the run-boundary handover: the carried shares' weight w and each class's weight
    as the mixing applies it (a new class's ramped by 1 - w), so the handover can be followed from the log."""
    w = float(handover.get('w') or 0.0)
    new = sorted(int(c) for c in handover.get('new') or ())

    def name(i):
        return names[i] if 0 <= i < len(names) else str(i)
    eff = ",".join(f"{name(i)}:{float(x) * ((1.0 - w) if i in new else 1.0):.4f}" for i, x in enumerate(weights))
    return f"[DEBETA-HANDOVER] w={w:.4f} weights={eff} new={','.join(name(i) for i in new) or '-'}"


def _blend_shares(carried, fresh, w, all_uids) -> dict:
    """w of the carried shares and 1 - w of the fresh ones, each normalised within the class; the carried alone while
    the class has earned nothing fresh, the fresh alone when nothing was carried."""
    ct = sum(max(0.0, float(carried.get(u, 0.0))) for u in all_uids)
    ft = sum(max(0.0, float(fresh.get(u, 0.0))) for u in all_uids)
    if ct <= 0.0:
        return fresh
    if ft <= 0.0:
        return {u: max(0.0, float(carried.get(u, 0.0))) / ct for u in all_uids}
    return {u: w * max(0.0, float(carried.get(u, 0.0))) / ct + (1.0 - w) * max(0.0, float(fresh.get(u, 0.0))) / ft
            for u in all_uids}


def books_with_history(young, books, now) -> float:
    """How many of ``books`` have history to be scored on: a book a run boundary added counts by the part of one
    lookback it has existed for (``young``: ``{'span', 'since': {book: start}}``, trade.note_young_books), every other
    book counts 1. The skill bar is a share of this count, so it rises with the added books' history, not at once."""
    since = (young or {}).get('since') or {}
    span = int((young or {}).get('span') or 0)
    n = 0.0
    for b in books:
        t = since.get(b)
        n += 1.0 if t is None or span <= 0 else min(1.0, max(0.0, (int(now or 0) - int(t)) / span))
    return n


def split_by_class(capture_buy_sums, capture_sell_sums, pool_by_book, class_of_book) -> dict:
    """The scorer's per-uid per-book inputs restricted to each class's books, keyed by class:
    ``{class: {'capture_buy', 'capture_sell', 'pool', 'n_books', 'books'}}``."""
    out = {}
    for c in sorted(set(class_of_book.values())):
        books = {b for b, k in class_of_book.items() if k == c}
        part = {'n_books': len(books), 'books': sorted(books), 'capture_buy': {}, 'capture_sell': {}, 'pool': {}}
        for key, src in (('capture_buy', capture_buy_sums), ('capture_sell', capture_sell_sums), ('pool', pool_by_book)):
            for uid, by_book in (src or {}).items():
                kept = {b: v for b, v in by_book.items() if b in books}
                if kept:
                    part[key][uid] = kept
        out[c] = part
    return out


def class_pool_shares(details_by_class, weights, all_uids, bars, handover=None, vectors_out=None) -> tuple:
    """The pool's making and skill share vectors under a per-class emission weight.

    Under the flat rule a class weighs whatever share of the field's capture and alpha it produces, so
    a new class the size of the old one takes about half the pool on its first day. Here each class's
    share vector is normalised within the class (the same rule as making_pool_inputs and
    skill_pool_share, on that class's books and bar) and the classes are mixed at the dial, so a new
    class can start at five per cent and be stepped up once observed. A class with no credit in a half
    contributes nothing and the other classes' weights are renormalised for that half, as the flat
    rule already hands the whole vector to the ladder when nothing was captured.

    Args:
        details_by_class: ``{class: detail}`` from one debeta_scores run per class.
        weights: Normalised weights per class (class_weights_from), indexed by class.
        all_uids: Uids in emission order.
        bars: ``{class: skill bar}`` (resolve_skill_min_books on the class's book count).
        handover: the run-boundary handover at this cycle (class_handover_now), or None: each carried class's
            vectors are blended with its fresh ones, and a class new to the layout ramps its weight in.
        vectors_out: a dict filled with each class's making and skill vectors as paid this cycle.

    Returns:
        ``(making_share, skill_share)``, each ``{uid: share}`` summing to 1 (or all zero).
    """
    making_by, skill_by = {}, {}
    for c, detail in details_by_class.items():
        raw = {u: (max(0.0, _making_credit(detail.get(u) or {}))
                   if (detail.get(u) or {}).get('present', True) else 0.0) for u in all_uids}
        tot = sum(raw.values())
        making_by[c] = {u: (raw[u] / tot if tot > 0 else 0.0) for u in all_uids}
        skill_by[c] = skill_pool_share(detail, all_uids, int(bars.get(c, SKILL_MIN_BOOKS_FLOOR)))
    weights = list(weights)
    if handover:
        _w = float(handover.get('w') or 0.0)
        for c, carried in (handover.get('carried') or {}).items():
            if c in making_by:
                # the carried shares pass the presence gate the fresh ones pass: an absent uid keeps none of them
                present = {u for u in all_uids if ((details_by_class.get(c) or {}).get(u) or {}).get('present', True)}
                cm = {u: v for u, v in (carried.get('making') or {}).items() if u in present}
                cs = {u: v for u, v in (carried.get('skill') or {}).items() if u in present}
                making_by[c] = _blend_shares(cm, making_by[c], _w, all_uids)
                skill_by[c] = _blend_shares(cs, skill_by[c], _w, all_uids)
        for c in handover.get('new') or ():
            if 0 <= int(c) < len(weights):
                weights[int(c)] = weights[int(c)] * (1.0 - _w)
    if vectors_out is not None:
        for c in making_by:
            vectors_out[c] = {'making': dict(making_by[c]), 'skill': dict(skill_by[c])}
    mixed = []
    for by in (making_by, skill_by):
        live = {c: w for c, w in enumerate(weights) if c in by and sum(by[c].values()) > 0.0}
        wt = sum(live.values())
        mixed.append({u: (sum(live[c] / wt * by[c][u] for c in live) if wt > 0 else 0.0) for u in all_uids})
    return mixed[0], mixed[1]


def skill_bar(self) -> int:
    """The resolved skill bar for this validator (main or the scoring child): the engine's canonical ids
    when it publishes them, else the child's simulation config, else the simulation's book count."""
    dcfg = getattr(getattr(getattr(self, 'config', None), 'scoring', None), 'debeta', None)
    ids = getattr(getattr(self, 'engine', None), 'book_ids', None)
    n = len(ids) if ids else 0
    if not n:
        sc = getattr(self, 'simulation_config', None)
        if isinstance(sc, dict):
            n = len(sc.get('book_ids') or []) or int(sc.get('book_count') or 0)
    if not n:
        n = int(getattr(getattr(self, 'simulation', None), 'book_count', 0) or 0)
    return resolve_skill_min_books(debeta_dial(dcfg, 'skill_min_books'), debeta_dial(dcfg, 'skill_min_books_share'), n)


def smoothed_skill_share(dcfg, detail, all_uids, class_shares, pool_ema, deregs, ts, halflife, n_snap, last_snap,
                         scorable, skill_min_books=SKILL_MIN_BOOKS_FLOOR):
    """The skill half's share after the track-record EMA, under scoring.debeta.skill_share_ema; None when the dial
    is off or there is no EMA, which leaves pool_pay_vector computing the round's share.

    The making term and share already pass apply_track_record_ema before allocation, so a later bad window costs
    standing gradually rather than all at once; this gives the skill half the same schedule (a copy of the
    pre-round count map and timestamp, as the making vectors use), carried under pool_ema["skill"]. ONE
    implementation for main (get_rewards) and the scoring child (shadow_score)."""
    if not int(debeta_dial(dcfg or {}, 'skill_share_ema')) or not halflife or halflife <= 0:
        return None
    if class_shares:
        share = {uid: float(class_shares[1].get(uid, 0.0)) for uid in all_uids}
    else:
        share = skill_pool_share(detail or {}, all_uids, int(skill_min_books))
    st = dict(pool_ema.get("skill") or {})
    smoothed, _ = apply_track_record_ema(dict(share), all_uids, deregs, ts, halflife, st, dict(n_snap), last_snap,
                                         scorable)
    pool_ema["skill"] = st
    return smoothed


def paid_skill_share(pool_mode, pool, detail, all_uids, skill_min_books, class_shares=None, skill_share=None):
    """The skill share pool_pay_vector pays, the rule stated once: None unless the pool pays skill apart
    ('proportional_both' with a pool); else the caller's smoothed share (smoothed_skill_share), else the class-mixed
    share at the dial (class_pool_shares), else the flat share on all books (skill_pool_share)."""
    if pool_mode != "proportional_both" or not pool > 0.0:
        return None
    if skill_share is not None:
        return skill_share
    if class_shares:
        return {uid: float(class_shares[1].get(uid, 0.0)) for uid in all_uids}
    return skill_pool_share(detail or {}, all_uids, int(skill_min_books or 4))


def note_skill_share(kappa_values, skill_share, all_uids) -> None:
    """Each uid's paid skill share, normalized, on its kappa_values row as 'skill_share', beside 'making_share', for
    the report's debeta_skill_share gauge (0.6.8: the gauge counts the paid skill, not the flat rank); None when the
    pool pays no skill apart."""
    tot = sum(max(0.0, float(v)) for v in (skill_share or {}).values()) if skill_share is not None else 0.0
    for uid in all_uids:
        kv = (kappa_values or {}).get(uid)
        if kv is None:
            continue
        if skill_share is None:
            kv['skill_share'] = None
        else:
            kv['skill_share'] = (max(0.0, float(skill_share.get(uid, 0.0))) / tot) if tot > 0 else 0.0


def pool_pay_vector(pool_mode, pool, detail, all_uids, ladder_scores, trading_scores, making_share, config,
                    skill_min_books, class_shares=None, skill_share=None) -> torch.FloatTensor:
    """The trading emission vector for a making_pool setting. ONE implementation for main (get_rewards) and the
    scoring child (scoring_shadow.shadow_score): the child had its own copy that knew only 'proportional', so
    under 'proportional_both' it paid the Pareto ladder and main adopted it after every restart.

    Args:
        pool_mode: ``scoring.debeta.making_pool``.
        pool: Share of emission the making pool pays (debeta.weight * debeta.w_make).
        detail: The per-uid de-beta decomposition.
        all_uids: Uids in emission order.
        ladder_scores: The making-stripped ladder input from `making_pool_inputs` (after its EMA).
        trading_scores: The published (post-EMA) trading score per uid.
        making_share: Per-uid smoothed share of captured spread.
        config: Validator config (reward floor and Pareto parameters).
        skill_min_books: ``scoring.debeta.skill_min_books``.
        class_shares: ``(making_share, skill_share)`` mixed across asset classes at the dial
            (class_pool_shares), or None for the flat rule. The making vector is the one the caller
            smoothed and passes as ``making_share``; the skill half is taken from here.
    """
    if pool_mode in ("proportional", "proportional_blended", "proportional_both") and pool > 0.0:
        skill_share = paid_skill_share(pool_mode, pool, detail, all_uids, skill_min_books, class_shares, skill_share)
        return allocate_trading(pool_ladder_input(pool_mode, ladder_scores, trading_scores, all_uids),
                                making_share, pool, all_uids, config, skill_share=skill_share)
    floored = apply_reward_floor([trading_scores[uid] for uid in all_uids], config)
    return distribute_rewards(floored, config)


def maker_capture_sums(self):
    """The captured pair with its taker legs taken back out (0.6.6): the making pool is paid on maker fills only, since
    taking never earns making credit. The captured pair itself keeps every leg, because the skill leg reads it for the
    books a uid filled on. A state saved before the taker pair existed carries none, so its taker legs stay in the
    captured pair until they leave the lookback."""
    cb = getattr(self, 'capture_buy_sums', {}) or {}
    cs = getattr(self, 'capture_sell_sums', {}) or {}
    tb = getattr(self, 'capture_taker_buy_sums', {}) or {}
    ts = getattr(self, 'capture_taker_sell_sums', {}) or {}

    def _less(pair, legs):
        return {u: {b: v - (legs.get(u) or {}).get(b, 0.0) for b, v in books.items()} for u, books in pair.items()}
    return _less(cb, tb), _less(cs, ts)


def making_basis_sums(self):
    """The capture pair the making pool reads: realized_buy_sums / realized_sell_sums when
    scoring.debeta.making_basis is 'realized' (each fill marked against the centered mid making_horizon_s of
    simulation time after it), else capture_buy_sums / capture_sell_sums. Anything but 'realized' reads as
    captured, so a misspelt value cannot select a third behaviour. Both pairs are accumulated and published
    whatever the dial says."""
    dcfg = getattr(getattr(getattr(self, 'config', None), 'scoring', None), 'debeta', None)
    basis = str(debeta_dial(dcfg, 'making_basis'))
    cb, cs = maker_capture_sums(self)
    if basis == 'realized':
        # captured credit scaled by each uid's markout quality (debeta.markout_quality): two-sided on the stable
        # captured sums, judged by the share of spread kept at the horizon; scaling both sides scales the credit
        q = markout_quality(cb, cs, getattr(self, 'realized_buy_sums', {}) or {},
                            getattr(self, 'realized_sell_sums', {}) or {}, sorted(set(cb) | set(cs)))
        return ({u: {b: v * q.get(u, 0.0) for b, v in books.items()} for u, books in cb.items()},
                {u: {b: v * q.get(u, 0.0) for b, v in books.items()} for u, books in cs.items()})
    return (cb, cs)


def conjunction_by_class(self, cmap):
    """Each uid's conjunction presence per asset class, summed over the class's books, and the farm reference per
    class (0.6.6), from the windowed per-book sums; published, never paid."""
    by_class = {}
    for uid, books in (getattr(self, 'debeta_conj', None) or {}).items():
        for b, v in (books or {}).items():
            c = cmap.get(int(b))
            if c is None or not v:
                continue
            row = by_class.setdefault(c, {})
            row[uid] = row.get(uid, 0.0) + float(v)
    farm = {}
    for b, v in (getattr(self, 'debeta_conj_farm', None) or {}).items():
        c = cmap.get(int(b))
        if c is None:
            continue
        farm[c] = farm.get(c, 0.0) + float(v)
    return by_class, farm


def _shrunk_skills(pool_by_book):
    """Both shrinkage forms over one skill pool ``{uid: {book: alpha}}``: ``({uid: self-normalising}, {uid: empirical
    Bayes})``, the second with the pool as its population."""
    lists = {u: list(b.values()) for u, b in (pool_by_book or {}).items()}
    return {u: shrunk_skill_self(a) for u, a in lists.items()}, shrunk_skill_eb(lists)


def compute_debeta_scores(self: 'Validator', absent=None, presence=None, now=None,
                          end_handover=True) -> Dict[int, float]:
    """Finalize the de-beta (P8) per-uid trading score from the fill-stream accumulators
    (self.capture_buy_sums/capture_sell_sums + self.debeta_mtm/invsum/invn/pfirst/plast, populated
    in trade.update_trade_volumes). making = balanced two-sided spread capture; skill =
    kappa-of-alpha with alpha = MTM_pnl - mean_inventory*drift (drift-beta stripped); rank-combined
    by w_make. Returns {} when disabled, on error, or while the accumulators are still warming
    (coverage guard) so callers fall back to the legacy kappa+pnl path. Computed in-process (this is
    where the accumulators live) and used by both get_rewards (weights) and the reporting snapshot.

    `absent` and `presence`, when given, are the presence gate's absent set and shares to score on in place
    of the live query windows (the cutover VERIFY passes the ones the child was given). `now` is the timestamp the
    run-boundary handover is weighed at (the cycle's pinned one); `end_handover` False leaves its ending to the
    scoring cycle (the reporting snapshot scores on the live clock)."""
    dcfg = getattr(getattr(self, 'config', None), 'scoring', None)
    dcfg = getattr(dcfg, 'debeta', None)
    # ALWAYS computed and published (weight replaced the enabled boolean): weight 0 means legacy
    # emissions with the decomposition visible, never an invisible mechanism. Only a missing config
    # object (tests, exotic callers) skips.
    if dcfg is None:
        self.debeta_detail = {}
        return {}
    _bar = skill_bar(self)
    self._debeta_class_shares = None
    self._debeta_class_summary = None
    self._debeta_class_details = None
    self._debeta_carry = {}
    try:
        # Windowed finalizer: drift = telescoped sum(dp) over the kappa window (debeta_drift), NOT the
        # full-run p_last-p_first. Equals book_alphas_from_mtm over a non-pruned run (asserted in tests).
        # The pool for the skill leg and its floor: the books each uid FILLED inside the window. The
        # accumulators also carry every book a uid merely holds a position on, and a static holder's
        # alpha is exactly zero by the invariant; on a long-running validator those pairs are half
        # of all pairs and a floor over every pair collapses to a rounding residue. The capture maps
        # are pruned on the same clock and hold exactly the fill pairs (traded_book_alphas).
        _caps_b = getattr(self, 'capture_buy_sums', {}) or {}
        _caps_s = getattr(self, 'capture_sell_sums', {}) or {}
        _traded = {u: set(_caps_b.get(u) or {}) | set(_caps_s.get(u) or {}) for u in set(_caps_b) | set(_caps_s)}
        # The seam (0.6.8, scoring.debeta.seam_split): while the window still holds the old run's entries, each run
        # is stripped on its own from the histories, so the old run's mean inventory never meets the new run's move.
        _seam = getattr(self, 'debeta_seam_ts', None)
        _split = int(debeta_dial(dcfg, 'seam_split')) and seam_inside(getattr(self, 'debeta_drift_hist', None), _seam)
        self.debeta_alphas_by_book = traded_book_alphas(
            book_alphas_split(
                getattr(self, 'debeta_mtm_hist', {}) or {}, getattr(self, 'debeta_invsum_hist', {}) or {},
                getattr(self, 'debeta_invn_hist', {}) or {}, getattr(self, 'debeta_drift_hist', {}) or {}, _seam, only=_traded,
            ) if _split else book_alphas_by_book(
                getattr(self, 'debeta_mtm', {}), getattr(self, 'debeta_invsum', {}),
                getattr(self, 'debeta_invn', {}), getattr(self, 'debeta_drift', {}), only=_traded,
            ),
            _caps_b, _caps_s,
        )
        # skill-leg forms, every one behind a dial whose default is the plain leg. A form is computed when its dial
        # pays it; an unpaid form is not computed; set its dial to compute it.
        _variant = str(debeta_dial(dcfg, 'skill_variant'))
        pool_by_book = (traded_book_alphas(
            book_alphas_held_split(getattr(self, 'debeta_mtm_hist', {}) or {}, getattr(self, 'debeta_heldinv_hist', {}) or {},
                                   getattr(self, 'debeta_heldn_hist', {}) or {}, getattr(self, 'debeta_helddrift_hist', {}) or {},
                                   _seam, only=_traded)
            if _split else
            book_alphas_held_by_book(getattr(self, 'debeta_mtm', {}), getattr(self, 'debeta_heldinv', {}),
                                     getattr(self, 'debeta_heldn', {}), getattr(self, 'debeta_helddrift', {}),
                                     only=_traded),
            _caps_b, _caps_s) if _variant == 'held' else self.debeta_alphas_by_book)
        alphas = {uid: list(by_book.values()) for uid, by_book in pool_by_book.items()}
        floor = median_abs_floor(alphas, scale=float(dcfg.floor_scale))
        # the alternative mark's skill (scoring.debeta.mark_mode_alt): the paid leg's floor rule and bar on its own
        # accumulators, published per uid so a change of mark is judged on live data; never paid
        _alt_mtm = getattr(self, 'debeta_mtm_alt', None) or {}
        _alt_by_book = ((book_alphas_split(getattr(self, 'debeta_mtm_alt_hist', {}) or {}, getattr(self, 'debeta_invsum_alt_hist', {}) or {},
                                           getattr(self, 'debeta_invn_alt_hist', {}) or {}, getattr(self, 'debeta_drift_alt_hist', {}) or {},
                                           _seam, only=_traded)
                         if _split else
                         book_alphas_by_book(_alt_mtm, getattr(self, 'debeta_invsum_alt', {}) or {},
                                             getattr(self, 'debeta_invn_alt', {}) or {}, getattr(self, 'debeta_drift_alt', {}) or {},
                                             only=_traded))
                        if _alt_mtm else {})
        _alt_floor = median_abs_floor({u: list(b.values()) for u, b in _alt_by_book.items()}, scale=float(dcfg.floor_scale))
        alt_skill = {u: kappa_floored(list(b.values()), _alt_floor, _bar) for u, b in _alt_by_book.items()}
        alt_net = {u: sum(float(a) for a in b.values()) for u, b in _alt_by_book.items()}
        # the close-out mark's skill (scoring.debeta.mark_closeout): the same derivation on the leg that
        # values each position at its close-out against the book; published per uid, never paid
        _co_mtm = getattr(self, 'debeta_mtm_co', None) or {}
        _co_by_book = ((book_alphas_split(getattr(self, 'debeta_mtm_co_hist', {}) or {}, getattr(self, 'debeta_invsum_co_hist', {}) or {},
                                          getattr(self, 'debeta_invn_co_hist', {}) or {}, getattr(self, 'debeta_drift_co_hist', {}) or {},
                                          _seam, only=_traded)
                        if _split else
                        book_alphas_by_book(_co_mtm, getattr(self, 'debeta_invsum_co', {}) or {},
                                            getattr(self, 'debeta_invn_co', {}) or {}, getattr(self, 'debeta_drift_co', {}) or {},
                                            only=_traded))
                       if _co_mtm else {})
        _co_floor = median_abs_floor({u: list(b.values()) for u, b in _co_by_book.items()}, scale=float(dcfg.floor_scale))
        co_skill = {u: kappa_floored(list(b.values()), _co_floor, _bar) for u, b in _co_by_book.items()}
        co_net = {u: sum(float(a) for a in b.values()) for u, b in _co_by_book.items()}
        # Absolute hurdle on filled notional, and the pool it leaves.
        _hurdle_bps = float(debeta_dial(dcfg, 'skill_hurdle_bps'))
        _hurdle_books = int(debeta_dial(dcfg, 'skill_hurdle_books'))
        kept_by_book = hurdle_filter(pool_by_book, getattr(self, 'debeta_notional', {}) or {}, _hurdle_bps)
        pool_factor = skill_pool_factor(kept_by_book, pool_by_book, _hurdle_books)
        skill_pool = kept_by_book if _hurdle_bps > 0 else pool_by_book
        # Temporal consistency over the window's sub-windows, when skill_subwindows pays it.
        _hists = (getattr(self, 'debeta_mtm_hist', {}) or {}, getattr(self, 'debeta_invsum_hist', {}) or {},
                  getattr(self, 'debeta_invn_hist', {}) or {}, getattr(self, 'debeta_drift_hist', {}) or {})
        _t_end = max((ts for tsd in _hists[3].values() for ts in tsd), default=None)
        _kcfg = getattr(getattr(getattr(self, 'config', None), 'scoring', None), 'kappa', None)
        _lookback = int(getattr(_kcfg, 'lookback', 0) or 0) if _t_end is not None else 0
        _t_start = (_t_end - _lookback) if _t_end is not None else None
        _k = int(debeta_dial(dcfg, 'skill_subwindows'))
        _form = str(debeta_dial(dcfg, 'skill_subwindow_form'))
        _agree = int(debeta_dial(dcfg, 'skill_subwindow_min_agree'))
        skill_values, sub_info = None, {}
        _hurdle_books_by_uid = None
        if _k > 1 and _t_end is not None and _lookback > 0:
            sub_k = book_alphas_by_subwindow(*_hists, _t_start, _t_end, _k, only=skill_pool)
            skill_values, sub_info = subwindow_skill(skill_pool, sub_k, _form, _agree, floor, min_books=_bar)
        elif _hurdle_bps > 0:
            skill_values, _hurdle_books_by_uid = hurdle_skill(skill_pool, floor, _bar)
        _pool_scaling = int(debeta_dial(dcfg, 'skill_pool_scaling'))
        p11_strength = float(debeta_dial(dcfg, 'p11_strength'))
        skill_p11_strength = float(debeta_dial(dcfg, 'skill_p11_strength'))
        p11_topk = int(debeta_dial(dcfg, 'p11_topk'))
        s3_k = float(debeta_dial(dcfg, 's3_k'))
        # The order-to-trade discount: the reading is built only when the dial pays, so the shipped
        # default (0, off) computes and publishes nothing new.
        _otr_threshold = float(debeta_dial(dcfg, 'making_otr_threshold'))
        _otr_power = float(debeta_dial(dcfg, 'making_otr_power'))
        _otr = messages_per_fill(self) if _otr_threshold > 0 else None
        # The counterparty map feeds BOTH discounts: built for the making one only, the skill-leg factor
        # would receive no map with p11_strength 0 and stay at 1.0, against the dial's own help text.
        # debeta_cp is the making-window sum of the counterparty history, so the factor the skill leg
        # sees is the one the validator publishes, not a short-window replica's.
        cp = ({int(m): dict(t) for m, t in getattr(self, 'debeta_cp', {}).items()}
              if (p11_strength > 0 or skill_p11_strength > 0) else None)
        # The legs, for the dashboards. Stashed on the validator rather than returned so the
        # Dict[int, float] contract every caller relies on is unchanged. Cleared on every path
        # that returns {}, so a fallback cycle cannot publish the previous cycle's decomposition.
        _detail = {}
        _mk_b, _mk_s = making_basis_sums(self)
        scores = debeta_scores(
            {u: dict(b) for u, b in _mk_b.items()},
            {u: dict(b) for u, b in _mk_s.items()},
            alphas,
            floor=floor,
            w_make=float(dcfg.w_make),
            cp=cp,
            p11_strength=p11_strength,
            detail=_detail,
            making_floor_scale=float(debeta_dial(dcfg, 'making_floor_scale')),
            skill_rank_scope=str(debeta_dial(dcfg, 'skill_rank_scope')),
            making_rank_scope=str(debeta_dial(dcfg, 'making_rank_scope')),
            skill_values=skill_values,
            skill_rank_scale=(pool_factor if _pool_scaling else 1.0),
            skill_max_inactive_books=float(debeta_dial(dcfg, 'skill_max_inactive_books')),
            skill_min_books=_bar,
            skill_p11_strength=skill_p11_strength,
            p11_topk=p11_topk,
            s3_k=s3_k,
            otr=_otr,
            otr_threshold=_otr_threshold,
            otr_power=_otr_power,
        )
        # Both making bases per uid, two-sided per book as the pool reads them, and which one pays (1.0 = realized),
        # so the gauges show what the other basis would pay before any dial moves.
        _rb, _rs = getattr(self, 'realized_buy_sums', {}) or {}, getattr(self, 'realized_sell_sums', {}) or {}
        _cb, _cs = maker_capture_sums(self)
        _cap_credit = balanced_reward_per_book(_cb, _cs, sorted(set(_cb) | set(_cs)))
        _q = markout_quality(_cb, _cs, _rb, _rs, sorted(set(_cb) | set(_cs)))
        _real_credit = {u: v * _q.get(u, 0.0) for u, v in _cap_credit.items()}
        _basis_flag = 1.0 if str(debeta_dial(dcfg, 'making_basis')) == 'realized' else 0.0
        for _u in set(_detail) | set(_real_credit) | set(_cap_credit):
            _dd = _detail.setdefault(_u, {})
            _dd['making_realized'] = float(_real_credit.get(_u, 0.0))
            _dd['making_captured'] = float(_cap_credit.get(_u, 0.0))
            _dd['making_basis'] = _basis_flag
        _notional = getattr(self, 'debeta_notional', {}) or {}
        # both shrinkage forms of the per-book alphas the present skill reads (0.6.6), published beside it; never paid
        _shrunk_self, _shrunk_eb = _shrunk_skills(skill_pool)
        # the dust-fill reading, measured and not paid: the fills each uid took and made under the floor over
        # the making window and the takes' share of its fills, published whatever the dials say, paid by nothing
        _dust = dust_fill_shares(self)
        for _u, _dd in _detail.items():
            _du = _dust.get(_u) or {}
            _dd["dust_takes"] = int(_du.get("takes", 0))
            _dd["dust_makes"] = int(_du.get("makes", 0))
            _dd["dust_take_share"] = float(_du.get("take_share", 0.0))
            # under the hurdle a qualifying book is one it kept; the pool's bar reads this count
            if _hurdle_books_by_uid is not None:
                _dd['skill_books'] = int(_hurdle_books_by_uid.get(_u, 0))
            _dd['skill_mark_alt'] = float(alt_skill.get(_u, 0.0))
            _dd['skill_net_alpha_mark_alt'] = float(alt_net.get(_u, 0.0))
            _dd['skill_mark_closeout'] = float(co_skill.get(_u, 0.0))
            _dd['skill_net_alpha_mark_closeout'] = float(co_net.get(_u, 0.0))
            # the liquidity the uid provides (0.6.5): two-sided maker notional, states at the best, size at the best
            _mbn = (getattr(self, 'debeta_maker_buy_notional', None) or {}).get(_u) or {}
            _msn = (getattr(self, 'debeta_maker_sell_notional', None) or {}).get(_u) or {}
            _dd['maker_notional_two_sided'] = float(sum(2.0 * min(float(_mbn.get(b, 0.0)), float(_msn.get(b, 0.0)))
                                                        for b in set(_mbn) | set(_msn)))
            _dd['at_best_seconds'] = int(sum(((getattr(self, 'debeta_at_best', None) or {}).get(_u) or {}).values()))
            _dd['best_size'] = float(sum(((getattr(self, 'debeta_best_size', None) or {}).get(_u) or {}).values()))
            # the conjunction (0.6.6): two-sided resting presence near the touch over all books, published, never paid
            _dd['conjunction'] = float(sum(((getattr(self, 'debeta_conj', None) or {}).get(_u) or {}).values()))
            _dd['skill_books_kept'] = int(sub_info[_u]['books']) if _u in sub_info else len(skill_pool.get(_u, {}))
            _dd['skill_pool_factor'] = float(pool_factor)
            _dd['notional'] = float(sum((_notional.get(_u) or {}).values()))
            _dd['skill_shrunk_self'] = float(_shrunk_self.get(_u, 0.0))
            _dd['skill_shrunk_eb'] = float(_shrunk_eb.get(_u, 0.0))
        # the scoring-rule dials (each off by default): the paid making credit and the skill factor per uid
        _rules = rule_dials(dcfg)
        apply_rule_dials(self, _rules, _detail, 'flat', None, None, _detail, now)
        # PRESENCE GATE: a uid whose last presence_window queries all failed is not scorable this
        # cycle (dropped from the map, so the blend reads 0 and scorable is False); its legs stay in
        # the detail with present=False and its accumulators keep running. The scoring child gets the
        # absent set from main with its score inputs (debeta_absent), so both scorers agree.
        _gate = int(debeta_dial(dcfg, 'presence_gate'))
        _absent = set()
        if _gate:
            _shipped = absent if absent is not None else getattr(self, 'debeta_absent', None)
            if _shipped is not None:
                _absent = {int(u) for u in _shipped}
            else:
                _absent = absent_uids(getattr(self, 'miner_presence', {}) or {},
                                      int(debeta_dial(dcfg, 'presence_window') or 50))
        # Graded presence: the success share over the presence window, shipped from main to the child
        # like the absent set. Weighting and the minimum share are dials that default to off.
        _shares = presence if presence is not None else getattr(self, 'debeta_presence_shares', None)
        if _shares is None and _gate:
            _shares = presence_shares(getattr(self, 'miner_presence', {}) or {},
                                      int(debeta_dial(dcfg, 'presence_window') or 50))
        _shares = {int(u): float(v) for u, v in (_shares or {}).items()}
        _min_share = float(debeta_dial(dcfg, 'presence_min_share'))
        _share_weighting = int(debeta_dial(dcfg, 'presence_share_weighting'))
        if _gate and _min_share > 0:
            _absent |= {u for u, sh in _shares.items() if sh < _min_share}
        for _u in list(scores):
            if _u in _absent:
                scores.pop(_u)
            elif _share_weighting and _u in _shares:
                scores[_u] = scores[_u] * _shares[_u]
        for _u, _dd in _detail.items():
            _dd['present'] = _u not in _absent
            _dd['presence_share'] = _shares.get(_u)
        # Per-class shares for the pool when scoring.debeta.class_weights is set on a multi-asset
        # layout: the same scorer over each class's books with that class's bar, each class's share
        # vectors normalised within it, mixed at the dial (class_pool_shares). The flat detail above
        # stays what the gauges publish. The counterparty map is per uid, not per book, so the P11
        # factor a class run sees is the uid's whole-field factor.
        _cmap = class_map(self)
        _cw = class_weights_for_layout(debeta_dial(dcfg, 'class_weights'), _cmap)
        if len(_cw) >= 2 and _cmap:
            _by_class = split_by_class(
                {u: dict(b) for u, b in _mk_b.items()},
                {u: dict(b) for u, b in _mk_s.items()},
                skill_pool, _cmap)
            _details, _bars = {}, {}
            _cnames = class_names_by_index(self)
            # each uid's filled notional per class, summed in the books' order as the per-class sums were
            _notional_by_class = {}
            for _u, _nb in (getattr(self, 'debeta_notional', {}) or {}).items():
                _acc = _notional_by_class[_u] = {}
                for _b, _v in (_nb or {}).items():
                    _bc = _cmap.get(_b)
                    _acc[_bc] = _acc.get(_bc, 0) + _v
            for _c, _part in _by_class.items():
                _bars[_c] = resolve_skill_min_books(
                    debeta_dial(dcfg, 'skill_min_books'), debeta_dial(dcfg, 'skill_min_books_share'),
                    books_with_history(getattr(self, '_debeta_young_books', None), _part['books'],
                                       now if now is not None else getattr(self, 'simulation_timestamp', 0)))
                _cvals, _ckept = ((hurdle_skill(_part['pool'], floor, _bars[_c]))
                                  if _hurdle_bps > 0 else (None, None))
                _cd = {}
                debeta_scores(
                    _part['capture_buy'], _part['capture_sell'],
                    {u: list(b.values()) for u, b in _part['pool'].items()},
                    floor=floor, w_make=float(dcfg.w_make),
                    cp=((getattr(self, 'debeta_cpc', None) or {}).get(_c) or cp), cp_tether=cp,
                    p11_strength=p11_strength, detail=_cd,
                    making_floor_scale=float(debeta_dial(dcfg, 'making_floor_scale')),
                    skill_rank_scope=str(debeta_dial(dcfg, 'skill_rank_scope')),
                    making_rank_scope=str(debeta_dial(dcfg, 'making_rank_scope')),
                    skill_values=_cvals, skill_rank_scale=1.0,
                    skill_max_inactive_books=float(debeta_dial(dcfg, 'skill_max_inactive_books')),
                    skill_min_books=_bars[_c], skill_p11_strength=skill_p11_strength, p11_topk=p11_topk,
                    s3_k=s3_k,
                )
                # the empirical Bayes pool is the class's own, as the class's skill is ranked within it
                _cself, _ceb = _shrunk_skills(_part['pool'])
                for _u, _dd in _cd.items():
                    if _ckept is not None:
                        _dd['skill_books'] = int(_ckept.get(_u, 0))
                    _dd['present'] = _u not in _absent
                    _dd['notional'] = float((_notional_by_class.get(_u) or {}).get(_c, 0))
                    _dd['skill_shrunk_self'] = float(_cself.get(_u, 0.0))
                    _dd['skill_shrunk_eb'] = float(_ceb.get(_u, 0.0))
                _cname = _cnames[int(_c)] if 0 <= int(_c) < len(_cnames) else str(_c)
                apply_rule_dials(self, _rules, _cd, f"class:{_cname}", _cname, set(_part['books']), _detail, now)
                _details[_c] = _cd
            # the run-boundary handover (0.6.6): carried class shares blended in, a new class ramped in; the vectors
            # each class pays this cycle are kept by name for the next boundary
            _vectors = {}
            _handover = class_handover_now(self, now, end_handover)
            self._debeta_class_shares = class_pool_shares(_details, _cw, sorted(_detail), _bars,
                                                          handover=_handover, vectors_out=_vectors)
            _names = class_names_by_index(self)
            if _handover:
                bt.logging.info(handover_log_line(_handover, _cw, _names))
            self._debeta_class_vectors = {(_names[c] if 0 <= int(c) < len(_names) else str(c)): v
                                          for c, v in _vectors.items()}
            # published as gauges while a class that lost books carries its standing (0.6.8)
            self._debeta_carry = carry_report(getattr(self, '_debeta_handover', None), self._debeta_class_vectors,
                                              _handover, _names)
            self._debeta_class_summary = class_summary(_details, _cw, _bars, {c: p['n_books'] for c, p in _by_class.items()})
            # the conjunction per class (0.6.6), after the pools and the summary are built from the scored uids: a uid
            # resting two-sided with no credit in the class still gets its row, and each class its farm reference
            _conj_c, _conj_farm = conjunction_by_class(self, _cmap)
            for _c, _rows in _conj_c.items():
                _cd = _details.setdefault(_c, {})
                for _u, _v in _rows.items():
                    _cd.setdefault(_u, {})['conjunction'] = float(_v)
            for _c, _v in _conj_farm.items():
                self._debeta_class_summary.setdefault(int(_c), {})['conjunction_farm'] = float(_v)
            # the per-class per-uid detail the pools were built from, kept for the report (agent_class_gauges)
            self._debeta_class_details = _details
        warm = sum(1 for v in scores.values() if v > 0.0)
        if warm < int(dcfg.min_books):
            bt.logging.info(f"De-beta warming ({warm} positive scores < {int(dcfg.min_books)}); legacy path this cycle")
            return _debeta_fallback_map(self, dcfg, "warming")
        self.debeta_detail = _detail
        self.debeta_floor = float(floor)
        self.debeta_w_make = float(dcfg.w_make)
        self._debeta_last = {
            'scores': dict(scores), 'detail': dict(_detail), 'class_shares': self._debeta_class_shares,
            'floor': float(floor),
            'w_make': float(dcfg.w_make), 'ts': time.time(),
        }
        return scores
    except Exception:
        bt.logging.exception("De-beta score computation failed; falling back to legacy scoring")
        return _debeta_fallback_map(self, dcfg, "exception")


def debeta_for_report(self: 'Validator', report_ts: int):
    """``(scores, class summary, class details)`` for the report of the state at ``report_ts``: the map the scoring of
    its boundary paid, as main kept it on adopting the scoring service's result, else (a fallback cycle, a missed
    reply) computed here, without ending a handover."""
    interval = int(self.config.scoring.interval)
    boundary = (int(report_ts) // interval) * interval
    scored = getattr(self, '_scored_debeta', None)
    if scored is not None and scored.get('ts') == boundary:
        return scored['scores'], scored['class_summary'], scored['class_details']
    scores = compute_debeta_scores(self, end_handover=False)
    return (scores, getattr(self, '_debeta_class_summary', None) or {},
            getattr(self, '_debeta_class_details', None) or {})


def carry_report(handover, vectors, handover_now, names) -> dict:
    """``{class name: {'w', 'carried', 'paid'}}`` for each class the live run-boundary handover carries: the weight
    this scoring paid the carried shares at (``handover_now``, class_handover_now's), the carried making and skill
    shares (``handover``, the raw _debeta_handover keyed by name) and the shares paid (``vectors``, by name); {} with no
    live handover or nothing carried. A reader can check the paid against the carried within 1 - w."""
    if not handover_now:
        return {}
    w = float(handover_now.get('w') or 0.0)
    live = {names[int(i)] for i in (handover_now.get('carried') or {}) if 0 <= int(i) < len(names)}
    out = {}
    for name, legs in ((handover or {}).get('carried') or {}).items():
        if name not in live:
            continue
        paid = (vectors or {}).get(name) or {}
        out[name] = {'w': w,
                     'carried': {leg: {int(u): float(x) for u, x in ((legs or {}).get(leg) or {}).items()}
                                 for leg in ('making', 'skill')},
                     'paid': {leg: {int(u): float(x) for u, x in (paid.get(leg) or {}).items()}
                              for leg in ('making', 'skill')}}
    return out


def carry_for_report(self: 'Validator', report_ts: int) -> dict:
    """The carry (carry_report) of the boundary the report's state belongs to: the scoring service's, as main kept it
    on adopting its result, else main's own scoring's (a fallback cycle, a missed reply), as debeta_for_report reads."""
    interval = int(self.config.scoring.interval)
    boundary = (int(report_ts) // interval) * interval
    scored = getattr(self, '_scored_debeta', None)
    if scored is not None and scored.get('ts') == boundary:
        return scored.get('carry') or {}
    return getattr(self, '_debeta_carry', None) or {}


# How long a de-beta map may be carried at the (0, 0, 1) rung when the current cycle produced none.
_DEBETA_CARRY_MAX_S = 600.0


def _debeta_fallback_map(self: 'Validator', dcfg, why: str) -> Dict[int, float]:
    """What score_uid gets when this cycle produced no de-beta map.

    Below weight 1.0 the answer is the empty map: score_uid renormalises the de-beta share onto the
    legacy components, which is the characterised warming behaviour of every blend rung. At weight
    1.0 there is nothing to renormalise onto (kappa and pnl carry weight 0 and are not computed), so
    an empty map would score every miner 0 for the cycle, whether a warming guard or an exception in
    the computation left it empty. At
    that rung the previous cycle's map is carried instead, for at most _DEBETA_CARRY_MAX_S, with its
    decomposition, and the carry is logged every time; with nothing to carry the zero cycle is
    logged as the error it is rather than passing silently.
    """
    weight = 0.0
    try:
        weight = float(debeta_dial(dcfg, 'weight'))
    except (TypeError, ValueError):
        pass
    last = getattr(self, '_debeta_last', None) or {}
    if weight >= 1.0 and last.get('scores'):
        age = time.time() - float(last.get('ts') or 0.0)
        if age <= _DEBETA_CARRY_MAX_S:
            self.debeta_detail = dict(last.get('detail') or {})
            self._debeta_class_shares = last.get('class_shares')
            self.debeta_floor = last.get('floor')
            self.debeta_w_make = last.get('w_make')
            bt.logging.warning(
                f"De-beta {why} at weight {weight:.2f}: carrying the previous map "
                f"({len(last['scores'])} uids, {age:.0f}s old) so the cycle does not score every miner 0"
            )
            return dict(last['scores'])
    self.debeta_detail = {}
    if weight >= 1.0:
        bt.logging.error(
            f"De-beta {why} at weight {weight:.2f} with no recent map to carry: every trading score is "
            f"0 this cycle"
        )
    return {}


def build_scoring_config(self: 'Validator') -> Dict:
    """Plain-dict scoring/rewarding config exactly as score_uids consumes it.

    Single source of truth shared by get_rewards and the shadow scoring service
    (scoring_shadow ships this dict to the child), so the two sides can never
    drift on config shape.
    """
    _dcfg = getattr(self.config.scoring, 'debeta', None)
    return {
        'scoring': {
            'kappa': {
                'weight': self.config.scoring.kappa.weight,
                'normalization_min': self.config.scoring.kappa.normalization_min,
                'normalization_max': self.config.scoring.kappa.normalization_max,
                'min_lookback': self.config.scoring.kappa.min_lookback,
                'lookback': self.config.scoring.kappa.lookback,
                'min_realized_observations': self.config.scoring.kappa.min_realized_observations,
                'parallel_workers': self.config.scoring.kappa.parallel_workers,
                'reward_cores': self.reward_cores,
                'tau': self.config.scoring.kappa.tau,
                'pnl_impact': self.config.scoring.kappa.pnl.impact
            },
            'pnl': {
                'weight': self.config.scoring.pnl.weight,
                'lookback': getattr(self.config.scoring.pnl, 'lookback', self.config.scoring.kappa.lookback),
                'normalization': {
                    'min_daily_return': self.config.scoring.pnl.normalization.min_daily_return,
                    'max_daily_return': self.config.scoring.pnl.normalization.max_daily_return,
                }
            },
            'debeta': {
                'weight': float(debeta_dial(_dcfg, 'weight')),
                'w_make': float(debeta_dial(_dcfg, 'w_make')),
                'centered_window': int(debeta_dial(_dcfg, 'centered_window')),
                'floor_scale': float(debeta_dial(_dcfg, 'floor_scale')),
                'min_books': int(debeta_dial(_dcfg, 'min_books')),
                'p11_strength': float(debeta_dial(_dcfg, 'p11_strength')),
                'p11_topk': int(debeta_dial(_dcfg, 'p11_topk')),
                'mark_mode': str(debeta_dial(_dcfg, 'mark_mode')),
                'mark_window': int(debeta_dial(_dcfg, 'mark_window')),
                'fill_charge': str(debeta_dial(_dcfg, 'fill_charge')),
                'seam_split': int(debeta_dial(_dcfg, 'seam_split')),
                'charge_ref': str(debeta_dial(_dcfg, 'charge_ref')),
                'making_pool': str(debeta_dial(_dcfg, 'making_pool')),
                # resolved here so the scoring child and the pool read the same count as the legs
                'skill_min_books': skill_bar(self),
                'skill_min_books_share': float(debeta_dial(_dcfg, 'skill_min_books_share')),
                'skill_share_ema': int(debeta_dial(_dcfg, 'skill_share_ema')),
                'class_weights': class_weights_published(debeta_dial(_dcfg, 'class_weights')),
            },
            'gentrx': {
                'simulation_share': getattr(getattr(self.config.scoring, 'gentrx', None), 'simulation_share', 0.0) or 0.0,
                'ema_alpha': getattr(getattr(self.config.scoring, 'gentrx', None), 'ema_alpha', 0.1) or 0.1,
            },
            'activity': {
                'capital_turnover_cap': self.config.scoring.activity.capital_turnover_cap,
                'trade_volume_sampling_interval': self.config.scoring.activity.trade_volume_sampling_interval,
                'trade_volume_assessment_period': self.config.scoring.activity.trade_volume_assessment_period,
                'decay_grace_period': self.config.scoring.activity.decay_grace_period,
                'impact' : self.config.scoring.activity.impact,
                'decay_rate': self.config.scoring.activity.decay_rate
            },
            'max_inactive_books_ratio': self.config.scoring.max_inactive_books,
            'interval': self.config.scoring.interval,
            'score_ema_halflife': getattr(self.config.scoring, 'score_ema_halflife', 0) or 0,
        },
        'rewarding': {
            'seed': self.config.rewarding.seed,
            'pareto': {
                'shape': self.config.rewarding.pareto.shape,
                'scale': self.config.rewarding.pareto.scale,
            },
            'floor': {
                'enabled': bool(getattr(getattr(self.config.rewarding, 'floor', None), 'enabled', False)),
                'percentile': float(getattr(getattr(self.config.rewarding, 'floor', None), 'percentile', 50.0)),
                'softness': float(getattr(getattr(self.config.rewarding, 'floor', None), 'softness', 0.5)),
            },
        },
    }


def build_simulation_config_dict(self: 'Validator') -> Dict:
    """Plain-dict simulation knobs as score_uid consumes them (shared with the
    shadow scoring service — see build_scoring_config)."""
    return {
        'miner_wealth': (
            getattr(getattr(self.config, 'exchange', None), 'volume_cap', 50000.0)
            / max(self.config.scoring.activity.capital_turnover_cap, 1e-9)
            if self.simulation.miner_wealth == 0.0
            else self.simulation.miner_wealth
        ),
        'publish_interval': self.simulation.publish_interval,
        'volumeDecimals': self.simulation.volumeDecimals,
        'grace_period': self.simulation.grace_period,
        'book_count': self.simulation.book_count,
        # Actual traded book-id set (netuids), NOT range(book_count). Root
        # (netuid 0) is never a book, so
        # every scoring/reporting loop must iterate this set rather than assume
        # 0-based contiguous ids. Flows to the shadow scorer for parity.
        'book_ids': (
            list(self.engine.book_ids)
            if getattr(self, 'engine', None) is not None
            else list(range(self.simulation.book_count))
        ),
        # Canonical book id -> background index under a multi-asset layout (empty on a single
        # market); the scoring child pays the per-class dial from this map, as main does.
        'class_of_book': {str(k): int(v) for k, v in class_map(self).items()},
        # the classes' names in index order, which the run-boundary handover keys its carried shares by
        'class_names': class_names_by_index(self),
    }



def apply_track_record_ema(scores: Dict, all_uids, deregs, ts: int, halflife: int,
                           ema: Dict, ema_n: Dict, last_ts, scorable=None):
    """Age-annealed track-record EMA on the trading score, applied BEFORE floor+Pareto.

    Standing is earned over multiple periods rather than from a single window, the way real
    allocators assess performance: multi-period track records / deferred compensation, so a
    single strong window converts into standing only gradually. alpha derives from
    the sim-time gap (cadence-independent half-life); the age-annealed floor
    alpha_eff = max(alpha_dt, 1/(k+1)) makes a young miner's standing track its live
    performance inside the immunity window (k=1 puts >=50% weight on the new window),
    converging to the half-life EMA as a track record accumulates, with every window
    counting from the start.

    Mutates `ema`/`ema_n` in place (per-UID value and application count); returns
    (smoothed_scores, new_last_ts). Deregistered UIDs are reset so a new occupant of the
    slot starts a fresh track record. Shared by main (get_rewards) and the scoring
    shadow/cutover child (shadow_score) so both sides stay in exact parity.

    Args:
        scores: This round's trading scores, mutated toward the EMA.
        all_uids: Uids the vector is aligned to.
        deregs: Uids deregistered this round (their standing resets).
        ts: Round timestamp.
        halflife: EMA halflife in seconds.
        ema: Carried EMA state.
        ema_n: Carried per-uid observation counts.
        last_ts: Carried per-uid last-update timestamps.
        scorable: Which uids are scorable this round.

    Returns:
        The age-annealed scores.
    """
    # Deregistered/vacant slots (uid in deregs until re-registration: the exchange engine
    # appends on dereg, removes on re-register) are excluded from the EMA entirely: cleared here
    # AND skipped in the update below, so the slot stays empty (no value, k=0) through its
    # vacancy. Otherwise a vacant slot would keep accruing k on neutral scores, and a miner
    # later registering at the reused slot would inherit a large k -> a tiny annealing alpha ->
    # under-scored through its immunity window (newcomer protection defeated). With this, the
    # re-registered miner's first scored round seeds at k=0 = full protection.
    dereg = set(deregs or [])
    for uid in dereg:
        ema.pop(uid, None)
        ema_n.pop(uid, None)
    # Simulation-boundary handling. Scores are NOT reset on a new sim run (by design —
    # scoring is continuous across runs): the assessment window spans the boundary until the
    # new run exceeds the lookback, then narrows to the new run (see shift_simulation_histories,
    # which rebases old-run history timestamps into the negative region). The EMA state persists
    # the same way. But simulation_timestamp itself RESETS to ~0 at the seam (on_start:
    # new_simulation_timestamp = 0), so a naive `ts > last_ts` guard would freeze the EMA for a
    # whole sim-day and the time-based alpha (ts-last_ts) would go negative. Detect the seam
    # (ts < last_ts) and treat it as a normal continuous step: drop the time term (alpha_dt=0 →
    # each UID updates at its annealing weight 1/(k+1), so established miners barely move and a
    # young miner stays responsive), keep the persisted values, and rebase the clock. This keeps
    # scoring continuous across the boundary rather than skipping the seam round.
    seam = last_ts is not None and ts < last_ts
    if last_ts is None or ts > last_ts or seam:
        if seam or last_ts is None:
            alpha_dt = 0.0 if seam else 1.0
        else:
            alpha_dt = 1.0 - 0.5 ** ((ts - last_ts) / halflife)
        for uid in all_uids:
            if uid in dereg:
                continue
            cur = scores[uid]
            # Newcomer warmup: skip the annealing-counter advance while a UID's incoming
            # score is still 0 AND it has never been scored (ema_n 0). This subsumes BOTH
            # warmup cases: a UID inside its min_lookback window (no valid Kappa yet =>
            # score 0) AND a scorable-but-poor newcomer whose early Kappa normalizes to 0.
            # In either case advancing k would burn the 1/(k+1) newcomer protection before
            # the first REAL (nonzero) score, leaving the standing to crawl up from 0 across
            # the whole immunity window while the live Kappa is already high => an
            # excellent-but-young miner floored below median and culled. Seeding instead at
            # the first nonzero score (k=0 => alpha 1 => standing = live score) gives a
            # genuine newcomer its real standing immediately. The guard is ema_n 0: once a
            # UID has been scored it always updates, so an established miner going silent
            # still decays toward 0, so the multi-period property is preserved. A skipped round
            # earns nothing, and a seeded standing requires a genuine nonzero Kappa that decays
            # away unless it is sustained. (The `scorable` arg is retained for
            # signature/caller stability; the score-based guard supersedes it.)
            if cur == 0 and ema_n.get(uid, 0) == 0:
                continue
            k = ema_n.get(uid, 0)
            alpha = max(alpha_dt, 1.0 / (k + 1.0))
            ema[uid] = alpha * cur + (1.0 - alpha) * ema.get(uid, cur)
            ema_n[uid] = k + 1
        last_ts = ts
    return {uid: ema.get(uid, scores[uid]) for uid in all_uids}, last_ts


def get_rewards(self: 'Validator', pinned_inputs: Dict = None) -> Tuple[torch.FloatTensor, torch.FloatTensor, Dict]:
    """
    Calculate per-round trading and gentrx rewards for all UIDs.

    pinned_inputs (optional): {'simulation_timestamp', 'deregistered_uids',
    'gentrx_scores', 'gentrx_ema', 'absent', 'presence', ...} override the live reads. Used by the
    scoring-service VERIFY path so main computes with EXACTLY the inputs the
    child was given: simulation_timestamp advances 1-2 rounds during the
    adoption wait, shifting activity-decay windows and producing false
    MISMATCHes on edge uids (then spurious, expensive re-INITs) when compared
    against a live-read compute. Default None = live reads (legacy behavior).

    Two-pool architecture:
    - Trading rewards: kappa+pnl combine, then Pareto sort-multiply
    - GenTRX rewards:  rank-norm + per-UID EMA, NO Pareto

    Args:
        self (Validator): The intelligent markets simulation validator.

    Returns:
        Tuple[torch.FloatTensor, torch.FloatTensor, Dict, List[int]]:
            (trading_rewards_pareto, gentrx_rewards, updated_data, all_uids).
            Both tensors are length-effective_max_uids in UID order.
            all_uids is returned so the caller uses the same snapshot, not a
            re-evaluated range that may have grown if the metagraph synced
            concurrently.
    """
    roundtrip_volumes = self.roundtrip_volumes
    realized_pnl_history = self.realized_pnl_history
    all_uids = list(range(self.effective_max_uids))

    _pin = pinned_inputs or {}
    validator_data = {
        'kappa_values': self.kappa_values,
        'kappa_cache': self.kappa_cache,
        'activity_factors': self.activity_factors,
        'pnl_factors': self.pnl_factors,
        'roundtrip_volumes': roundtrip_volumes,
        'realized_pnl_history': realized_pnl_history,
        'config': build_scoring_config(self),
        'simulation_config': build_simulation_config_dict(self),
        'debeta_scores': _pin.get('debeta_scores') if 'debeta_scores' in _pin else compute_debeta_scores(
            self, absent=_pin.get('absent'), presence=_pin.get('presence'), now=_pin.get('simulation_timestamp')),
        # Read AFTER the line above, which is what populates them. Stashed on self by
        # compute_debeta_scores; empty on any fallback path.
        'debeta_detail': getattr(self, 'debeta_detail', {}) or {},
        'debeta_floor': getattr(self, 'debeta_floor', None),
        'debeta_w_make': getattr(self, 'debeta_w_make', None),
        'simulation_timestamp': _pin.get('simulation_timestamp', self.simulation_timestamp),
        'uids': all_uids,
        'deregistered_uids': _pin.get('deregistered_uids', self.deregistered_uids),
        'device': self.device,
        # GenTRX gradient-training scores (empty dict when GenTRX disabled).
        # Shape: {uid: {"score": float, "accepted": bool, "books": [...]}}
        'gentrx_scores': _pin.get('gentrx_scores') if 'gentrx_scores' in _pin else (
            self._gentrx.get_scores()
            if hasattr(self, '_gentrx') and self._gentrx is not None
            else {}
        ),
        # EMA state for GenTRX score smoothing — persists across rounds on self.
        'gentrx_ema': _pin.get('gentrx_ema', getattr(self, '_gentrx_ema', {})),
    }
    
    # [REWARD-PROFILE] Coarse phase split. get_rewards runs on the core-pinned
    # reward_executor thread but shares the ONE process GIL with the main event
    # loop, so any in-process (non-loky) time here directly starves overlapping
    # rounds. score_uids fans kappa out to loky worker processes (off-GIL) but
    # holds the GIL for the arg marshalling + result collection; distribute
    # (Pareto) is in-process torch. This line shows
    # which phase dominates the reward calculation.
    _prof_t0 = time.perf_counter()
    trading_uid_scores, gentrx_uid_scores = score_uids(validator_data)
    _prof_score = time.perf_counter()

    # Track-record EMA on the trading score, BEFORE the floor+Pareto allocation. Window
    # scoring with a one-sided payoff (score floors at 0, never negative) is a trader's
    # option: a max-variance strategy collects on its up-windows and pays nothing back on
    # its down-windows. Real allocators counter this convex-payoff moral hazard with
    # multi-period track records / deferred compensation; this EMA is exactly that — one
    # hot window converts into standing only gradually, and later bad windows forfeit
    # unearned standing before it is monetized. Placement matters (measured): memory
    # AFTER Pareto only re-times payouts; memory BEFORE the floor+Pareto convexity
    # changes rankings. Alpha derives from the sim-time gap so the half-life is
    # cadence-independent; new/dereg UIDs seed neutrally at their first score (the 3h
    # window + min_lookback already gate fresh UIDs).
    # Track-record EMA (see apply_track_record_ema). Parity contract with the scoring
    # shadow/cutover child: the SAME pre-round EMA state must produce the same outputs on
    # both sides, so verify uses the pinned (tee-time) state on copies, and the pre-round
    # snapshot is stashed for the shadow-compare tee (on_main_scored).
    # carried between rounds only when the proportional making pool is on; bound here so the
    # ladder block below can read it whether or not the EMA ran
    _pool_ema, _n_snap, _last_snap = None, {}, None
    _ema_hl = validator_data['config']['scoring'].get('score_ema_halflife', 0)
    if _ema_hl and _ema_hl > 0:
        _ts = validator_data['simulation_timestamp']
        # UIDs with a valid Kappa this round; the rest (fresh miners still in min_lookback)
        # keep k=0 in apply_track_record_ema until their first real score.
        _scorable = {
            uid for uid in all_uids if (validator_data['kappa_values'].get(uid) or {}).get('scorable')
        }
        if _pin and 'trading_ema' in _pin:
            # verify path: compute with EXACTLY the child's inputs, on copies (self state
            # must not double-advance)
            _ema = dict(_pin['trading_ema'] or {})
            _ema_n = dict(_pin['trading_ema_n'] or {})
            _last = _pin.get('trading_ema_ts')
            self._trading_score_ema_pre = (dict(_ema), dict(_ema_n), _last)
            _n_snap, _last_snap = dict(_ema_n), _last
            _pool_ema = {k: dict(v or {}) for k, v in (_pin.get('debeta_pool_ema') or {}).items()}
            trading_uid_scores, _ = apply_track_record_ema(
                trading_uid_scores, all_uids, validator_data['deregistered_uids'],
                _ts, _ema_hl, _ema, _ema_n, _last, _scorable)
        else:
            _ema = getattr(self, '_trading_score_ema', None)
            if _ema is None:
                _ema = {}
                self._trading_score_ema = _ema
            _ema_n = getattr(self, '_trading_score_ema_n', None)
            if _ema_n is None:
                _ema_n = {}
                self._trading_score_ema_n = _ema_n
            _last = getattr(self, '_trading_score_ema_ts', None)
            self._trading_score_ema_pre = (dict(_ema), dict(_ema_n), _last)
            _n_snap, _last_snap = dict(_ema_n), _last
            _pool_ema = getattr(self, '_debeta_pool_ema', None)
            if _pool_ema is None:
                _pool_ema = {}
                self._debeta_pool_ema = _pool_ema
            trading_uid_scores, _new_last = apply_track_record_ema(
                trading_uid_scores, all_uids, validator_data['deregistered_uids'],
                _ts, _ema_hl, _ema, _ema_n, _last, _scorable)
            self._trading_score_ema_ts = _new_last

    # Trading rewards run through Pareto sort-multiply. Optional soft floor (off by
    # default) tapers below-median scores toward zero before the Pareto step so a
    # fleet of merely-adequate UIDs stops earning; a no-op unless rewarding.floor is on.
    #
    # scoring.debeta.making_pool == "proportional" pays the making leg's share of emission in
    # proportion to captured spread instead of through the ladder (see making_pool_inputs). The two
    # auxiliary EMAs deliberately reuse the trading EMA's alpha schedule: alpha depends only on the
    # sim-time gap, the per-uid application count and scorability, all identical across the three
    # vectors, so a COPY of the pre-call count map and timestamp advances exactly as the real one
    # did. Only the smoothed values carry between rounds, which keeps one state key on the wire.
    _dcfg = (validator_data['config']['scoring'].get('debeta') or {})
    _pool_mode = str(debeta_dial(_dcfg, 'making_pool'))
    _w_deb = float(debeta_dial(_dcfg, 'weight'))
    _w_mk = float(debeta_dial(_dcfg, 'w_make'))
    _pool = max(0.0, min(1.0, _w_deb * _w_mk))
    # Computed and published under BOTH settings, and its EMA kept warm under both, so the
    # alternative is visible on the dashboards before the dial turns and switching costs no
    # re-warming. Only the allocation below depends on the dial.
    _ladder_scores, _make_term, _make_share = making_pool_inputs(
        validator_data.get('debeta_detail') or {}, all_uids, trading_uid_scores, _w_deb, _w_mk)
    # Under a per-class dial the making vector smoothed and paid is the class-mixed one; the flat
    # share stays in the detail for the gauges.
    _class_shares = getattr(self, '_debeta_class_shares', None)
    if _class_shares:
        _make_share = {uid: float(_class_shares[0].get(uid, 0.0)) for uid in all_uids}
    if _ema_hl and _ema_hl > 0 and _pool > 0.0:
        _pool_ema = _pool_ema if isinstance(_pool_ema, dict) else {}
        for _k, _vec in (("term", _make_term), ("share", _make_share)):
            _st = dict(_pool_ema.get(_k) or {})
            _sm, _ = apply_track_record_ema(
                _vec, all_uids, validator_data['deregistered_uids'],
                _ts, _ema_hl, _st, dict(_n_snap), _last_snap, _scorable)
            _pool_ema[_k] = _st
            _vec.update(_sm)
        # trading_uid_scores is now the smoothed score; the ladder input is it minus the smoothed
        # making term, so both sides of the subtraction carry the same standing.
        _ladder_scores = {uid: max(0.0, float(trading_uid_scores[uid]) - float(_make_term[uid]))
                          for uid in all_uids}
        if not (_pin and 'trading_ema' in _pin):
            self._debeta_pool_ema = _pool_ema
    _share_tot = sum(_make_share.values())
    for uid in all_uids:
        _kv = validator_data['kappa_values'].get(uid)
        if _kv is not None:
            _kv['making_share'] = (float(_make_share[uid]) / _share_tot) if _share_tot > 0 else 0.0
            _kv['ladder_input'] = float(_ladder_scores[uid])
    _skill_sm = None
    if _ema_hl and _ema_hl > 0 and _pool > 0.0 and _pool_mode == "proportional_both":
        _skill_sm = smoothed_skill_share(_dcfg, validator_data.get('debeta_detail') or {}, all_uids, _class_shares,
                                         _pool_ema, validator_data['deregistered_uids'], _ts, _ema_hl, _n_snap,
                                         _last_snap, _scorable, skill_min_books=skill_bar(self))
        if not (_pin and 'trading_ema' in _pin):
            self._debeta_pool_ema = _pool_ema
    # the skill share the pool pays, noted per uid beside the making share for the report (0.6.8)
    _skill_paid = paid_skill_share(_pool_mode, _pool, validator_data.get('debeta_detail') or {}, all_uids,
                                   skill_bar(self), _class_shares, _skill_sm)
    note_skill_share(validator_data['kappa_values'], _skill_paid, all_uids)
    distributed_trading = pool_pay_vector(
        _pool_mode, _pool, validator_data.get('debeta_detail') or {}, all_uids, _ladder_scores,
        trading_uid_scores, _make_share, validator_data['config'], skill_bar(self),
        class_shares=_class_shares, skill_share=_skill_paid,
    ).to(self.device)
    _prof_pareto = time.perf_counter()
    # INFO (not debug): one line per scoring round, so the reward calculation's
    # phase split can be read from a running validator's log.
    bt.logging.info(
        f"[REWARD-PROFILE] score_uids={_prof_score - _prof_t0:.3f}s "
        f"pareto={_prof_pareto - _prof_score:.3f}s uids={len(all_uids)}"
    )

    # GenTRX rewards skip Pareto. Pool sizing happens in prepare_weights.
    gentrx_rewards = torch.tensor(
        [gentrx_uid_scores[uid] for uid in all_uids],
        dtype=torch.float32,
        device=self.device,
    )

    # Persist GenTRX per-round EMA state back to validator for next round
    self._gentrx_ema = validator_data.get('gentrx_ema', {})

    updated_data = {
        'kappa_values': validator_data['kappa_values'],
        'activity_factors': validator_data['activity_factors'],
        'pnl_factors': validator_data['pnl_factors'],
        # The exact live inputs this run consumed (simulation_timestamp can
        # advance mid-reward under lock queueing) — the shadow scoring service
        # replays with these so score parity compares like against like.
        'sim_ts_used': validator_data['simulation_timestamp'],
        'deregs_used': list(validator_data['deregistered_uids']),
    }

    return distributed_trading, gentrx_rewards, updated_data, all_uids
