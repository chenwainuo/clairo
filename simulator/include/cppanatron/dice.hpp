#pragma once

#include <array>
#include <cstdint>
#include <random>

namespace cppanatron {

/**
 * Colonist.io "Balanced Dice", as published by Colonist in its
 * DiceControllerBalanced source.
 *
 * A deck of the 36 two-dice combinations is drawn without replacement and
 * reshuffled whole once fewer than 13 cards remain. Each draw first picks a
 * total by weight, then a face pair of that total:
 *
 *   weight(total) = cards_left(total) / cards_left
 *                 * max(0, 1 - 0.34 * times total came up in the last 5 rolls)
 *
 * The seven's weight is then scaled for the roller by
 * clamp(imbalance + streak, 0, 2), where
 *
 *   imbalance = 1 + (ideal - share) / ideal   once the sevens rolled so far
 *               number at least the players who have rolled, else 1
 *               (share = the roller's fraction of all sevens rolled,
 *                ideal = 1 / players who have rolled)
 *   streak    = 0.4 * length of the current run of sevens by one player,
 *               negative when the run is the roller's own
 *
 * A run of sevens is broken only by another player rolling a seven; other
 * totals do not reset it. The last-5 memory survives reshuffles.
 *
 * Only counts per total are tracked: which face pairs remain affects
 * nothing in the game, so a drawn pair's faces are chosen uniformly among
 * the ordered pairs of its total.
 */
class BalancedDice {
public:
    static constexpr int kReshuffleBelow = 13;
    // OpenHex's balanced dice differ from Colonist's in two places: the deck is reshuffled at 13 cards or fewer
    // (below 14), and any total other than a seven ends a run of sevens. Process-wide switches, set once by a
    // program that follows an OpenHex game (set_openhex_dice); everything else keeps Colonist's rules.
    static inline int reshuffle_below = kReshuffleBelow;
    static inline bool streak_clears = false;
    static constexpr int kRecentMemory = 5;
    static constexpr double kRecentReduction = 0.34;
    static constexpr double kSevenStreakStep = 0.4;
    static constexpr double kSevenAdjustMin = 0.0;
    static constexpr double kSevenAdjustMax = 2.0;
    static constexpr std::array<std::uint8_t, 11> kFullDeck{1, 2, 3, 4, 5, 6, 5, 4, 3, 2, 1};

    BalancedDice() = default;

    /** Weights of totals 2..12 for `player`'s next roll (unnormalized). */
    [[nodiscard]] std::array<double, 11> weights(int player) const;

    /** Probabilities of totals 2..12 for `player`'s next roll. */
    [[nodiscard]] std::array<double, 11> probabilities(int player) const;

    /** Draw `player`'s roll and record it. Returns the total (2..12). */
    int draw(int player, std::mt19937_64& random);

    /**
     * Record that `player` rolled `total` (a replayed or searched outcome).
     * Throws std::logic_error if no card of that total is left in the deck.
     */
    void record(int player, int total);

    [[nodiscard]] const std::array<std::uint8_t, 11>& left() const noexcept { return left_; }
    [[nodiscard]] int cards_left() const noexcept { return cards_left_; }
    [[nodiscard]] const std::array<int, 4>& sevens() const noexcept { return sevens_; }
    [[nodiscard]] std::uint8_t seen_mask() const noexcept { return seen_; }
    [[nodiscard]] int streak_player() const noexcept { return streak_player_; }
    [[nodiscard]] int streak_length() const noexcept { return streak_length_; }
    /** The last rolls, oldest first; only the first `recent_size()` are set. */
    [[nodiscard]] const std::array<std::uint8_t, kRecentMemory>& recent() const noexcept {
        return recent_;
    }
    [[nodiscard]] int recent_size() const noexcept { return recent_size_; }

    auto operator<=>(const BalancedDice&) const = default;

private:
    /** The deck the next draw is taken from: reshuffled if it has run low. */
    [[nodiscard]] std::array<std::uint8_t, 11> deck_for_draw(int& cards) const;
    [[nodiscard]] double seven_scale(int player) const;
    void consume(int player, int total);

    std::array<std::uint8_t, 11> left_{kFullDeck};
    int cards_left_{36};
    std::array<std::uint8_t, kRecentMemory> recent_{};
    int recent_size_{};
    std::array<int, 4> sevens_{};
    std::uint8_t seen_{};  // bit i: player i has rolled at least once
    int streak_player_{-1};
    int streak_length_{};
};

}  // namespace cppanatron
