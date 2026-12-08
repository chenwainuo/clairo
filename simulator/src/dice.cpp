#include "cppanatron/dice.hpp"

#include <algorithm>
#include <bit>
#include <stdexcept>

namespace cppanatron {

std::array<std::uint8_t, 11> BalancedDice::deck_for_draw(int& cards) const {
    if (cards_left_ < reshuffle_below) {
        cards = 36;
        return kFullDeck;
    }
    cards = cards_left_;
    return left_;
}

double BalancedDice::seven_scale(int player) const {
    // The roller counts as a player who has rolled, as Colonist registers it
    // before drawing.
    const std::uint8_t seen = static_cast<std::uint8_t>(seen_ | (1u << player));
    const int players_seen = std::popcount(seen);
    int total_sevens = 0;
    for (int i = 0; i < 4; ++i) {
        if (seen & (1u << i)) {
            total_sevens += sevens_[static_cast<std::size_t>(i)];
        }
    }
    double imbalance = 1.0;
    if (total_sevens >= players_seen) {
        const double share =
            static_cast<double>(sevens_[static_cast<std::size_t>(player)]) / total_sevens;
        const double ideal = 1.0 / players_seen;
        imbalance = 1.0 + (ideal - share) / ideal;
    }
    const double direction = streak_player_ == player ? -1.0 : 1.0;
    const double streak = kSevenStreakStep * streak_length_ * direction;
    return std::clamp(imbalance + streak, kSevenAdjustMin, kSevenAdjustMax);
}

std::array<double, 11> BalancedDice::weights(int player) const {
    int cards = 0;
    const auto deck = deck_for_draw(cards);
    std::array<double, 11> out{};
    for (std::size_t i = 0; i < out.size(); ++i) {
        int recent_count = 0;
        for (int r = 0; r < recent_size_; ++r) {
            recent_count += recent_[static_cast<std::size_t>(r)] == i + 2 ? 1 : 0;
        }
        const double base = static_cast<double>(deck[i]) / cards;
        out[i] = std::max(0.0, base * (1.0 - kRecentReduction * recent_count));
    }
    out[5] *= seven_scale(player);
    return out;
}

std::array<double, 11> BalancedDice::probabilities(int player) const {
    auto out = weights(player);
    double total = 0.0;
    for (double w : out) {
        total += w;
    }
    if (total <= 0.0) {
        // Unreachable with 13+ cards in the deck (at most two totals can be
        // zeroed); fall back to the deck's own counts.
        int cards = 0;
        const auto deck = deck_for_draw(cards);
        for (std::size_t i = 0; i < out.size(); ++i) {
            out[i] = static_cast<double>(deck[i]) / cards;
        }
        return out;
    }
    for (double& w : out) {
        w /= total;
    }
    return out;
}

int BalancedDice::draw(int player, std::mt19937_64& random) {
    const auto probs = probabilities(player);
    std::discrete_distribution<int> pick(probs.begin(), probs.end());
    const int total = pick(random) + 2;
    consume(player, total);
    return total;
}

void BalancedDice::record(int player, int total) {
    if (total < 2 || total > 12) {
        throw std::invalid_argument("dice total must be in [2, 12]");
    }
    consume(player, total);
}

void BalancedDice::consume(int player, int total) {
    if (player < 0 || player >= 4) {
        throw std::invalid_argument("player index must be in [0, 3]");
    }
    if (cards_left_ < reshuffle_below) {
        left_ = kFullDeck;
        cards_left_ = 36;
    }
    auto& count = left_[static_cast<std::size_t>(total - 2)];
    if (count == 0) {
        throw std::logic_error("balanced dice: no card of that total is left in the deck");
    }
    --count;
    --cards_left_;
    seen_ = static_cast<std::uint8_t>(seen_ | (1u << player));

    if (recent_size_ == kRecentMemory) {
        std::rotate(recent_.begin(), recent_.begin() + 1, recent_.end());
        recent_[kRecentMemory - 1] = static_cast<std::uint8_t>(total);
    } else {
        recent_[static_cast<std::size_t>(recent_size_++)] = static_cast<std::uint8_t>(total);
    }

    if (total == 7) {
        ++sevens_[static_cast<std::size_t>(player)];
        if (streak_player_ == player) {
            ++streak_length_;
        } else {
            streak_player_ = player;
            streak_length_ = 1;
        }
    } else if (streak_clears) {
        streak_length_ = 0;
    }
}

}  // namespace cppanatron
