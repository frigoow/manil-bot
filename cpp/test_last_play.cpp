// Last to play, the bot's card within a run (rule::Params::last_play_points):
// the positions from the user's request, played through the same mobile API
// call the app's bot makes -- sampled worlds, the play-out (rule policy on
// Standard, the shipped fast net throughout on Whole deal), then the card.
// Usage: manille_test_last_play [fast-net .bin]  (Whole deal part skipped
// when the file is missing)

#include "manille_game.h"
#include "mobile/manille_mobile.h"
#include "rule_agent.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <string>
#include <vector>

namespace {

constexpr int D = 0, H = 1, C = 2, S = 3;
constexpr int R7 = 0, R8 = 1, R9 = 2, J = 3, Q = 4, K = 5, A = 6, T = 7;

int cd(int suit, int rank) { return suit * 8 + rank; }

int64_t maskOf(std::initializer_list<int> cards) {
    int64_t m = 0;
    for (int c : cards)
        m |= int64_t(1) << c;
    return m;
}

std::string name(int c) {
    static const char* r[] = {"7", "8", "9", "J", "Q", "K", "A", "10"};
    static const char* s[] = {"D", "H", "C", "S"};
    return std::string(r[c & 7]) + s[c >> 3];
}

int failures = 0;

void check(bool ok, const std::string& msg) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
        ++failures;
    }
}

struct Scenario {
    const char* label;
    int trump;
    std::array<int64_t, 4> hands;
    std::vector<int> plays;  // from player 0's lead; player 3 is then last
    int expected;
};

ManilleMobileGame* setUp(const Scenario& sc) {
    ManilleMobileState st{};
    st.current_player = 0;
    st.trump_suit = sc.trump;
    st.declarer = 0;
    st.multiplier = sc.trump < 0 ? 2 : 1;
    for (int i = 0; i < 4; ++i)
        st.trick_cards[i] = st.trick_players[i] = -1;
    for (int i = 0; i < 32; ++i)
        st.played_cards[i] = st.played_players[i] = -1;
    ManilleMobileGame* g = nullptr;
    if (manille_mobile_create(sc.hands.data(), &st, &g) != MANILLE_MOBILE_OK) {
        std::fprintf(stderr, "%s: create failed: %s\n", sc.label, manille_mobile_last_error());
        std::exit(1);
    }
    for (int c : sc.plays)
        if (manille_mobile_apply_card(g, c) != MANILLE_MOBILE_OK) {
            std::fprintf(stderr, "%s: %s illegal: %s\n", sc.label, name(c).c_str(),
                         manille_mobile_last_error());
            std::exit(1);
        }
    return g;
}

void runScenario(const Scenario& sc, ManilleFastNet* net, const char* mode, int reps) {
    ManilleMobileGame* g = setUp(sc);
    int64_t legal = 0;
    manille_mobile_legal_mask(g, &legal);
    for (int rep = 0; rep < reps; ++rep) {
        const int n_want = net ? 1000 : 400;
        std::vector<int64_t> cur(4 * n_want), init(4 * n_want);
        int32_t n = 0;
        manille_mobile_sample_worlds(g, 0, n_want, cur.data(), init.data(), &n);
        int32_t card = -1;
        double values[32];
        const int rc = manille_mobile_rule_choose_worlds_net_ex(g, cur.data(), n, 0, nullptr, nullptr,
                                                                nullptr, net, &card, values);
        check(rc == MANILLE_MOBILE_OK, std::string(sc.label) + ": choose failed");
        check(card == sc.expected, std::string(sc.label) + " [" + mode + "]: expected "
              + name(sc.expected) + ", got " + name(card));
        // the hint must not rank another card of the run above the card played
        for (int c = 0; c < 32; ++c)
            if (((legal >> c) & 1) && !std::isnan(values[c]) && !std::isnan(values[card]))
                if ((c >> 3) == (sc.expected >> 3))
                    check(values[card] >= values[c] - 1e-9,
                          std::string(sc.label) + " [" + mode + "]: hint ranks " + name(c)
                          + " above " + name(card));
    }
    manille_mobile_destroy(g);
}

// Same position straight into rule::choose without worlds (rule tiers only):
// with and without the post-pass.
int ruleOnly(const Scenario& sc, bool on) {
    ManilleGame g(sc.hands, {-1, -1, -1, -1}, {-1, -1, -1, -1}, 0, 0, sc.trump, 0, 0, 0, 0, false, 0);
    rollout::History hist;
    for (int c : sc.plays) {
        hist.emplace_back(g.currentPlayer(), c);
        g.doMove(Card::from_index(c));
    }
    rule::Params p;
    p.last_play_points = on;
    return rule::choose(g, g.currentPlayer(), 0, {}, hist, nullptr, nullptr, p).card;
}

}  // namespace

int main(int argc, char** argv) {
    std::vector<Scenario> scs = {
        // 1. must trump, holding Q K A of trumps (10 still out): the Ace
        {"trump with QKA", S,
         {maskOf({cd(H, R7), cd(H, J), cd(H, Q), cd(D, R7), cd(D, R8), cd(D, R9), cd(D, J), cd(D, Q)}),
          maskOf({cd(H, R8), cd(H, K), cd(H, A), cd(H, T), cd(C, R7), cd(C, R8), cd(C, R9), cd(C, J)}),
          maskOf({cd(H, R9), cd(S, R7), cd(S, R8), cd(S, R9), cd(S, J), cd(S, T), cd(D, K), cd(D, A)}),
          maskOf({cd(S, Q), cd(S, K), cd(S, A), cd(D, T), cd(C, Q), cd(C, K), cd(C, A), cd(C, T)})},
         {cd(H, R7), cd(H, R8), cd(H, R9)}, cd(S, A)},
        // 2. Q A of trumps, the K (and the 10) played in trick 1: the Ace
        //    (also past last_ruff_low, which would keep the master Ace)
        {"trump with QA, K gone", S,
         {maskOf({cd(S, T), cd(H, R7), cd(H, J), cd(H, Q), cd(D, R7), cd(D, R8), cd(D, R9), cd(D, J)}),
          maskOf({cd(S, R7), cd(H, R8), cd(H, K), cd(H, A), cd(H, T), cd(C, R7), cd(C, R8), cd(C, R9)}),
          maskOf({cd(S, K), cd(S, R8), cd(S, J), cd(H, R9), cd(D, K), cd(D, A), cd(D, Q), cd(C, J)}),
          maskOf({cd(S, R9), cd(S, Q), cd(S, A), cd(D, T), cd(C, Q), cd(C, K), cd(C, A), cd(C, T)})},
         {cd(S, T), cd(S, R7), cd(S, K), cd(S, R9), cd(H, R7), cd(H, R8), cd(H, R9)}, cd(S, A)},
        // 3. follow into the opponents' (trumped) trick with Q K: the Queen
        {"follow lost trick QK", S,
         {maskOf({cd(H, R7), cd(H, R9), cd(H, T), cd(D, R7), cd(D, R8), cd(D, R9), cd(D, J), cd(D, Q)}),
          maskOf({cd(H, R8), cd(H, J), cd(H, A), cd(C, R7), cd(C, R8), cd(C, R9), cd(C, J), cd(D, K)}),
          maskOf({cd(S, R7), cd(S, R8), cd(S, R9), cd(S, J), cd(S, T), cd(D, A), cd(D, T), cd(C, Q)}),
          maskOf({cd(H, Q), cd(H, K), cd(S, Q), cd(S, K), cd(S, A), cd(C, K), cd(C, A), cd(C, T)})},
         {cd(H, R7), cd(H, R8), cd(S, R7)}, cd(H, Q)},
        // 4. partner's trick (his Ace), following with Q K: the King
        {"partner's trick QK", S,
         {maskOf({cd(H, R7), cd(H, T), cd(D, R7), cd(D, R8), cd(D, R9), cd(D, J), cd(D, Q), cd(D, K)}),
          maskOf({cd(H, A), cd(H, R8), cd(H, J), cd(C, R7), cd(C, R8), cd(C, R9), cd(C, J), cd(D, A)}),
          maskOf({cd(H, R9), cd(S, R7), cd(S, R8), cd(S, R9), cd(S, J), cd(S, T), cd(D, T), cd(C, Q)}),
          maskOf({cd(H, Q), cd(H, K), cd(S, Q), cd(S, K), cd(S, A), cd(C, K), cd(C, A), cd(C, T)})},
         {cd(H, R7), cd(H, A), cd(H, R9)}, cd(H, K)},
    };
    // 4 at no trump (mull)
    Scenario mull = scs[3];
    mull.label = "partner's trick QK, mull";
    mull.trump = -1;
    scs.push_back(mull);

    for (const auto& sc : scs)
        runScenario(sc, nullptr, "Standard", 5);

    const char* path = argc > 1 ? argv[1] : nullptr;
    ManilleFastNet* net = nullptr;
    if (path && manille_mobile_fastnet_load(path, &net) == MANILLE_MOBILE_OK) {
        manille_mobile_fastnet_set_plies(net, 32);  // Whole deal
        for (const auto& sc : scs)
            runScenario(sc, net, "Whole deal", 5);
        manille_mobile_fastnet_free(net);
    } else {
        std::printf("fast net not found (%s): Whole deal part skipped\n", path ? path : "no path");
    }

    // rule tiers alone, post-pass on: same targets
    for (const auto& sc : scs)
        check(ruleOnly(sc, true) == sc.expected, std::string(sc.label) + " [rule tiers]: got "
              + name(ruleOnly(sc, true)));

    // not a run (Q still out between J and K): the post-pass leaves the card alone
    Scenario gap = scs[3];
    gap.label = "J K with Q out";
    gap.hands[1] = maskOf({cd(H, A), cd(H, R8), cd(H, Q), cd(C, R7), cd(C, R8), cd(C, R9), cd(C, J), cd(D, A)});
    gap.hands[3] = maskOf({cd(H, J), cd(H, K), cd(S, Q), cd(S, K), cd(S, A), cd(C, K), cd(C, A), cd(C, T)});
    check(ruleOnly(gap, true) == ruleOnly(gap, false), "J K with Q out: post-pass changed a non-run card");

    if (failures) {
        std::fprintf(stderr, "%d failure(s)\n", failures);
        return 1;
    }
    std::printf("last play: all positions OK\n");
    return 0;
}
