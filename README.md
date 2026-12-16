<p align="center"><img src="docs/logo.png" width="128" alt="Manille"></p>

# Manille

**Manille on your phone**, against bots that play it properly. Everything runs
on the device -- the rules engine, the bots and their networks -- so there is
no account, no server and no connection needed.

### [Download Manille.apk](https://github.com/frigoow/manil-bot/releases/latest/download/Manille.apk)

Android 8.0 or newer, about 330 MB (almost all of it the bots' networks).
Older versions are on the [releases page](https://github.com/frigoow/manil-bot/releases).

To install: open the downloaded file on your phone and allow your browser or
file manager to install unknown apps when Android asks. New versions install
over the old one and keep your profiles, statistics and saved game.

### On a computer: [Windows](https://github.com/frigoow/manil-bot/releases/latest/download/Manille-Windows.msi) · [macOS](https://github.com/frigoow/manil-bot/releases/latest/download/Manille-macOS.dmg) · [Linux (.deb)](https://github.com/frigoow/manil-bot/releases/latest/download/Manille-Linux.deb)

The same game, bots and settings. macOS needs an Apple Silicon Mac (M1 or
later). The packages are not signed: Windows may show a SmartScreen warning
(*More info* > *Run anyway*), and on macOS open the app the first time with
right-click > *Open*.

---

## What's in it

- **Matches to 101** with the real calls -- trump or *mull* (no trump, ×2),
  *kloppen* (knock, ×2) and *terugkloppen* (knock back, ×2) -- or quick single
  deals.
- **Dutch or English**, Dutch by default, with the game's own words.
- **Hints**: the bot's own analysis of your position -- every legal card with
  how much it likes it -- and the same for declarations and knocks.
- **Bot thinking**: by default *Whole deal* (the learned fast policy plays out
  every simulated deal across up to 4 cores); *Standard* (rule play-out) and
  1, 2 or 3 tricks remain selectable, with the measured thinking time shown
  next to the setting.
- The **last trick**, **statistics** per profile, a saved game you can resume,
  six table themes, and bots that react to the game -- including a partner who
  lets you know when you threw away a ten.

---

## The game

Manille is played by four players in two partnerships with a 32-card deck.
The card ranking is unusual: **the 10 (the *manille*) is the highest card**,
above the Ace.

| Card | 10 | A | K | Q | J | 9 | 8 | 7 |
|---|---|---|---|---|---|---|---|---|
| Points | 5 | 4 | 3 | 2 | 1 | 0 | 0 | 0 |

60 points are in play per deal. You must follow suit; if you cannot, you must
trump if able, and you must overtrump if able. The dealer's team chooses trump
or **mull** (no trump, ×2); the other team may **knock** (*kloppen*, ×2), and
the dealer's team may **knock back** (*terugkloppen*, ×2). A deal scores
`(winner's points − 30) × multiplier`, so 30–30 scores nothing. First team to
101 wins the match.

---

## How the bots play

Every move, for whichever bot is to play:

1. **Track** what is public: the cards played, who showed out of which suit,
   the declaration and the knocks.
2. **Sample worlds from the belief network**: a **belief network** (separate
   models for trump and mull deals) predicts which hidden seat holds each unseen
   card. An exact bottom-up weighted DP then draws **1,000 worlds** directly
   from that belief distribution consistent with every public constraint (or
   **400 worlds** on *Standard*, and **exact enumeration** late in the deal when
   all consistent worlds fit). Worlds are weighted by play-history likelihood
   (the fast net's honest card probabilities on trump deals, rule-policy
   mismatches otherwise) and, after a knock, by how likely each dealt hand was
   to make that call under the announce network, then deduplicated and
   stratified-resampled before play-out.
3. **Rule tiers** propose a fallback card: cash winners, keep partner's trick,
   don't feed opponents' trick, lead the suit that develops tricks -- with a
   separate rule set for no-trump play and a margin guard against weak-trump
   defender leads.
4. **Play-out**: across up to 4 CPU cores in parallel, every legal card is
   played out to the end of the deal across the sampled worlds using either the
   rule policy (*Standard*) or a learned fast play-out network (*Whole deal*,
   default -- with a dedicated trump-deal network and a mull network). Two-stage
   candidate racing prunes clearly dominated cards after 192 worlds; in the last
   4 tricks of a mull deal, an exact double-dummy alpha-beta solver replaces
   rollouts.
5. **Blend & decide**: each card's play-out value is blended with a learned
   **Q-GRU network** (60/40 play-out/Q, tapering linearly to 85/15 late in a
   trump deal and in the exact mull endgame), and the play-out overrules the
   rule tiers' proposal only when the paired evidence across worlds clears a
   z-test.

Sampling, knock weighting and play-out take about **32 ms/move** on *Whole deal*
(**16.6 ms** undoubled) and **~7 ms/move** on *Standard* (**1.4 ms** undoubled)
on a desktop CPU -- well under a tenth of a second. Hints run the exact same
analysis and are cached per board position so toggling hints off and on at the
same turn never re-rolls the percentages.

The calls -- trump or mull, knock, knock back -- come from a separate
**decision layer**. It plays for the *match*, not for the points of one deal:
a margin network predicts how the deal will end for each option, and each
outcome is scored by the exact probability of winning the match from the
resulting score. The same hand mulls at 50–90 behind and plays safe at 90–50
ahead.

The trump/mull choice comes from a version of the decision layer refit to
these bots' own deals; the knocks from the original. On the 5000 deals of
22,000 where the two disagreed, the refit chose trump as well (match
equity −0.04 pp, and +1.4 points per deal) but knocked worse (−2.2 pp).

### How strong

Points per deal, from duplicate deals -- every deal replayed with the teams
swapped, so the comparison is how two players handled *the same cards*:

| The phone bot against | Points per deal (95% CI) |
|---|---|
| ISMCTS-5000, the classic search baseline | **+2.29** (4000 deals) |
| A DMC self-play network playing on its own | **+1.7** (4000 deals) |
| The same network, with real declarations and knocks (as in the app) | **+1.43** [+1.18, +1.67] (3000 deals) |
| SPARTA, a GPU search over that network | +0.14 [−0.22, +0.50] -- level (1200 deals) |

**Against SPARTA, version 1.0.4** (500 deals of each kind; the declarations
and knocks as in the app; "with knocks" counts the doubled scores):

| Bot thinking | Trump deals | with knocks | Mull deals | with knocks |
|---|---|---|---|---|
| Standard (the v1.0.4 default) | +0.31 [−0.25, +0.87] | +0.33 [−0.17, +0.84] | +0.27 [−0.58, +1.12] | +0.42 [−0.48, +1.33] |
| Whole deal | **+0.81** [+0.23, +1.40] | +0.28 [−0.17, +0.74] | **+1.07** [+0.24, +1.90] | **+1.13** [+0.21, +2.06] |

Level on *Standard*; on *Whole deal* the phone bot beats the strongest search
player of the research project, clearly on mull deals and on trump-deal
points (the trump result with the knocked deals' doubling counted is not yet
significant).

What the *Bot thinking* setting buys over *Standard*, each on 3000 deals
against the network: *Whole deal* +0.37 on trump deals, +0.36 on mull deals;
*2 tricks* about +0.75 on mull deals. Version 1.0.4's changes, on the same
kind of test: the no-trump play-out (cash the team's sure winners, cross to
the partner's) +0.49 and +0.51 on two separate sets of mull deals; the
defenders' trump leads from weak holdings fell from about 25 to 2 per 150
trump deals at no measurable cost (+0.09 [−0.14, +0.32]).

**Latest rule-agent improvements against the shipped 36M Q-GRU network** (1000
trump deals and 1000 mull deals, duplicate, with real declarations and knocks;
1-core time measures sampling + knock weighting + play-out on a desktop core):

| Bot thinking | Trump deals | with knocks | Mull deals | with knocks | 1-core time |
|---|---|---|---|---|---|
| v1.1.2 Standard | +1.45 [+1.07, +1.82] | +1.00 [+0.72, +1.28] | +1.54 [+1.02, +2.06] | +1.68 [+1.12, +2.23] | ~26 ms |
| v1.1.2 Whole deal | +1.54 [+1.17, +1.90] | +1.26 [+0.96, +1.57] | +1.14 [+0.66, +1.63] | +1.15 [+0.63, +1.67] | ~490 ms |
| Standard (400 worlds) | +1.30 [+0.92, +1.68] | +0.94 [+0.65, +1.22] | +1.71 [+1.19, +2.24] | +1.77 [+1.22, +2.32] | 7.9 ms |
| 2 tricks (800 worlds) | +1.87 [+1.50, +2.24] | +1.31 [+1.01, +1.61] | **+1.76** [+1.28, +2.24] | **+1.89** [+1.34, +2.44] | 35.6 ms |
| **Whole deal** (800 worlds) | **+2.13** [+1.76, +2.50] | **+1.60** [+1.30, +1.91] | **+1.75** [+1.27, +2.24] | **+1.88** [+1.37, +2.38] | 50.2 ms |

On paired deals, the v1.1.3 *Whole deal* beat v1.1.2 *Whole deal* by **+0.59**
[+0.19, +0.99] on trump deals (+0.34 [+0.01, +0.67] with knocks) and **+0.61**
[+0.10, +1.12] on mull deals (+0.72 [+0.17, +1.27] with knocks) while running
roughly 10× faster, and beat v1.1.2 *Standard* by **+0.68** [+0.24, +1.12] on
trump deals (+0.61 [+0.25, +0.96] with knocks). Defenders' trump leads from weak
holdings stay low (~3.9 per 150 trump deals).

**Follow-up releases (`v1.2.0` → `v1.2.5`, duplicate deals against the 36M Q-GRU network, paired vs previous release):**

| Release | Key change | Trump vs prev | Mull vs prev | 4-core latency (undoubled) | Deals |
|---|---|---|---|---|---|
| **v1.2.0** (`models-v2`) | Dedicated `256×128` trump-deal `fast_policy` net (534 KB) | **+0.30** (+0.28 knocks) | — | unchanged | 1200 |
| **v1.2.1 / v1.2.2** | 4-thread pool, candidate racing (`K0=192, z=2.5`), 1600w, trump Q-taper (`0.40→0.15`), 4-card mull AB; *Whole deal* default | **+0.33** | **+0.45** | 44.3 ms (17.3 ms) | 1400 |
| **v1.2.3** | Exact belief-weighted DP world sampling (1000w) + position-key hint cache | −0.13 ± 0.29 (flat) | **+0.27** (+0.31 knocks) | **32.0 ms** (**16.6 ms**) | 1400 (incl. 800 OOS) |
| **v1.2.4** (`last-play-run`) | Last-to-play same-run points post-pass (`last_play_points`), `cardbot-framework` platform, Linux glibc 2.35+ | +0.01 ± 0.08 (flat) | −0.04 ± 0.13 (flat) | unchanged | 1000 trump + 1000 mull |
| **v1.2.5** (`bridge-levers`) | 4-card exact root AB on trump (`suit_endgame_ab_cards=4`, `q_w=0.15`, `z=0.0`) + 3-trick exact AB handoff inside mull fast-policy play-outs (`mull_playout_ab_cards=3`); zero model changes | **+0.19** (**+0.21** knocks, `p < 0.02`) | **+0.10** (+0.13 knocks) | **−4% trump / −23% mull** | 2000 trump + 2000 mull (incl. 2000 OOS) |

In `v1.2.3`, exact belief-weighted DP sampling cuts doubled-deal knock-weighting
time by 43% (27.0 → 15.5 ms), cuts pick flips on tricks 1–5 by 2–6× by
eliminating effective-sample-size collapse, and position-key caching makes
toggling hints off/on at the same turn completely stable (0% jump).

**Experiments tested and discarded** (did not beat `v1.2.x` out-of-sample or hit diminishing returns):

| Experiment | Result (paired vs baseline) | Verdict |
|---|---|---|
| Wider `fast_policy` (`384×192`, `512×256`) | +0.27 trump (vs +0.34 for `256×128`), −0.50 mull | Saturated on trump, hurt mull |
| Late-deal Q-GRU taper on mull (`0.40→0.15`) | −0.43 mull | Kept trump-only |
| 5-card exact mull AB + 132 KB `FastDecl` | +0.40/+0.29 in-sample → +0.12 trump / +0.03 mull OOS (2200 deals) | Regressed out-of-sample |
| Adaptive extra worlds (`1000w + 1600w` if top-2 < 0.65 pts) | +0.01 trump / −0.08 mull vs Belief-DP 1000w; fired on 46% of moves (2.35× slower) | Not worth latency cost |
| Self-play policy iteration `v2` nets (61k trump + 37k mull `v1.2.3` deals: `FastPolicy` + `Belief` + `Q-GRU` PV+KL) | +0.06 ± 0.45 trump / +0.14 ± 0.50 mull vs `v1.2.3` (600 deals each) | Flat within noise; skipped 300 MB `models-v3` |
| Mid-playout exact AB handoff on trump (`playout_ab_cards=2/3`) | −0.15 to −0.23 trump vs `suit_ab4` (1000 deals) | Double-dummy peeking hurts trump play-outs; kept mull-only |
| `FastPolicy` softmax tiebreak (`policy_blend=0.35`) | +0.16 in-sample → +0.10 OOS trump (−0.13 vs `suit_ab4`) | Dilutes Manille's 36M `Q-GRU` tiebreak |
| Drop-in 5.1 MB `BeliefGRUv2` (`256`-GRU over 31-ply history, 24× suit symmetry) | Strong CE win (Suit `0.9195 → 0.9075`, T7 `−0.039`; Mull `0.9010 → 0.8962`), but −0.03 trump / +0.04 mull in play (2000d) | Over-sharpens world weights at `lik_belief_w=0.75` alongside `FastPolicy` likelihood; kept shipped ONNX |

How to rerun these matches: [research/README.md](research/README.md).

A deal splits 60 card points, so a point or two per deal is a large edge. The
bots have never been formally measured against people.

---

## Build it yourself

Needs the Android SDK with platform 37, NDK 30.0.16138531 and CMake 3.22.1
(Android Studio installs them) and a JDK 17+.

```bash
git clone --recurse-submodules https://github.com/frigoow/manil-bot.git && cd manil-bot
scripts/fetch_models.sh                 # the networks, into android/app/src/main/assets/models
cd android && ./build.sh assembleDebug  # -> app/build/outputs/apk/debug/app-debug.apk
```

`build.sh` uses Android Studio's bundled JDK on common Linux paths; set
`JAVA_HOME` to use another. The C++ can also be built and tested on a desktop,
no phone needed:

```bash
cmake -B build -S cpp -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
ctest --test-dir build
```

**Your own names.** The bots are called Jef, Mieke, Staf and friends. To give
them other names in your own builds, put this in `~/.gradle/gradle.properties`
(it never enters the repository):

```properties
manille.botNames=Ann,Bob,Cas,Dirk
manille.cafeThemeName=Our café
```

---

## Releases

Pushing a tag `vX.Y.Z` runs `.github/workflows/release.yml`: it fetches the
networks, builds and signs the APK, and publishes it as release `vX.Y.Z`,
which `releases/latest/download/Manille.apk` then points at. It then builds
the desktop packages on Windows, macOS and Linux runners
(`.github/workflows/desktop.yml`) and attaches them to the same release. To
release:

1. bump `versionCode` (+1) and `versionName` in `android/app/build.gradle.kts`,
2. commit, then `git tag vX.Y.Z && git push origin main vX.Y.Z`.

The workflow refuses a tag that does not match `versionName`. Signing uses
four repository secrets: `MANILLE_KEYSTORE_B64` (the keystore, base64),
`MANILLE_KEYSTORE_PASSWORD`, `MANILLE_KEY_ALIAS`, `MANILLE_KEY_PASSWORD`.
Android only installs an update signed with the same key as the installed
app, so that key must never change.

The networks are versioned separately as release `models-v2`
(`manille-app-models.zip`). A new set of networks goes into a new models
release, and `MODELS_TAG` in the workflow and `scripts/fetch_models.sh` moves
to it.

---

## Repository layout

```
android/            the app: Kotlin Multiplatform game and UI (manille/), Android shell (app/),
                    desktop shell (desktop/)
cardbot-framework/  shared Kotlin Multiplatform UI (:platform) and JNI build logic (git submodule)
cpp/                the rules engine, world samplers, rule agent and play-out; ISMCTS
                    and the Python module for research/
cpp/mobile/         the plain C interface the app calls through JNI
research/           DMC training, SPARTA, the evaluation harness (research/README.md)
scripts/            fetch_models.sh
third_party/        ismcsolver, header-only ISMCTS (MIT)
```

**The engine is the only rules implementation.** Legality, trick resolution
and scoring live in `cpp/manille_game.cpp`; the UI, the samplers and the bots
all ask it.

The networks were trained by self-play (Deep Monte Carlo: a Q-network trained
on full-episode returns, separate networks for trump and no-trump deals) and
exported to ONNX. The training code, the SPARTA search, the Python reference
of the rule agent (parity-tested card for card against the C++) and the
duplicate-deal harness behind the numbers above are in
[`research/`](research/README.md), with the trained networks as a release
download, so every result can be inspected and reproduced. Code comments that
mention `gui/` refer to the project's desktop GUI, which is not included.

---

## Related CardBot Projects

- **[cardbot-framework](https://github.com/frigoow/cardbot-framework)** — shared C++ / PyTorch training & search framework and `:platform` KMP UI module
- **[belote-bot](https://github.com/frigoow/belote-bot)** — Bulgarian Belot & Belgian Belote bots + cross-platform apps
- **Contract Bridge (`ghcr.io/frigoow/cardbot-brill`, `ghcr.io/frigoow/cardbot-rl`)** — CPU-only Seat Robot API Docker images for [Brill Bridge Challenge](https://brillchallenge.snippen.dk/)

---

## License

Apache 2.0 -- see [LICENSE](LICENSE).

Includes the game interface header of
[ismcsolver](https://github.com/sfranzen/ismcsolver) by Steven Franzen (MIT,
`third_party/ismcsolver`). The app uses
[ONNX Runtime](https://github.com/microsoft/onnxruntime) (MIT) from Maven.
