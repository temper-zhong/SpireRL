// CPU-only packing for the frozen structured-v2 rollout policy. Linear layers,
// reductions, attention and numeric scaling stay in the original FP32 backend.
#include <algorithm>
#include <array>
#include <cstring>
#include <stdexcept>
#include <pybind11/numpy.h>
#include "env/Env.h"

namespace py = pybind11;
using namespace sts::env;
using Floats = py::array_t<float, py::array::c_style>;
using Mask = py::array_t<bool, py::array::c_style>;
// Every fixed-width write below depends on these dimensions. Fail at build
// time even if a future layout preserves the total number of floats.
static_assert(OBS_VERSION == 3 && OBS_SIZE == 1761 && OBS_GLOBAL == 0 && N_GLOBAL == 32 &&
              N_CHOICES == 64 && CHOICE_W == 6 && HAND_W == 6 && MONSTER_W == 52 &&
              RELIC_W == 2 && CARD_W == 2 && MAP_W == 2 && N_CLASS == 64 &&
              CLASS_ORBS == 3 && CLASS_RETAIN == 33 && OBS_MONSTERS - OBS_PLAYER == 95);

namespace {
// Retain an owning view of every tensor. Check IDs before addressing an
// embedding, including the upgraded half of the card table.
struct Table {
    Floats storage;
    const float *base;
    int width, count;

    Table(const py::dict &tables, const char *name, int w)
        : storage(tables[name].cast<Floats>()), base(storage.data()), width(w) {
        if (storage.ndim() != 2 || storage.shape(1) != w || storage.shape(0) > 100000)
            throw std::invalid_argument(std::string("bad embedding layout: ") + name);
        count = static_cast<int>(storage.shape(0));
    }
    void put(float *dest, float id) const {
        if (!(id >= 0 && id < count) || static_cast<int>(id) != id)
            throw std::out_of_range("invalid observation embedding ID");
        std::memcpy(dest, base + static_cast<int>(id) * width, width * sizeof(float));
    }
};

struct Encoder {
    Table cards, relics, potions, rooms, monsters, intents, orbs, kinds, reward, drawback;
    Table character, stance, input;
    std::array<Table, 6> global;

    explicit Encoder(const py::dict &t)
        : cards(t, "cards", 16), relics(t, "relics", 12), potions(t, "potions", 8),
          rooms(t, "rooms", 4), monsters(t, "monsters", 12), intents(t, "intents", 6),
          orbs(t, "orbs", 4), kinds(t, "kinds", 6), reward(t, "neow_reward", 4),
          drawback(t, "neow_drawback", 4), character(t, "character", 4),
          stance(t, "stance", 4), input(t, "input_state", 4),
          global{{{t,"6",4}, {t,"9",8}, {t,"15",8}, {t,"26",4}, {t,"30",4}, {t,"31",4}}} {}

    void card(float *dest, float id, float upgraded) const {
        if (!(id >= 0 && id < cards.count / 2) || !(upgraded == 0 || upgraded == 1))
            throw std::out_of_range("invalid observation card");
        cards.put(dest, id + upgraded * (cards.count / 2));
    }

    // Preserve the exact order used by ObservationFeatures.forward.
    void state(float *out, float *ctx, const float *x, const float *s) const {
        constexpr int ids[] = {6, 9, 15, 26, 30, 31};
        for (int i = 0; i < N_GLOBAL; ++i) {
            if (i == 6 || i == 8 || i == 9 || i == 15 || (i >= 17 && i < 22)
                || i == 26 || i == 30 || i == 31) continue;
            *out++ = s[i];
        }
        rooms.put(out, x[8]); out += 4;
        for (int i = 0; i < 6; ++i) {
            global[i].put(out, x[ids[i]]);
            out += global[i].width;
        }
        for (int i = 17; i < 22; ++i, out += 8) potions.put(out, x[i]);
        std::copy_n(s, 5, ctx);
        std::copy_n(s + OBS_PLAYER + 2, 3, ctx + 5);
        out = std::copy_n(s + OBS_PLAYER, 7, out);
        input.put(out, x[OBS_PLAYER + 7]); out += 4;
        out = std::copy(s + OBS_PLAYER + 8, s + OBS_MONSTERS, out);
        const auto *cls = x + OBS_CLASS;
        const auto *scaled = s + OBS_CLASS;
        character.put(out, cls[0]); out += 4;
        stance.put(out, cls[1]); out += 4;
        *out++ = scaled[2];
        for (int i = CLASS_ORBS; i < CLASS_RETAIN; i += 3, out += 4) orbs.put(out, cls[i]);
        for (int i = CLASS_ORBS; i < CLASS_RETAIN; i += 3) {
            *out++ = scaled[i+1];
            *out++ = scaled[i+2];
        }
        constexpr int night = CLASS_RETAIN + 11;
        out = std::copy(scaled + CLASS_RETAIN, scaled + night, out);
        for (int i = night; i < night + 12; i += 3, out += 16) card(out, cls[i], cls[i+1]);
        for (int i = night; i < night + 12; i += 3) *out++ = scaled[i+2];
        std::copy(scaled + night + 12, scaled + N_CLASS, out);
    }

    void choice(float *dst, const float *row, const float *s) const {
        kinds.put(dst + 40, row[0]);
        const auto kind = static_cast<ChoiceKind>(static_cast<int>(row[0]));
        const bool isCard = kind == ChoiceKind::CARD;
        const bool hasCard = isCard || kind == ChoiceKind::MATCH_CARD;
        const bool relic = kind == ChoiceKind::RELIC;
        const bool potion = kind == ChoiceKind::POTION;
        const bool map = kind == ChoiceKind::MAP_NODE;
        const bool neow = kind == ChoiceKind::NEOW_OPTION;
        card(dst, hasCard ? row[1] : 0, isCard ? row[2] : 0);
        relics.put(dst + 16, relic ? row[1] : 0);
        potions.put(dst + 28, potion ? row[1] : 0);
        rooms.put(dst + 36, map ? row[2] : 0);
        reward.put(dst + 46, neow ? row[1] : 0);
        drawback.put(dst + 50, neow ? row[2] : 0);
        dst[54] = (hasCard || relic || potion || neow) ? 0 : s[1];
        dst[55] = (isCard || map || neow) ? 0 : s[2];
        std::copy_n(s + 3, 3, dst + 56);
    }

    py::tuple pack(const Floats &obs, const Floats &scaled) const {
        if (obs.ndim() != 2 || obs.shape(1) != OBS_SIZE || obs.shape(0) > 4096 ||
            scaled.ndim() != 2 || scaled.shape(0) != obs.shape(0) || scaled.shape(1) != OBS_SIZE)
            throw std::invalid_argument("unexpected rollout observation shape");
        const int n = static_cast<int>(obs.shape(0));
        constexpr int prefix = 96 + (OBS_MONSTERS - OBS_PLAYER + 3) + 156;
        constexpr int nodes = N_MAP / MAP_W;
        Floats base({n, prefix}), context({n, 8}), map({n, nodes * 7});
        Floats hand({n, 10, 20}), choices({n, N_CHOICES, 59}), foes({n, 5, 68});
        Mask hasHand({n, 10}), hasChoice({n, N_CHOICES}), hasFoe({n, 5});
        Floats equip({n, MAX_RELICS, 13}), counts({n, 5});
        constexpr int offsets[] = {OBS_DECK, OBS_DRAW, OBS_DISCARD, OBS_EXHAUST};
        std::array<Floats, 4> piles;
        for (int k = 0; k < 4; ++k) piles[k] = Floats({n, k ? MAX_PILE : MAX_DECK, 16});
        bool anyChoice = false;
        for (int i = 0; i < n; ++i) {
            const float *x = obs.data(i, 0), *s = scaled.data(i, 0);
            state(base.mutable_data(i, 0), context.mutable_data(i, 0), x, s);
            auto *num = counts.mutable_data(i, 0);
            int present = 0;
            for (int j = 0; j < MAX_RELICS; ++j) {
                const int p = OBS_RELICS + j * RELIC_W;
                auto *dst = equip.mutable_data(i, j, 0);
                if (x[p] == 0) { std::fill_n(dst, 13, 0.f); continue; }
                ++present;
                relics.put(dst, x[p]);
                dst[12] = s[p+1];
            }
            num[0] = std::max(1, present);
            for (int j = 0; j < nodes; ++j) {
                const int p = OBS_MAP + j * MAP_W;
                auto *dst = map.mutable_data(i, j * 7);
                rooms.put(dst, x[p]);
                // The last map row can also carry high and signed edge bits.
                // Like the torch encoder, use only bits 0..2 of the integer.
                if (!(x[p+1] >= -0x1p31f && x[p+1] <= 0x1p31f))
                    throw std::out_of_range("invalid map edges");
                const auto bits = static_cast<std::uint32_t>(static_cast<std::int64_t>(x[p+1]));
                for (int k = 0; k < 3; ++k) dst[k+4] = (bits >> k) & 1;
            }
            for (int j = 0; j < 10; ++j) {
                const int p = OBS_HAND + j * HAND_W;
                auto *dst = hand.mutable_data(i, j, 0);
                hasHand.mutable_at(i, j) = x[p] != 0;
                card(dst, x[p], x[p+1]);
                std::copy_n(s + p + 2, 4, dst + 16);
            }
            for (int j = 0; j < N_CHOICES; ++j) {
                const int p = OBS_CHOICES + j * CHOICE_W;
                hasChoice.mutable_at(i, j) = x[p] != 0;
                if (x[p] == 0) {
                    std::fill_n(choices.mutable_data(i, j, 0), 59, 0.f);
                    continue;
                }
                anyChoice = true;
                choice(choices.mutable_data(i, j, 0), x + p, s + p);
            }
            for (int j = 0; j < 5; ++j) {
                const int p = OBS_MONSTERS + j * MONSTER_W;
                auto *dst = foes.mutable_data(i, j, 0);
                hasFoe.mutable_at(i, j) = x[p] != 0;
                monsters.put(dst, x[p]);
                intents.put(dst + 12, x[p+7]);
                std::copy_n(s + p + 1, 6, dst + 18);
                std::copy_n(s + p + 8, MONSTER_W - 8, dst + 24);
            }
            for (int k = 0; k < 4; ++k) {
                present = 0;
                auto *dst = piles[k].mutable_data(i, 0, 0);
                for (int j = 0; j < piles[k].shape(1); ++j, dst += 16) {
                    const int p = offsets[k] + 2*j;
                    if (x[p] == 0) { std::fill_n(dst, 16, 0.f); continue; }
                    ++present;
                    card(dst, x[p], x[p+1]);
                }
                num[k+1] = std::max(1, present);
            }
        }
        return py::make_tuple(anyChoice, base, context, map, hand, choices, foes,
                              hasHand, hasChoice, hasFoe, equip, piles[0], piles[1], piles[2], piles[3], counts);
    }
};
} // namespace

PYBIND11_MODULE(sts_features, m) {
    py::class_<Encoder>(m, "Encoder")
        .def(py::init<const py::dict &>())
        .def("pack", &Encoder::pack, py::arg("obs").noconvert(), py::arg("scaled").noconvert());
}
