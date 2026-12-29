// SPDX-License-Identifier: Apache-2.0
#include "matching.hpp"

#include <cassert>
#include <cmath>
#include <stdexcept>

#include "sdk/state.hpp"

int main() {
    using namespace osnet;
    const Crop crop{1, 1, {255, 128, 0}};
    {
        OSNet model({"model"});
        const auto prepared = model.preprocess(crop);
        const auto raw = model.infer(prepared);
        assert(raw.front() == 0 && raw.back() == 511);
        const auto feature = model.postprocess(raw);
        assert(model.predict(crop) == feature);
        assert(raw.back() == 511);
        if (prepared.normalized.empty()) {
            assert(fake::first_input == 127);
        } else {
            assert(std::abs(fake::first_input - (1 - .485) / .229) < 1e-6);
        }
        model.predict(Crop{1, 1, {0, 0, 0}});
        assert(prepared.planes[0] == 127);
        try {
            model.preprocess(Crop{2, 1, {0, 0, 0}});
            assert(false);
        } catch (const std::runtime_error &) {
        }
    }
    for (const auto *failure :
         {"bad_shape", "bad_capacity", "allocation", "submission", "wait", "release"}) {
        try {
            OSNet model({failure});
            model.predict(crop);
            assert(false);
        } catch (const std::runtime_error &) {
        }
        assert(fake::tasks == 0 && fake::allocations == 0 && fake::models == 0);
    }
}
