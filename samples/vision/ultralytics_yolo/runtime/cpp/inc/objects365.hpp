// Copyright (c) 2026 D-Robotics Corporation
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <algorithm>
#include <cmath>
#include <queue>
#include <vector>

namespace yolo {
struct Objects365Candidate {
  float logit;
  int scale;
  int index;
  bool operator<(const Objects365Candidate& b) const {
    if (logit != b.logit) return logit > b.logit;
    return scale != b.scale ? scale < b.scale : index < b.index;
  }
};

// Keep the highest 300 cell/class pairs across all scales without NMS.
class Objects365TopK {
 public:
  void add(const std::vector<float>& scores, int scale, float cutoff) {
    for (int i = 0; i < static_cast<int>(scores.size()); ++i) {
      if (!(scores[i] > cutoff)) continue;
      Objects365Candidate entry{scores[i], scale, i};
      if (heap_.size() == 300) {
        if (!(entry < heap_.top())) continue;
        heap_.pop();
      }
      heap_.push(entry);
    }
  }

  std::vector<Objects365Candidate> take() {
    std::vector<Objects365Candidate> result;
    while (!heap_.empty()) {
      result.push_back(heap_.top());
      heap_.pop();
    }
    std::reverse(result.begin(), result.end());
    return result;
  }

 private:
  std::priority_queue<Objects365Candidate> heap_;
};
}  // namespace yolo
