// Copyright (c) 2026 D-Robotics Corporation
// SPDX-License-Identifier: Apache-2.0
#include "segment.hpp"
#include "backend.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <opencv2/imgproc.hpp>
namespace yolov5 {
namespace {
constexpr int grids[] = {80, 40, 20, 160};
constexpr int channels[] = {351, 351, 351, 32};
constexpr float anchors[][3][2] = {
    {{10, 13}, {16, 30}, {33, 23}},
    {{30, 61}, {62, 45}, {59, 119}},
    {{116, 90}, {156, 198}, {373, 326}}};
float sigmoid(float value) {
  return 1.F / (1.F + std::exp(-std::clamp(value, -80.F, 80.F)));
}
void check_geometry(const YoloV5Segment::Geometry& g) {
  if (g.left < 0 || g.top < 0 || g.width <= 0 || g.height <= 0 ||
      g.source_w <= 0 || g.source_h <= 0 || g.left > 640 - g.width ||
      g.top > 640 - g.height)
    throw std::invalid_argument("Invalid segmentation geometry");
}
float overlap(const Detection& a, const Detection& b) {
  float intersection = std::max(0.F, std::min(a.x2,b.x2)-std::max(a.x1,b.x1)) *
                       std::max(0.F, std::min(a.y2,b.y2)-std::max(a.y1,b.y1));
  return intersection / ((a.x2-a.x1)*(a.y2-a.y1) +
                         (b.x2-b.x1)*(b.y2-b.y1)-intersection+1e-9F);
}
struct Candidate {
  Detection box;
  std::array<float,32> coefficients;
};
}
struct YoloV5Segment::Impl {
  explicit Impl(const Config& config) : cfg(config) {
    if (cfg.target != YOLOV5_TARGET_NAME || !std::isfinite(cfg.score_threshold) ||
        !std::isfinite(cfg.nms_threshold) || cfg.score_threshold < 0 ||
        cfg.score_threshold > 1 || cfg.nms_threshold < 0 || cfg.nms_threshold > 1 ||
        cfg.max_det <= 0)
      throw std::invalid_argument("Invalid segmentation configuration");
    const char* file = cfg.model_path.c_str();
    if (hbDNNInitializeFromFiles(&packed.handle, &file, 1))
      throw std::runtime_error("Cannot initialize segmentation model");
    const char** names = nullptr;
    int count = 0;
    if (hbDNNGetModelNameList(&names, &count, packed.handle) || count != 1 ||
        !names || !names[0] || hbDNNGetModelHandle(&model, packed.handle, names[0]))
      throw std::runtime_error("Expected exactly one named segmentation model");
    std::string error;
    plan = backend::probe_input_protocol(model, &error);
    if (plan.input_h != 640 || plan.input_w != 640 ||
        plan.protocol == backend::InputProtocol::kUnknown)
      throw std::runtime_error("Expected 640x640 NV12: " + error);
    // Match heads by shape because SDK output enumeration can vary by export.
    outputs.bind(model, 4, [&](const std::vector<backend::OutputShape>& shapes) {
      for (int i = 0; i < 4; ++i) {
        order[i] = backend::find_output_by_shape(shapes, grids[i], grids[i], channels[i]);
        if (order[i] < 0) throw std::invalid_argument("Invalid segmentation output shapes");
      }
    });
    if (!input.allocate(model, plan)) throw std::runtime_error("Cannot allocate NV12 input");
    outputs.allocate();
  }
  Config cfg;
  backend::PackedModelOwner packed;
  hbDNNHandle_t model = nullptr;
  backend::InputPlan plan;
  backend::Nv12Input input;
  backend::TaskOutputs outputs;
  std::array<int,4> order{};
};
YoloV5Segment::YoloV5Segment(const Config& config) : impl_(new Impl(config)) {}
YoloV5Segment::~YoloV5Segment() = default;
YoloV5Segment::Prepared YoloV5Segment::preprocess(const Yolov5::Input& input) const {
  int w = input.source_cols, h = input.source_rows;
  if (w <= 0 || h <= 0 || size_t(w) > std::numeric_limits<size_t>::max()/size_t(h)/3 ||
      input.bgr.size() != size_t(w)*h*3)
    throw std::invalid_argument("Invalid BGR input");
  double ratio = 640.0 / std::max(w,h);
  int width = std::max(1, int(std::nearbyint(w*ratio)));
  int height = std::max(1, int(std::nearbyint(h*ratio)));
  Prepared result;
  result.geometry = {(640-width)/2, (640-height)/2, width, height, w, h};
  cv::Mat canvas(640,640,CV_8UC3,cv::Scalar(114,114,114));
  cv::Mat source(h,w,CV_8UC3,const_cast<uint8_t*>(input.bgr.data()));
  cv::resize(source, canvas(cv::Rect(result.geometry.left,result.geometry.top,width,height)),
             cv::Size(width,height));
  cv::Mat i420;
  cv::cvtColor(canvas,i420,cv::COLOR_BGR2YUV_I420);
  constexpr size_t n = 640*640;
  result.y.assign(i420.data,i420.data+n);
  // Interleave planar I420 chroma for both packed and split NV12 uploads.
  result.uv.resize(n/2);
  for (size_t i=0;i<n/4;++i) {
    result.uv[2*i] = i420.data[n+i];
    result.uv[2*i+1] = i420.data[n+n/4+i];
  }
  return result;
}
YoloV5Segment::RawResult YoloV5Segment::infer(const Prepared& prepared) {
  check_geometry(prepared.geometry);
  if (!impl_->input.upload_planes(impl_->plan,prepared.y.data(),prepared.y.size(),
                                  prepared.uv.data(),prepared.uv.size()))
    throw std::runtime_error("Cannot upload prepared NV12 input");
  if (backend::infer_sync(impl_->outputs.tensors(),impl_->input.tensors(),
                      impl_->input.input_count(),impl_->model))
    throw std::runtime_error("Segmentation inference failed");
  auto data = impl_->outputs.read();
  RawResult raw;
  raw.geometry = prepared.geometry;
  for (int i=0;i<4;++i) raw.outputs[i] = std::move(data[impl_->order[i]]);
  return raw;
}
YoloV5Segment::Result YoloV5Segment::postprocess(const RawResult& raw) const {
  check_geometry(raw.geometry);
  const auto& g = raw.geometry;
  for (int i=0;i<4;++i)
    if (raw.outputs[i].size() != size_t(grids[i])*grids[i]*channels[i] ||
        !std::all_of(raw.outputs[i].begin(),raw.outputs[i].end(),
                     [](float v){return std::isfinite(v);}))
      throw std::invalid_argument("Invalid segmentation raw output");
  std::vector<Candidate> candidates;
  for (int l=0;l<3;++l) {
    int grid=grids[l], stride=640/grid;
    for (int a=0;a<3;++a) for (int y=0;y<grid;++y) for (int x=0;x<grid;++x) {
      const float* p = raw.outputs[l].data()+(y*grid+x)*351+a*117;
      float obj=sigmoid(p[4]);
      if (obj<=impl_->cfg.score_threshold) continue;
      int id=std::max_element(p+5,p+85)-(p+5);
      float score=obj*sigmoid(p[5+id]);
      if (score<=impl_->cfg.score_threshold) continue;
      float cx=(sigmoid(p[0])*2-.5F+x)*stride;
      float cy=(sigmoid(p[1])*2-.5F+y)*stride;
      // Match the float32 square and anchor scaling in Python. std::pow
      // with an integer exponent promotes to double and can change NMS.
      const float sw = sigmoid(p[2]) * 2.F;
      const float sh = sigmoid(p[3]) * 2.F;
      const float hw = (sw * sw) * anchors[l][a][0] * .5F;
      const float hh = (sh * sh) * anchors[l][a][1] * .5F;
      Candidate c{{cx-hw,cy-hh,cx+hw,cy+hh,score,id},{}};
      for (int i=0;i<32;++i) c.coefficients[i]=p[85+i]*obj;
      candidates.push_back(c);
    }
  }
  std::stable_sort(candidates.begin(),candidates.end(),[](const Candidate& a,const Candidate& b){
    if (a.box.score != b.box.score) return a.box.score>b.box.score;
    return a.box.class_id<b.box.class_id;
  });
  std::vector<Detection> kept;
  Result result;
  cv::Mat proto(160*160,32,CV_32F,const_cast<float*>(raw.outputs[3].data()));
  for (const auto& candidate:candidates) {
    auto b=candidate.box;
    if (std::any_of(kept.begin(),kept.end(),[&](const Detection& k){
          return k.class_id==b.class_id && overlap(k,b)>=impl_->cfg.nms_threshold;
        })) continue;
    kept.push_back(b);
    b.x1=std::clamp((b.x1-g.left)*g.source_w/g.width,0.F,float(g.source_w));
    b.x2=std::clamp((b.x2-g.left)*g.source_w/g.width,0.F,float(g.source_w));
    b.y1=std::clamp((b.y1-g.top)*g.source_h/g.height,0.F,float(g.source_h));
    b.y2=std::clamp((b.y2-g.top)*g.source_h/g.height,0.F,float(g.source_h));
    int x1=int(b.x1), y1=int(b.y1), x2=int(b.x2), y2=int(b.y2);
    if (x2<=x1 || y2<=y1) continue;
    cv::Mat coefficients(32,1,CV_32F,const_cast<float*>(candidate.coefficients.data()));
    cv::Mat prob=proto*coefficients;
    prob=prob.reshape(1,160);
    for (int i=0;i<160*160;++i) prob.ptr<float>()[i]=sigmoid(prob.ptr<float>()[i]);
    // Map source pixel centers to the prototype grid with 1/32-pixel rounding.
    cv::Mat map_x(y2-y1,x2-x1,CV_32F), map_y(map_x.size(),CV_32F);
    for (int y=0;y<map_x.rows;++y) for (int x=0;x<map_x.cols;++x) {
      map_x.at<float>(y,x)=std::nearbyint((((x+x1+.5F)*g.width/g.source_w+g.left)/4-.5F)*32)/32;
      map_y.at<float>(y,x)=std::nearbyint((((y+y1+.5F)*g.height/g.source_h+g.top)/4-.5F)*32)/32;
    }
    cv::Mat mask;
    cv::remap(prob,mask,map_x,map_y,cv::INTER_LINEAR,cv::BORDER_REPLICATE);
    cv::compare(mask,.5,mask,cv::CMP_GT);
    mask/=255;
    result.push_back({b,std::move(mask)});
    if (result.size()==size_t(impl_->cfg.max_det)) break;
  }
  return result;
}
YoloV5Segment::Result YoloV5Segment::predict(const Yolov5::Input& input) {
  return postprocess(infer(preprocess(input)));
}
}
