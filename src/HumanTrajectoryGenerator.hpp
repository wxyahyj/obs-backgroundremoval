#ifndef YOLOAIM_HUMAN_TRAJECTORY_HPP
#define YOLOAIM_HUMAN_TRAJECTORY_HPP

// ============================================================================
// 开环人形轨迹生成器 (2026-08-12)
//
// 用法: 给定 起点→终点 像素坐标, 用 TrajectoryModel 一次性生成整条轨迹
// (开环: 生成后不依赖实时反馈), 每帧消费一个点移动鼠标。
// 移动过程: 加速起步 → 峰值速度 → 减速接近 → (可能的)小幅过冲回正,
// 叠加横向 Perlin 噪声 = 真人手感。
// ============================================================================

#include <vector>
#include <utility>
#include <cmath>
#include <random>
#include <cstdint>
#include "TrajectoryTrainer.hpp"

namespace ya {

class HumanTrajectoryGenerator {
public:
    void set_model(const TrajectoryModel& m) { model_ = m; }
    const TrajectoryModel& model() const { return model_; }

    // 生成一条轨迹: 返回逐帧位移增量(dx,dy); 调用后 consume() 逐帧取
    void generate(float start_x, float start_y, float end_x, float end_y) {
        const int N = model_.valid() ? std::max(10, model_.points) : 25;
        const float dist = std::hypot(end_x - start_x, end_y - start_y);
        if (dist < 1.f) { steps_.clear(); return; }

        // 归一化方向
        const float ux = (end_x - start_x) / dist;
        const float uy = (end_y - start_y) / dist;
        // 垂直方向
        const float px = -uy, py = ux;

        // 时长: 统计模型 (Fitts 类) 或默认
        float duration_ms = model_.valid()
            ? model_.dur_a * dist + model_.dur_b
            : 0.35f * dist + 120.f;

        // 速度包络采样: 从模型 profile 或默认单峰 (加速-减速)
        std::vector<float> prof = model_.valid() && model_.velocity_profile.size() >= 4
            ? model_.velocity_profile
            : default_profile();

        // 过冲 (统计分布采样)
        std::normal_distribution<float> overshoot_dist(
            model_.valid() ? model_.overshoot_mean : 0.02f,
            model_.valid() ? model_.overshoot_std : 0.02f);
        const float overshoot = std::max(0.f, overshoot_dist(rng_));

        // 生成 N+1 个位置点(含终点), 投影距离按速度包络积分
        steps_.clear();
        std::vector<double> proj_pos(N + 1, 0.0);
        double acc = 0.0;
        for (int i = 1; i <= N; ++i) {
            const float tn = static_cast<float>(i) / N;
            const float tn_prev = static_cast<float>(i - 1) / N;
            float v = profile_at(tn);
            float v_prev = profile_at(tn_prev);
            acc += (v + v_prev) * 0.5f / N;
            proj_pos[i] = acc;
        }
        // 归一化到 0~1 (最后一点 = 1 + 过冲)
        const double p_max = proj_pos[N];
        for (int i = 1; i <= N; ++i) {
            double proj = proj_pos[i] / p_max;  // 0~1
            // 过冲: 接近终点时冲过 overshoot 比例再回来(三角)
            if (i == N) proj = 1.0;  // 最后精确终点
            // 横向噪声 (正弦 + 随机)
            double lateral = std::sin(proj * 6.28318 * (model_.valid() ? 1.0 : 0.8) + seed_phase_) * model_.lateral_noise * 0.3;
            lateral += (dist_random_(rng_) - 0.5) * model_.lateral_noise * 0.5;
            double fx = start_x + ux * (proj * dist) + px * lateral;
            double fy = start_y + uy * (proj * dist) + py * lateral;
            if (i == N) { fx = end_x; fy = end_y; }
            steps_.push_back({fx, fy});
        }
        // 转位移增量
        // 注意显式 static_cast<float>: steps_ 是 pair<double,double>, delta_ 是
        // pair<float,float>, 不加转换在 /W4 下触发 C4244(被视为错误)。
        delta_.clear();
        for (size_t i = 1; i < steps_.size(); ++i) {
            delta_.push_back({static_cast<float>(steps_[i].first - steps_[i - 1].first),
                              static_cast<float>(steps_[i].second - steps_[i - 1].second)});
        }
        idx_ = 0;
    }

    // 取下一帧位移增量; 用尽返回 false
    bool consume(float& dx, float& dy) {
        if (idx_ >= delta_.size()) return false;
        dx = delta_[idx_].first;
        dy = delta_[idx_].second;
        ++idx_;
        return true;
    }

    // 一次消费 n 个点(累加位移): 加速轨迹, 每帧走多步
    bool consumeN(int n, float& dx, float& dy) {
        dx = 0.f; dy = 0.f;
        if (idx_ >= delta_.size()) return false;
        for (int i = 0; i < n && idx_ < delta_.size(); ++i) {
            dx += delta_[idx_].first;
            dy += delta_[idx_].second;
            ++idx_;
        }
        return true;
    }

    bool active() const { return idx_ < delta_.size(); }
    void reset() { delta_.clear(); steps_.clear(); idx_ = 0; }

private:
    std::vector<float> default_profile() const {
        // 单峰加速-减速 (开环最小方差模型近似)
        return {0.05f, 0.25f, 0.6f, 0.9f, 1.0f, 0.9f, 0.65f, 0.35f, 0.12f, 0.0f};
    }

    float profile_at(float t) const {
        const auto& p = model_.valid() && model_.velocity_profile.size() >= 4
            ? model_.velocity_profile : default_profile();
        const int n = static_cast<int>(p.size());
        float x = std::clamp(t, 0.f, 1.f) * (n - 1);
        int i0 = static_cast<int>(x);
        int i1 = std::min(i0 + 1, n - 1);
        float frac = x - i0;
        return p[i0] * (1.f - frac) + p[i1] * frac;
    }

    TrajectoryModel model_;
    std::vector<std::pair<double, double>> steps_;   // 绝对位置
    std::vector<std::pair<float, float>> delta_;     // 位移增量
    size_t idx_ = 0;
    float seed_phase_ = 0.f;
    std::mt19937 rng_{std::random_device{}()};
    std::uniform_real_distribution<float> dist_random_{0.f, 1.f};
};

} // namespace ya

#endif