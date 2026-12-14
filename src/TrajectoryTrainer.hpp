#ifndef YOLOAIM_TRAJECTORY_TRAINER_HPP
#define YOLOAIM_TRAJECTORY_TRAINER_HPP

// ============================================================================
// 人形轨迹采集 + 统计模型训练 (2026-08-12)
//
// 玩法(用户指定): WebUI 训练页显示 起点球+终点球, 用户用真实鼠标移动多次,
// 每轮记录一条轨迹; 采集够后训练出"个人移动风格"统计模型; 开环生成时
// 按该模型采样轨迹, 让自瞄移动过程像人。
//
// 统计量(文献依据):
//   - 速度包络: 加速-减速单峰曲线 (Harris&Wolpert 开环最小方差模型)
//   - 移动时长: 随距离增长 (Fitts 定律)
//   - 过冲/噪声/曲率: 每轮随机但分布稳定 (individual style)
// ============================================================================

#include <vector>
#include <string>
#include <cmath>
#include <chrono>
#include <fstream>
#include <random>
#include <algorithm>
#include <cstdio>

namespace ya {

// 一条采集轨迹
struct TrajectorySample {
    // 归一化轨迹: t in [0,1], x/y in [0,1] (起点 0,0 → 终点 1,1 方向)
    std::vector<float> t;
    std::vector<float> x;
    std::vector<float> y;
    float duration_ms = 0.f;   // 实际移动时长
    float distance_px = 0.f;   // 起点到终点像素距离
    float overshoot = 0.f;     // 过冲比例(0=无, >0=冲过终点再回)
};

// 统计模型(训练结果): 速度包络 + 时长缩放 + 噪声分布
struct TrajectoryModel {
    // 速度包络: 归一化速度曲线(时间 0~1 → 速度 0~1), 平均所有样本
    std::vector<float> velocity_profile;   // 如 40 点
    // 时长模型: duration_ms = a * distance_px + b (线性拟合)
    float dur_a = 0.35f;   // ms per px
    float dur_b = 120.f;   // 基础时长
    // 过冲分布
    float overshoot_mean = 0.02f;
    float overshoot_std = 0.02f;
    // 横向噪声
    float lateral_noise = 6.f;   // 像素级
    // 轨迹点数量(生成时)
    int points = 25;
    int samples_used = 0;

    bool valid() const { return samples_used >= 3 && !velocity_profile.empty(); }
};

// 采集器: 一轮移动的记录缓冲
class TrajectoryRecorder {
public:
    void begin(float start_x, float start_y, float end_x, float end_y) {
        start_ = {start_x, start_y};
        end_ = {end_x, end_y};
        pts_.clear();
        t0_ = std::chrono::steady_clock::now();
        recording_ = true;
    }

    // 每帧调用, 记录鼠标当前位置(屏幕坐标)
    void record(float mx, float my) {
        if (!recording_) return;
        auto now = std::chrono::steady_clock::now();
        float dt_ms = std::chrono::duration<float, std::milli>(now - t0_).count();
        pts_.push_back({mx, my, dt_ms});
    }

    // 结束一轮, 返回样本(失败返回 false)
    bool end(TrajectorySample& out) {
        if (!recording_ || pts_.size() < 5) { recording_ = false; return false; }
        recording_ = false;
        const float sx = start_.first, sy = start_.second;
        const float ex = end_.first, ey = end_.second;
        const float dist = std::hypot(ex - sx, ey - sy);
        if (dist < 10.f) return false;  // 太短无意义

        // 归一化: 起点→终点方向映射到 (0,0)→(1,1)
        const float total_t = pts_.back().t;
        if (total_t <= 0) return false;
        out.t.clear(); out.x.clear(); out.y.clear();
        float max_dev = 0.f;  // 最大垂直偏离(过冲参考)
        for (const auto& p : pts_) {
            float tn = static_cast<float>(p.t / total_t);
            // 沿终点方向的投影比例
            float proj = ((p.x - sx) * (ex - sx) + (p.y - sy) * (ey - sy)) / (dist * dist);
            float cross = ((p.x - sx) * (ey - sy) - (p.y - sy) * (ex - sx)) / dist;
            out.t.push_back(tn);
            out.x.push_back(proj);
            out.y.push_back(cross / dist);  // 垂直偏差归一化
            if (proj > 1.05f) max_dev = std::max(max_dev, proj - 1.0f);
        }
        out.duration_ms = total_t;
        out.distance_px = dist;
        out.overshoot = max_dev;
        return true;
    }

    size_t size() const { return pts_.size(); }
    bool recording() const { return recording_; }

private:
    std::pair<float, float> start_, end_;
    struct Pt { float x, y, t; };
    std::vector<Pt> pts_;
    std::chrono::steady_clock::time_point t0_;
    bool recording_ = false;
};

// 训练器: 从样本集合训练统计模型
class TrajectoryTrainer {
public:
    // 添加样本
    void add(const TrajectorySample& s) { samples_.push_back(s); }
    size_t count() const { return samples_.size(); }
    void clear() { samples_.clear(); }

    // 训练质量指标 (0~1)
    struct Quality {
        float consistency = 0.f;  // 当前一致性: 样本间速度包络一致度(1=完全一致)
        float coverage = 0.f;     // 覆盖深度: 距离/方向多样性(1=覆盖充分)
        float maturity = 0.f;     // 训练成熟度: 样本数/推荐量(10条)
        float overall = 0.f;      // 训练质量: 综合分
    };

    Quality quality(int recommend = 300) const {
        Quality q;
        const size_t n = samples_.size();
        if (n == 0) return q;
        q.maturity = std::min(1.f, static_cast<float>(n) / recommend);

        // 一致性: 每条样本的速度包络 vs 全体平均的相关系数
        // 简化: 对每条样本重采样速度曲线, 与平均曲线算 MAE → 转一致度
        const int N = 20;
        std::vector<std::vector<float>> curves;
        std::vector<float> mean(N, 0.f);
        for (const auto& s : samples_) {
            std::vector<float> v(N, 0.f);
            for (int i = 1; i < N; ++i) {
                float tn = static_cast<float>(i) / (N - 1);
                size_t lo = 0;
                for (size_t k = 1; k < s.t.size(); ++k) { if (s.t[k] <= tn) lo = k; else break; }
                size_t hi = std::min(lo + 1, s.t.size() - 1);
                float dt = s.t[hi] - s.t[lo];
                float dx = s.x[hi] - s.x[lo];
                v[i] = dt > 1e-6f ? std::abs(dx) / dt : 0.f;
            }
            curves.push_back(v);
            for (int i = 0; i < N; ++i) mean[i] += v[i];
        }
        for (auto& m : mean) m /= static_cast<float>(n);
        // 归一化平均(峰值 1) + 每条曲线归一化, 算平均 MAE
        float mpeak = *std::max_element(mean.begin(), mean.end());
        if (mpeak > 1e-6f) for (auto& m : mean) m /= mpeak;
        float mae = 0.f;
        for (const auto& c : curves) {
            float cpeak = *std::max_element(c.begin(), c.end());
            for (int i = 0; i < N; ++i) {
                float cn = cpeak > 1e-6f ? c[i] / cpeak : 0.f;
                mae += std::abs(cn - mean[i]);
            }
        }
        mae /= static_cast<float>(n * N);
        q.consistency = std::max(0.f, 1.f - mae * 2.f);  // MAE 0→1, 0.5→0

        // 覆盖: 距离多样性 + 方向多样性
        float dist_min = 1e9f, dist_max = 0.f;
        std::vector<float> angles;
        for (const auto& s : samples_) {
            dist_min = std::min(dist_min, s.distance_px);
            dist_max = std::max(dist_max, s.distance_px);
        }
        float dist_range = dist_max > dist_min ? (dist_max - dist_min) / std::max(1.f, dist_max) : 0.f;
        // 方向覆盖: 样本间方向角差异(简化: 首尾点方向)
        for (const auto& s : samples_) {
            if (s.x.size() >= 2) {
                float dx = s.x.back() - s.x.front();
                float dy = s.y.back() - s.y.front();
                angles.push_back(std::atan2(dy, dx));
            }
        }
        // 方向范围(角度跨度)
        float ang_min = 1e9f, ang_max = -1e9f;
        for (float a : angles) { ang_min = std::min(ang_min, a); ang_max = std::max(ang_max, a); }
        float ang_span = ang_max - ang_min;
        float dir_cov = std::min(1.f, ang_span / 3.14159f);  // 半圆=1
        q.coverage = std::clamp(0.3f * dir_cov + 0.7f * dist_range, 0.f, 1.f);

        // 综合: 一致性 40% + 覆盖 30% + 成熟度 30%
        q.overall = 0.4f * q.consistency + 0.3f * q.coverage + 0.3f * q.maturity;
        return q;
    }

    // 训练(采集够后调用): 生成速度包络 + 时长拟合 + 过冲分布
    TrajectoryModel train(int profile_points = 40) const {
        TrajectoryModel m;
        m.samples_used = static_cast<int>(samples_.size());
        if (samples_.size() < 3) return m;

        // 1. 速度包络: 对每条样本计算速度, 重采样到统一时间网格, 平均
        const int N = profile_points;
        std::vector<double> vel_acc(N, 0.0);
        // 每条样本: 从 x(t) 差分得速度
        for (const auto& s : samples_) {
            std::vector<float> v(s.t.size(), 0.f);
            for (size_t i = 1; i < s.t.size(); ++i) {
                float dt = s.t[i] - s.t[i - 1];
                if (dt > 1e-6f) {
                    float dx = s.x[i] - s.x[i - 1];
                    v[i] = std::abs(dx) / dt;
                }
            }
            // 重采样到 N 点
            for (int i = 0; i < N; ++i) {
                float tn = static_cast<float>(i) / (N - 1);
                // 线性遍历找最近 t(防 t 非单调)
                size_t lo = 0;
                for (size_t k = 1; k < s.t.size(); ++k) {
                    if (s.t[k] <= tn) lo = k; else break;
                }
                size_t hi = std::min(lo + 1, s.t.size() - 1);
                float vv = v[lo] + (v[hi] - v[lo]) * (s.t.size() > 1 ? (tn - s.t[lo]) / std::max(1e-6f, s.t[hi] - s.t[lo]) : 0.f);
                vel_acc[i] += vv;
            }
        }
        // 平均 + 归一化(峰值 1)
        float vmax = 0.f;
        for (int i = 0; i < N; ++i) {
            vel_acc[i] /= samples_.size();
            vmax = std::max(vmax, static_cast<float>(vel_acc[i]));
        }
        if (vmax > 1e-6f)
            for (int i = 0; i < N; ++i) m.velocity_profile.push_back(static_cast<float>(vel_acc[i] / vmax));
        else
            m.velocity_profile.assign(N, 0.5f);

        // 2. 时长线性拟合 duration = a*dist + b (最小二乘)
        double sx_ = 0, sy_ = 0, sxx = 0, sxy = 0;
        for (const auto& s : samples_) {
            sx_ += s.distance_px;
            sy_ += s.duration_ms;
            sxx += s.distance_px * s.distance_px;
            sxy += s.distance_px * s.duration_ms;
        }
        const double n = static_cast<double>(samples_.size());
        const double denom = n * sxx - sx_ * sx_;
        if (std::abs(denom) > 1e-9) {
            m.dur_a = static_cast<float>((n * sxy - sx_ * sy_) / denom);
            m.dur_b = static_cast<float>((sy_ - m.dur_a * sx_) / n);
        }
        if (m.dur_a <= 0) m.dur_a = 0.35f;
        if (m.dur_b < 50.f) m.dur_b = 50.f;

        // 3. 过冲分布
        float sum = 0, sq = 0;
        for (const auto& s : samples_) {
            sum += s.overshoot;
            sq += s.overshoot * s.overshoot;
        }
        m.overshoot_mean = static_cast<float>(sum / n);
        double var = std::max(0.0, sq / n - m.overshoot_mean * m.overshoot_mean);
        m.overshoot_std = static_cast<float>(std::sqrt(var) + 0.01);

        return m;
    }

private:
    std::vector<TrajectorySample> samples_;
};

// 模型文件读写 (JSON 简单格式)
inline bool save_model(const TrajectoryModel& m, const std::string& path) {
    std::ofstream f(path);
    if (!f) return false;
    f << "{\n  \"samples_used\": " << m.samples_used << ",\n";
    f << "  \"dur_a\": " << m.dur_a << ",\n  \"dur_b\": " << m.dur_b << ",\n";
    f << "  \"overshoot_mean\": " << m.overshoot_mean << ",\n";
    f << "  \"overshoot_std\": " << m.overshoot_std << ",\n";
    f << "  \"lateral_noise\": " << m.lateral_noise << ",\n";
    f << "  \"points\": " << m.points << ",\n";
    f << "  \"velocity_profile\": [";
    for (size_t i = 0; i < m.velocity_profile.size(); ++i) {
        if (i) f << ",";
        f << m.velocity_profile[i];
    }
    f << "]\n}\n";
    return true;
}

inline bool load_model(const std::string& path, TrajectoryModel& m) {
    std::ifstream f(path);
    if (!f) return false;
    std::string s((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    m = TrajectoryModel();  // 重置
    auto find_num = [&](const std::string& key, float& out) {
        auto pos = s.find(key);
        if (pos == std::string::npos) return false;
        pos = s.find(':', pos);
        if (pos == std::string::npos) return false;
        out = static_cast<float>(std::atof(s.c_str() + pos + 1));
        return true;
    };
    // 注意: samples_used 是 int, 不能按 float 写(原实现用 reinterpret_cast<float*>
    // 会把 4 字节 int 当 float 存, 读回是垃圾值 → valid() 恒假, 模型永远不生效)
    float samplesUsed = 0.0f;
    find_num("\"samples_used\"", samplesUsed);
    m.samples_used = static_cast<int>(samplesUsed);
    find_num("\"dur_a\"", m.dur_a);
    find_num("\"dur_b\"", m.dur_b);
    find_num("\"overshoot_mean\"", m.overshoot_mean);
    find_num("\"overshoot_std\"", m.overshoot_std);
    find_num("\"lateral_noise\"", m.lateral_noise);
    float pts = 0;
    find_num("\"points\"", pts);
    m.points = static_cast<int>(pts);
    // velocity_profile
    auto pos = s.find("\"velocity_profile\": [");
    if (pos != std::string::npos) {
        pos = s.find('[', pos) + 1;
        auto end = s.find(']', pos);
        std::string nums = s.substr(pos, end - pos);
        size_t i = 0;
        while (i < nums.size()) {
            while (i < nums.size() && (nums[i] == ' ' || nums[i] == ',')) ++i;
            size_t j = i;
            while (j < nums.size() && nums[j] != ',' && nums[j] != ' ') ++j;
            if (j > i) {
                m.velocity_profile.push_back(static_cast<float>(std::atof(nums.substr(i, j - i).c_str())));
                i = j;
            }
        }
    }
    return !m.velocity_profile.empty();
}

} // namespace ya

#endif