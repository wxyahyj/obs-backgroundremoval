#pragma once

// 实时目标速度增益调度（gain scheduling）
// 目标移动越快 → Kp/Kd 放大, 移动越慢/静止 → 缩小, 防抖。
// 纯函数, 便于单元测试。

#include <algorithm>
#include <cmath>

namespace ya {

struct SpeedGainParams {
    bool enabled = false;
    float lo_speed = 60.0f;      // px/s: 低于此档按低速缩放
    float hi_speed = 180.0f;     // px/s: 高于此档按高速缩放
    float lo_kp_scale = 0.7f;    // 低速 Kp 缩放
    float lo_kd_scale = 0.7f;    // 低速 Kd 缩放
    float hi_kp_scale = 1.6f;    // 高速 Kp 缩放
    float hi_kd_scale = 1.4f;    // 高速 Kd 缩放
};

// 根据目标速度返回 Kp/Kd 缩放系数。speed<=0 视为静止。
inline void speed_gain_scales(const SpeedGainParams& p, float target_speed,
                              float& kp_scale, float& kd_scale)
{
    if (!p.enabled || !std::isfinite(target_speed) || target_speed <= 0.0f) {
        kp_scale = 1.0f;
        kd_scale = 1.0f;
        return;
    }
    const float lo = std::max(1e-3f, p.lo_speed);
    const float hi = std::max(lo + 1e-3f, p.hi_speed);
    float t = (target_speed - lo) / (hi - lo);
    t = std::clamp(t, 0.0f, 1.0f);
    kp_scale = p.lo_kp_scale + (p.hi_kp_scale - p.lo_kp_scale) * t;
    kd_scale = p.lo_kd_scale + (p.hi_kd_scale - p.lo_kd_scale) * t;
    kp_scale = std::max(0.05f, kp_scale);
    kd_scale = std::max(0.05f, kd_scale);
}

} // namespace ya