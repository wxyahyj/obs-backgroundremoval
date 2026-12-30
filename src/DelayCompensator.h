#pragma once

#include <chrono>
#include <cstdint>
#include <type_traits>

namespace delay_detail {

template <typename T, std::uint32_t Cap>
class FixedQueue {
    static_assert(std::is_trivially_copyable_v<T>);
    static_assert(Cap > 0);

public:
    [[nodiscard]] bool push_back(const T& v) noexcept {
        if (n_ >= Cap) return false;
        d_[wrap(h_ + n_)] = v;
        ++n_;
        return true;
    }
    void pop_front() noexcept {
        if (!n_) return;
        h_ = wrap(h_ + 1);
        --n_;
    }
    void clear() noexcept { h_ = 0; n_ = 0; }

    [[nodiscard]] std::uint32_t size() const noexcept { return n_; }
    [[nodiscard]] bool empty() const noexcept { return n_ == 0; }
    [[nodiscard]] bool full() const noexcept { return n_ == Cap; }
    [[nodiscard]] static constexpr std::uint32_t capacity() noexcept { return Cap; }

    [[nodiscard]] T& operator[](std::uint32_t i) noexcept { return d_[wrap(h_ + i)]; }
    [[nodiscard]] const T& operator[](std::uint32_t i) const noexcept { return d_[wrap(h_ + i)]; }
    [[nodiscard]] T& front() noexcept { return d_[h_]; }
    [[nodiscard]] const T& front() const noexcept { return d_[h_]; }
    [[nodiscard]] T& back() noexcept { return d_[wrap(h_ + n_ - 1)]; }
    [[nodiscard]] const T& back() const noexcept { return d_[wrap(h_ + n_ - 1)]; }

private:
    [[nodiscard]] static constexpr std::uint32_t wrap(std::uint32_t i) noexcept { return i >= Cap ? i - Cap : i; }

    T d_[Cap];
    std::uint32_t h_ = 0;
    std::uint32_t n_ = 0;
};

}

class DelayCompensator {
public:
    using Clock = std::chrono::steady_clock;

    struct Config {
        double latencyMs = 12.0;
        double pixelsPerCount = 0.55;
    };

    struct Tuning {
        double responseAlpha = 1.0;
        double compensationStrength = 1.0;
        double softStartRate = 1.0;
    };

    void Configure(const Config& config);
    void SetTuning(const Tuning& tuning);
    void Reset();
    void ResetController();
    void ResetFeedforward();
    void RecordCommand(double deltaCounts, Clock::time_point sendTime);
    void SetOpenLoopOffset(double counts) { m_openLoopOffset = counts; }
    void SetEvidenceGate(bool open) { m_calibWindowOpen = open; }
    static void FuseLatency(DelayCompensator& a, DelayCompensator& b);
    double Update(
        double errorPx,
        double aimOffsetPx,
        Clock::time_point captureTime);
    double FilteredErrorPx() const { return m_initialized ? m_x[P] : 1e9; }
    double LatencyMs() const { return m_tau * 1000.0; }
    double PredictionLeadPx() const;
    double DeLaggedLeadPx() const;
    double LatencyLagPx() const;

private:
    static constexpr int N = 2;
    enum : int { P = 0, V = 1 };

    struct PendingCommand {
        Clock::time_point time;
        double delta = 0.0;
    };

    static constexpr int kHypCount = 15;
    static constexpr int kHypHalf = kHypCount / 2;
    static constexpr std::uint32_t kPendingCapacity = 512;
    static constexpr double kMinFrameStepSeconds = 0.0005;
    static constexpr double kSoftResetSpreadPx = 20.0;
    static constexpr double kSoftResetGate = 0.35;

    struct Hypothesis {
        double x[N] = {};
        double P[N][N] = {};
        double logL = 0.0;
    };

    double MeasVar() const;
    void Measure(double errorPx, double aimOffsetPx, Clock::time_point captureTime);
    double Command();
    void InitializeFilter(double z);
    void SoftReset(double z);
    void ModelFQ(double n, double sigmaM, double (*F)[N], double (*Q)[N]) const;
    void PredictState(
        const double* x,
        const double (*Pin)[N],
        double n,
        double sigmaM,
        double deltaU,
        double* xp,
        double (*Pp)[N]) const;
    void UpdateState(double* x, double (*Pm)[N], double z, double S) const;
    bool StepFilter(double z, double n, double deltaU, double extraMeasVar);
    void ClampStates();
    void UpdateInterventionDetector(double nu, double S, double deltaU);
    void AdvancePredictionGate(double absErrorPx);
    void SymmetrizeCovariance(double (*Pm)[N]) const;
    void UpdateTauCalibration(
        double z,
        Clock::time_point captureTime,
        double n,
        double stepSeconds);
    void ResetEvidence();
    double HypTau(int i) const;
    int HypIndex(double tau) const;
    void ShiftHypotheses(int k);
    void ResetHypotheses(double z);
    void IntegrateHypothesisGrid(Clock::time_point at, double* u) const;
    void EvictOldCommands(Clock::time_point now);
    double EvaluateCommandIntegral(Clock::time_point s) const;
    double LandingVariance(Clock::time_point captureTime, double sigma) const;
    static Clock::time_point DelayedTime(Clock::time_point t, double seconds);

    double m_ppc = 0.55;
    double m_tau = 0.012;
    double m_tauPrior = 0.012;
    double m_tauUsed = 0.012;
    double m_sigmaM = 0.0;

    Hypothesis m_hyp[kHypCount];
    double m_hypCenter = 0.012;
    bool m_calibWindowOpen = false;
    bool m_lastOutlier = false;
    double m_ctrlAlpha = 1.0;
    double m_ffStrength = 1.0;
    double m_ctrlRate = 1.0;
    double m_ctrlGate = 0.0;
    double m_openLoopOffset = 0.0;
    double m_predGate = 0.0;
    double m_leadSmooth = 0.0;
    double m_lastStepSeconds = 0.0;
    double m_frameDt = 0.0;

    double m_x[N] = {};
    double m_P[N][N] = {};
    bool m_initialized = false;
    int m_updateCount = 0;
    int m_outlierStreak = 0;
    double m_interveneCusum = 0.0;

    delay_detail::FixedQueue<PendingCommand, kPendingCapacity> m_pendingCommands;
    double m_baseCum = 0.0;
    double m_totalCum = 0.0;
    double m_lastUVisible = 0.0;

    Clock::time_point m_lastUpdateTime{};
    bool m_hasLastUpdate = false;
};
