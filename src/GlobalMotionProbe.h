#pragma once

#include <array>
#include <chrono>
#include <cstdint>
#include <utility>
#include <vector>

class GlobalMotionEstimator {
public:
    struct Result {
        bool reliable = false;
        double dx = 0.0;
        double dy = 0.0;
        double score = 0.0;
        int agree = 0;
    };

    void Reset();
    bool PushFrame(const std::uint8_t* bgr, int width, int height);
    bool HasPrevFrame() const { return m_hasPrev; }

    void LockReference();
    void ClearReference() { m_hasRef = false; }
    bool HasReference() const { return m_hasRef; }

    Result MeasureInterFrame() const;
    Result MeasureAgainstReference() const;

    static constexpr int kBands = 5;
    static constexpr int kMinFrameDim = 192;
    static constexpr double kRangeFraction = 0.45;

private:
    struct Curves {
        std::vector<float> colFull;
        std::vector<float> rowFull;
        std::array<std::vector<float>, kBands> col;
        std::array<std::vector<float>, kBands> row;
    };

    struct AxisVote {
        double shift = 0.0;
        double score = 0.0;
    };

    struct Plan {
        int length = 0;
        int size = 0;
        std::vector<float> window;
        std::vector<int> bitrev;
        std::vector<double> cosTable;
        std::vector<double> sinTable;
        mutable std::vector<double> ar;
        mutable std::vector<double> ai;
        mutable std::vector<double> br;
        mutable std::vector<double> bi;
    };

    static void BuildPlan(Plan& plan, int length);
    static void Transform(
        const Plan& plan,
        std::vector<double>& re,
        std::vector<double>& im,
        bool inverse);
    static bool PhaseShift(
        const Plan& plan,
        const float* ref,
        const float* cur,
        double& outShift,
        double& outScore);
    static void BandVote(
        const Plan& plan,
        const std::array<std::vector<float>, kBands>& ref,
        const std::array<std::vector<float>, kBands>& cur,
        double& shift,
        double& score,
        int& agree);
    Result Measure(const Curves& ref, const Curves& cur) const;

    int m_width = 0;
    int m_height = 0;
    bool m_hasCur = false;
    bool m_hasPrev = false;
    bool m_hasRef = false;
    Curves m_cur;
    Curves m_prev;
    Curves m_ref;
    std::vector<std::uint8_t> m_bandOfX;
    std::vector<std::uint8_t> m_bandOfY;
    int m_bandRows[kBands] = {};
    int m_bandCols[kBands] = {};
    Plan m_planX;
    Plan m_planY;
};

class GmcProbe {
public:
    using Clock = std::chrono::steady_clock;

    enum class Fail {
        kNone,
        kFrameTooSmall,
        kNotStill,
        kPulseNotSent,
        kTooFewRounds,
        kGainInconsistent,
        kLatencyInconsistent,
        kLatencyOutOfRange
    };

    bool CalibrationActive() const { return m_phase != Phase::kOff; }
    void StartCalibration(double pulseCounts, int roundsPerAxis = 6);
    void StopCalibration();
    Fail LastFail() const { return m_fail; }

    void OnFrame(
        const std::uint8_t* bgr,
        int width,
        int height,
        Clock::time_point captureTime);

    bool PollPulse(double& outCountsX, double& outCountsY, double& outDelayUs);
    void NotifyPulseSent(Clock::time_point sentTime);

    bool TakeCalibrationWriteback(
        double& latencyMs,
        double& gainX,
        double& gainY);

private:
    enum class Phase { kOff, kSettle, kAwaitSend, kObserve };

    struct RoundFrame {
        double tMs = 0.0;
        double sOn = 0.0;
        double sOff = 0.0;
        bool ok = false;
    };

    bool RoundAxisX() const { return m_roundIndex < m_roundsPerAxis; }
    double RoundCounts() const;
    void Abort(Fail reason);
    void EnterSettle(Clock::time_point captureTime);
    void HandleSettle(Clock::time_point captureTime);
    void HandleAwaitSend(Clock::time_point captureTime);
    void HandleObserve(Clock::time_point captureTime);
    void FinishRound(Clock::time_point captureTime);
    void NextRound(Clock::time_point captureTime);
    void EmitResult();

    GlobalMotionEstimator m_estimator;

    Phase m_phase = Phase::kOff;
    Fail m_fail = Fail::kNone;

    double m_pulseCounts = 0.0;
    int m_roundsPerAxis = 0;
    int m_roundIndex = 0;
    int m_roundsOk = 0;
    int m_sendFailures = 0;

    Clock::time_point m_pollTime{};
    Clock::time_point m_pulseTime{};

    Clock::time_point m_settleStart{};
    int m_stillRun = 0;
    int m_settleFailures = 0;

    bool m_hasLastCapture = false;
    Clock::time_point m_lastCapture{};
    std::vector<double> m_frameGaps;
    double m_framePeriodMs = 7.0;

    std::vector<RoundFrame> m_frames;

    std::vector<double> m_gainSamples[2];
    std::vector<std::pair<double, double>> m_tauIntervals;

    bool m_hasWriteback = false;
    double m_wbLatencyMs = 0.0;
    double m_wbGainX = 0.0;
    double m_wbGainY = 0.0;
};
