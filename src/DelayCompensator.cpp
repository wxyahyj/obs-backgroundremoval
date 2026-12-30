#include "DelayCompensator.h"

#include <algorithm>
#include <cmath>

namespace {

constexpr double kSpreadSeconds = 0.002;
constexpr double kAgePadSeconds = 0.2;
constexpr double kMaxFrameGapSeconds = 0.1;

constexpr double kSigmaAccelPxS2 = 2000.0;
constexpr double kMeasNoisePx = 2;
constexpr double kVMaxPxS = 3000.0;
constexpr double kVMaxPerUnit = kVMaxPxS * kSpreadSeconds;

constexpr double kOutlierGateSigma = 6.0;
constexpr int kOutlierResetFrames = 3;

constexpr double kPredGateThresholdPx = 45.0;
constexpr double kPredGateNearPx = 6.0;
constexpr double kPredGateRiseRate = 0.05;
constexpr double kPredGateMaxRate = 0.325;
constexpr double kFrameDtRate = 0.05;
constexpr double kLandingSigmaFrames = 0.3;
constexpr double kLandingSigmaSpan = 4.0;
constexpr double kLandingGroupGapSeconds = 0.0005;
constexpr int kLandingMaxTerms = 512;

constexpr double kInterveneMinOwnPx = 0.5;
constexpr double kInterveneDrift = 0.5;
constexpr double kInterveneThreshold = 10.0;

constexpr double kTauMaxSeconds = 0.15;
constexpr double kLatencyScale = 1.15;
constexpr double kTauUsedLpSeconds = 0.3;
constexpr double kHypSpacingSeconds = 0.004;
constexpr double kEvidenceSigmaAccelPxS2 = 20000.0;
constexpr double kEvidenceSigmaM = kEvidenceSigmaAccelPxS2 * kSpreadSeconds * kSpreadSeconds;
constexpr double kEvidenceMemorySeconds = 4.0;
constexpr double kEvidenceNisClip = 9.0;
constexpr double kEvidenceMinSpreadPx = 3.0;
constexpr double kTauPriorSigmaSeconds = 0.006;
constexpr double kTauSwitchNats = 6.0;
constexpr int kHypShiftSteps = 2;
constexpr int kLeadMinUpdates = 2;
constexpr double kLeadSmoothFrames = 2.0;

double Square(double value) { return value * value; }

double NormalCdf(double x) { return 0.5 * std::erfc(-x * 0.70710678118654752440); }

}  // namespace

void DelayCompensator::Configure(const Config& config) {
    m_ppc = (std::isfinite(config.pixelsPerCount) && config.pixelsPerCount > 0.0)
        ? config.pixelsPerCount
        : 0.55;
    m_tau = std::isfinite(config.latencyMs)
        ? std::clamp(config.latencyMs * kLatencyScale / 1000.0, 0.0, kTauMaxSeconds)
        : 0.0;
    m_tauPrior = m_tau;
    m_tauUsed = m_tau;
    m_sigmaM = kSigmaAccelPxS2 * kSpreadSeconds * kSpreadSeconds;
    m_pendingCommands.clear();
    m_baseCum = 0.0;
    m_totalCum = 0.0;
    m_lastUVisible = 0.0;
    m_hasLastUpdate = false;
    m_frameDt = 0.0;
    m_lastOutlier = false;
    ResetEvidence();
    Reset();
}

void DelayCompensator::SetTuning(const Tuning& tuning) {
    m_ctrlAlpha =
        (std::isfinite(tuning.responseAlpha) && tuning.responseAlpha > 0.0)
        ? tuning.responseAlpha
        : 0.0;
    m_ffStrength =
        (std::isfinite(tuning.compensationStrength) && tuning.compensationStrength > 0.0)
        ? tuning.compensationStrength
        : 0.0;
    m_ctrlRate =
        (std::isfinite(tuning.softStartRate) && tuning.softStartRate > 0.0)
        ? std::min(tuning.softStartRate, 1.0)
        : 1.0;
}

double DelayCompensator::MeasVar() const {
    return Square(kMeasNoisePx);
}

void DelayCompensator::Reset() {
    for (int i = 0; i < N; ++i) {
        m_x[i] = 0.0;
        for (int j = 0; j < N; ++j) m_P[i][j] = 0.0;
    }
    m_ctrlGate = 0.0;
    m_openLoopOffset = 0.0;
    m_predGate = 0.0;
    m_updateCount = 0;
    m_interveneCusum = 0.0;
    m_initialized = false;
    m_outlierStreak = 0;
    m_leadSmooth = 0.0;
    m_lastStepSeconds = 0.0;
}

void DelayCompensator::ResetController() {
    m_ctrlGate = 0.0;
    m_predGate = 0.0;
}

void DelayCompensator::ResetFeedforward() {
    if (!m_initialized) return;
    m_x[V] = 0.0;
    for (int i = 0; i < N; ++i) {
        m_P[V][i] = m_P[i][V] = 0.0;
    }
    m_P[V][V] = Square(kVMaxPerUnit);
    m_predGate = 0.0;
}

void DelayCompensator::AdvancePredictionGate(double absErrorPx) {
    double rate = 0.0;
    if (absErrorPx < kPredGateThresholdPx) {
        const double t = std::clamp(
            (kPredGateThresholdPx - absErrorPx) / (kPredGateThresholdPx - kPredGateNearPx),
            0.0,
            1.0);
        rate = kPredGateRiseRate + (kPredGateMaxRate - kPredGateRiseRate) * t * t;
    }
    m_predGate += (1.0 - m_predGate) * rate;
    m_predGate = std::clamp(m_predGate, 0.0, 1.0);
}

void DelayCompensator::UpdateInterventionDetector(double nu, double S, double deltaU) {
    const double own = m_ppc * deltaU;
    if (std::fabs(own) < kInterveneMinOwnPx) {
        m_interveneCusum = std::max(0.0, m_interveneCusum - kInterveneDrift);
        return;
    }
    const double norm = std::clamp(nu / std::sqrt(S), -kOutlierGateSigma, kOutlierGateSigma);
    const double aligned = own > 0.0 ? norm : -norm;
    m_interveneCusum = std::max(0.0, m_interveneCusum + aligned - kInterveneDrift);
    if (m_interveneCusum > kInterveneThreshold) {
        m_interveneCusum = 0.0;
        ResetFeedforward();
    }
}

void DelayCompensator::RecordCommand(double deltaCounts, Clock::time_point sendTime) {
    if (!std::isfinite(deltaCounts) || deltaCounts == 0.0) return;
    if (m_pendingCommands.full()) {
        m_baseCum += m_pendingCommands.front().delta;
        m_pendingCommands.pop_front();
    }
    static_cast<void>(m_pendingCommands.push_back({ sendTime, deltaCounts }));
    m_totalCum += deltaCounts;
}

void DelayCompensator::IntegrateHypothesisGrid(Clock::time_point at, double* u) const {
    const double tau0 = m_hypCenter - kHypHalf * kHypSpacingSeconds;
    double hist[kHypCount] = {};
    for (std::uint32_t k = 0; k < m_pendingCommands.size(); ++k) {
        const PendingCommand& c = m_pendingCommands[k];
        const double age = std::chrono::duration<double>(at - c.time).count();
        if (age < tau0) continue;
        const int idx = std::min(static_cast<int>((age - tau0) / kHypSpacingSeconds), kHypCount - 1);
        hist[idx] += c.delta;
    }
    double sum = m_baseCum;
    for (int i = kHypCount - 1; i >= 0; --i) {
        sum += hist[i];
        u[i] = sum;
    }
}

void DelayCompensator::ResetHypotheses(double z) {
    for (Hypothesis& h : m_hyp) {
        h.x[P] = z;
        h.x[V] = 0.0;
        h.P[P][P] = MeasVar();
        h.P[P][V] = h.P[V][P] = 0.0;
        h.P[V][V] = Square(kVMaxPerUnit);
    }
}

void DelayCompensator::ResetEvidence() {
    const double halfSpan = kHypHalf * kHypSpacingSeconds;
    m_hypCenter = std::clamp(m_tauPrior, halfSpan, kTauMaxSeconds - halfSpan);
    for (Hypothesis& h : m_hyp) h.logL = 0.0;
}

double DelayCompensator::HypTau(int i) const {
    return m_hypCenter + (i - kHypHalf) * kHypSpacingSeconds;
}

int DelayCompensator::HypIndex(double tau) const {
    const long idx = std::lround((tau - HypTau(0)) / kHypSpacingSeconds);
    return static_cast<int>(std::clamp(idx, 0L, static_cast<long>(kHypCount - 1)));
}

void DelayCompensator::ShiftHypotheses(int k) {
    double floorL = 0.0;
    for (const Hypothesis& h : m_hyp) floorL = std::min(floorL, h.logL);
    Hypothesis shifted[kHypCount];
    for (int i = 0; i < kHypCount; ++i) {
        const int src = i + k;
        shifted[i] = m_hyp[std::clamp(src, 0, kHypCount - 1)];
        if (src < 0 || src >= kHypCount) shifted[i].logL = floorL;
    }
    for (int i = 0; i < kHypCount; ++i) m_hyp[i] = shifted[i];
    m_hypCenter += k * kHypSpacingSeconds;
}

void DelayCompensator::UpdateTauCalibration(
    double z,
    Clock::time_point captureTime,
    double n,
    double stepSeconds) {
    double uNow[kHypCount];
    double uPrev[kHypCount];
    IntegrateHypothesisGrid(captureTime, uNow);
    IntegrateHypothesisGrid(m_lastUpdateTime, uPrev);
    double lowU = uNow[0] - uPrev[0];
    double highU = lowU;
    for (int i = 1; i < kHypCount; ++i) {
        lowU = std::min(lowU, uNow[i] - uPrev[i]);
        highU = std::max(highU, uNow[i] - uPrev[i]);
    }
    const bool accumulate = m_calibWindowOpen && m_ppc * (highU - lowU) >= kEvidenceMinSpreadPx;

    const double R = MeasVar();
    const double decay = std::exp(-stepSeconds / kEvidenceMemorySeconds);
    double maxL = -1e300;
    for (int i = 0; i < kHypCount; ++i) {
        Hypothesis& h = m_hyp[i];
        double xp[N], Pp[N][N];
        PredictState(h.x, h.P, n, kEvidenceSigmaM, uNow[i] - uPrev[i], xp, Pp);
        for (int a = 0; a < N; ++a) {
            h.x[a] = xp[a];
            for (int b = 0; b < N; ++b) h.P[a][b] = Pp[a][b];
        }
        const double S = Pp[P][P] + R;
        if (m_calibWindowOpen && S > 1e-12 && std::isfinite(S)) {
            const double nu = z - xp[P];
            const double nis = nu * nu / S;
            if (accumulate) h.logL = h.logL * decay - 0.5 * std::min(nis, kEvidenceNisClip);
            UpdateState(h.x, h.P, z, nis > kEvidenceNisClip ? nu * nu / kEvidenceNisClip : S);
            h.x[V] = std::clamp(std::isfinite(h.x[V]) ? h.x[V] : 0.0, -kVMaxPerUnit, kVMaxPerUnit);
        }
        maxL = std::max(maxL, h.logL);
    }
    if (accumulate) {
        for (Hypothesis& h : m_hyp) h.logL -= maxL;
    }
}

void DelayCompensator::FuseLatency(DelayCompensator& a, DelayCompensator& b) {
    if (!(a.m_tauPrior > 0.0) || a.m_tauPrior != b.m_tauPrior || a.m_hypCenter != b.m_hypCenter) return;

    double J[kHypCount];
    int best = 0;
    for (int i = 0; i < kHypCount; ++i) {
        const double d = (a.HypTau(i) - a.m_tauPrior) / kTauPriorSigmaSeconds;
        J[i] = a.m_hyp[i].logL + b.m_hyp[i].logL - 0.5 * d * d;
        if (J[i] > J[best]) best = i;
    }
    double frac = 0.0;
    if (best > 0 && best < kHypCount - 1) {
        const double den = J[best - 1] - 2.0 * J[best] + J[best + 1];
        if (den < -1e-12) frac = std::clamp(0.5 * (J[best - 1] - J[best + 1]) / den, -0.5, 0.5);
    }
    const double floorTau = a.m_tauPrior;
    const double candidate = std::clamp(a.HypTau(best) + frac * kHypSpacingSeconds, floorTau, kTauMaxSeconds);
    const int current = a.HypIndex(a.m_tau);
    if (best == current || J[best] - J[current] >= kTauSwitchNats) {
        a.m_tau = candidate;
        b.m_tau = candidate;
    }

    const double shift = kHypShiftSteps * kHypSpacingSeconds;
    if (best <= 1 && a.HypTau(0) - shift >= -1e-12) {
        a.ShiftHypotheses(-kHypShiftSteps);
        b.ShiftHypotheses(-kHypShiftSteps);
    }
    else if (best >= kHypCount - 2 && a.HypTau(kHypCount - 1) + shift <= kTauMaxSeconds + 1e-12) {
        a.ShiftHypotheses(kHypShiftSteps);
        b.ShiftHypotheses(kHypShiftSteps);
    }
}

double DelayCompensator::PredictionLeadPx() const {
    return m_initialized ? m_leadSmooth : 0.0;
}

double DelayCompensator::DeLaggedLeadPx() const {
    if (!m_initialized) return 0.0;
    const double lag = LatencyLagPx();
    if (lag > 0.0) return std::max(0.0, m_leadSmooth - lag);
    if (lag < 0.0) return std::min(0.0, m_leadSmooth - lag);
    return m_leadSmooth;
}

double DelayCompensator::LatencyLagPx() const {
    if (!m_initialized) return 0.0;
    return m_x[V] * (m_tauUsed / kSpreadSeconds);
}

double DelayCompensator::Update(
    double errorPx,
    double aimOffsetPx,
    Clock::time_point captureTime) {
    Measure(errorPx, aimOffsetPx, captureTime);
    return Command();
}

void DelayCompensator::Measure(
    double errorPx,
    double aimOffsetPx,
    Clock::time_point captureTime) {
    const double z = errorPx + aimOffsetPx + m_openLoopOffset * m_ppc;
    if (!std::isfinite(z)) return;

    EvictOldCommands(captureTime);

    double step = 0.0;
    bool stepValid = false;
    if (m_hasLastUpdate) {
        step = std::chrono::duration<double>(captureTime - m_lastUpdateTime).count();
        const double dropLimit = std::max(0.02, 3.0 * (m_frameDt > 0.0 ? m_frameDt : 0.016));
        if (step > dropLimit) {
            m_lastUpdateTime = captureTime;
            m_lastUVisible = EvaluateCommandIntegral(DelayedTime(captureTime, m_tauUsed));
            return;
        }
        stepValid = step > 0.0;
    }
    m_lastStepSeconds = stepValid ? step : 0.0;
    if (stepValid) {
        m_frameDt = m_frameDt > 0.0
            ? m_frameDt + kFrameDtRate * (std::min(step, 2.0 * m_frameDt) - m_frameDt)
            : step;
        const double blend = step / (kTauUsedLpSeconds + step);
        m_tauUsed += blend * (m_tau - m_tauUsed);
    }

    const double uVisible = EvaluateCommandIntegral(DelayedTime(captureTime, m_tauUsed));

    if (!m_initialized || !stepValid) {
        InitializeFilter(z);
    }
    else {
        const double n = std::max(step / kSpreadSeconds, 0.25);
        const double landingVar =
            Square(m_ppc) * LandingVariance(captureTime, kLandingSigmaFrames * m_frameDt);
        if (StepFilter(z, n, uVisible - m_lastUVisible, landingVar)) {
            ++m_updateCount;
            AdvancePredictionGate(std::fabs(z));
            if (m_tauPrior > 0.0) UpdateTauCalibration(z, captureTime, n, step);
        }
    }
    m_lastUpdateTime = captureTime;
    m_hasLastUpdate = true;
    m_lastUVisible = uVisible;
}

double DelayCompensator::Command() {
    if (!m_initialized || m_ctrlAlpha <= 0.0) return 0.0;

    const double inflight = m_totalCum - m_lastUVisible;

    m_ctrlGate += (1.0 - m_ctrlGate) * m_ctrlRate;
    m_ctrlGate = std::clamp(m_ctrlGate, 0.0, 1.0);

    double leadPx = 0.0;
    if (m_ffStrength > 0.0 && m_updateCount >= kLeadMinUpdates) {
        leadPx = m_ffStrength * m_predGate * m_x[V] * (m_tauUsed / kSpreadSeconds);
    }
    if (m_lastStepSeconds > 0.0 && m_frameDt > 0.0) {
        const double a = 1.0 - std::exp(-m_lastStepSeconds / (kLeadSmoothFrames * m_frameDt));
        m_leadSmooth += a * (leadPx - m_leadSmooth);
    } else {
        m_leadSmooth = leadPx;
    }

    const double ePred = m_x[P] + m_leadSmooth - m_ppc * inflight;
    const double compPx = m_ctrlAlpha * ePred;

    return compPx / m_ppc * m_ctrlGate;
}

void DelayCompensator::InitializeFilter(double z) {
    m_x[P] = z;
    m_x[V] = 0.0;
    m_P[P][P] = MeasVar();
    m_P[P][V] = m_P[V][P] = 0.0;
    m_P[V][V] = Square(kVMaxPerUnit);
    ResetHypotheses(z);
    m_initialized = true;
    m_outlierStreak = 0;
    m_lastOutlier = false;
    m_ctrlGate = 0.0;
    m_predGate = 0.0;
    m_leadSmooth = 0.0;
    m_updateCount = 0;
    m_interveneCusum = 0.0;
}

void DelayCompensator::SoftReset(double z) {
    if (!m_initialized) {
        InitializeFilter(z);
        return;
    }

    m_x[P] = z;
    m_x[V] = 0.0;
    m_P[P][P] += Square(kSoftResetSpreadPx);
    m_P[P][V] = m_P[V][P] = 0.0;
    m_P[V][V] = Square(kVMaxPerUnit);

    m_ctrlGate = std::min(m_ctrlGate, kSoftResetGate);
    m_predGate = 0.0;
    m_leadSmooth = 0.0;
    m_interveneCusum = 0.0;
    m_outlierStreak = 0;
    m_lastOutlier = false;
}

void DelayCompensator::ModelFQ(double n, double sigmaM, double (*F)[N], double (*Q)[N]) const {
    const double T = n;
    F[0][0] = 1; F[0][1] = T;
    F[1][0] = 0; F[1][1] = 1;
    const double q = sigmaM * sigmaM;
    const double T2 = T * T, T3 = T2 * T, T4 = T3 * T;
    Q[0][0] = q * T4 * 0.25;
    Q[0][1] = Q[1][0] = q * T3 * 0.5;
    Q[1][1] = q * T2;
}

void DelayCompensator::PredictState(
    const double* x,
    const double (*Pin)[N],
    double n,
    double sigmaM,
    double deltaU,
    double* xp,
    double (*Pp)[N]) const {
    double F[N][N], Q[N][N];
    ModelFQ(n, sigmaM, F, Q);
    for (int i = 0; i < N; ++i) {
        xp[i] = 0.0;
        for (int k = 0; k < N; ++k) xp[i] += F[i][k] * x[k];
    }
    xp[P] -= m_ppc * deltaU;
    double FP[N][N] = {};
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j)
            for (int k = 0; k < N; ++k) FP[i][j] += F[i][k] * Pin[k][j];
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j) {
            double s = 0.0;
            for (int k = 0; k < N; ++k) s += FP[i][k] * F[j][k];
            Pp[i][j] = s + Q[i][j];
        }
}

void DelayCompensator::UpdateState(double* x, double (*Pm)[N], double z, double S) const {
    const double R = S - Pm[P][P];
    const double nu = z - x[P];
    double gain[N];
    for (int i = 0; i < N; ++i) {
        gain[i] = Pm[i][P] / S;
        x[i] += gain[i] * nu;
    }
    double M[N][N];
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j) M[i][j] = Pm[i][j] - gain[i] * Pm[P][j];
    for (int i = 0; i < N; ++i) {
        const double mip = M[i][P];
        for (int j = 0; j < N; ++j) Pm[i][j] = M[i][j] - mip * gain[j] + gain[i] * gain[j] * R;
    }
    SymmetrizeCovariance(Pm);
}

bool DelayCompensator::StepFilter(double z, double n, double deltaU, double extraMeasVar) {
    double xp[N], Pp[N][N];
    PredictState(m_x, m_P, n, m_sigmaM, deltaU, xp, Pp);
    const double R = MeasVar() + extraMeasVar;
    const double S = Pp[P][P] + R;
    if (S <= 1e-12 || !std::isfinite(S)) return false;

    const double nu = z - xp[P];
    const double gatePx = std::min(
        kOutlierGateSigma * std::sqrt(S),
        kVMaxPerUnit * n + kOutlierGateSigma * std::sqrt(R));
    double effS = S;
    m_lastOutlier = std::fabs(nu) > gatePx;
    if (m_lastOutlier) {
        if (++m_outlierStreak >= kOutlierResetFrames) {
            InitializeFilter(z);
            return false;
        }
        effS = S * Square(nu / gatePx);
    }
    else {
        m_outlierStreak = 0;
    }

    for (int i = 0; i < N; ++i) {
        m_x[i] = xp[i];
        for (int j = 0; j < N; ++j) m_P[i][j] = Pp[i][j];
    }
    UpdateState(m_x, m_P, z, effS);
    ClampStates();
    if (!m_lastOutlier) UpdateInterventionDetector(nu, S, deltaU);
    return true;
}

void DelayCompensator::ClampStates() {
    if (!std::isfinite(m_x[V]) || std::fabs(m_x[V]) > kVMaxPerUnit)
        m_x[V] = std::clamp(std::isfinite(m_x[V]) ? m_x[V] : 0.0, -kVMaxPerUnit, kVMaxPerUnit);
}

void DelayCompensator::SymmetrizeCovariance(double (*Pm)[N]) const {
    for (int i = 0; i < N; ++i) {
        for (int j = i + 1; j < N; ++j) {
            const double s = 0.5 * (Pm[i][j] + Pm[j][i]);
            Pm[i][j] = s;
            Pm[j][i] = s;
        }
        Pm[i][i] = std::max(Pm[i][i], 1e-12);
    }
}

void DelayCompensator::EvictOldCommands(Clock::time_point now) {
    const double limit = std::max(m_tau, HypTau(kHypCount - 1)) + kAgePadSeconds;
    while (!m_pendingCommands.empty()) {
        const double age =
            std::chrono::duration<double>(now - m_pendingCommands.front().time).count();
        if (age <= limit) break;
        m_baseCum += m_pendingCommands.front().delta;
        m_pendingCommands.pop_front();
    }
}

double DelayCompensator::EvaluateCommandIntegral(Clock::time_point s) const {
    double sum = m_baseCum;
    for (std::uint32_t k = 0; k < m_pendingCommands.size(); ++k) {
        const PendingCommand& c = m_pendingCommands[k];
        if (c.time <= s) sum += c.delta;
    }
    return sum;
}

double DelayCompensator::LandingVariance(Clock::time_point captureTime, double sigma) const {
    if (sigma <= 0.0 || !m_hasLastUpdate) return 0.0;
    struct Term {
        double sendOffset;
        double bias;
        double spread;
    };
    Term terms[kLandingMaxTerms];
    int count = 0;
    const double span = kLandingSigmaSpan * sigma;
    for (std::uint32_t k = 0; k < m_pendingCommands.size(); ++k) {
        const PendingCommand& c = m_pendingCommands[k];
        const double ageNow = std::chrono::duration<double>(captureTime - c.time).count();
        const double agePrev = std::chrono::duration<double>(m_lastUpdateTime - c.time).count();
        if (ageNow < m_tauUsed - span || agePrev > m_tauUsed + span) continue;
        if (count == kLandingMaxTerms) break;
        const double q = std::max(0.0,
            NormalCdf((ageNow - m_tauUsed) / sigma) - NormalCdf((agePrev - m_tauUsed) / sigma));
        const double booked = (ageNow >= m_tauUsed ? 1.0 : 0.0) - (agePrev >= m_tauUsed ? 1.0 : 0.0);
        terms[count++] = { -ageNow, c.delta * (q - booked), c.delta * std::sqrt(q * (1.0 - q)) };
    }
    std::sort(terms, terms + count, [](const Term& a, const Term& b) { return a.sendOffset < b.sendOffset; });
    double sum = 0.0;
    double bias = 0.0;
    double spread = 0.0;
    for (int i = 0; i < count; ++i) {
        if (i > 0 && terms[i].sendOffset - terms[i - 1].sendOffset > kLandingGroupGapSeconds) {
            sum += Square(bias) + Square(spread);
            bias = 0.0;
            spread = 0.0;
        }
        bias += terms[i].bias;
        spread += terms[i].spread;
    }
    return sum + Square(bias) + Square(spread);
}

DelayCompensator::Clock::time_point DelayCompensator::DelayedTime(
    Clock::time_point t, double seconds) {
    return t - std::chrono::duration_cast<Clock::duration>(
        std::chrono::duration<double>(seconds));
}
