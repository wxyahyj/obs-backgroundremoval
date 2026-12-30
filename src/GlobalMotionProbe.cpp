#include "GlobalMotionProbe.h"

#include <algorithm>
#include <cmath>

namespace {

    constexpr int kMinFrameDim = GlobalMotionEstimator::kMinFrameDim;
    constexpr int kPeakExcludeRadius = 5;
    constexpr double kAgreePx = 1.5;
    constexpr double kMinPsr = 6.0;
    constexpr int kMinBandAgree = 3;
    constexpr double kBandValidFraction = 0.5;
    constexpr double kPi = 3.14159265358979323846;

    constexpr double kStillMaxPx = 0.6;
    constexpr int kSettleStillFrames = 3;
    constexpr double kSettleTimeoutMs = 4000.0;
    constexpr int kMaxSettleFailures = 3;
    constexpr double kAwaitSendTimeoutMs = 250.0;
    constexpr int kMaxSendFailures = 3;

    constexpr double kObserveMs = 420.0;
    constexpr double kPlateauFromMs = 220.0;
    constexpr int kMaxRoundFrames = 128;
    constexpr int kMinRoundFrames = 8;
    constexpr double kMaxTauMs = 80.0;
    constexpr double kMinVisiblePx = 3.0;
    constexpr double kMaxPlateauMadPx = 0.6;
    constexpr double kMaxOffAxisPx = 2.0;
    constexpr double kMaxPreMovePx = 1.5;
    constexpr double kFirstPointMaxMs = 60.0;
    constexpr int kMinGainSamples = 3;
    constexpr double kMaxGainSpread = 0.10;
    constexpr double kGolden = 0.6180339887498949;

    double Parabola(double cm, double c0, double cp) {
        const double denom = cm - 2.0 * c0 + cp;
        if (std::abs(denom) < 1e-12) {
            return 0.0;
        }
        return std::clamp(0.5 * (cm - cp) / denom, -0.5, 0.5);
    }

    double PeakOffset(double cm, double c0, double cp) {
        if (cm > 0.0 && c0 > 0.0 && cp > 0.0) {
            const double lm = std::log(cm);
            const double l0 = std::log(c0);
            const double lp = std::log(cp);
            const double denom = lm - 2.0 * l0 + lp;
            if (std::abs(denom) > 1e-12) {
                return std::clamp(0.5 * (lm - lp) / denom, -0.5, 0.5);
            }
        }
        return Parabola(cm, c0, cp);
    }

    double Median(std::vector<double> values) {
        if (values.empty()) {
            return 0.0;
        }
        std::sort(values.begin(), values.end());
        const std::size_t n = values.size();
        return (n % 2 != 0)
            ? values[n / 2]
            : 0.5 * (values[n / 2 - 1] + values[n / 2]);
    }

    double Mad(const std::vector<double>& values, double center) {
        std::vector<double> devs;
        devs.reserve(values.size());
        for (const double v : values) {
            devs.push_back(std::abs(v - center));
        }
        return Median(devs);
    }

    double MsBetween(
        GmcProbe::Clock::time_point from,
        GmcProbe::Clock::time_point to) {
        return std::chrono::duration<double, std::milli>(to - from).count();
    }

}

void GlobalMotionEstimator::BuildPlan(Plan& plan, int length) {
    plan.length = length;
    int size = 1;
    const int want = length + length / 2;
    while (size < want) {
        size <<= 1;
    }
    plan.size = size;

    plan.window.assign(length, 0.0f);
    if (length > 1) {
        const double step = 2.0 * kPi / (length - 1);
        for (int i = 0; i < length; ++i) {
            plan.window[i] =
                static_cast<float>(0.5 - 0.5 * std::cos(step * i));
        }
    }

    int bits = 0;
    while ((1 << bits) < size) {
        ++bits;
    }
    plan.bitrev.assign(size, 0);
    for (int i = 0; i < size; ++i) {
        int r = 0;
        for (int b = 0; b < bits; ++b) {
            if ((i >> b) & 1) {
                r |= 1 << (bits - 1 - b);
            }
        }
        plan.bitrev[i] = r;
    }

    plan.cosTable.assign(size, 0.0);
    plan.sinTable.assign(size, 0.0);
    for (int i = 0; i < size; ++i) {
        const double a = 2.0 * kPi * i / size;
        plan.cosTable[i] = std::cos(a);
        plan.sinTable[i] = std::sin(a);
    }

    plan.ar.assign(size, 0.0);
    plan.ai.assign(size, 0.0);
    plan.br.assign(size, 0.0);
    plan.bi.assign(size, 0.0);
}

void GlobalMotionEstimator::Transform(
    const Plan& plan,
    std::vector<double>& re,
    std::vector<double>& im,
    bool inverse) {
    const int size = plan.size;
    for (int i = 0; i < size; ++i) {
        const int j = plan.bitrev[i];
        if (j > i) {
            std::swap(re[i], re[j]);
            std::swap(im[i], im[j]);
        }
    }
    for (int len = 2; len <= size; len <<= 1) {
        const int half = len >> 1;
        const int step = size / len;
        for (int base = 0; base < size; base += len) {
            for (int j = 0; j < half; ++j) {
                const int t = j * step;
                const double wr = plan.cosTable[t];
                const double wi = inverse ? plan.sinTable[t] : -plan.sinTable[t];
                const int a = base + j;
                const int b = a + half;
                const double vr = re[b] * wr - im[b] * wi;
                const double vi = re[b] * wi + im[b] * wr;
                re[b] = re[a] - vr;
                im[b] = im[a] - vi;
                re[a] += vr;
                im[a] += vi;
            }
        }
    }
    if (inverse) {
        const double scale = 1.0 / size;
        for (int i = 0; i < size; ++i) {
            re[i] *= scale;
            im[i] *= scale;
        }
    }
}

bool GlobalMotionEstimator::PhaseShift(
    const Plan& plan,
    const float* ref,
    const float* cur,
    double& outShift,
    double& outScore) {
    const int n = plan.length;
    const int size = plan.size;
    if (n < 8 || size < n) {
        return false;
    }

    std::vector<double>& ar = plan.ar;
    std::vector<double>& ai = plan.ai;
    std::vector<double>& br = plan.br;
    std::vector<double>& bi = plan.bi;
    std::fill(ar.begin(), ar.end(), 0.0);
    std::fill(ai.begin(), ai.end(), 0.0);
    std::fill(br.begin(), br.end(), 0.0);
    std::fill(bi.begin(), bi.end(), 0.0);

    double meanA = 0.0;
    double meanB = 0.0;
    for (int i = 0; i < n; ++i) {
        meanA += ref[i];
        meanB += cur[i];
    }
    meanA /= n;
    meanB /= n;

    double energyA = 0.0;
    double energyB = 0.0;
    for (int i = 0; i < n; ++i) {
        const double w = plan.window[i];
        const double a = (ref[i] - meanA) * w;
        const double b = (cur[i] - meanB) * w;
        ar[i] = a;
        br[i] = b;
        energyA += a * a;
        energyB += b * b;
    }
    if (energyA <= 1e-9 || energyB <= 1e-9) {
        return false;
    }

    Transform(plan, ar, ai, false);
    Transform(plan, br, bi, false);

    double magSum = 0.0;
    for (int k = 0; k < size; ++k) {
        const double rr = br[k] * ar[k] + bi[k] * ai[k];
        const double ii = bi[k] * ar[k] - br[k] * ai[k];
        br[k] = rr;
        bi[k] = ii;
        magSum += std::sqrt(rr * rr + ii * ii);
    }
    const double floorMag = 1e-3 * magSum / size + 1e-30;
    for (int k = 0; k < size; ++k) {
        const double mag =
            std::sqrt(br[k] * br[k] + bi[k] * bi[k]) + floorMag;
        br[k] /= mag;
        bi[k] /= mag;
    }
    Transform(plan, br, bi, true);

    int best = 0;
    for (int i = 1; i < size; ++i) {
        if (br[i] > br[best]) {
            best = i;
        }
    }
    const double peak = br[best];
    if (!(peak > 0.0)) {
        return false;
    }

    double sum = 0.0;
    double sumSq = 0.0;
    int count = 0;
    for (int i = 0; i < size; ++i) {
        int d = std::abs(i - best);
        d = std::min(d, size - d);
        if (d <= kPeakExcludeRadius) {
            continue;
        }
        sum += br[i];
        sumSq += br[i] * br[i];
        ++count;
    }
    if (count < 8) {
        return false;
    }
    const double mean = sum / count;
    const double var = std::max(sumSq / count - mean * mean, 1e-24);
    const double psr = (peak - mean) / std::sqrt(var);
    if (psr < kMinPsr) {
        return false;
    }

    const double cm = br[(best - 1 + size) % size];
    const double cp = br[(best + 1) % size];
    double shift = static_cast<double>(best) + PeakOffset(cm, peak, cp);
    if (shift > 0.5 * size) {
        shift -= size;
    }
    outShift = shift;
    outScore = psr;
    return true;
}

void GlobalMotionEstimator::Reset() {
    m_hasCur = false;
    m_hasPrev = false;
    m_hasRef = false;
}

bool GlobalMotionEstimator::PushFrame(
    const std::uint8_t* bgr,
    int width,
    int height) {
    if (bgr == nullptr || width < kMinFrameDim || height < kMinFrameDim) {
        return false;
    }
    if (width != m_width || height != m_height) {
        m_width = width;
        m_height = height;
        const auto resize = [&](Curves& curves) {
            curves.colFull.assign(width, 0.0f);
            curves.rowFull.assign(height, 0.0f);
            for (int b = 0; b < kBands; ++b) {
                curves.col[b].assign(width, 0.0f);
                curves.row[b].assign(height, 0.0f);
            }
        };
        resize(m_cur);
        resize(m_prev);
        resize(m_ref);
        m_bandOfX.assign(width, 0);
        m_bandOfY.assign(height, 0);
        for (int b = 0; b < kBands; ++b) {
            m_bandRows[b] = 0;
            m_bandCols[b] = 0;
        }
        for (int x = 0; x < width; ++x) {
            const int band = std::min(x * kBands / width, kBands - 1);
            m_bandOfX[x] = static_cast<std::uint8_t>(band);
            ++m_bandCols[band];
        }
        for (int y = 0; y < height; ++y) {
            const int band = std::min(y * kBands / height, kBands - 1);
            m_bandOfY[y] = static_cast<std::uint8_t>(band);
            ++m_bandRows[band];
        }
        BuildPlan(m_planX, width);
        BuildPlan(m_planY, height);
        m_hasCur = false;
        m_hasPrev = false;
        m_hasRef = false;
    }

    if (m_hasCur) {
        std::swap(m_prev, m_cur);
        m_hasPrev = true;
    }

    std::fill(m_cur.colFull.begin(), m_cur.colFull.end(), 0.0f);
    for (int b = 0; b < kBands; ++b) {
        std::fill(m_cur.col[b].begin(), m_cur.col[b].end(), 0.0f);
    }

    for (int y = 0; y < m_height; ++y) {
        const std::uint8_t* row = bgr +
            static_cast<std::size_t>(y) * m_width * 3;
        float* col = m_cur.col[m_bandOfY[y]].data();
        float* colFull = m_cur.colFull.data();
        float rowSum[kBands] = {};
        float wholeSum = 0.0f;
        for (int x = 0; x < m_width; ++x) {
            const std::uint8_t* px = row + x * 3;
            const float gray =
                static_cast<float>((px[0] + 2 * px[1] + px[2] + 2) >> 2);
            col[x] += gray;
            colFull[x] += gray;
            rowSum[m_bandOfX[x]] += gray;
            wholeSum += gray;
        }
        for (int b = 0; b < kBands; ++b) {
            m_cur.row[b][y] = rowSum[b] /
                static_cast<float>(std::max(m_bandCols[b], 1));
        }
        m_cur.rowFull[y] = wholeSum / static_cast<float>(m_width);
    }
    for (int b = 0; b < kBands; ++b) {
        const float inv = 1.0f / static_cast<float>(std::max(m_bandRows[b], 1));
        for (int x = 0; x < m_width; ++x) {
            m_cur.col[b][x] *= inv;
        }
    }
    {
        const float inv = 1.0f / static_cast<float>(m_height);
        for (int x = 0; x < m_width; ++x) {
            m_cur.colFull[x] *= inv;
        }
    }

    m_hasCur = true;
    return true;
}

void GlobalMotionEstimator::LockReference() {
    m_ref = m_cur;
    m_hasRef = m_hasCur;
}

GlobalMotionEstimator::Result
GlobalMotionEstimator::MeasureInterFrame() const {
    if (!m_hasPrev || !m_hasCur) {
        return {};
    }
    return Measure(m_prev, m_cur);
}

GlobalMotionEstimator::Result
GlobalMotionEstimator::MeasureAgainstReference() const {
    if (!m_hasRef || !m_hasCur) {
        return {};
    }
    return Measure(m_ref, m_cur);
}

GlobalMotionEstimator::Result GlobalMotionEstimator::Measure(
    const Curves& ref,
    const Curves& cur) const {
    Result result;
    if (m_width < kMinFrameDim || m_height < kMinFrameDim) {
        return result;
    }

    double sx = 0.0, scx = 0.0, sy = 0.0, scy = 0.0;
    const bool okX = PhaseShift(
        m_planX, ref.colFull.data(), cur.colFull.data(), sx, scx);
    const bool okY = PhaseShift(
        m_planY, ref.rowFull.data(), cur.rowFull.data(), sy, scy);
    if (!okX || !okY) {
        return result;
    }

    int agreeX = 1;
    int agreeY = 1;
    const double bandHeight =
        static_cast<double>(m_height) / kBands;
    const double bandWidth =
        static_cast<double>(m_width) / kBands;
    if (std::abs(sy) < kBandValidFraction * bandHeight) {
        BandVote(m_planX, ref.col, cur.col, sx, scx, agreeX);
    }
    if (std::abs(sx) < kBandValidFraction * bandWidth) {
        BandVote(m_planY, ref.row, cur.row, sy, scy, agreeY);
    }

    result.dx = sx;
    result.dy = sy;
    result.score = std::min(scx, scy);
    result.agree = std::min(agreeX, agreeY);
    result.reliable =
        std::abs(sx) <= kRangeFraction * m_width &&
        std::abs(sy) <= kRangeFraction * m_height;
    return result;
}

void GlobalMotionEstimator::BandVote(
    const Plan& plan,
    const std::array<std::vector<float>, kBands>& ref,
    const std::array<std::vector<float>, kBands>& cur,
    double& shift,
    double& score,
    int& agree) {
    std::vector<AxisVote> votes;
    votes.reserve(kBands);
    for (int b = 0; b < kBands; ++b) {
        double s = 0.0;
        double sc = 0.0;
        if (PhaseShift(plan, ref[b].data(), cur[b].data(), s, sc)) {
            votes.push_back({ s, sc });
        }
    }
    if (static_cast<int>(votes.size()) < kMinBandAgree) {
        return;
    }

    std::sort(votes.begin(), votes.end(),
        [](const AxisVote& a, const AxisVote& b) { return a.shift < b.shift; });
    double total = 0.0;
    for (const AxisVote& v : votes) {
        total += v.score;
    }
    double acc = 0.0;
    double median = votes.back().shift;
    for (const AxisVote& v : votes) {
        acc += v.score;
        if (acc >= 0.5 * total) {
            median = v.shift;
            break;
        }
    }

    double sum = 0.0;
    double weight = 0.0;
    int count = 0;
    for (const AxisVote& v : votes) {
        if (std::abs(v.shift - median) <= kAgreePx) {
            sum += v.shift * v.score;
            weight += v.score;
            ++count;
        }
    }
    if (count < kMinBandAgree || weight <= 1e-9) {
        return;
    }
    shift = sum / weight;
    score = weight / count;
    agree = count;
}

void GmcProbe::StartCalibration(double pulseCounts, int roundsPerAxis) {
    m_estimator.Reset();
    m_fail = Fail::kNone;
    m_pulseCounts = std::abs(pulseCounts);
    m_roundsPerAxis = std::max(roundsPerAxis, 2);
    m_roundIndex = 0;
    m_roundsOk = 0;
    m_sendFailures = 0;
    m_settleFailures = 0;

    m_hasLastCapture = false;
    m_frameGaps.clear();
    m_framePeriodMs = 7.0;
    m_frames.clear();
    m_gainSamples[0].clear();
    m_gainSamples[1].clear();
    m_tauIntervals.clear();
    m_hasWriteback = false;

    EnterSettle(Clock::now());
}

void GmcProbe::StopCalibration() {
    m_phase = Phase::kOff;
    m_frames.clear();
    m_estimator.ClearReference();
}

void GmcProbe::Abort(Fail reason) {
    m_fail = reason;
    StopCalibration();
}

double GmcProbe::RoundCounts() const {
    const int k = m_roundIndex % m_roundsPerAxis;
    return (k % 2 == 0) ? m_pulseCounts : -m_pulseCounts;
}

void GmcProbe::OnFrame(
    const std::uint8_t* bgr,
    int width,
    int height,
    Clock::time_point captureTime) {
    if (m_phase == Phase::kOff) {
        return;
    }
    if (!m_estimator.PushFrame(bgr, width, height)) {
        Abort(Fail::kFrameTooSmall);
        return;
    }
    if (!m_estimator.HasPrevFrame()) {
        return;
    }
    if (m_hasLastCapture) {
        const double gap = MsBetween(m_lastCapture, captureTime);
        if (gap > 0.5 && gap < 100.0) {
            m_frameGaps.push_back(gap);
            if (m_frameGaps.size() > 64) {
                m_frameGaps.erase(m_frameGaps.begin());
            }
            if (m_frameGaps.size() >= 8) {
                m_framePeriodMs = Median(m_frameGaps);
            }
        }
    }
    m_lastCapture = captureTime;
    m_hasLastCapture = true;

    switch (m_phase) {
    case Phase::kSettle:
        HandleSettle(captureTime);
        break;
    case Phase::kAwaitSend:
        HandleAwaitSend(captureTime);
        break;
    case Phase::kObserve:
        HandleObserve(captureTime);
        break;
    default:
        break;
    }
}

void GmcProbe::EnterSettle(Clock::time_point captureTime) {
    m_phase = Phase::kSettle;
    m_settleStart = captureTime;
    m_stillRun = 0;
    m_estimator.ClearReference();
}

void GmcProbe::HandleSettle(Clock::time_point captureTime) {
    const GlobalMotionEstimator::Result r =
        m_estimator.MeasureInterFrame();
    const bool still = r.reliable &&
        std::abs(r.dx) <= kStillMaxPx &&
        std::abs(r.dy) <= kStillMaxPx;
    m_stillRun = still ? m_stillRun + 1 : 0;
    if (m_stillRun >= kSettleStillFrames) {
        m_estimator.LockReference();
        m_frames.clear();
        m_phase = Phase::kAwaitSend;
        m_pollTime = Clock::time_point{};
        m_settleFailures = 0;
        return;
    }
    if (MsBetween(m_settleStart, captureTime) > kSettleTimeoutMs) {
        if (++m_settleFailures >= kMaxSettleFailures) {
            Abort(Fail::kNotStill);
            return;
        }
        EnterSettle(captureTime);
    }
}

bool GmcProbe::PollPulse(
    double& outCountsX,
    double& outCountsY,
    double& outDelayUs) {
    if (m_phase != Phase::kAwaitSend ||
        m_pollTime != Clock::time_point{}) {
        return false;
    }
    const double counts = RoundCounts();
    outCountsX = RoundAxisX() ? counts : 0.0;
    outCountsY = RoundAxisX() ? 0.0 : counts;
    const double phase = std::fmod(
        (m_roundIndex + 0.5) * kGolden, 1.0);
    outDelayUs = phase * m_framePeriodMs * 1000.0;
    m_pollTime = Clock::now();
    return true;
}

void GmcProbe::NotifyPulseSent(Clock::time_point sentTime) {
    if (m_phase != Phase::kAwaitSend ||
        m_pollTime == Clock::time_point{}) {
        return;
    }
    m_pulseTime = sentTime;
    m_frames.clear();
    m_phase = Phase::kObserve;
}

void GmcProbe::HandleAwaitSend(Clock::time_point captureTime) {
    if (m_pollTime == Clock::time_point{}) {
        return;
    }
    if (MsBetween(m_pollTime, Clock::now()) > kAwaitSendTimeoutMs) {
        if (++m_sendFailures >= kMaxSendFailures) {
            Abort(Fail::kPulseNotSent);
            return;
        }
        EnterSettle(captureTime);
    }
}

void GmcProbe::HandleObserve(Clock::time_point captureTime) {
    const double sinceMs = MsBetween(m_pulseTime, captureTime);
    const GlobalMotionEstimator::Result r =
        m_estimator.MeasureAgainstReference();

    RoundFrame frame;
    frame.tMs = sinceMs;
    frame.sOn = RoundAxisX() ? r.dx : r.dy;
    frame.sOff = RoundAxisX() ? r.dy : r.dx;
    frame.ok = r.reliable;
    m_frames.push_back(frame);

    if (sinceMs >= kObserveMs ||
        static_cast<int>(m_frames.size()) >= kMaxRoundFrames) {
        FinishRound(captureTime);
    }
}

void GmcProbe::FinishRound(Clock::time_point captureTime) {
    const int axis = RoundAxisX() ? 0 : 1;
    const double counts = RoundCounts();
    m_estimator.ClearReference();

    std::vector<std::pair<double, double>> onPts;
    std::vector<double> platOn;
    std::vector<double> platOff;
    int okCount = 0;
    double preMoveMax = 0.0;
    for (const RoundFrame& f : m_frames) {
        if (!f.ok) {
            continue;
        }
        ++okCount;
        if (f.tMs < 0.0) {
            preMoveMax = std::max(preMoveMax, std::abs(f.sOn));
            continue;
        }
        onPts.push_back({ f.tMs, f.sOn });
        if (f.tMs >= kPlateauFromMs) {
            platOn.push_back(f.sOn);
            platOff.push_back(f.sOff);
        }
    }

    const int total = static_cast<int>(m_frames.size());
    bool valid = total >= kMinRoundFrames &&
        okCount * 100 >= total * 55 &&
        static_cast<int>(platOn.size()) >= 4 &&
        preMoveMax <= kMaxPreMovePx &&
        !onPts.empty() &&
        onPts.front().first <= kFirstPointMaxMs;

    double steady = 0.0;
    double gain = 0.0;
    if (valid) {
        steady = Median(platOn);
        gain = -steady / counts;
        valid = Mad(platOn, steady) <= kMaxPlateauMadPx &&
            std::abs(steady) >= kMinVisiblePx &&
            std::abs(Median(platOff)) <= kMaxOffAxisPx &&
            gain > 0.02 && gain < 10.0;
    }

    if (valid) {
        m_gainSamples[axis].push_back(gain);

        double lastZero = 0.0;
        double firstOne = -1.0;
        bool monotone = true;
        for (const auto& p : onPts) {
            const double n = p.second / steady;
            if (n < 0.5) {
                if (firstOne >= 0.0) {
                    monotone = false;
                    break;
                }
                lastZero = std::max(lastZero, p.first);
            }
            else if (firstOne < 0.0) {
                firstOne = p.first;
            }
        }
        if (monotone && firstOne >= 0.0 && firstOne > lastZero &&
            firstOne <= kMaxTauMs + kFirstPointMaxMs) {
            m_tauIntervals.push_back({ lastZero, firstOne });
        }
        ++m_roundsOk;
    }

    NextRound(captureTime);
}

void GmcProbe::NextRound(Clock::time_point captureTime) {
    ++m_roundIndex;
    m_frames.clear();
    if (m_roundIndex >= 2 * m_roundsPerAxis) {
        EmitResult();
        StopCalibration();
        return;
    }
    EnterSettle(captureTime);
}

void GmcProbe::EmitResult() {
    double axisGain[2] = { 0.0, 0.0 };
    for (int axis = 0; axis < 2; ++axis) {
        const std::vector<double>& samples = m_gainSamples[axis];
        if (static_cast<int>(samples.size()) < kMinGainSamples) {
            m_fail = Fail::kTooFewRounds;
            return;
        }
        const double med = Median(samples);
        if (med <= 0.0 || Mad(samples, med) > kMaxGainSpread * med) {
            m_fail = Fail::kGainInconsistent;
            return;
        }
        axisGain[axis] = med;
    }

    const int nTau = static_cast<int>(m_tauIntervals.size());
    if (nTau < std::max(4, m_roundsPerAxis)) {
        m_fail = Fail::kTooFewRounds;
        return;
    }

    std::vector<double> edges;
    edges.reserve(2 * nTau);
    for (const auto& iv : m_tauIntervals) {
        edges.push_back(iv.first);
        edges.push_back(iv.second);
    }
    std::sort(edges.begin(), edges.end());
    int bestCount = -1;
    double bestLo = 0.0;
    double bestHi = 0.0;
    for (std::size_t i = 0; i + 1 < edges.size(); ++i) {
        const double lo = edges[i];
        const double hi = edges[i + 1];
        if (hi <= lo) {
            continue;
        }
        const double mid = 0.5 * (lo + hi);
        int count = 0;
        for (const auto& iv : m_tauIntervals) {
            if (mid > iv.first && mid <= iv.second) {
                ++count;
            }
        }
        if (count > bestCount) {
            bestCount = count;
            bestLo = lo;
            bestHi = hi;
        }
        else if (count == bestCount && lo <= bestHi) {
            bestHi = hi;
        }
    }
    if (bestCount * 3 < nTau * 2) {
        m_fail = Fail::kLatencyInconsistent;
        return;
    }
    const double latency = 0.5 * (bestLo + bestHi);
    if (latency < 0.5 || latency > kMaxTauMs) {
        m_fail = Fail::kLatencyOutOfRange;
        return;
    }

    m_wbGainX = std::round(axisGain[0] * 1000.0) / 1000.0;
    m_wbGainY = std::round(axisGain[1] * 1000.0) / 1000.0;
    m_wbLatencyMs = std::round(latency * 100.0) / 100.0;
    m_hasWriteback = true;
}

bool GmcProbe::TakeCalibrationWriteback(
    double& latencyMs,
    double& gainX,
    double& gainY) {
    if (!m_hasWriteback) {
        return false;
    }
    m_hasWriteback = false;
    latencyMs = m_wbLatencyMs;
    gainX = m_wbGainX;
    gainY = m_wbGainY;
    return true;
}
