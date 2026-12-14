#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace ya {

/**
 * NDI 画面接收(双机作战: 主机推 NDI → 本机直收)。
 *
 * 与 capture/FrameSource 的 ycap 后端(dxgi/wgc/gdi)并列, 作为第四种采集后端。
 *
 * 模型差异: ycap 是"同步抓取", 而 NDI 是"异步推流"。
 * 本类用后台线程持续收帧并覆盖写入"最新帧槽位", fetch() 只取当前最新帧 ——
 * 这样对上层完全透明, FrameSource::grab() 的语义不变。
 *
 * 线程安全: open/close/fetch 可从不同线程调用。
 *
 * 依赖: NDI SDK 头 + NDI Runtime DLL。未编译 SDK 时 open() 恒失败并给出
 * last_error(), 不影响 dxgi/wgc/gdi 常规采集。
 * 运行时通过 NDIlib_v5_load() 动态取函数表, 不链接 .lib。
 */
class NdiCapture {
public:
    /// 编译期是否带 NDI 支持(CMake 选项 ENABLE_NDI)
    static bool is_compiled_in();

    /// 枚举网络可见的 NDI 源名。未编译/无 Runtime 时返回空
    static std::vector<std::string> list_sources();

    NdiCapture();
    ~NdiCapture();

    NdiCapture(const NdiCapture&) = delete;
    NdiCapture& operator=(const NdiCapture&) = delete;

    /**
     * 开始接收。
     * @param source_name 源名; 留空则自动连第一个发现的源
     * @return 成功后后台线程持续更新最新帧
     */
    bool open(const std::string& source_name);
    void close();
    bool is_open() const;

    /**
     * 取当前最新帧(BGR8 紧密排列)。
     * @param frame_seq 输出该帧的序号; 调用方可据此判断是否是新帧
     * @return 尚无帧时返回 false
     */
    bool fetch(std::vector<uint8_t>& bgr, int& w, int& h, int64_t& pts_ns,
               uint64_t* frame_seq = nullptr);

    double fps() const;
    uint64_t received_frames() const;
    int width() const;
    int height() const;
    const std::string& last_error() const;
    const std::string& connected_source() const;

private:
    void thread_func(std::string source_name);

    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ya
