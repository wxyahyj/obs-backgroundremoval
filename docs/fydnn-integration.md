# fydnn 可选推理后端接入记录

日期：2026-12-28。原始输入：`E:\下载\fydnn-0.1.0bate.7z`（SHA-256 `0D5FFC99AECC300B6735EA8AC4D0017FF460D98E9AFEB8ACDCC686251BB14E46`）。

## 1. 结论

**适配成功，定位为可选实验后端。默认仍为 ONNX Runtime。**

- 当前活动模型 `D:\AI\cs2j0x1tf2x3t.onnx` 成功转成 `.fymf`，在 RTX 4060 / Vulkan 1.4 上正常装载与推理，非空输出与 ONNX Runtime CPU 数值一致，真实样例图的最终框一致。
- OBS 里已实际加载 fymf、对实时画面连续推理；新模型对象实现了现有 `IYoloModel`，复用原 `ModelYOLO` 预处理/解码。
- fydnn 自身没有 OBS GPU 纹理互操作，接入路径是 CPU 预处理 → Vulkan 主机可见缓冲 → 同步 → FP32 读回 → 原解码。它可替代部分模型前向计算，不能替代当前 DirectML/CUDA/TensorRT 纹理快速路径。
- 本机默认 OBS 场景原本是 DirectML 纹理推理，日志约 1.8–2.5 ms/帧；fydnn 在 OBS 端到端约 3.39 ms 平均值（6501 帧含首帧预热；稳态单次多数 1.6–2.7 ms）。所以虽比 ORT CPU 前向快很多，**没有超过当前 DML 纹理路径，不设为默认**。
- fydnn 为预编译引擎，只有 Vulkan 执行器、无 CPU 回退，私有 `.fymf` 需要离线转换；归档没有引擎源码/许可文件。外部再分发前需要确认许可；当前只做本地可选集成。

## 2. 引入与构建隔离

只抽取到 `third_party/fydnn/`：

- `include/fy/` 20 个头文件；
- `lib/fy_engine.lib`（MD，原包中大小 59,309,312 字节）；
- `lib/vulkan-1.lib`；
- `tools/onnx2fymf.exe`；
- `MANIFEST.json` 记录每个抽取文件的归档路径、大小、SHA-256。

未引入附带的 OpenCV 4.9、旧 Debug/Release 构建目录、obj/tlog/EXE/PDB。原压缩包和原 `.onnx` 均未改。

工具链事实：主插件是 v143 / C++17 / Release `/MD`；fydnn 头文件使用 `std::span` 等 C++20 特性，附带库由 v145 生成。没有升级整个 OBS 目标，而是：

1. `tools/fydnn_bridge/fydnn_bridge.cpp` + `FydnnBridgeApi.h` 编成独立 `fydnn_bridge.dll`（C++20 / `/MD`，本机 VC 14.51 编译器，静态链入 fy_engine）。
2. 主插件的 `src/models/FydnnModel.*` 仍由原 v143 / C++17 编译，只按需 `LoadLibraryW` 同目录 `fydnn_bridge.dll` 并调用纯 C ABI。
3. 默认 ONNX Runtime 启动路径不会加载桥接 DLL；OBS 插件目录扫描会打印“Skipping module ... not an OBS plugin”，这是文件名 DLL 的扫描提示，不影响插件加载。

构建：

```powershell
cmd /c E:\obs-heji\obs-backgroundremoval\tools\fydnn_bridge\build_bridge.bat
cmd /c E:\obs-heji\obs-backgroundremoval\tools\fydnn_probe\build_probe.bat
```

桥接输出 `artifacts/fydnn-bridge/fydnn_bridge.dll`；主插件仍用现有 `build_x64_trt/obs-backgroundremoval.vcxproj` 构建。`CMakeLists.txt` 也已加入 `src/models/FydnnModel.cpp`，原 vcxproj 同步加入了该文件，自动生成的 filters 未改。

## 3. 模型转换

转换器参数：`onnx2fymf.exe <source.onnx> <output.fymf>`。

| 源模型（均位于 `D:\AI`） | 输出 `artifacts/fydnn` | 输出大小 | 结果 |
|---|---|---:|---|
| `cs2j0x1tf2x3t.onnx`，opset 13、245 节点 | `cs2j0x1tf2x3t.fymf` | 7,406,358 | 成功；主输入 [1,3,320,320] FP32；主输出 [1,6300,9] FP32，另有 3 个辅助头 |
| `cs2j0x1tf2x3t_fp16.onnx`，363 节点 | `cs2j0x1tf2x3t_fp16.fymf` | 3,836,634 | 成功；输入/输出 FP16，形状同上 |
| `aimlab_320_V8n.onnx`，opset 12、234 节点 | `aimlab_320_V8n.fymf` | 12,325,858 | 成功；输入 [1,3,320,320] FP32，输出 [1,5,2100] FP32 |

转换器日志还显示其内部把 opset 升级为 18、保存常量。当前只验证了上述模型，不代表任意 ONNX 都能转换/执行；新模型应先跑探针，观察 `engine.load()` 报出的缺算子。

## 4. 探针与数值门禁

工具 `artifacts/fydnn-probe/fydnn_probe.exe`：Vulkan 打开、模型装载、输入输出 dtype/shape、每个节点实际 kernel、内存规划、同步计时；`--save-input` / `--input` 可校验同一输入，`--output` 保存主输出 FP32。

cs2 FP32 探测（RTX 4060 Laptop，Vulkan loader 1.4.341，驱动 610.88）：

- 设备打开约 135.5 ms，图装载约 46.6 ms；输入 [1,3,320,320] FP32；输出 4 个但只绑定主输出。
- 图优化为 116 节点；实际 Vulkan kernel 含 conv 的 im2col/wino/pointwise 族、sigmoid、silu、add、mul、sub、maxpool2d、concat、split、reshape、transpose、upsample_concat。
- 内存规划：activations 5,065,216 B，workspace 0，peak 2,457,600 B（fydnn 自报，非整进程）。
- 100 次预热后计时：平均 **0.713 ms**，p50 **0.649 ms**，p95 **1.021 ms**；此处仅 fydnn `run()+sync`，不含 Python/C++ 图像预处理与输出读回。
- FP16 模型首个 50 次 run 平均 1.167 ms、p50 0.931 ms；后续单批平均约 0.428 ms，存在预热/频率差异，不能当稳定端到端指标。V8n FP32 首个 50 次平均约 0.928 ms。

### 4.1 当前活动模型 FP32

同一合成 FP32 输入（307,200 个元素，保存于 `input-synthetic.f32`）：

- fydnn raw vs ORT 1.17 CPU（4 intra threads）：max_abs **4.8828125e-04**、mean_abs 4.84e-06、cosine **0.9999999999999889**。
- ORT CPU 50 次 run 平均 **5.567 ms**、p50 **5.603 ms**。相同“裸前向”口径下 fydnn 约快 7–8 倍；这不等同于 OBS 实拍加速倍数。
- 模型完整辅助头形状也匹配 `[1,3,40,40,9]`、`[1,3,20,20,9]`、`[1,3,10,10,9]`，不是静默截断了图输出。

### 4.2 FP16 与 V8n

- cs2 FP16：与 ORT CPU F16 同输入比较，max_abs 0.625、mean_abs 0.00658、cosine **0.9999999706**。绝对 max 较大是 FP16 量化精度和原始输出量级达 300+ 的共同结果，不是布局错位；未把它升为默认模型。
- aimlab V8n：fydnn 成功装载运行，输出 10,500 float 全有限。旧 ORT 1.17 拒绝该模型 IR version 10，因此未用旧 Python 运行时作数值对比；只确认 fydnn 可装载，正式数值门禁采用活动模型 cs2 FP32。

### 4.3 真实样例图

从原归档抽取其 `1.png` 到 `artifacts/fydnn-probe/sample.png`。按当前 `ModelYOLO::letterbox` 的缩放/填充选择相同规则生成 `input-real.f32`（416² 游戏截图 → 320²，BGR→RGB，CHW /255），fydnn 与 ORT 使用这份完全相同输入：

- raw max_abs **2.593994e-04**，mean_abs 3.80e-06，cosine **0.9999999999999933**。
- 用相同 v5 行格式解码 + 同类 NMS（conf 0.25 / IoU 0.45）：各 2 个框，类别一致，IoU 分别为 **0.99999978 / 0.99999952**，分数差 <1e-6。阈值 0.5 时各 1 个框，IoU 0.99999978。
- 原图只是一张归档自带样例（416×416），不是当前用户游戏实拍；真实实拍效果未作游戏内验证，也不触碰游戏进程。

## 5. OBS 集成

### 5.1 代码

- `src/yolo-detector-filter.cpp` 真正内联定义的 `yolo_detector_filter` 新增 `inferenceBackend`（默认 `"onnxruntime"`）；模型属性新增“推理后端”下拉，选择 fydnn 时创建 `FydnnModel`，改选 ONNX Runtime 时创建原 `ModelYOLO`。`needModelUpdate` 包含后端名。
- 选 fydnn 时即使旧场景保存了 GPU 纹理开关，也强制该实例禁用它并记日志；fydnn 输出不会走 DML/TrtDirect。
- `src/models/FydnnModel.*`：实现 `IYoloModel`；同目录动态装载桥、固定 NCHW 输入检查、输入输出 dtype 检查、出错返回空结果并记录 `fydnn_bridge_error`、自有端到端延迟统计。仅 Windows 编译。
- `src/models/ModelYOLO.*`：新增三个外部 codec 钩子 `configureExternalCodec`、`preprocessForExternalBackend`、`decodeExternalOutput`；直接复用现有 `letterbox/preprocessInput/detectOutputLayoutFromShape/postprocessYOLOv5/v8/v11/end2end/NMS`。没有新建第二套解码器，也没有改 ORT `doInference` 原有代码路径。配置时传入全部输出形状，保留 v5 辅助头消歧逻辑。
- `tools/fydnn_bridge/`：纯 C ABI。接收插件给的 FP32 CHW、内部按需转 FP16 写入 Vulkan host-visible input binding；`run` 同步后把主输出转 FP32 写回；可返回主/辅助输出形状、错误文本。session 用互斥保护，仅单次推理；模型重载创建新 `FydnnModel`，旧对象由过滤器现有 `shared_ptr`/model lock 生命周期管理。
- `.fymf` 固定输入尺寸；UI 改“输入分辨率”不会改造模型图，fydnn 会警告/保持 fymf 原生形状；后端切换/重新装载才重新读模型。
- 类别名：桥接公开 API 不暴露 fymf 类别名字典，当前沿用现有模型类别数字和解码器默认；通过 `loadClassNames(namesFile)` 仍能加载外名。不要把 fydnn 接入描述成已迁移类别名 metadata。

### 5.2 实机结果

主插件构建输出（最终源码重建）`build_x64_trt/RelWithDebInfo/obs-backgroundremoval.dll`：

- 大小 4,851,712 字节，SHA-256 `78B1ADE609293C48EE43F93E879ACA9BD12EC834DD5FAB245624C59AEFFB5280`。
- 桥接 `artifacts/fydnn-bridge/fydnn_bridge.dll`：10,533,376 字节，SHA-256 `BF99E45DE841445178D7047EBBD61C84722E3E936788B760C7CD8613D7E30789`。

**默认 ORT 回归**：部署首个功能等价构建 `8973166FF9F5E9977D27F6B9417E9F1C10D0757F2417D63C50D5049F9301BFAC`，启动 `trt_test`；日志显示 backend=onnxruntime/device=dml、Model loaded successfully、DML texture inference 持续运行约 1.8–2.5 ms，没有 fydnn 加载。该二进制与最终重建的差别只在 FydnnModel 的日志计数成员（避免跨实例静态计数）；未改 ORT/模型/解码逻辑。

**fydnn 启动验证**：因桌面另有活跃 OBS 实例，使用独立 `fydnn_test` profile/collection 和 `--multi`，场景仅把 YOLO 过滤器模型改为 `artifacts/fydnn/cs2j0x1tf2x3t.fymf`、backend=fydnn、禁纹理开关。真实日志：

```text
[YOLO Filter] Loading new model: .../cs2j0x1tf2x3t.fymf (backend: fydnn, device: dml)
[ModelYOLO] External codec configured: input=320x320 primary=[1,6300,9] nc=4
[FydnnModel] Loaded Vulkan backend: input=320x320 dtype=FP32 outputs=4 primary_elems=56700
[YOLO Filter] Model loaded successfully
[YOLO Detector] Async inference thread started (4-buffer mode)
[FydnnModel] Vulkan end-to-end ... frames=6501 detections=2
```

连续跑过至少 6501 帧（OBS 日志统计），检测数随实时桌面变化，无崩溃/无错误返回；端到端平均约 3.39 ms（包含首帧预热 28.6ms、最大约 31.9ms；稳态最后几批多数 1.6–2.7ms）。“端到端”在 FydnnModel 内是预处理+提交同步+读回+解码，不含 OBS 抓屏、结果后续控制/绘制。与默认 DML 纹理日志不是完全相同边界，但方向明确：fydnn 没显示出超过默认 DML 的总延迟优势，故保持可选且默认关闭。

UI 方面已验证后端下拉可出现“fydnn Vulkan（实验，需 .fymf）”、后端变化会触发重载；选 fydnn 但路径仍是 `.onnx` 时给出明确错误并停止该模型推理，不静默改写路径。最终双向切换的完整图形界面操作受共享桌面输入竞争影响，未作为独立自动化测试项；启动时 ORT 默认与 fydnn 可选两条路径各自实跑成功。

## 6. 使用

1. 保留默认场景：推理后端选“ONNX Runtime（默认）”，模型路径保持 `.onnx`，行为与之前相同。
2. 使用 fydnn：
   - 离线执行 `third_party/fydnn/tools/onnx2fymf.exe D:\AI\某模型.onnx <绝对路径>\某模型.fymf`；
   - 确认 `artifacts/fydnn-bridge/fydnn_bridge.dll` 与主插件 `obs-backgroundremoval.dll` 放在同一 `obs-plugins\64bit` 目录；
   - OBS 重启后把“推理后端”切到 fydnn，把模型路径选成转换后的 `.fymf`，关闭 GPU 纹理推理（即使不关代码也会强制关闭）。
3. 需要更高速度的现有 DML 纹理路径时：后端切回 ONNX Runtime、路径选 `.onnx`，按需要开启 GPU 纹理推理。若 fydnn 模型不兼容或设备不可用，它不会修改原 ONNX；回到 ORT 即可。
4. 仅想测模型兼容性：运行探针 `artifacts/fydnn-probe/fydnn_probe.exe <model.fymf> --iters 100`。

## 7. 回滚与边界

- 原部署主插件备份：`artifacts/fydnn-backup/obs-backgroundremoval.B87BDF7E.dll`，4,827,648 字节，SHA-256 `B87BDF7EC2BCEA4CA12D5F570AFC2215DDAAB5B7AA39355877761448F2CD2BAD`。回滚时关 OBS，把该备份复制回部署目录 `obs-backgroundremoval.dll`，可移除 `fydnn_bridge.dll`，不动其他插件。
- 测试前场景备份：`artifacts/fydnn-backup/trt_test.before_fydnn.json`；恢复用的干净 ORT 配置：`artifacts/fydnn-backup/trt_test.restore_ort.json`（cs2 ONNX、backend=onnxruntime、device=dml、纹理开关=true）。独立 fydnn_test profile/场景已移除。截至交付，共享桌面另有一个运行中的 OBS 实例仍持有 `trt_test`，其保存的场景是本轮 UI 测试改成的临时 fymf/fydnn 路径；未强行结束该实例，也未在它运行时改场景文件。等它关闭后再用恢复文件覆盖 `%APPDATA%\obs-studio\basic\scenes\trt_test.json` 即可恢复原默认显示；新安装或新建滤镜的代码默认值本来就是 ONNX Runtime。
- 本次未修改任何原有控制器、标定、跟踪算法；fydnn 只替换检测前向。未验证 fydnn 的 FP16 作为 OBS 默认模型，也未声称支持动态 shape、批处理、多输入、DirectML/TensorRT 或 OBS 纹理零拷贝。
- OBS 当前存在另一个长期运行实例时 DLL 会被锁；最终源码重建已成功生成新的二进制，部署同步需等该实例退出。已部署且实际通过上述默认 ORT/fydnn 运行的是前一功能等价构建，不能把未部署的最终 hash 写成正在运行。
