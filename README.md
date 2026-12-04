# Crack Detection: 二分类识别与裂缝等级评估

本仓库整理自范智超的裂缝检测交接项目，并加入石缝负场景实验与可直接运行的串联入口。完整流程为：

```text
照片 → ResNet18 二分类（裂缝 / 非裂缝）
                    ├─ 非裂缝：停止，不进行等级评估
                    └─ 裂缝：U-Net 分割 → 宽度、长度、形态量化 → LV0–LV3 分级
```

石缝增强候选权重是**实验模型**，默认仍使用原二分类权重。原分割模型和分级规则保持不变。新增 [DamCrack 坝体裂缝样本整理与实验](experiments/README.md) 和 [Gemini 335 现场采集建议](docs/gemini335_field_capture.md)；公开坝体图片仅进入离线训练数据，不包含深度或 LV 等级标注。

## 快速运行

需要 Python 3.10+。安装与 PyTorch 兼容的运行环境后，在仓库根目录执行：

```bash
python -m pip install -r requirements.txt
python scripts/detect_and_grade.py path/to/photo.jpg
```

多张照片可连续传入。结果保存在 `outputs/results.json`，判为裂缝的照片另有 `*_mask_overlay.png` 分割叠加图。只运行二分类：

```bash
python scripts/predict_binary.py path/to/photo.jpg
```

比较石缝负场景实验权重：

```bash
python scripts/detect_and_grade.py --classifier models/classifier_stone_joints_experimental.pth path/to/photo.jpg
```

比较最新的 DamCrack 保守微调权重：

```bash
python scripts/detect_and_grade.py --classifier models/classifier_damcrack_conservative_experimental.pth path/to/photo.jpg
```

`results.json` 中的 `crack_detected` 是二分类结论。`grade_status=no_crack` 表示已在第一步停止；`grade_status=graded` 表示已完成分割与分级；`grade_status=ungradable_no_mask` 表示二分类阳性、但分割未得到可测区域，此时不会强行给出等级。等级 0 可以表示已检出的发丝级裂缝，需结合 `crack_detected` 理解。

可以通过 `--class-threshold`、`--min-hits` 和 `--seg-threshold` 控制推理阈值。默认值分别为 0.6、2 个命中窗口和 0.5，与交接实验的设置一致。

加入 `--detail-scan` 后，若照片在原扫描下未检出裂缝，程序可再按最长边 1536 像素扫描一次。该选项适合比较细裂缝检出和拼缝误报，使用同样的二分类阈值和窗口数要求。

### 机器狗机身遮挡过滤

Gemini 335 固定机位实拍图可启用预设地面区域。分割结果只在该区域内参与报警、测量和分级。

```bash
python scripts/detect_and_grade.py path/to/robot_frame.jpg --ground-profile configs/gemini335_b2w_ground.json
```

预设对应当前 B2-W 的 1920×1080 RGB 视角。相机位置或裁切变化后需重新核对多边形。轮架随姿态进入预设区域时，可通过 `--ground-mask path/to/ground.png` 传入与单张 RGB 同尺寸、同坐标的二值图，其中白色为可检测地面，黑色为遮挡或无效区域。两个选项同时使用时取交集。狗端接入时，在分级和绘制前调用 `crack_detection.ground.suppress_non_ground` 过滤分割结果。

启用过滤后，报警读取最终的 `crack_detected`。如果地面内没有裂缝候选，结果为 `false`。如果画面没有可检测地面，返回 `null` 和 `ungradable_no_visible_ground`。

### 机器狗版裂缝识别与分级

在机器狗上用采集到的 16:9 原始 RGB 照片验证新版。Jetson 需要与其运行环境匹配的 PyTorch 和 torchvision，以及 [依赖清单](requirements.txt) 中的其余库。

发布权重 `robot_component_verifier_full.pth` 复用同目录 `classifier_original.pth` 的冻结骨干。拷贝部署时将这两份权重和 `segmenter_original.pth` 一起放在 `models/`。

```bash
python3 scripts/detect_and_grade.py /path/to/robot_frame.png \
  --ground-profile configs/gemini335_b2w_ground.json \
  --joint-verifier models/robot_component_verifier_full.pth \
  --output outputs/robot
```

复核模型给出检测结论，原 U-Net 在复核支持的区域内提供分割测量。现场报警读取 `results.json` 中的 `crack_detected`，等级和分割图路径分别读取 `grade.level` 与 `mask_overlay`。`grade_status=ungradable_no_mask` 表示检测到候选，但该区域没有可测的 U-Net 掩膜。

接入常驻进程时，可以用 `crack_detection.joint_verifier.JointVerifier` 加载一次权重并调用 `predict(rgb, ground)`。`rgb` 为 `H×W×3` 的 RGB 数组，`ground` 为同尺寸的二维布尔有效地面掩膜。照片串联入口已经包含分割与分级。实时取流、事件上报和设备服务的启动由狗端程序接入。

训练使用 108 张人工标注照片和 100 张暂定无裂缝的现场照片。全量训练回放中，6 张机器狗裂缝照片全部检出并分级，100 张暂定无裂缝照片均未报警。按场景留出的开发实验仍有漏检。使用新现场照片检查误报和漏检；分级使用像素相对阈值，毫米宽度需另行标定。

训练入口见 `experiments/train_robot_joint_verifier.py` 和 `experiments/train_robot_component_verifier.py`。场景清单为 JSON 数组，每项包含 `name`、`split` 和 `ranges`，其中 `ranges` 由闭区间 `[首帧编号, 末帧编号]` 组成。全量重训先用 `--full-fit-proposals` 拟合上游，再将其权重传给复核训练的 `--proposal`，同时使用 `--full-fit-only`。

### 本机标注台

将拍摄的 `编号_Color.png` 放在数据集的 `有裂缝` 和 `无裂缝` 子目录中，编号在两个目录间保持唯一。目录名作为界面提示，最终结论由使用者选择。启动后可在原图上描出裂缝、正常拼缝和存疑线。

```bash
python tools/gemini_annotator/serve.py --dataset "path/to/capture" --open
```

浏览器地址为 `http://127.0.0.1:8765/`。标注按数据集目录保存在本机 `tools/gemini_annotator/data/`，也可通过 `--save-path` 指定已有记录或新的保存文件。页面支持继续标注和导出原图像素坐标 JSON。训练脚本及历史实验的输入说明见 [实验记录](experiments/README.md)。

### 等级与标定

`grade.py` 使用分割掩膜的 95 分位裂缝宽度，并结合范围与形态给出 0–3 级及处置描述。**未提供相机标定时，等级使用工作图像上的像素相对阈值**，不能作为实际毫米宽度或正式工程安全结论。若已知缩放到工作图像后对应的毫米/像素比，可传入 `--mm-per-px`；默认工作图像长边为 480 像素。`--dam-mode` 需要额外确认坝轴方向，可配合 `--dam-axis-deg` 使用。

## 模型与验证

| 权重 | 作用 | 状态 |
|---|---|---|
| `models/classifier_original.pth` | ResNet18 二分类 | 默认 |
| `models/segmenter_original.pth` | U-Net 裂缝分割 | 默认 |
| `models/classifier_stone_joints_experimental.pth` | 石砌体/砂浆缝负样本微调 | 实验候选，不默认启用 |
| `models/classifier_damcrack_conservative_experimental.pth` | 加入坝体裂缝正样本的保守微调 | 最新实验候选，不默认启用 |
| `models/robot_component_verifier_full.pth` | 机器狗实拍裂缝定位与拼缝复核 | 通过 `--joint-verifier` 启用 |

原交接包记录的分类 patch 测试准确率为 99.03%（1,134 张），分割测试 IoU 为 0.555、Dice 为 0.714；见 `models/*_archived_metrics.json`。跨场景效果低于同源 patch 测试。对交接包的 23 张现场照片，原二分类模型检出 12/14 张人工标注裂缝，同时误报 3/9 张负照片；实验候选检出 13/14，误报仍为 3/9。现场样本量很小，等级预测也依赖二分类和分割两步的正确性。详见 [实验记录](experiments/README.md)。

整条串联流程已在本地对 23 张现场照片运行。候选分类器判阳性的 16 张照片，其 LV 等级均与交接包原有 `auto_grade_real.json` 相同；其余照片不进入等级评估。测试照片和生成图因来源、隐私及体积考虑未上传。

## 仓库结构

- `crack_detection/`：二分类扫描、U-Net 分割、量化与分级流程。
- `scripts/`：可直接运行的推理入口。
- `models/`：两个原模型和两个明确标注的实验候选；见 [模型说明](models/README.md)。
- `experiments/`：石缝和坝体裂缝实验代码、指标与数据来源说明。公开数据需从原始来源取得。
- `legacy/scripts/`：交接包原始研究脚本，保留训练历史；其中目录假设依赖原交接包，不作为新仓库的运行入口。

原交接包未附可确认的统一开源许可证。这里保留其作者归属，也没有替原始代码、模型或第三方数据声明新的许可。对外再分发或商用前应确认相应权利。
