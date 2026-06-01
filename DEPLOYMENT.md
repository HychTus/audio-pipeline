# FOA SELD 云端部署与运行说明

这个目录已经基于 `external/DCASE2024_seld_baseline` 增加了一个直接面向 FOA wav 的推理入口：

```bash
python run_seld.py /path/to/foa.wav --output-dir outputs/seld
```

输入必须是 4 通道 FOA 音频，支持 `.wav`、`.opus`、`.flac`、`.ogg`、`.m4a`。脚本会重采样到 baseline 使用的 24 kHz，抽取 log-mel + FOA intensity vector 特征，加载 `3_1_dev_split0_multiaccdoa_foa_model.h5`，并输出两类结果：

- `<clip>.dcase.csv`：DCASE 风格逐帧结果，格式为 `frame,class_index,source_id,x,y,z,distance`，帧移 100 ms。
- `<clip>.timeline.json`：面向清洗和半自动打标的格式化结果，按声源轨迹聚合事件，并保留 `spatial_timeline` 和 `sector_timeline`。移动声源不会被压成单个方向。

## 推荐云端环境

GPU 不是硬要求，但批量跑 YouTube clip 时建议使用 NVIDIA T4/L4/A10 级别实例。推荐：

- Ubuntu 22.04
- Python 3.10
- CUDA 12.x + PyTorch 2.2 或更新版本
- 至少 16 GB RAM
- ffmpeg，用于解码 `.opus` 等压缩音频

## 部署步骤

```bash
git clone <your-repo-url> audio-pipeline
cd audio-pipeline

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip

sudo apt-get update
sudo apt-get install -y ffmpeg

# GPU 机器建议先按云厂商 CUDA 版本安装 PyTorch，例如：
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# 再装其余依赖
pip install -r requirements.txt
```

如果是 CPU 环境，可以直接：

```bash
pip install -r requirements.txt
```

确认权重文件存在：

```bash
ls external/DCASE2024_seld_baseline/3_1_dev_split0_multiaccdoa_foa_model.h5
```

## 单文件推理

```bash
python run_seld.py /data/clips/vid123_000150_000155.foa.opus \
  --output-dir /data/seld_outputs \
  --device auto \
  --write-frame-jsonl
```

如果你在云端也跑过 DCASE 的 `batch_feature_extraction.py`，并保存了 FOA 的全局 scaler，例如 `foa_wts`，建议推理时传入：

```bash
python run_seld.py /data/clips/vid123_000150_000155.foa.opus \
  --output-dir /data/seld_outputs \
  --normalizer /data/DCASE2024_SELD_dataset/seld_feat_label/foa_wts
```

如果不传 `--normalizer`，脚本会使用单文件标准化；这适合先跑通流程，但模型分数通常不如使用训练集全局 scaler 稳定。

## 批量推理

`run_seld.py` 支持输入目录，会递归查找 `.wav`、`.opus`、`.flac`、`.ogg`、`.m4a`：

```bash
python run_seld.py /data/foa_clips \
  --output-dir /data/seld_outputs \
  --device cuda
```

## 输出字段说明

`timeline.json` 中每个事件包含：

- `start` / `end`：事件时间段，单位秒。
- `event_label`：DCASE/STARSS 13 类事件标签。
- `source_id`：脚本根据连续空间轨迹分配的文件内声源 ID。
- `motion`：根据方向变化粗分为 `static` 或 `moving`。
- `sector_timeline`：离散空间扇区随时间变化，例如 `front_left -> left`。
- `spatial_timeline`：100 ms 粒度的连续方位轨迹，包括 `azimuth`、`elevation`、`distance`、`sector`、`activity`。

这份 JSON 更适合接入你文档里的“预标注包”：事件层负责时间，`spatial_timeline` 提供 FOA 空间证据，后续再与视频 instance tube 和 soundingness 分数融合。

## 常用参数

```bash
--activity-threshold 0.5
```

控制 ACCDOA 向量范数的激活阈值。更低会提高召回，但误检也会更多。

```bash
--association-angle-threshold 35
```

控制相邻帧检测被合成同一条空间时间线的最大角度差。移动较快的声源可以调到 `45`。

```bash
--min-event-frames 2
```

控制最短事件长度。默认至少 200 ms，避免单帧噪声进入证据包。

## 注意事项

当前模型是 DCASE2024/STARSS23 baseline，类别空间固定为 13 类。YouTube 开放域音频会出现大量类外事件，因此结果应作为“空间和事件候选证据”，不应直接当最终真值。对于你的半自动打标流程，建议把 `timeline.json` 作为空间证据层，再由人工结合视频实例、AV soundingness 和事件边界裁决。
