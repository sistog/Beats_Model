import os
import torchaudio
import torch
from tqdm import tqdm
import glob

# ======================
# 1. 参数配置
# ======================
DATA_ROOT = "wav_prj/v1/DeepShip"               # 原始音频根目录，包含 Cargo/, Passengership/...
SAVE_ROOT = "wav_prj/v1/DeepShip_16k_Segmented"  # 切分后音频的保存根目录（16k，3秒/段）
ORIGINAL_SR = 32000                             # 原始采样率（你的音频是这个）
TARGET_SR = 16000                               # 目标采样率：16kHz
SEGMENT_DURATION_SEC = 3.0                      # 每段 3 秒
SEGMENT_SAMPLES = int(SEGMENT_DURATION_SEC * TARGET_SR)  # 3秒对应的采样点数 = 48000

# 类别文件夹（根据你的实际目录调整，必须与 DATA_ROOT 下的文件夹一致）
CLASS_NAMES = ['Cargo', 'Passengership', 'Tanker', 'Tug']

# ======================
# 2. 切分并保存音频 segment 的函数
# ======================
def process_and_save_audio(audio_path, save_dir, class_name, target_sr=TARGET_SR):
    # 加载音频 [channels, samples] 或 [samples]
    waveform, sr = torchaudio.load(audio_path)

    # ✅ 只有原始采样率不是目标采样率时才重采样
    if sr != target_sr:
        resampler = torchaudio.transforms.Resample(orig_freq=sr, new_freq=target_sr)
        waveform = resampler(waveform)

    # 转为单声道（取第一个声道），并去除多余的维度 -> [T]
    if waveform.size(0) > 1:
        waveform = waveform[0:1, :]  # 取单声道
    waveform = waveform.squeeze(0)  # -> [T]

    total_samples = waveform.size(0)
    segments = []

    # 按 3 秒（48000 点）切分
    for seg_idx in range(0, total_samples, SEGMENT_SAMPLES):
        start = seg_idx
        end = start + SEGMENT_SAMPLES
        segment = waveform[start:end]

        # 如果不够 3 秒，补零
        if segment.size(0) < SEGMENT_SAMPLES:
            padded_segment = torch.zeros(SEGMENT_SAMPLES, dtype=segment.dtype)
            padded_segment[:segment.size(0)] = segment
            segment = padded_segment

        # 构造 segment 文件名，例如：ship001_seg001.wav
        base_name = os.path.splitext(os.path.basename(audio_path))[0]
        seg_filename = f"{base_name}_seg{seg_idx // SEGMENT_SAMPLES + 1:03d}.wav"
        seg_save_path = os.path.join(save_dir, seg_filename)

        # 保存为 WAV 文件，采样率为 16000
        torchaudio.save(seg_save_path, segment.unsqueeze(0), target_sr)  # [1, T]

        # 可选：打印保存信息
        # print(f"✅ Saved: {seg_save_path}")

def main():
    # 确保保存目录存在
    os.makedirs(SAVE_ROOT, exist_ok=True)

    for class_name in CLASS_NAMES:
        print(f"\n🔁 正在处理类别：{class_name}")

        # 原始音频目录
        src_dir = os.path.join(DATA_ROOT, class_name)
        # 目标保存目录
        dst_dir = os.path.join(SAVE_ROOT, class_name)
        os.makedirs(dst_dir, exist_ok=True)

        # 获取该类别下所有 .wav 文件
        audio_paths = glob.glob(os.path.join(src_dir, "*.wav"))

        if not audio_paths:
            print(f"⚠️ 类别 {class_name} 下未检测到 .wav 文件")
            continue

        print(f"📂 发现 {len(audio_paths)} 个音频文件，开始重采样 + 切分...")

        # 遍历每个音频，进行重采样 + 切分 + 保存
        for audio_path in tqdm(audio_paths, desc=f"Processing {class_name}"):
            process_and_save_audio(audio_path, dst_dir, class_name, target_sr=TARGET_SR)

    print("\n✅ 所有音频已重采样为 16kHz，并按 3 秒切分保存到：", SAVE_ROOT)

# ======================
# 3. 运行主函数
# ======================
if __name__ == "__main__":
    main()