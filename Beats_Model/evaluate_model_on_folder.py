import os
import torch
import torchaudio
from torch.nn.functional import softmax
from tqdm import tqdm
import argparse
import glob

# ======================
# 1. 参数设置
# ======================
parser = argparse.ArgumentParser()
parser.add_argument("--model_ckpt", type=str, default="wav_prj/v1/Beats_Model/my_trained_model.ckpt" , help="训练好的模型 checkpoint 路径，如：wav_prj/v1/Beats_Model/my_trained_model.ckpt")
parser.add_argument("--audio_root", type=str, default="wav_prj/v1/DeepShip_16k_Segmented/", help="要检测的音频文件夹根目录，如：wav_prj/v1/TestSet/")
parser.add_argument("--target_sr", type=int, default=16000, help="目标采样率，一般为 16000")
parser.add_argument("--segment_duration", type=float, default=3.0, help="切分时长（秒），如 3.0 秒")
args = parser.parse_args()

MODEL_CKPT = args.model_ckpt
AUDIO_ROOT = args.audio_root
SAMPLE_RATE = args.target_sr
SEGMENT_DURATION_SEC = args.segment_duration
SEGMENT_SAMPLES = int(SEGMENT_DURATION_SEC * SAMPLE_RATE)  # 比如 3秒 = 48000

# 类别顺序必须与训练时一致！
CLASS_NAMES = ['Cargo', 'Passengership', 'Tanker', 'Tug']
CLASS_TO_IDX = {cls: idx for idx, cls in enumerate(CLASS_NAMES)}
IDX_TO_CLASS = {idx: cls for idx, cls in enumerate(CLASS_NAMES)}

# ======================
# 2. 加载训练好的模型
# ======================
from Beats_Transfer import BEATsTransferLearningModel  # 替换为你的模型文件路径

model = BEATsTransferLearningModel.load_from_checkpoint(
    checkpoint_path=MODEL_CKPT,
    num_target_classes=4,
    model_path="wav_prj/v1/Beats_Model/model/BEATs_iter3_plus_AS2M.pt",  # 和训练时一致
    lr=1e-3,  # 无关紧要，不会训练
    ft_entire_network=False,
)
model.eval()  # 切换到评估模式
print("[INFO] 模型加载完成 ✅")

# ======================
# 3. 音频预处理与预测函数
# ======================
def preprocess_and_predict(audio_path, model, target_sr, segment_samples):
    # 加载音频
    waveform, sr = torchaudio.load(audio_path)

    # 重采样
    if sr != target_sr:
        resampler = torchaudio.transforms.Resample(orig_freq=sr, new_freq=target_sr)
        waveform = resampler(waveform)

    # 转为单声道
    if waveform.size(0) > 1:
        waveform = waveform[0:1, :]
    waveform = waveform.squeeze(0)  # [T]

    segments = []
    # 切分成多个 segment
    for start in range(0, len(waveform), segment_samples):
        end = start + segment_samples
        segment = waveform[start:end]

        if segment.size(0) < segment_samples:
            # 补零
            padded = torch.zeros(segment_samples, dtype=segment.dtype)
            padded[:segment.size(0)] = segment
            segment = padded

        segments.append(segment)

    # 对每个 segment 做预测，这里简单取第一个 segment 的结果（也可投票）
    if not segments:
        return None, None  # 无效音频

    first_segment = segments[0]  # 取第一个 segment 作为代表（可改进为投票）
    segment_tensor = first_segment.unsqueeze(0)  # [1, 48000]

    with torch.no_grad():
        logits = model(segment_tensor)  # [1, 4]
        probs = softmax(logits, dim=1)  # [1, 4]
        pred_idx = torch.argmax(probs, dim=1).item()  # 0~3
        confidence = probs[0, pred_idx].item()
        predicted_class = IDX_TO_CLASS[pred_idx]

    return predicted_class, confidence

# ======================
# 4. 遍历文件夹，统计预测结果
# ======================
def evaluate_on_folder(audio_root, class_to_idx):
    correct = 0
    total = 0

    errorpath_list = []

    for class_name in CLASS_NAMES:  # 假定文件夹结构是按类别分的
        class_dir = os.path.join(audio_root, class_name)
        if not os.path.isdir(class_dir):
            continue

        print(f"\n🔍 正在评估类别：{class_name}")
        audio_paths = glob.glob(os.path.join(class_dir, "*.wav"))

        

        for audio_path in tqdm(audio_paths, desc=f"Processing {class_name}"):
            true_label = class_to_idx[class_name]  # 真实类别的 idx
            pred_class, confidence = preprocess_and_predict(audio_path, model, SAMPLE_RATE, SEGMENT_SAMPLES)

            if pred_class is None:
                print(f"⚠️ 跳过无效音频：{audio_path}")
                continue

            pred_idx = CLASS_TO_IDX[pred_class]  # 预测类别对应的 idx
            total += 1

            if pred_idx == true_label:
                correct += 1
                print(f"✅ 正确: {audio_path} | 预测: {pred_class} | 真实: {class_name} | 置信度: {confidence:.2f}")
            else:
                errorpath_list.append(audio_path)
                print(f"❌ 错误: {audio_path} | 预测: {pred_class} | 真实: {class_name} | 置信度: {confidence:.2f}")

    # 计算总体准确率
    if total > 0:
        accuracy = correct / total
        print(f"\n🎯 总体分类准确率：{correct}/{total} = {accuracy:.2%}")
        print("错误样本列表：")
        for err_path in errorpath_list:
            print(err_path)
    else:
        print("⚠️ 没有有效的音频文件用于评估")

# ======================
# 5. 主函数
# ======================
if __name__ == "__main__":
    evaluate_on_folder(AUDIO_ROOT, CLASS_TO_IDX)