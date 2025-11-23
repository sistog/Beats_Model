import torch
import torchaudio
import os
from Beats_Transfer import BEATsTransferLearningModel  

checkpoint_path = "wav_prj/v1/Beats_Model/my_trained_model.ckpt"  # 替换为你的模型路径
model = BEATsTransferLearningModel.load_from_checkpoint(
    checkpoint_path=checkpoint_path,
    num_target_classes=4,  # 类别数需与训练时一致
    model_path="wav_prj/v1/Beats_Model/model/BEATs_iter3_plus_AS2M.pt",  # 你的 BEATs 预训练模型路径！
    lr = 1e-3,
    ft_entire_network=False,  # 是否微调整个 BEATs，建议先 False
)

model.eval()
print("模型加载完成，准备进行单音频预测。")

def process_audio(audio_path, target_sr=16000, segment_duration_sec=3):
    waveform, sr = torchaudio.load(audio_path)

    if sr != target_sr:
        resampler = torchaudio.transforms.Resample(orig_freq=sr, new_freq=target_sr)
        waveform = resampler(waveform)
    if waveform.size(0) > 1:
        waveform = waveform[0:1, :]  # 取第一个声道
    waveform = waveform.squeeze(0)  # [num_samples]

    segment_samples = int(segment_duration_sec * target_sr)
    segments = []

    for start in range(0, len(waveform), segment_samples):
        end = start + segment_samples
        segment = waveform[start:end]
        if segment.size(0) < segment_samples:
            padded = torch.zeros(segment_samples, dtype=segment.dtype)
            padded[:segment.size(0)] = segment
            segment = padded

        segments.append(segment)  # [1, segment_samples]
    
    return segments

def predict_audio_class(audio_segments, model):
    class_names = ['Cargo', 'Passengership', 'Tanker', 'Tug']  # 与训练时类别一致
    predictions = []
    
    with torch.no_grad():
        for segment in audio_segments:
            segment_tensor = segment.unsqueeze(0)  # [1, num_samples]
            logits = model(segment_tensor)
            probs = torch.softmax(logits, dim=1)
            pred_idx = torch.argmax(probs, dim=1).item()
            pred_class = class_names[pred_idx]
            confidence = probs[0, pred_idx].item()
            predictions.append((pred_class, confidence))

        if predictions:
            return predictions[0]
        else:
            return "Unknown", 0.0
        
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--audio_path", type=str, required=True, help="Path to the audio file for prediction")
    args = parser.parse_args()

    audio_path = args.audio_path
    

    if not os.path.isfile(audio_path):
        print(f"错误：音频文件 '{audio_path}' 不存在！")
    else:
        print(f"正在处理音频文件：{audio_path}")
        segments = process_audio(audio_path,target_sr=16000, segment_duration_sec=3)

        if not segments:
            print("音频文件过短，无法进行预测。")
        else:
            predicted_class, confidence = predict_audio_class(segments, model)
            print(f"预测类别：{predicted_class}，置信度：{confidence:.4f}")
