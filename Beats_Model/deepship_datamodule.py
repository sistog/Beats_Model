import os
import torch
from torch.utils.data import Dataset,DataLoader
import torchaudio
from pytorch_lightning import LightningDataModule
from sklearn.model_selection import train_test_split
from glob import glob

class DeepshipAudioDataset(Dataset):
    def __init__(self, segments):
        """
        segments: List of tuples (segment_tensor, label_idx)
        """
        self.segments = segments

    def __len__(self):
        return len(self.segments)

    def __getitem__(self, idx):
        segment, label = self.segments[idx]
        return torch.tensor(segment, dtype=torch.float32), torch.tensor(label, dtype=torch.long)
    
class DeepshipAudioDataModule(LightningDataModule):
    def __init__(
        self,
        data_root="wav_prj/v1/wav_prj/DeepShip",
        batch_size=16,
        num_workers=4,
        sample_rate=16000,
        train_ratio=0.2,
        val_ratio=0.40,
        test_ratio=0.40,
    ):
        super().__init__()
        self.data_root = data_root
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.sample_rate = sample_rate
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio

        assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-3, "Ratios must sum to 1.0"
        self.segment_duration_sec = 3.0  # 每个 segment 是 3 秒
        self.segment_samples = int(self.segment_duration_sec * self.sample_rate)  # 3s = 48000

    def prepare_data(self):
        pass

    def setup(self, stage=None):
        # 1. 获取所有类别
        class_folders = ['Cargo', 'Passengership', 'Tanker', 'Tug']  # 与你的实际类别目录一致
        self.class_names = class_folders
        self.num_classes = len(self.class_names)

        print(f"🔍 发现 {self.num_classes} 个类别：{self.class_names}")

        # 2. 遍历所有类别文件夹，加载所有音频，并切分成 segments
        all_segments = []  # 最终所有 segment 的列表：[(segment, label), ...]

        for label_idx, class_name in enumerate(self.class_names):
            class_dir = os.path.join(self.data_root, class_name)
            audio_paths = glob(os.path.join(class_dir, "*.wav"))

            print(f"📂 正在处理类别 '{class_name}'，音频文件数：{len(audio_paths)}")

            for audio_path in audio_paths:
                # --- Step 1: 加载音频 ---
                waveform, sr = torchaudio.load(audio_path)

                # --- Step 2: 重采样到 16kHz ---
                if sr != self.sample_rate:
                    resampler = torchaudio.transforms.Resample(orig_freq=sr, new_freq=self.sample_rate)
                    waveform = resampler(waveform)

                # --- Step 3: 转为单声道 ---
                if waveform.size(0) > 1:
                    waveform = waveform[0:1, :]  # 取第一个通道
                waveform = waveform.squeeze(0)  # -> [T]

                samples_total = waveform.size(0)
                segment_length = self.segment_samples

                # --- Step 4: 切分成多个 3 秒 segment ---
                for start in range(0, samples_total, segment_length):
                    end = start + segment_length
                    segment = waveform[start:end]

                    if segment.size(0) < segment_length:
                        # 不足 3 秒则补零
                        padded_segment = torch.zeros(segment_length, dtype=segment.dtype)
                        padded_segment[:segment.size(0)] = segment
                        segment = padded_segment

                    # 添加到全局列表，label 是当前类别的 idx
                    all_segments.append((segment, label_idx))

        print(f"✅ 所有音频切分完成，总共生成 segment 数量：{len(all_segments)}")

        # 3. 统一对所有 segment 进行 train / val / test 划分
        train_val_segments, test_segments = train_test_split(
            all_segments, test_size=self.test_ratio, random_state=42, stratify=[x[1] for x in all_segments]
        )
        train_segments, val_segments = train_test_split(
            train_val_segments, test_size=self.val_ratio / (self.train_ratio + self.val_ratio), 
            random_state=42, stratify=[x[1] for x in train_val_segments]
        )

        print(f"🔸 训练集 segment 数量: {len(train_segments)}")
        print(f"🔸 验证集 segment 数量: {len(val_segments)}")
        print(f"🔸 测试集 segment 数量: {len(test_segments)}")

        # 4. 为每个集合创建对应的 Dataset
        self.train_dataset = DeepshipAudioDataset(train_segments)
        self.val_dataset = DeepshipAudioDataset(val_segments)
        self.test_dataset = DeepshipAudioDataset(test_segments)

    def train_dataloader(self):
        return DataLoader(self.train_dataset, batch_size=self.batch_size, shuffle=True, num_workers=self.num_workers)

    def val_dataloader(self):
        return DataLoader(self.val_dataset, batch_size=self.batch_size, shuffle=False, num_workers=self.num_workers)

    def test_dataloader(self):
        return DataLoader(self.test_dataset, batch_size=self.batch_size, shuffle=False, num_workers=self.num_workers)