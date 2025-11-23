import pytorch_lightning as pl
from deepship_datamodule import DeepshipAudioDataModule
from Beats_Transfer import BEATsTransferLearningModel  

# --------------------------
# 1. 数据模块
# --------------------------
datamodule = DeepshipAudioDataModule(
    data_root="wav_prj/v1/DeepShip",
    batch_size=16,
    sample_rate=16000,
    train_ratio=0.7,
    val_ratio=0.15,
    test_ratio=0.15,
)

# --------------------------
# 2. 模型：BEATs
# --------------------------
model = BEATsTransferLearningModel(
    num_target_classes=4,                     # 类别数：Class_1 ~ Class_4
    model_path="wav_prj/v1/Beats_Model/model/BEATs_iter3_plus_AS2M.pt",  # 你的 BEATs 预训练模型路径！
    lr=1e-3,
    ft_entire_network=False,  # 是否微调整个 BEATs，建议先 False
)

# --------------------------
# 3. Trainer
# --------------------------
trainer = pl.Trainer(
    max_epochs=50,
    accelerator="auto",
    devices="auto",
    log_every_n_steps=10,
)

# 开始训练！
trainer.fit(model, datamodule=datamodule)

trainer.test(model, datamodule=datamodule)

# 训练完成后，保存整个模型（包括结构和参数）
trainer.save_checkpoint("wav_prj/v1/Beats_Model/my_trained_model.ckpt")

