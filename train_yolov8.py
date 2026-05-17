import multiprocessing
from pathlib import Path
from ultralytics import YOLO

def main():
    # Windows系统下使用多进程(workers>0)时，建议加上这一句，防止进程无限递归报错
    multiprocessing.freeze_support()

    print("🚀 正在初始化 YOLOv8 训练引擎...")

    # 1. 加载模型
    # 当前默认使用“重新训练”模式：
    # - True: 从官方预训练权重重新训练（推荐你当前阶段使用）
    # - False: 从旧 best.pt 继续微调
    retrain_mode = True
    finetune_weights = Path('runs/train/yolov8_ppe_aug/weights/best.pt')
    init_weights = 'yolov8n.pt' if retrain_mode else (
        str(finetune_weights) if finetune_weights.exists() else 'yolov8n.pt'
    )
    run_name = 'yolov8_ppe_v1.100' if retrain_mode else 'yolov8_ppe_v2'
    base_lr = 0.003 if retrain_mode else 0.0015
    print(f"Using init weights: {init_weights}")
    model = YOLO(init_weights)

    # 2. 开始训练 (请根据你的显卡显存大小微调 batch 参数)
    print("开始炼丹！...")
    results = model.train(
        data='datasets/helmet-vest/rebuild/data.yaml',
        epochs=10,                # 重训100轮；微调60轮
        imgsz=640,                # 图像输入尺寸，通常保持640即可
        batch=8,                  # 你的 4GB 显存，将批次大小调整为 8，防止显存溢出报错
        device=0,                 # 指定使用第一张独立显卡 (GPU)
        workers=4,                # Dataloader 的线程数，推荐设为电脑 CPU 核心数的一半，可以设为 2 或 4
        project='runs/train',     # 训练结果保存的主目录
        name=run_name,            # 实验名称按训练模式自动切换
        optimizer='AdamW',        # 更稳定的优化器配置
        lr0=base_lr,              # 重训用0.003；微调用0.0015
        lrf=0.01,                 # 最终学习率倍率（配合余弦衰减）
        cos_lr=True,              # 开启学习率余弦衰减
        warmup_epochs=3.0,        # 预热轮数
        patience=30,              # 提前停止，节省时间
        close_mosaic=10,          # 后期关闭马赛克，稳定收敛
        mosaic=0.30,              # 中等强度增强，防止过增强
        mixup=0.05,
        hsv_h=0.01,
        hsv_s=0.60,
        hsv_v=0.35,
        translate=0.06,
        scale=0.30,
        degrees=5.0,
        fliplr=0.20,
        amp=True,                 # 开启自动混合精度训练，加快训练速度并节省显存 (开题报告中有提到)
        save_period=10,           # 每 10 轮保存一次权重，防止意外断电
    )

    print("训练任务完成")
    metrics = model.val()

    print("\n" + "=" * 50)
    print("🎉 YOLOv8n 对比实验已跑完！")
    print(f"👉 该模型在验证集上的 mAP@0.5 为: {metrics.box.map50:.4f}")
    print("=" * 50)
if __name__ == '__main__':
    main()
