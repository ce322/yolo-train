from ultralytics import YOLO


def main():
    # 关键改动：用预训练权重启动（比纯 yaml 更容易提升 Recall/mAP）
    model = YOLO("yolov12n.pt")

    # 训练
    results = model.train(
        data=r"E:/dataset/Fire-Smoke.v1-fire-smoke.yolov12/data.yaml",
        epochs=180,          # 100 -> 180
        patience=50,
        batch=8,             # 显存不够可改 6 或 4
        imgsz=768,           # 640 -> 768
        device=0,
        workers=2,
        amp=True,
        cache=False,

        # 优化器与学习率（更稳）
        optimizer="AdamW",
        lr0=0.003,
        lrf=0.01,
        weight_decay=0.0007,
        warmup_epochs=5.0,

        # 数据增强（偏向提升召回与泛化）
        mosaic=0.8,
        mixup=0.1,
        copy_paste=0.2,
        close_mosaic=20,

        # 保留你原本常用增强项
        scale=0.6,
        translate=0.1,
        fliplr=0.5,
    )

    # 验证
    metrics = model.val()
    print(metrics)

    # 推理测试
    pred_results = model(r"E:\dataset\Fire-Smoke.v1-fire-smoke.yolov12\test\images", conf=0.25)
    pred_results[0].show()


if __name__ == "__main__":
    main()