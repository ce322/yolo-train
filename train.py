from ultralytics import YOLO
def main():
    model = YOLO('yolov12.yaml')

    # Train the model
    # results = model.train(
    #   data='E:\dataset\Fire-Smoke.v1-fire-smoke.yolov12\data.yaml',
    #   epochs=600,
    #   batch=256,
    #   imgsz=640,
    #   scale=0.5,  # S:0.9; M:0.9; L:0.9; X:0.9
    #   mosaic=1.0,
    #   mixup=0.0,  # S:0.05; M:0.15; L:0.15; X:0.2
    #   copy_paste=0.1,  # S:0.15; M:0.4; L:0.5; X:0.6
    #   device="0,1,2,3",
    # )

    results = model.train(
        data=r"E:\dataset\archive(1)\fire_data.yaml",
        epochs=100,  # 正式训练
        batch=8,  # RTX 3050 上限
        imgsz=640,
        device=0,
        mosaic=0.4,  # 稍微保守一点
        mixup=0.0,
        copy_paste=0.1,
        amp=True,  # ⭐ 必开
        workers=2,  # ⭐ 笔记本最优
        cache=False,  # 防止内存爆
        close_mosaic=10,  # 最后 10 epoch 关 Mosaic
    )
    # Evaluate model performance on the validation set
    metrics = model.val()

    # Perform object detection on an image
    results = model(r'E:\dataset\archive(1)\test\images')
    results[0].show()
if __name__ == "__main__":
    main()
