from ultralytics import YOLO
def main():
    model = YOLO('yolov12s.yaml')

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
        data='E:/dataset/Fire-Smoke.v1-fire-smoke.yolov12/data.yaml',
        epochs=10,
        batch=8,
        imgsz=640,
        device=0,        # 先单卡更稳
        mosaic=0.5,      # 火焰可以，但别太强
        mixup=0.0,
        copy_paste=0.1,
        amp=False,
        workers=2,  # ⭐ 从 8 → 2
    )
    # Evaluate model performance on the validation set
    metrics = model.val()

    # Perform object detection on an image
    results = model('E:/dataset/Fire-Smoke.v1-fire-smoke.yolov12/test/images')
    results[0].show()
if __name__ == "__main__":
    main()
