import cv2
import os
import tempfile

from license_plate_locate.LicensePlateDetector import LicensePlateDetector
from license_plate_locate.LicensePlateAdjuster import LicensePlateAdjuster
from license_plate_recognition_PaddleOCR.LicensePlateRecognizor import LicensePlateRecognizor

def main():
    # ----------------------------
    # 1. 直接在代码中定义相关路径
    # ----------------------------
    # YOLO 模型文件路径（请根据实际情况修改）
    model_path = r"D:\OneDrive\Desktop\License_Plate_recognition\模型\best.pt"
    # 输入图片路径（请根据实际情况修改）
    input_image_path = r"D:\OneDrive\Desktop\License_Plate_recognition\dataset\拍照\1.jpg"

    # 检查模型和图片是否存在
    if not os.path.exists(model_path):
        print(f"❌ 模型文件不存在: {model_path}")
        return

    if not os.path.exists(input_image_path):
        print(f"❌ 输入图片不存在: {input_image_path}")
        return

    # ----------------------------
    # 2. 初始化检测器并检测车牌
    # ----------------------------
    try:
        detector = LicensePlateDetector(model_path)
    except FileNotFoundError as e:
        print(e)
        return

    # 检测车牌，返回标注好检测框的原图和车牌坐标 (x_min, y_min, x_max, y_max)
    annotated_image, plate_coords = detector.detect_plate(input_image_path)
    if plate_coords is None:
        print("❌ 未检测到车牌，请检查输入图片或模型！")
        return
    else:
        print(f"✅ 检测到车牌区域坐标: {plate_coords}")

    # ----------------------------
    # 3. 提取车牌区域并调整车牌角度
    # ----------------------------
    plate_image = detector.extract_plate(input_image_path)
    if plate_image is None:
        print("❌ 无法提取车牌图像！")
        return

    adjuster = LicensePlateAdjuster()
    angle, rotated_thresh, lp_rotated = adjuster.adjust(plate_image)
    print(f"✅ 车牌调整角度: {angle:.2f} 度")

    # ----------------------------
    # 4. 利用 PaddleOCR 识别车牌文本
    # ----------------------------
    # 将调整后的车牌图像保存为临时文件，供 OCR 使用
    with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as tmp:
        temp_plate_path = tmp.name
        cv2.imwrite(temp_plate_path, lp_rotated)

    recognizer = LicensePlateRecognizor()
    try:
        plate_text = recognizer.recognize_license_plate(temp_plate_path)
        print(f"✅ 识别出的车牌号: {plate_text}")
    except Exception as e:
        print(f"❌ 车牌识别失败: {e}")
        os.remove(temp_plate_path)
        return

    # 删除临时保存的车牌图像文件
    os.remove(temp_plate_path)

    # ----------------------------
    # 5. 在原图上绘制检测框和识别结果
    # ----------------------------
    x_min, y_min, x_max, y_max = plate_coords
    output_image = annotated_image.copy()
    # 在车牌框上方显示识别出的文字
    cv2.putText(output_image, plate_text, (x_min, max(y_min - 10, 0)),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    # 显示最终结果
    cv2.imshow("License Plate Recognition", output_image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()
