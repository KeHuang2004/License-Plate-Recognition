import cv2
import numpy as np
from ultralytics import YOLO
import os

class LicensePlateDetector:
    """
    车牌检测器：基于 YOLO 模型进行车牌检测并提取车牌区域。
    """
    def __init__(self, model_path: str):
        """
        初始化车牌检测器，加载 YOLO 模型。

        Args:
            model_path (str): YOLO 模型文件路径。
        Raises:
            FileNotFoundError: 当模型文件不存在时抛出异常。
        """
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"❌ YOLO 模型 {model_path} 不存在，请检查路径！")
        self.model = YOLO(model_path)
        print("✅ YOLO 模型加载成功！")

    def detect_plate(self, image_input) -> (np.ndarray, tuple):
        """
        使用 YOLO 模型检测车牌，并在图像上绘制检测框。

        Args:
            image_input (str or np.ndarray): 图片路径或已读取的图片数组。

        Returns:
            output_image (np.ndarray): 带检测框的图片。
            plate_coords (tuple or None): 车牌区域坐标 (x_min, y_min, x_max, y_max)，若未检测到车牌则返回 None.
        Raises:
            ValueError: 当输入图片无效时抛出异常。
        """
        # 支持直接传入图片路径或 numpy 数组
        if isinstance(image_input, str):
            image = cv2.imread(image_input)
        else:
            image = image_input

        if image is None:
            raise ValueError("❌ 无法读取输入图像，请检查路径或格式！")

        # 运行 YOLO 进行车牌检测
        results = self.model(image)

        if not results:
            print("⚠️ YOLO 没有返回检测结果")
            return image, None

        # 获取检测到的所有车牌框（这里使用第一个检测结果）
        plates = results[0].boxes.xyxy.cpu().numpy()
        if len(plates) == 0:
            print("⚠️ 未检测到车牌")
            return image, None

        # 获取第一个检测到的车牌坐标
        x_min, y_min, x_max, y_max = map(int, plates[0])

        # 确保坐标在图像边界内
        x_min = max(0, x_min)
        y_min = max(0, y_min)
        x_max = min(image.shape[1], x_max)
        y_max = min(image.shape[0], y_max)

        # 复制图像并绘制检测框
        output_image = image.copy()
        cv2.rectangle(output_image, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)

        return output_image, (x_min, y_min, x_max, y_max)

    def extract_plate(self, image_input) -> np.ndarray:
        """
        直接提取车牌区域，不进行颜色过滤或其他变换。

        Args:
            image_input (str or np.ndarray): 图片路径或已读取的图片数组。

        Returns:
            plate_image (np.ndarray or None): 裁剪后的车牌区域，若未检测到车牌则返回 None.
        """
        # 检测车牌并获取坐标
        _, plate_coords = self.detect_plate(image_input)
        if plate_coords is None:
            print("⚠️ 未检测到车牌")
            return None

        x_min, y_min, x_max, y_max = plate_coords

        # 如果输入为路径，则重新读取图片（或者你也可以调整逻辑避免重复读取）
        if isinstance(image_input, str):
            image = cv2.imread(image_input)
        else:
            image = image_input

        plate_image = image[y_min:y_max, x_min:x_max]
        return plate_image


# 如果直接运行该文件，可以执行一个简单的测试
if __name__ == "__main__":
    # 请修改以下路径为你的模型及测试图片路径
    model_path = r"D:\OneDrive\Desktop\License_Plate_recognition\模型\best.pt"
    test_image_path = r"D:\OneDrive\Desktop\License_Plate_recognition\dataset\yellow\6.png"

    # 初始化检测器
    detector = LicensePlateDetector(model_path)

    # 进行车牌检测
    annotated_img, coords = detector.detect_plate(test_image_path)
    if coords is not None:
        print(f"检测到车牌区域坐标: {coords}")
    else:
        print("未检测到车牌")

    # 提取车牌区域
    plate_img = detector.extract_plate(test_image_path)
    if plate_img is not None:
        cv2.imshow("Extracted License Plate", plate_img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    else:
        print("⚠️ 无法提取车牌")
