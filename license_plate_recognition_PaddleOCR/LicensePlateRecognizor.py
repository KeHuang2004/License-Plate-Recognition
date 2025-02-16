from paddleocr import PaddleOCR
import cv2


class LicensePlateRecognizor:
    """
    LicensePlateRecognizor 使用 PaddleOCR 进行车牌识别
    """

    def __init__(self, lang="en"):
        """
        初始化 OCR 模型
        :param lang: OCR 使用的语言，默认为 "en"
        """
        self.ocr = PaddleOCR(lang=lang)

    def recognize_license_plate(self, image_path):
        """
        使用 PaddleOCR 识别车牌字符
        :param image_path: 车牌图片文件路径
        :return: 识别出的车牌文本
        """
        # 读取图像
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError("无法读取图像，请检查路径是否正确")

        # 进行 OCR 识别
        results = self.ocr.ocr(image_path, cls=False)

        # 解析 OCR 结果
        license_plate_text = ""
        for result in results:
            for line in result:
                text = line[1][0]  # 提取文本
                license_plate_text += text

        return license_plate_text


# 示例调用
if __name__ == "__main__":
    image_path = r"D:\OneDrive\Desktop\License_Plate_recognition\seg1.png"
    recognizer = LicensePlateRecognizor()
    plate_text = recognizer.recognize_license_plate(image_path)
    print(f"识别出的车牌号: {plate_text}")
