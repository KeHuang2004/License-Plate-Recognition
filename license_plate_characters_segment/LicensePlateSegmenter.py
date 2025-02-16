import cv2
import numpy as np


class LicensePlateSegmenter:
    """
    车牌字符分割器：对输入的车牌图像进行预处理，提取并分割出字符图像。
    """

    def __init__(self, num_chars=7):
        """
        初始化分割器

        :param num_chars: 车牌上字符的数量，默认7个
        """
        self.num_chars = num_chars

    @staticmethod
    def find_contours(dimensions, img):
        """
        根据尺寸过滤轮廓并分割出字符图像。

        参数：
            dimensions: [lower_width, upper_width, lower_height, upper_height]
            img: 二值化处理后的图像
        返回：
            按从左到右排序的字符图像数组，每个字符大小为 24x44 像素
        """
        # 查找图像中的所有轮廓
        cntrs, _ = cv2.findContours(img.copy(), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

        lower_width, upper_width, lower_height, upper_height = dimensions

        # 按照轮廓面积降序排序，并只保留最大的15个轮廓
        cntrs = sorted(cntrs, key=cv2.contourArea, reverse=True)[:15]

        x_cntr_list = []  # 存储每个候选轮廓的 x 坐标，用于排序
        img_res = []  # 存储提取的字符图像

        for cntr in cntrs:
            intX, intY, intWidth, intHeight = cv2.boundingRect(cntr)

            # 根据设定的尺寸过滤轮廓
            if intWidth > lower_width and intWidth < upper_width and intHeight > lower_height and intHeight < upper_height:
                x_cntr_list.append(intX)

                # 新建一个黑底图，用于放置标准尺寸字符图像（最终尺寸为 24x44）
                char_copy = np.zeros((44, 24), np.uint8)
                # 截取当前轮廓区域（字符图像）
                char = img[intY:intY + intHeight, intX:intX + intWidth]
                # 归一化为 20x40
                char = cv2.resize(char, (20, 40))
                # 注释掉反色处理，保持黑底白字
                # char = cv2.subtract(255, char)
                # 将字符图像放入 char_copy 的中间（上下左右各留2像素边距）
                char_copy[2:42, 2:22] = char
                img_res.append(char_copy)

        # 根据 x 坐标对提取的字符图像进行从左到右排序
        indices = sorted(range(len(x_cntr_list)), key=lambda k: x_cntr_list[k])
        img_res_sorted = [img_res[idx] for idx in indices]

        return np.array(img_res_sorted)

    def segment_characters(self, image_input):
        """
        对车牌图像进行字符分割，并返回分割后的字符图像数组。

        参数：
            image_input: 车牌图像的路径或图像数组
        返回：
            分割的字符图像数组
        """
        # 如果传入的是文件路径，则读取图像
        if isinstance(image_input, str):
            img = cv2.imread(image_input)
            if img is None:
                raise ValueError("Error: 无法读取图片，请检查路径是否正确！")
        else:
            img = image_input

        # 转换为灰度图像并进行二值化处理
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        # 使用 THRESH_BINARY_INV 得到黑底白字的效果
        _, thresh = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY_INV)

        # 根据车牌图像尺寸及预期字符数量设定尺寸过滤参数
        plate_height, plate_width = thresh.shape
        num_chars = self.num_chars
        lower_width = 0
        upper_width = int(plate_width / num_chars)
        lower_height = int(plate_height / 2)
        upper_height = int(4 * plate_height / 5)
        dimensions = [lower_width, upper_width, lower_height, upper_height]

        # 调用 find_contours() 提取字符图像，并返回排序后的字符数组
        segmented_characters = self.find_contours(dimensions, thresh)
        return segmented_characters


# 测试代码
if __name__ == "__main__":
    # 修改为实际图片路径，确保图片为车牌图像或已裁剪出车牌区域
    image_path = r"D:\OneDrive\Desktop\License_Plate_recognition\plate3.png"
    segmenter = LicensePlateSegmenter(num_chars=7)
    segmented_chars = segmenter.segment_characters(image_path)

    # 显示每个分割出来的字符
    for i, char_img in enumerate(segmented_chars):
        cv2.imshow(f"Character {i}", char_img)
        cv2.waitKey(0)  # 按任意键显示下一个字符
    cv2.destroyAllWindows()
