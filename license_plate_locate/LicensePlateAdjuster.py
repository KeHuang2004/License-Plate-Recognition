import cv2
import numpy as np


class LicensePlateAdjuster:
    """
    车牌图像调整器：用于调整裁剪后的车牌图像角度，使车牌区域水平。
    """

    @staticmethod
    def rotate(image, angle):
        """
        旋转图像

        :param image: 输入图像 (numpy 数组)
        :param angle: 旋转角度（单位：度）
        :return: 旋转后的图像
        """
        (h, w) = image.shape[:2]
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(image, M, (w, h))
        return rotated

    @staticmethod
    def compute_rotation_angle(linesP):
        """
        根据霍夫变换检测到的直线计算旋转角度

        :param linesP: 霍夫变换检测到的直线（格式为 [[x1, y1, x2, y2], ...]）
        :return: 旋转角度（单位：度）
        """
        angles = []
        for line in linesP:
            x1, y1, x2, y2 = line[0]
            angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))
            angles.append(angle)
        return np.median(angles)  # 使用中值作为最终旋转角度

    @staticmethod
    def hough_transform(image, nol=6):
        """
        利用霍夫变换检测图像中的直线

        :param image: 输入图像（一般为边缘检测后的二值图）
        :param nol: 需要检测的最多直线数量
        :return: 检测到的直线列表
        """
        linesP = cv2.HoughLinesP(image, 1, np.pi / 180, threshold=50, minLineLength=50, maxLineGap=10)
        if linesP is not None:
            linesP = linesP[:nol]  # 只取前 nol 条直线
        return linesP

    @staticmethod
    def preprocess(image):
        """
        预处理图像：灰度化和二值化

        :param image: 输入图像 (BGR格式)
        :return: 灰度图和二值图
        """
        imgGrayscale = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        _, imgThresh = cv2.threshold(imgGrayscale, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return imgGrayscale, imgThresh

    def adjust(self, cropped_LP):
        """
        调整裁剪后的车牌图像，返回旋转角度、旋转后的二值图像和旋转后的车牌图像

        :param cropped_LP: 裁剪好的车牌图像
        :return: (angle, rotate_thresh, LP_rotated)
                 angle         - 计算得到的旋转角度（单位：度）
                 rotate_thresh - 旋转后的二值图像
                 LP_rotated    - 旋转后的彩色车牌图像
        """
        # 图像预处理
        _, imgThresh = self.preprocess(cropped_LP)

        # Canny边缘检测
        canny_image = cv2.Canny(imgThresh, 250, 255)

        # 膨胀操作，增强边缘
        kernel = np.ones((3, 3), np.uint8)
        dilated_image = cv2.dilate(canny_image, kernel, iterations=2)

        # 霍夫变换检测直线
        linesP = self.hough_transform(dilated_image, nol=6)
        if linesP is None:
            # 若未检测到直线，则无需旋转
            angle = 0
        else:
            # 计算旋转角度
            angle = self.compute_rotation_angle(linesP)

        # 根据角度旋转二值图像和原图
        rotate_thresh = self.rotate(imgThresh, angle)
        LP_rotated = self.rotate(cropped_LP, angle)

        return angle, rotate_thresh, LP_rotated


# 如果直接运行该模块，可以进行简单的测试
if __name__ == "__main__":
    image_path = r"D:\OneDrive\Desktop\License_Plate_recognition\MA20ETV.png"  # 请修改为实际路径
    cropped_LP = cv2.imread(image_path)

    if cropped_LP is None:
        print("图片加载失败，请检查路径是否正确！")
    else:
        print("图片加载成功！")
        adjuster = LicensePlateAdjuster()
        angle, rotate_thresh, LP_rotated = adjuster.adjust(cropped_LP)

        print(f"旋转角度: {angle:.2f} 度")
        cv2.imshow("Original Cropped LP", cropped_LP)
        cv2.imshow("Rotated License Plate", LP_rotated)
        cv2.imshow("Rotated Threshold", rotate_thresh)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
