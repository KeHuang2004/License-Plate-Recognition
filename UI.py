import os
import cv2
import tempfile
import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk

# 如果使用树莓派摄像头
from picamera import PiCamera
from time import sleep

# 导入你自定义的车牌检测、调整和识别模块
from license_plate_locate.LicensePlateDetector import LicensePlateDetector
from license_plate_locate.LicensePlateAdjuster import LicensePlateAdjuster
from license_plate_recognition_PaddleOCR.LicensePlateRecognizor import LicensePlateRecognizor


class LicensePlateApp:
    def __init__(self, root):
        self.root = root
        self.root.title("车牌识别")
        self.root.geometry("850x700")

        # 创建树莓派摄像头对象
        self.camera = PiCamera()
        self.camera.resolution = (1280, 720)  # 设置分辨率
        self.captured_image_path = "/home/pi/captured_plate.jpg"  # 存放拍摄照片的路径

        # 输入图片地址的标签和输入框
        tk.Label(root, text="请输入图片路径：").pack(pady=5)
        self.entry = tk.Entry(root, width=80)
        self.entry.pack(pady=5)

        # “选择文件”按钮，弹出文件对话框选择图片
        tk.Button(root, text="选择文件", command=self.choose_file).pack(pady=5)

        # “拍照”按钮，使用摄像头拍摄新照片
        tk.Button(root, text="拍照", command=self.capture_photo).pack(pady=5)

        # “识别车牌”按钮
        tk.Button(root, text="识别车牌", command=self.recognize_plate).pack(pady=10)

        # 显示识别结果（车牌字符）的标签
        self.result_label = tk.Label(root, text="识别结果：", font=("Arial", 14))
        self.result_label.pack(pady=10)

        # 显示原图（带检测框）的区域
        self.image_label = tk.Label(root)
        self.image_label.pack(pady=10)

        # 显示提取并调整后的车牌图像
        self.plate_image_label = tk.Label(root)
        self.plate_image_label.pack(pady=10)

        # 固定模型路径（你也可以修改为其他路径）
        self.model_path = "model/best.pt"
        if not os.path.exists(self.model_path):
            messagebox.showerror("错误", f"模型文件不存在：{self.model_path}")
            root.quit()

        # 初始化检测器、调整器和识别器
        try:
            self.detector = LicensePlateDetector(self.model_path)
        except Exception as e:
            messagebox.showerror("错误", str(e))
            root.quit()
        self.adjuster = LicensePlateAdjuster()
        self.recognizer = LicensePlateRecognizor()

    def choose_file(self):
        """通过文件对话框选择图片路径"""
        file_path = filedialog.askopenfilename(filetypes=[("Image Files", "*.png;*.jpg;*.jpeg;*.bmp")])
        if file_path:
            self.entry.delete(0, tk.END)
            self.entry.insert(0, file_path)

    def capture_photo(self):
        """使用树莓派摄像头拍照并保存"""
        try:
            messagebox.showinfo("拍照中", "拍照将在 3 秒后进行，请准备...")
            sleep(3)  # 延迟 3 秒，给用户准备时间

            self.camera.capture(self.captured_image_path)
            messagebox.showinfo("成功", f"拍照完成！照片已保存至 {self.captured_image_path}")

            # 更新输入框为拍照图片路径
            self.entry.delete(0, tk.END)
            self.entry.insert(0, self.captured_image_path)

        except Exception as e:
            messagebox.showerror("错误", f"拍照失败：{str(e)}")

    def recognize_plate(self):
        """调用车牌检测、调整和识别，并在 UI 上显示结果"""
        image_path = self.entry.get().strip()
        if not os.path.exists(image_path):
            messagebox.showerror("错误", "输入图片路径不存在！")
            return

        try:
            # 1. 利用检测器检测车牌，返回原图（带检测框）及车牌区域坐标
            annotated_image, plate_coords = self.detector.detect_plate(image_path)
            if plate_coords is None:
                messagebox.showinfo("提示", "未检测到车牌！")
                return

            # 2. 提取车牌图像
            plate_image = self.detector.extract_plate(image_path)
            if plate_image is None:
                messagebox.showinfo("提示", "无法提取车牌图像！")
                return

            # 3. 对提取的车牌图像进行角度调整
            angle, rotated_thresh, lp_rotated = self.adjuster.adjust(plate_image)

            # 4. 利用 OCR 识别车牌字符（使用临时文件传入识别器）
            with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as tmp:
                temp_plate_path = tmp.name
                cv2.imwrite(temp_plate_path, lp_rotated)
            plate_text = self.recognizer.recognize_license_plate(temp_plate_path)
            os.remove(temp_plate_path)

        except Exception as e:
            messagebox.showerror("错误", str(e))
            return

        # ----------------------
        # 更新 UI 显示结果
        # ----------------------
        # 显示原图（带检测框）
        annotated_image_rgb = cv2.cvtColor(annotated_image, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(annotated_image_rgb)
        pil_img = pil_img.resize((400, 300))  # 根据需要调整显示大小
        imgtk = ImageTk.PhotoImage(image=pil_img)
        self.image_label.imgtk = imgtk  # 保存引用防止被垃圾回收
        self.image_label.configure(image=imgtk)

        # 显示调整后的车牌图像
        lp_rotated_rgb = cv2.cvtColor(lp_rotated, cv2.COLOR_BGR2RGB)
        pil_plate = Image.fromarray(lp_rotated_rgb)
        pil_plate = pil_plate.resize((200, 100))  # 根据需要调整显示大小
        imgtk_plate = ImageTk.PhotoImage(image=pil_plate)
        self.plate_image_label.imgtk = imgtk_plate
        self.plate_image_label.configure(image=imgtk_plate)

        # 显示识别出的车牌字符
        self.result_label.config(text=f"识别结果：{plate_text}")


if __name__ == '__main__':
    root = tk.Tk()
    app = LicensePlateApp(root)
    root.mainloop()
