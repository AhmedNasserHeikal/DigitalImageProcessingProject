import tkinter as tk
from tkinter import filedialog, ttk, messagebox, simpledialog
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from PIL import Image
import numpy as np
import cv2
import sys

# ============= Image Processing Functions =============

# 1. Point Operations
def addition(x1, x2):
    """Addition: y = x1 + x2"""
    if x1.shape != x2.shape:
        x2 = cv2.resize(x2, (x1.shape[1], x1.shape[0]))
    return np.clip(x1 + x2, 0, 255).astype(np.uint8)

def subtraction(x1, x2):
    """Subtraction: y = x1 - x2"""
    if x1.shape != x2.shape:
        x2 = cv2.resize(x2, (x1.shape[1], x1.shape[0]))
    return np.clip(x1 - x2, 0, 255).astype(np.uint8)

def division(x1, x2):
    if x1.shape != x2.shape:
        x2 = cv2.resize(x2, (x1.shape[1], x1.shape[0]))

    denominator = x2.astype(np.float32) + 1
    denominator[denominator == 0] = 1e-5  # avoid deviding by zero 
    result = x1.astype(np.float32) / denominator
    return np.clip(result, 0, 255).astype(np.uint8)

def complement(x):
    """Complement: y = 255 - x"""
    return np.clip(255 - x, 0, 255).astype(np.uint8)

# 2. Color Image Operations
def change_red_lighting(image):
    imagec = image.copy()

     # Ask user for red illumination value
    root = tk.Tk()
    root.withdraw()  # Hide the main window
    
    try:
        red_value = simpledialog.askinteger(
            "Red Lighting", 
            "Enter red lighting value (e.g., 0 to 255):", 
            minvalue=-255, maxvalue=255
        )
        if red_value is None:
            messagebox.showinfo("Cancelled", "Operation cancelled by user.")
            return imagec

    except Exception as e:
        messagebox.showerror("Error", f"Invalid input: {e}")
        return imagec
    
    # Apply red lighting adjustment
    if len(imagec.shape) == 3 and imagec.shape[2] == 3:
        imagec[:, :, 2] = np.clip(imagec[:, :, 2] + red_value, 0, 255)
    return imagec

def swap_r_to_g(image):
    img = Image.fromarray(image).convert("RGB")
    r, g, b = img.split()
    new_img = Image.merge("RGB", (g, r, b))
    return np.array(new_img)

def eliminate_red(image):
    imagec = image.copy()
    if len(imagec.shape) == 3 and imagec.shape[2] == 3:
        imagec[:, :, 2] = 0
    return imagec

# 3. Image Histogram Operations
def histogram_stretching_gray(image):
    if len(image.shape) == 3:
        gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray_image = image.copy()
    
    min_val = np.min(gray_image)
    max_val = np.max(gray_image)
    
    stretched_image = ((gray_image - min_val) / (max_val - min_val) * 255).astype(np.uint8)
    
    return stretched_image

def histogram_equalization_gray(image):
    if len(image.shape) == 3:
        gray_img = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray_img = image.copy()

    hist_orig = cv2.calcHist([gray_img], [0], None, [256], [0, 256]).flatten()
    img_prop = hist_orig / gray_img.size
    cum_sum_arr = np.cumsum(img_prop)
    equalization_map = np.round(cum_sum_arr * 255).astype('uint8')
    equalized_img = equalization_map[gray_img]

    return equalized_img

# 4. Neighborhood Processing
def average_filter(image):
    kernel = np.ones((3, 3), np.float32) / 9
    filtered = np.zeros_like(image)
    for i in range(1, image.shape[0] - 1):
        for j in range(1, image.shape[1] - 1):
            region = image[i - 1:i + 2, j - 1:j + 2]
            filtered[i, j] = np.clip(np.sum(region * kernel), 0, 255)
    return filtered.astype(np.uint8)

def laplacian_filter(image):
    kernel = np.array([[0, 1, 0],
                       [1, -4, 1],
                       [0, 1, 0]], dtype=np.float32)
    filtered = np.zeros_like(image)
    for i in range(1, image.shape[0] - 1):
        for j in range(1, image.shape[1] - 1):
            region = image[i - 1:i + 2, j - 1:j + 2]
            filtered[i, j] = np.clip(np.sum(region * kernel), 0, 255)
    return filtered.astype(np.uint8)


def maximum_filter(image):
    filtered = np.zeros_like(image)
    for i in range(1, image.shape[0] - 1):
        for j in range(1, image.shape[1] - 1):
            region = image[i - 1:i + 2, j - 1:j + 2]
            filtered[i, j] = np.max(region)
    return filtered.astype(np.uint8)

def minimum_filter(image):
    filtered = np.zeros_like(image)
    for i in range(1, image.shape[0] - 1):
        for j in range(1, image.shape[1] - 1):
            region = image[i - 1:i + 2, j - 1:j + 2]
            filtered[i, j] = np.min(region)
    return filtered.astype(np.uint8)


def median_filter(image):
    filtered = np.zeros_like(image)
    rows, cols = image.shape
    for i in range(1, rows - 1):
        for j in range(1, cols - 1):
            region = image[i-1:i+2, j-1:j+2].flatten()
            median_val = sorted(region)[len(region) // 2]
            filtered[i, j] = median_val
    return filtered

def mode_filter(image):
    padded = cv2.copyMakeBorder(image, 1, 1, 1, 1, cv2.BORDER_REFLECT)
    result = np.zeros_like(image)
    for i in range(image.shape[0]):
        for j in range(image.shape[1]):
            window = padded[i:i+3, j:j+3].flatten()
            counts = np.bincount(window)
            result[i, j] = np.argmax(counts)
    return result

# 5. Image Restoration
def salt_pepper_avg(image):
    return average_filter(image)

def salt_pepper_median(image):
    return median_filter(image)

def salt_pepper_outlier(image):
    """Salt and pepper noise removal using outlier method"""
    output = np.zeros_like(image)
    kernel = np.array([[1/8, 1/8, 1/8],
                       [1/8, 0, 1/8],
                       [1/8, 1/8, 1/8]])
    average = cv2.filter2D(image, -1, kernel)
    diff = abs(image.astype(np.int16) - average.astype(np.int16))
    for i in range(image.shape[0]):
        for j in range(image.shape[1]):
            if diff[i][j] > 4:
                output[i][j] = average[i][j]
            else:
                output[i][j] = image[i][j]
    return output

def gaussian_image_averaging(image, num_noisy_images=10):
    """Gaussian noise removal using image averaging"""
    image = image.astype(np.float32)
    accumulated = np.zeros_like(image)
    for _ in range(num_noisy_images):
        noise = np.zeros_like(image)
        cv2.randn(noise, 0, 20)
        noisy_img = image + noise
        noisy_img = np.clip(noisy_img, 0, 255)
        accumulated += noisy_img
    average_img = accumulated / num_noisy_images
    return np.clip(average_img, 0, 255).astype(np.uint8)

def gaussian_average_filter(image):
    kernel = np.array([[1, 2, 1],
                       [2, 4, 2],
                       [1, 2, 1]], dtype=np.float32)
    kernel /= kernel.sum()  # Normalize to make sum = 1
    filtered = np.zeros_like(image)
    for i in range(1, image.shape[0] - 1):
        for j in range(1, image.shape[1] - 1):
            region = image[i - 1:i + 2, j - 1:j + 2]
            filtered[i, j] = np.clip(np.sum(region * kernel), 0, 255)
    return filtered.astype(np.uint8)

# 6. Image Segmentation

def basic_global_thresholding(image):
    if len(image.shape) == 3:
        img = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        img = image.copy()

    root = tk.Tk()
    root.withdraw()

    threshold_value = simpledialog.askinteger("Threshold Input", "Enter threshold (0–255):", minvalue=0, maxvalue=255)

    if threshold_value is None:
        messagebox.showinfo("Cancelled", "No threshold was entered.")
        return image

    thresholded_image = (img > threshold_value).astype('uint8') * 255

    messagebox.showinfo("Threshold Applied", f"You entered threshold: {threshold_value}")

    return thresholded_image


    def apply_threshold():
        try:
            val = int(entry.get())
            if 0 <= val <= 255:
                # Apply thresholding
                thresholded_image[0] = (img > val).astype('uint8') * 255
                threshold_value[0] = val
                root.quit()  # Exit the mainloop
            else:
                messagebox.showerror("Error", "Threshold must be between 0 and 255.")
        except ValueError:
            messagebox.showerror("Error", "Invalid input. Please enter an integer.")

    apply_btn = ttk.Button(frame, text="Apply", command=apply_threshold)
    apply_btn.pack(side=tk.LEFT)

    root.mainloop()
    root.destroy()

    # Create a figure to show the result
    if thresholded_image[0] is not None:
        fig, ax = plt.subplots(1, 2, figsize=(10, 5))
        ax[0].imshow(img, cmap='gray')
        ax[0].set_title('Original Image')
        ax[0].axis('off')
        ax[1].imshow(thresholded_image[0], cmap='gray')
        ax[1].set_title(f'Thresholded Image (Threshold: {threshold_value[0]})')
        ax[1].axis('off')
        plt.show()

    return thresholded_image[0] if thresholded_image[0] is not None else img


def automatic_thresholding(image):
    if len(image.shape) == 3:
        img = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        img = image.copy()

    Theta = np.mean(img)
    done = False

    while not done:
        p1 = img[img >= Theta]
        p2 = img[img < Theta]

        if len(p1) == 0 or len(p2) == 0:
            break

        m1 = np.mean(p1)
        m2 = np.mean(p2)
        Th_next = 0.5 * (m1 + m2)
        done = abs(Theta - Th_next) < 0.5
        Theta = Th_next

    _, im_bw = cv2.threshold(img, Theta, 255, cv2.THRESH_BINARY)
    return im_bw


def adaptive_thresholding(image):
    # Ask user for number of parts
    root = tk.Tk()
    root.withdraw()  # hide main window

    try:
        num_parts = simpledialog.askinteger("Input", "Enter number of horizontal slices (split image from top to bottom):", minvalue=1)
        if num_parts is None:
            messagebox.showinfo("Cancelled", "Operation cancelled by user.")
            return image  # Return original image if cancelled
    except:
        messagebox.showerror("Error", "Invalid input for number of parts.")
        return image

    if len(image.shape) == 3:
        img = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        img = image.copy()

    height = img.shape[0]
    step = height // num_parts
    parts = []

    for i in range(num_parts):
        start = i * step
        end = (i + 1) * step if i < num_parts - 1 else height
        part = img[start:end, :]
        _, threshed = cv2.threshold(part, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        parts.append(threshed)

    return np.concatenate(parts, axis=0)


# 7. Edge Detection
def sobel_detector(image):
    """Sobel edge detector (manual implementation)"""
    # تحويل الصورة إلى رمادية إذا كانت ملونة
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()
    rows, cols = gray.shape

    # تعريف كمائن Sobel
    Gx = np.array([[-1, 0, 1],
                   [-2, 0, 2],
                   [-1, 0, 1]], dtype=np.float32)
    Gy = np.array([[-1, -2, -1],
                   [ 0,  0,  0],
                   [ 1,  2,  1]], dtype=np.float32)

    # إنشاء مصفوفة فاضية للنتيجة
    edge_image = np.zeros((rows, cols), dtype=np.float32)

    # تطبيق الفلتر يدويًا مع تجاهل الأطراف
    for i in range(1, rows-1):
        for j in range(1, cols-1):
            region = gray[i-1:i+2, j-1:j+2]
            gx = np.sum(Gx * region)
            gy = np.sum(Gy * region)
            # حساب التدرج النهائي
            magnitude = np.sqrt(gx**2 + gy**2)
            edge_image[i, j] = magnitude

    # توحيد النتيجة بين 0 و255
    edge_image = np.clip(edge_image, 0, 255)
    return edge_image.astype(np.uint8)

# 8. Mathematical Morphology


def image_dilation(image, kernel):
    # نحول للصورة الرمادية لو كانت ملونة
    if len(image.shape) == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # نحول الصورة إلى binary
    _, binary_image = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # حجم الصورة
    h, w = binary_image.shape

    # حجم الكيرنل
    kh, kw = kernel.shape

    # نحسب نص حجم الكيرنل علشان نعرف نحطه حوالين البكسل
    pad_h = kh // 2
    pad_w = kw // 2

    # نحط padding حوالين الصورة علشان نقدر نرسم الكيرنل براحتنا
    padded_image = np.pad(binary_image, ((pad_h, pad_h), (pad_w, pad_w)), mode='constant', constant_values=0)

    # نجهز صورة الخرج كلها بصفر
    output = np.zeros_like(padded_image)

    # نعدي على كل البكسلات الأصلية في الصورة
    for i in range(h):
        for j in range(w):
            # لو البكسل ده أبيض (foreground)
            if padded_image[i + pad_h, j + pad_w] == 255:
                # نحط الكيرنل حوالين البكسل في الصورة الناتجة
                for m in range(kh):
                    for n in range(kw):
                        if kernel[m, n] == 1:
                            output[i + m, j + n] = 255  # نوسع الأبيض

    # نقص الصورة ونرجعها لحجمها الأصلي (نشيل البادينج)
    final_output = output[pad_h:pad_h+h, pad_w:pad_w+w]

    return final_output


# دالة التآكل (Erosion)
def image_erosion(image, kernel):
    # نحول للصورة الرمادية لو كانت ملونة
    if len(image.shape) == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # نحول الصورة إلى binary
    _, binary_image = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # حجم الصورة
    h, w = binary_image.shape

    # حجم الكيرنل
    kh, kw = kernel.shape

    # نحسب نص حجم الكيرنل علشان نقدر نشوف حوالين كل بكسل
    pad_h = kh // 2
    pad_w = kw // 2

    # نحط padding حوالين الصورة (أسود)
    padded_image = np.pad(binary_image, ((pad_h, pad_h), (pad_w, pad_w)), mode='constant', constant_values=0)

    # نجهز صورة الخرج (أسود كلها)
    output = np.zeros_like(binary_image)

    # نعدي على كل بكسل في الصورة الأصلية
    for i in range(h):
        for j in range(w):
            # ناخد المنطقة حوالين البكسل في الصورة بعد البادينج
            region = padded_image[i:i+kh, j:j+kw]

            # نشوف هل كل الأماكن اللي في الـ kernel = 1 متطابقة مع الأبيض في region؟
            if np.all(region[kernel == 1] == 255):
                output[i, j] = 255  # نثبت الأبيض هنا
            else:
                output[i, j] = 0    # نبقيه أسود

    return output

# ============= GUI Class =============

class ImageProcessingGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Image Processing GUI")
        self.root.geometry("1000x800")

        # Variables to store loaded images
        self.image1 = None
        self.image2 = None
        self.dual_op_buttons = []  # For operations requiring two images
        self.single_op_buttons = []  # For operations requiring one image

        try:
        # Create main containers
            self.create_frames()
            self.create_image_loading_section()
            self.create_operation_buttons()
            self.create_matplotlib_canvas()
            self.create_bottom_buttons()
        except Exception as e:
            messagebox.showerror("Error", f"An error occurred while creating the GUI: {str(e)}")
            sys.exit(1)

    def create_frames(self):
        self.top_frame = ttk.Frame(self.root)
        self.top_frame.pack(fill=tk.X, padx=5, pady=5)

        self.main_frame = ttk.Frame(self.root)
        self.main_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        self.bottom_frame = ttk.Frame(self.root)
        self.bottom_frame.pack(fill=tk.X, padx=5, pady=5)

    def create_image_loading_section(self):
        # Image 1 section
        self.img1_frame = ttk.LabelFrame(self.top_frame, text="Image 1")
        self.img1_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5)

        self.load_img1_btn = ttk.Button(self.img1_frame, text="Load Image 1",
                                        command=self.load_image1)
        self.load_img1_btn.pack(pady=5)

        self.img1_label = ttk.Label(self.img1_frame, text="No image loaded")
        self.img1_label.pack(pady=5)

        # Image 2 section
        self.img2_frame = ttk.LabelFrame(self.top_frame, text="Image 2")
        self.img2_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=5)

        self.load_img2_btn = ttk.Button(self.img2_frame, text="Load Image 2",
                                        command=self.load_image2)
        self.load_img2_btn.pack(pady=5)

        self.img2_label = ttk.Label(self.img2_frame, text="No image loaded")
        self.img2_label.pack(pady=5)

    def create_operation_buttons(self):
        # Create left and right operation frames
        self.left_ops_frame = ttk.Frame(self.main_frame)
        self.left_ops_frame.pack(side=tk.LEFT, fill=tk.Y, padx=5)

        self.right_ops_frame = ttk.Frame(self.main_frame)
        self.right_ops_frame.pack(side=tk.RIGHT, fill=tk.Y, padx=5)

        # Left Column Operations (1-4)
        # 1. Point Operations
        self.point_ops_frame = ttk.LabelFrame(self.left_ops_frame, text="1. Point Operations")
        self.point_ops_frame.pack(fill=tk.X, padx=5, pady=5)
        
        # Dual image operations
        dual_ops = ["Addition", "Subtraction", "Division"]
        for op in dual_ops:
            if op == "Addition":
                btn = ttk.Button(self.point_ops_frame, text=op, command=self.apply_addition)
            elif op == "Subtraction":
                btn = ttk.Button(self.point_ops_frame, text=op, command=self.apply_subtraction)
            elif op == "Division":
                btn = ttk.Button(self.point_ops_frame, text=op, command=self.apply_division)
            btn.pack(pady=2, padx=5, fill=tk.X)
            self.dual_op_buttons.append(btn)
            btn.state(['disabled'])

        # Single image operations
        btn = ttk.Button(self.point_ops_frame, text="Complement", command=self.apply_complement)
        btn.pack(pady=2, padx=5, fill=tk.X)
        self.single_op_buttons.append(btn)
        btn.state(['disabled'])

        # 2. Color Operations
        self.color_ops_frame = ttk.LabelFrame(self.left_ops_frame, text="2. Color Operations")
        self.color_ops_frame.pack(fill=tk.X, padx=5, pady=5)
        
        color_ops = ["Change Red", "Swap R to G", "Eliminate Red"]
        for op in color_ops:
            btn = ttk.Button(self.color_ops_frame, text=op,
                           command=lambda x=op: self.color_operation(x))
            btn.pack(pady=2, padx=5, fill=tk.X)
            self.single_op_buttons.append(btn)
            btn.state(['disabled'])

        # 3. Histogram Operations
        self.hist_ops_frame = ttk.LabelFrame(self.left_ops_frame, text="3. Histogram Operations")
        self.hist_ops_frame.pack(fill=tk.X, padx=5, pady=5)
        
        hist_ops = ["Histogram Stretching", "Histogram Equalization"]
        for op in hist_ops:
            btn = ttk.Button(self.hist_ops_frame, text=op,
                           command=lambda x=op: self.histogram_operation(x))
            btn.pack(pady=2, padx=5, fill=tk.X)
            self.single_op_buttons.append(btn)
            btn.state(['disabled'])

        # 4. Neighborhood Processing
        self.neigh_ops_frame = ttk.LabelFrame(self.left_ops_frame, text="4. Neighborhood Processing")
        self.neigh_ops_frame.pack(fill=tk.X, padx=5, pady=5)
        
        neigh_ops = ["Average Filter", "Laplacian Filter", "Maximum Filter", 
                    "Minimum Filter", "Median Filter", "Mode Filter"]
        for op in neigh_ops:
            btn = ttk.Button(self.neigh_ops_frame, text=op,
                           command=lambda x=op: self.neighborhood_operation(x))
            btn.pack(pady=2, padx=5, fill=tk.X)
            self.single_op_buttons.append(btn)
            btn.state(['disabled'])

        # Right Column Operations (5-8)
        # 5. Image Restoration
        self.rest_ops_frame = ttk.LabelFrame(self.right_ops_frame, text="5. Image Restoration")
        self.rest_ops_frame.pack(fill=tk.X, padx=5, pady=5)
        
        rest_ops = ["Salt & Pepper - Average", "Salt & Pepper - Median", 
                   "Salt & Pepper - Outlier", "Gaussian - Image Averaging",
                   "Gaussian - Average Filter"]
        for op in rest_ops:
            btn = ttk.Button(self.rest_ops_frame, text=op,
                           command=lambda x=op: self.restoration_operation(x))
            btn.pack(pady=2, padx=5, fill=tk.X)
            self.single_op_buttons.append(btn)
            btn.state(['disabled'])

        # 6. Image Segmentation
        self.seg_ops_frame = ttk.LabelFrame(self.right_ops_frame, text="6. Image Segmentation")
        self.seg_ops_frame.pack(fill=tk.X, padx=5, pady=5)
        
        seg_ops = ["Basic Global Thresholding", "Automatic Thresholding", 
                  "Adaptive Thresholding"]
        for op in seg_ops:
            btn = ttk.Button(self.seg_ops_frame, text=op,
                           command=lambda x=op: self.segmentation_operation(x))
            btn.pack(pady=2, padx=5, fill=tk.X)
            self.single_op_buttons.append(btn)
            btn.state(['disabled'])

        # 7. Edge Detection
        self.edge_ops_frame = ttk.LabelFrame(self.right_ops_frame, text="7. Edge Detection")
        self.edge_ops_frame.pack(fill=tk.X, padx=5, pady=5)
        
        edge_ops = ["Sobel Detector"]
        for op in edge_ops:
            btn = ttk.Button(self.edge_ops_frame, text=op,
                           command=lambda x=op: self.edge_operation(x))
            btn.pack(pady=2, padx=5, fill=tk.X)
            self.single_op_buttons.append(btn)
            btn.state(['disabled'])

        # 8. Mathematical Morphology
        self.morph_ops_frame = ttk.LabelFrame(self.right_ops_frame, text="8. Mathematical Morphology")
        self.morph_ops_frame.pack(fill=tk.X, padx=5, pady=5)
        
        morph_ops = ["Dilation", "Erosion"]
        for op in morph_ops:
            btn = ttk.Button(self.morph_ops_frame, text=op,
                           command=lambda x=op: self.morphology_operation(x))
            btn.pack(pady=2, padx=5, fill=tk.X)
            self.single_op_buttons.append(btn)
            btn.state(['disabled'])

    def create_matplotlib_canvas(self):
        self.fig, self.ax = plt.subplots(figsize=(8, 6))
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.main_frame)
        self.canvas.get_tk_widget().pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=10)

    def create_bottom_buttons(self):
        self.reset_btn = ttk.Button(self.bottom_frame, text="Reset", command=self.reset)
        self.reset_btn.pack(side=tk.LEFT, padx=5)

        self.exit_btn = ttk.Button(self.bottom_frame, text="Exit", command=self.root.quit)
        self.exit_btn.pack(side=tk.RIGHT, padx=5)

    def load_image1(self):
        file_path = filedialog.askopenfilename(
            filetypes=[("Image files", "*.png *.jpg *.jpeg *.bmp *.gif *.tiff")])
        if file_path:
            self.image1 = Image.open(file_path)
            self.img1_label.config(text=f"Loaded: {file_path.split('/')[-1]}")
            # Enable single image operations
            for btn in self.single_op_buttons:
                btn.state(['!disabled'])

    def load_image2(self):
        file_path = filedialog.askopenfilename(
            filetypes=[("Image files", "*.png *.jpg *.jpeg *.bmp *.gif *.tiff")])
        if file_path:
            self.image2 = Image.open(file_path)
            self.img2_label.config(text=f"Loaded: {file_path.split('/')[-1]}")
            # Enable dual image operations
            for btn in self.dual_op_buttons:
                btn.state(['!disabled'])

    def single_image_operation(self, operation):
        print(f"Single image operation: {operation}")

    def apply_addition(self):
        if self.image1 is None or self.image2 is None:
            return
        x1 = np.array(self.image1)
        x2 = np.array(self.image2)
        y = addition(x1, x2)
        self.display_results(x1, x2, y, "Addition Result")

    def apply_subtraction(self):
        if self.image1 is None or self.image2 is None:
            return
        x1 = np.array(self.image1)
        x2 = np.array(self.image2)
        y = subtraction(x1, x2)
        self.display_results(x1, x2, y, "Subtraction Result")

    def apply_division(self):
        if self.image1 is None or self.image2 is None:
            return
        x1 = np.array(self.image1)
        x2 = np.array(self.image2)
        y = division(x1, x2)
        self.display_results(x1, x2, y, "Division Result")

    def apply_complement(self):
        if self.image1 is None:
            return
        x1 = np.array(self.image1)
        y = complement(x1)
        # Display only two images for single image operations
        self.fig.clf()
        plt.subplot(121), plt.imshow(x1), plt.title('Original Image'), plt.axis('off')
        plt.subplot(122), plt.imshow(y), plt.title('Complement Result'), plt.axis('off')
        self.canvas.draw()

    def color_operation(self, operation):
        if self.image1 is None:
            return
        image = np.array(self.image1)
        if operation == "Change Red":
            result = change_red_lighting(image)
        elif operation == "Swap R to G":
            result = swap_r_to_g(image)
        elif operation == "Eliminate Red":
            result = eliminate_red(image)
        self.display_results(image, np.zeros_like(image), result, f"{operation} Result")

    def display_results(self, img1, img2, result, title):
        self.fig.clf()

        def show_img(idx, img, t):
            if len(img.shape) == 2 or (len(img.shape) == 3 and img.shape[2] == 1):
                plt.subplot(idx), plt.imshow(img, cmap='gray'), plt.title(t), plt.axis('off')
            else:
                plt.subplot(idx), plt.imshow(img), plt.title(t), plt.axis('off')

        if img2.any():
            show_img(131, img1, 'Image 1')
            show_img(132, img2, 'Image 2')
            show_img(133, result, title)
        else:
            if "Histogram" in title:
                show_img(221, img1, 'Original Image')
                show_img(222, result, title)
                plt.subplot(223), plt.hist(img1.ravel(), 256, [0, 256]), plt.title('Original Histogram')
                plt.subplot(224), plt.hist(result.ravel(), 256, [0, 255]), plt.title('Result Histogram')
            else:
                show_img(121, img1, 'Original Image')
                show_img(122, result, title)

        self.canvas.draw()

    def reset(self):
        self.fig.clf()
        self.canvas.draw()
        self.img1_label.config(text="No image loaded")
        self.img2_label.config(text="No image loaded")
        self.image1 = None
        self.image2 = None
        # Disable all buttons
        for btn in self.dual_op_buttons + self.single_op_buttons:
            btn.state(['disabled'])

    # Add these new operation handler methods
    def histogram_operation(self, operation):
        if self.image1 is None:
            return
        image = np.array(self.image1)
        if operation == "Histogram Stretching":
            result = histogram_stretching_gray(image)
        elif operation == "Histogram Equalization":
            result = histogram_equalization_gray(image)
        self.display_results(image, np.zeros_like(image), result, f"{operation} Result")

    def neighborhood_operation(self, operation):
        if self.image1 is None:
            return
        image = np.array(self.image1)
        if operation == "Average Filter":
            result = average_filter(image)
        elif operation == "Laplacian Filter":
            result = laplacian_filter(image)
        elif operation == "Maximum Filter":
            result = maximum_filter(image)
        elif operation == "Minimum Filter":
            result = minimum_filter(image)
        elif operation == "Median Filter":
            result = median_filter(image)
        elif operation == "Mode Filter":
            result = mode_filter(image)
        self.display_results(image, np.zeros_like(image), result, f"{operation} Result")

    def restoration_operation(self, operation):
        if self.image1 is None:
            return
        image = np.array(self.image1)
        if operation == "Salt & Pepper - Average":
            result = salt_pepper_avg(image)
        elif operation == "Salt & Pepper - Median":
            result = salt_pepper_median(image)
        elif operation == "Salt & Pepper - Outlier":
            result = salt_pepper_outlier(image)
        elif operation == "Gaussian - Image Averaging":
            result = gaussian_image_averaging([image])  # Need multiple images ideally
        elif operation == "Gaussian - Average Filter":
            result = gaussian_average_filter(image)
        self.display_results(image, np.zeros_like(image), result, f"{operation} Result")

    def segmentation_operation(self, operation):
        if self.image1 is None:
            return
        image = np.array(self.image1)
        if operation == "Basic Global Thresholding":
            result = basic_global_thresholding(image)
            if len(result) == 3:  # If we got both images and threshold value
                thresholded_img, original_img, threshold_value = result
                # Display results with histograms
                self.fig.clf()
                plt.subplot(221), plt.imshow(original_img, cmap='gray'), plt.title('Original Image'), plt.axis('off')
                plt.subplot(222), plt.imshow(thresholded_img, cmap='gray'), plt.title(f'Thresholded Image (T={threshold_value})'), plt.axis('off')
                plt.subplot(223), plt.hist(original_img.ravel(), 256, [0, 256]), plt.title('Original Histogram')
                plt.subplot(224), plt.hist(thresholded_img.ravel(), 256, [0, 256]), plt.title('Thresholded Histogram')
                self.canvas.draw()
            else:
                self.display_results(image, np.zeros_like(image), result, f"{operation} Result")
        elif operation == "Automatic Thresholding":
            result = automatic_thresholding(image)
            self.display_results(image, np.zeros_like(image), result, f"{operation} Result")
        elif operation == "Adaptive Thresholding":
            result = adaptive_thresholding(image)
            self.display_results(image, np.zeros_like(image), result, f"{operation} Result")

    def edge_operation(self, operation):
        if self.image1 is None:
            return
        image = np.array(self.image1)
        if operation == "Sobel Detector":
            result = sobel_detector(image)
        self.display_results(image, np.zeros_like(image), result, f"{operation} Result")

    def morphology_operation(self, operation):
        if self.image1 is None:
            messagebox.showerror("Error", "No image loaded.")
            return

        try:
            # إدخال حجم الكيرنل من المستخدم
            k_size = simpledialog.askinteger("Kernel Size", "Enter kernel size (e.g. 3 for 3x3):", minvalue=1)
            if k_size is None:
                return  # المستخدم لغى الإدخال
            kernel = np.ones((k_size, k_size), dtype=np.uint8)
        except Exception as e:
            messagebox.showerror("Error", f"Invalid kernel size: {e}")
            return

        image = np.array(self.image1)

        if operation == "Dilation":
            result = image_dilation(image, kernel)
        elif operation == "Erosion":
            # استخدام نفس مبدأ الديليشن لكن لتآكل (بشكل يدوي لو عندك دالة مخصصة)
            result =image_erosion(image,kernel)
        else:
            messagebox.showerror("Error", f"Unsupported operation: {operation}")
            return

        # عرض النتائج
        self.display_results(image, np.zeros_like(image), result, f"{operation} Result")


def main():
    try:
        root = tk.Tk()
        root.geometry("1000x800")
        app = ImageProcessingGUI(root)
        root.mainloop()
    except Exception as e:
        messagebox.showerror("Error", f"An error occurred: {str(e)}")
        sys.exit(1)


if __name__ == "__main__":
    main()