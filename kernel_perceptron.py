import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_circles

# --- BƯỚC 1: ĐỊNH NGHĨA HÀM KERNEL ---
# Đây là "lối tắt" toán học của chúng ta.
# Thay vì biến đổi x thành vector khổng lồ φ(x), ta dùng hàm này.
def polynomial_kernel(x1, x2, degree=2):
    """
    Tính toán tích vô hướng φ(x1) ⋅ φ(x2) bằng công thức kernel đa thức.
    K(x, z) = (x ⋅ z + 1)^d
    """
    # np.dot(x1, x2) chính là phép nhân vô hướng x ⋅ z
    return (np.dot(x1, x2) + 1) ** degree

# --- BƯỚC 2: XÂY DỰNG LỚP PERCEPTRON KERNEL HÓA ---
class KernelPerceptron:
    def __init__(self, kernel_func, epochs=10):
        self.kernel = kernel_func  # Hàm kernel sẽ được sử dụng
        self.epochs = epochs       # Số lần lặp qua toàn bộ dữ liệu
        self.alpha = None          # Các hệ số alpha, khởi tạo khi huấn luyện
        self.bias = 0              # Bias b
        self.X_train = None        # Dùng để lưu lại dữ liệu huấn luyện
        self.y_train = None

    def train(self, X, y):
        n_samples, n_features = X.shape
        # Khởi tạo alpha cho mỗi điểm dữ liệu bằng 0
        self.alpha = np.zeros(n_samples)
        self.X_train = X
        self.y_train = y

        print("Bắt đầu huấn luyện Perceptron Kernel hóa...")
        for epoch in range(self.epochs):
            for i in range(n_samples):
                # --- PHẦN CỐT LÕI CỦA THUẬT TOÁN ---
                # Tính toán mức kích hoạt 'a' bằng công thức kernel
                # a = Σ α_m * K(x_m, x_i) + b
                activation = 0
                for j in range(n_samples):
                    activation += self.alpha[j] * self.kernel(self.X_train[j], self.X_train[i])
                activation += self.bias
                
                # Kiểm tra lỗi và cập nhật alpha, bias
                # if y[i] * a <= 0
                if self.y_train[i] * activation <= 0:
                    self.alpha[i] += self.y_train[i]
                    self.bias += self.y_train[i]
        print("...Huấn luyện hoàn tất!")

    def predict(self, X_test):
        # Dự đoán cho một hoặc nhiều điểm dữ liệu mới
        predictions = []
        for x_i in X_test:
            activation = 0
            for j in range(len(self.X_train)):
                activation += self.alpha[j] * self.kernel(self.X_train[j], x_i)
            activation += self.bias
            predictions.append(np.sign(activation))
        return np.array(predictions)

# --- BƯỚC 3: CHƯƠNG TRÌNH CHÍNH ---
if __name__ == "__main__":
    # 1. Tạo dữ liệu vòng tròn không khả phân tuyến tính
    X, y = make_circles(n_samples=100, factor=0.5, noise=0.1, random_state=42)
    # Chuyển nhãn {0, 1} thành {-1, 1} để phù hợp với Perceptron
    y[y == 0] = -1

    # 2. Khởi tạo và huấn luyện mô hình
    kernel_perceptron = KernelPerceptron(kernel_func=polynomial_kernel, epochs=20)
    kernel_perceptron.train(X, y)

    # 3. Trực quan hóa kết quả
    print("Đang vẽ biểu đồ đường biên quyết định...")
    plt.figure(figsize=(10, 8))
    
    # Tạo một lưới các điểm để tô màu đường biên
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.02),
                         np.arange(y_min, y_max, 0.02))
    
    # Dự đoán trên mọi điểm của lưới
    Z = kernel_perceptron.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)
    
    # Vẽ đường biên và các điểm dữ liệu
    plt.contourf(xx, yy, Z, cmap=plt.cm.RdYlBu, alpha=0.5)
    plt.scatter(X[:, 0], X[:, 1], c=y, cmap=plt.cm.RdYlBu)
    
    plt.title("Đường biên Quyết định của Perceptron Kernel hóa")
    plt.xlabel("Đặc trưng 1")
    plt.ylabel("Đặc trưng 2")
    plt.grid(True)
    plt.show()