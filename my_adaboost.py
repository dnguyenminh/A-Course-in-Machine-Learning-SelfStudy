import numpy as np
from sklearn.tree import DecisionTreeClassifier
import matplotlib.pyplot as plt

class MyAdaBoost:
    """
    Triển khai thuật toán AdaBoost từ đầu dựa trên lý thuyết của sách.
    Chúng ta dùng DecisionTreeClassifier(max_depth=1) làm Trình học yếu (W).
    """

    def __init__(self, K_iterations):
        self.K = K_iterations  # Số lượng trình học yếu (vòng lặp boosting)
        self.alphas = []       # Danh sách để lưu các trọng số alpha
        self.learners = []     # Danh sách để lưu các trình học yếu

    def train(self, X, y):
        n_samples = len(y)
        
        # 1. Khởi tạo trọng số d(0) đồng nhất cho mọi ví dụ (Dòng 1 trong Thuật toán 31)
        d_weights = np.full(n_samples, (1 / n_samples))

        print(f"Bắt đầu huấn luyện với {n_samples} mẫu. Chạy {self.K} vòng lặp boosting...")
        print(f"Trọng số ban đầu: {d_weights}")

        # 2. Bắt đầu vòng lặp từ k=1 đến K (Dòng 2 trong Thuật toán 31)
        for k in range(self.K):
            
            # 3. Huấn luyện trình học yếu W trên dữ liệu có trọng số d (Dòng 3)
            # sklearn hỗ trợ dữ liệu có trọng số qua tham số 'sample_weight'
            weak_learner = DecisionTreeClassifier(max_depth=1)
            weak_learner.fit(X, y, sample_weight=d_weights)

            # 4. Lấy dự đoán của trình học yếu (Dòng 4)
            y_hat_k = weak_learner.predict(X)

            # 5. Tính tổng lỗi có trọng số epsilon (Dòng 5)
            # Chúng ta tìm tất cả các điểm mà y_hat != y (dự đoán sai)
            error_mask = (y_hat_k != y)
            epsilon_k = np.sum(d_weights[error_mask])

            # Thêm một số rất nhỏ (epsilon) để tránh chia cho 0 nếu lỗi bằng 0
            if epsilon_k == 0: epsilon_k = 1e-10 

            # 6. Tính alpha (trọng số bỏ phiếu của trình học này) (Dòng 6)
            alpha_k = 0.5 * np.log((1.0 - epsilon_k) / epsilon_k)

            # 7. Cập nhật trọng số d cho vòng lặp tiếp theo (Dòng 7)
            # (Lưu ý: y_hat_k * y sẽ là +1 nếu đúng, -1 nếu sai)
            exponent = -1 * alpha_k * y * y_hat_k
            d_weights = d_weights * np.exp(exponent)
            
            # Chuẩn hóa (phần 1/Z trong thuật toán) để d_weights luôn có tổng bằng 1
            d_weights = d_weights / np.sum(d_weights)

            # Lưu lại trình học và alpha của nó
            self.learners.append(weak_learner)
            self.alphas.append(alpha_k)
            
            print(f"\n--- Vòng lặp {k+1} ---")
            print(f"   Lỗi có trọng số (epsilon): {epsilon_k:.4f}")
            print(f"   Trọng số vote (alpha): {alpha_k:.4f}")
            print(f"   Trọng số dữ liệu mới (đã cập nhật): {np.round(d_weights, 3)}")


    def predict(self, X):
        # 9. Đưa ra dự đoán cuối cùng (Dòng 9 trong Thuật toán 31)
        # Đây là một cuộc bỏ phiếu có trọng số của TẤT CẢ các trình học yếu
        
        n_samples = X.shape[0]
        final_scores = np.zeros(n_samples)
        
        # Lặp qua tất cả các trình học yếu và các alpha tương ứng của chúng
        for alpha, learner in zip(self.alphas, self.learners):
            # Mỗi trình học yếu đưa ra dự đoán (-1 hoặc +1)
            # rồi nhân với "tiếng nói" (alpha) của nó
            final_scores += alpha * learner.predict(X)
            
        # Kết quả cuối cùng là dấu của tổng điểm
        return np.sign(final_scores)

    def decision_function(self, X):
        # Hàm này trả về tổng điểm thô (raw score) trước khi lấy dấu
        n_samples = X.shape[0]
        final_scores = np.zeros(n_samples)
            
        # Lặp qua tất cả các trình học yếu và các alpha tương ứng của chúng
        for alpha, learner in zip(self.alphas, self.learners):
            final_scores += alpha * learner.predict(X)
            
        return final_scores    

# --- Chương trình chính ---
if __name__ == "__main__":
    
    # 1. Tạo một bộ dữ liệu đơn giản (không khả phân tuyến tính với 1 đường cắt)
    # 10 điểm dữ liệu 1D
    X_train = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10]).reshape(-1, 1)
    
    # Các nhãn: [+1, +1, +1, -1, -1, -1, +1, +1, +1, -1]
    # Một gốc cây (1 đường cắt) không bao giờ có thể phân loại đúng bộ này
    y_train = np.array([1, 1, 1, -1, -1, -1, 1, 1, 1, -1])

    # 2. Huấn luyện mô hình AdaBoost của chúng ta với K=3 trình học yếu
    my_model = MyAdaBoost(K_iterations=3)
    my_model.train(X_train, y_train)

    # 3. Dự đoán trên dữ liệu huấn luyện để xem kết quả
    predictions = my_model.predict(X_train)

    print("\n" + "="*30)
    print("SO SÁNH KẾT QUẢ CUỐI CÙNG")
    print(f"Nhãn đúng:      {y_train}")
    print(f"Dự đoán tổ hợp: {predictions.astype(int)}")
    print(f"Kết quả chính xác? -> {np.all(y_train == predictions)}")

    # ===============================================
    # PHẦN CODE MỚI ĐỂ VẼ BIỂU ĐỒ
    # ===============================================
    import matplotlib.pyplot as plt

    print("\nĐang tạo biểu đồ đường biên quyết định...")
    
    # 1. Tạo một dải các điểm X_test (từ 0 đến 11) để vẽ đường biên
    x_test_grid = np.linspace(0, 11, 200).reshape(-1, 1)
    
    # 2. Lấy điểm số quyết định thô từ mô hình đã huấn luyện
    y_decision_scores = my_model.decision_function(x_test_grid)
    
    # 3. Vẽ biểu đồ
    plt.figure(figsize=(12, 7))
    
    # Vẽ đường quyết định (tổng điểm) - đây là đường lượn sóng
    plt.plot(x_test_grid, y_decision_scores, label='Tổng điểm Quyết định AdaBoost', color='red', linewidth=2)
    
    # Thêm một đường 0 ngang (ranh giới giữa +1 và -1)
    plt.axhline(0, color='grey', linestyle='--', label='Ngưỡng Quyết định (0.0)')
    
    # Vẽ dữ liệu huấn luyện gốc lên trên
    plt.scatter(X_train[y_train==1], y_train[y_train==1], 
                label='Nhãn gốc +1', color='blue', s=100, alpha=0.7)
    plt.scatter(X_train[y_train==-1], y_train[y_train==-1], 
                label='Nhãn gốc -1', color='green', s=100, alpha=0.7)
    
    plt.title('Cách AdaBoost kết hợp các Gốc cây (Stumps) để tạo đường biên phức tạp')
    plt.xlabel('Đặc trưng X')
    plt.ylabel('Tổng điểm Quyết định / Nhãn Y')
    plt.legend()
    plt.grid(True)
    plt.show()    