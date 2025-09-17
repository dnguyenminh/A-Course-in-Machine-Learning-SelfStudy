import numpy as np
import sklearn.datasets
import sklearn.model_selection
import matplotlib.pyplot as plt

# Định nghĩa hàm kích hoạt tanh và đạo hàm của nó
def tanh(x):
    return np.tanh(x)

def tanh_derivative(x):
    return 1.0 - np.tanh(x)**2

# Lớp Mạng Nơ-ron (Phiên bản cuối cùng)
class NeuralNetwork:
    def __init__(self, input_size, hidden_size, output_size):
        # Khởi tạo trọng số ngẫu nhiên
        self.W_h = np.random.randn(input_size, hidden_size) * 0.1
        self.b_h = np.zeros((1, hidden_size))
        self.W_o = np.random.randn(hidden_size, output_size) * 0.1
        self.b_o = np.zeros((1, output_size))
        
    def forward_pass(self, x):
        a_h = np.dot(x, self.W_h) + self.b_h
        h = tanh(a_h)
        a_out = np.dot(h, self.W_o) + self.b_o
        # Dùng hàm sigmoid cho đầu ra để xác suất trong khoảng (0,1)
        y_hat = 1 / (1 + np.exp(-a_out))
        return y_hat, h, a_h

    def backward_pass(self, x, y, y_hat, h, a_h):
        # Lỗi ở lớp ra
        delta_out = y_hat - y
        grad_Wo = np.dot(h.T, delta_out)
        grad_bo = np.sum(delta_out, axis=0, keepdims=True)
        
        # Lan truyền lỗi về lớp ẩn
        delta_h = np.dot(delta_out, self.W_o.T) * tanh_derivative(a_h)
        grad_Wh = np.dot(x.T, delta_h)
        grad_bh = np.sum(delta_h, axis=0, keepdims=True)
        
        return grad_Wh, grad_bh, grad_Wo, grad_bo

    def update_weights(self, grad_Wh, grad_bh, grad_Wo, grad_bo, learning_rate):
        self.W_h -= learning_rate * grad_Wh
        self.b_h -= learning_rate * grad_bh
        self.W_o -= learning_rate * grad_Wo
        self.b_o -= learning_rate * grad_bo

    # Vòng lặp huấn luyện với logic Dừng sớm cải tiến
    def train(self, X_train, y_train, X_val, y_val, epochs, learning_rate, patience=500, min_delta=1e-7):
        best_val_loss = float('inf')
        patience_counter = 0
        best_weights = {}
        # Lưu lại lịch sử loss để vẽ biểu đồ
        history = {'train_loss': [], 'val_loss': []}

        for epoch in range(epochs):
            # Huấn luyện trên tập training
            y_hat, h, a_h = self.forward_pass(X_train)
            grad_Wh, grad_bh, grad_Wo, grad_bo = self.backward_pass(X_train, y_train, y_hat, h, a_h)
            self.update_weights(grad_Wh, grad_bh, grad_Wo, grad_bo, learning_rate)

            # Sau mỗi 100 vòng, kiểm tra trên tập validation
            if epoch % 100 == 0:
                y_val_hat, _, _ = self.forward_pass(X_val)
                val_loss = 0.5 * np.mean((y_val - y_val_hat)**2)
                train_loss = 0.5 * np.mean((y_train - y_hat)**2)
                
                history['train_loss'].append(train_loss)
                history['val_loss'].append(val_loss)
                print(f'Vòng lặp {epoch}, Training Loss: {train_loss:.6f}, Validation Loss: {val_loss:.6f}')
                
                # --- LOGIC DỪNG SỚM NÂNG CẤP ---
                # 1. Dừng nếu loss đã quá nhỏ, không cần học thêm
                if val_loss < 1e-6:
                    print(f"\nValidation loss rất nhỏ. Dừng huấn luyện sớm.")
                    best_weights = {
                        'W_h': self.W_h.copy(), 'b_h': self.b_h.copy(),
                        'W_o': self.W_o.copy(), 'b_o': self.b_o.copy()
                    }
                    break

                # 2. Dừng nếu không có cải thiện đáng kể (lớn hơn min_delta)
                if val_loss < best_val_loss - min_delta:
                    best_val_loss = val_loss
                    patience_counter = 0 # Reset bộ đếm kiên nhẫn
                    # Lưu lại bộ trọng số tốt nhất
                    best_weights = {
                        'W_h': self.W_h.copy(), 'b_h': self.b_h.copy(),
                        'W_o': self.W_o.copy(), 'b_o': self.b_o.copy()
                    }
                else:
                    patience_counter += 1 # Tăng bộ đếm nếu không cải thiện
                
                if patience_counter >= patience:
                    print(f"\nDừng sớm ở vòng lặp {epoch}! Không có cải thiện trên tập validation trong {patience} lần kiểm tra.")
                    # Khôi phục lại bộ trọng số tốt nhất đã lưu
                    if best_weights:
                        self.W_h = best_weights['W_h']
                        self.b_h = best_weights['b_h']
                        self.W_o = best_weights['W_o']
                        self.b_o = best_weights['b_o']
                    break
        
        return history

    def predict(self, x):
        y_hat, _, _ = self.forward_pass(x)
        return 1 if y_hat[0][0] >= 0.5 else 0

# --- Chương trình chính ---
if __name__ == "__main__":
    # 1. Tạo và chia dữ liệu
    X, y_original = sklearn.datasets.make_moons(n_samples=500, noise=0.15, random_state=42)
    y = y_original.reshape(-1, 1) # Chuyển y thành vector cột
    X_train, X_val, y_train, y_val = sklearn.model_selection.train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # 2. Vẽ biểu đồ dữ liệu đầu vào (EDA)
    plt.figure(figsize=(10, 6))
    plt.scatter(X_train[:, 0], X_train[:, 1], c=y_train.ravel(), cmap=plt.cm.Spectral, label='Training Data')
    plt.scatter(X_val[:, 0], X_val[:, 1], c=y_val.ravel(), cmap=plt.cm.Spectral, marker='x', s=80, label='Validation Data')
    plt.title("Biểu đồ Dữ liệu Đầu vào 'Hai Vầng trăng'")
    plt.xlabel("Đặc trưng 1")
    plt.ylabel("Đặc trưng 2")
    plt.legend()
    plt.grid(True)
    plt.show()

    # 3. Khởi tạo và huấn luyện mạng
    print("\nBắt đầu quá trình huấn luyện...")
    nn = NeuralNetwork(input_size=2, hidden_size=16, output_size=1)
    history = nn.train(X_train, y_train, X_val, y_val, epochs=50000, learning_rate=0.01, patience=500)
    print("...Huấn luyện hoàn tất!")
    print("-" * 30)

    # 4. Đánh giá độ chính xác cuối cùng
    correct_predictions = 0
    for i in range(len(X_val)):
        prediction = nn.predict(X_val[i:i+1])
        if prediction == y_val[i][0]:
            correct_predictions += 1
    accuracy = (correct_predictions / len(X_val)) * 100
    print(f"Độ chính xác cuối cùng trên tập Validation: {accuracy:.2f}%")
    
    # 5. Vẽ biểu đồ quá trình học
    plt.figure(figsize=(10, 6))
    plt.plot(history['train_loss'], label='Training Loss')
    plt.plot(history['val_loss'], label='Validation Loss')
    plt.legend()
    plt.xlabel("Số lần kiểm tra (x100 Vòng lặp)")
    plt.ylabel("Mất mát (Loss)")
    plt.title("Biểu đồ Huấn luyện & Dừng sớm")
    plt.grid(True)
    plt.show()