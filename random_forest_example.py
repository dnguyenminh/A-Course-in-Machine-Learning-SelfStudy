import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from collections import Counter

# --- Bước 1: Định nghĩa các thành phần của Cây ---

# Một Nút Lá, dùng để lưu dự đoán cuối cùng
class TreeLeaf:
    def __init__(self, label):
        self.prediction = label

# Một Nút Quyết định (Bên trong cây)
class TreeNode:
    def __init__(self, feature_idx, threshold, left_child, right_child):
        self.feature_idx = feature_idx     # Chỉ số của đặc trưng được chọn ngẫu nhiên
        self.threshold = threshold   # Ngưỡng được chọn ngẫu nhiên
        self.left_child = left_child     # Cây con cho nhánh "nhỏ hơn hoặc bằng"
        self.right_child = right_child   # Cây con cho nhánh "lớn hơn"

# --- Bước 2: Xây dựng một Cây Quyết định Ngẫu nhiên (theo logic sách) ---
class RandomDecisionTree:
    def __init__(self, max_depth):
        self.max_depth = max_depth
        self.root = None

    def _get_majority_vote(self, y):
        # Hàm trợ giúp: tìm nhãn phổ biến nhất trong một nút lá
        if len(y) == 0:
            return 0 # Trường hợp dự phòng nếu nút lá không có dữ liệu
        vote_counts = Counter(y)
        most_common_label = vote_counts.most_common(1)[0][0]
        return most_common_label

    def _build_tree(self, X, y, current_depth):
        # Điều kiện dừng (Base Case): 
        # 1. Đã đạt độ sâu tối đa, hoặc
        # 2. Tất cả các nhãn đều giống nhau (thuần khiết)
        if current_depth >= self.max_depth or len(np.unique(y)) == 1:
            return TreeLeaf(self._get_majority_vote(y))

        n_samples, n_features = X.shape
        
        # --- Đây là logic cốt lõi của Algorithm 32 ---
        # 1. Chọn một đặc trưng HOÀN TOÀN NGẪU NHIÊN
        random_feature_idx = np.random.randint(0, n_features)
        
        # 2. Chọn một ngưỡng (threshold) ngẫu nhiên
        # (Một cách đơn giản là chọn giá trị của đặc trưng đó tại một điểm ngẫu nhiên)
        random_sample_idx = np.random.randint(0, n_samples)
        random_threshold = X[random_sample_idx, random_feature_idx]
        
        # 3. Phân chia dữ liệu dựa trên đặc trưng và ngưỡng ngẫu nhiên
        left_indices = X[:, random_feature_idx] <= random_threshold
        right_indices = X[:, random_feature_idx] > random_threshold

        # Xử lý trường hợp một nhánh không có dữ liệu (hiếm khi xảy ra nhưng cần thiết)
        if np.sum(left_indices) == 0 or np.sum(right_indices) == 0:
             return TreeLeaf(self._get_majority_vote(y))

        # 4. Xây dựng cây con một cách đệ quy
        left_child = self._build_tree(X[left_indices], y[left_indices], current_depth + 1)
        right_child = self._build_tree(X[right_indices], y[right_indices], current_depth + 1)
        
        return TreeNode(random_feature_idx, random_threshold, left_child, right_child)

    def fit(self, X, y):
        # Bắt đầu xây dựng cây từ gốc
        self.root = self._build_tree(X, y, current_depth=0)
        
    def _traverse_tree(self, x, node):
        # Hàm đệ quy để dự đoán cho 1 điểm dữ liệu
        if isinstance(node, TreeLeaf):
            return node.prediction
        
        if x[node.feature_idx] <= node.threshold:
            return self._traverse_tree(x, node.left_child)
        else:
            return self._traverse_tree(x, node.right_child)

    def predict(self, X):
        # Dự đoán cho một mảng các điểm dữ liệu
        predictions = [self._traverse_tree(x_sample, self.root) for x_sample in X]
        return np.array(predictions)


# --- Bước 3: Xây dựng Rừng Ngẫu nhiên (Quản lý các cây) ---
class MyRandomForest:
    def __init__(self, K_trees, max_depth):
        self.K = K_trees
        self.max_depth = max_depth
        self.forest = [] # Rừng là một danh sách các cây

    def fit(self, X, y):
        print(f"Bắt đầu huấn luyện Rừng Ngẫu nhiên gồm {self.K} cây (độ sâu={self.max_depth})...")
        # Algorithm 32, Dòng 1-4: Lặp K lần
        for _ in range(self.K):
            tree = RandomDecisionTree(max_depth=self.max_depth)
            
            # Thuật toán trong sách nói: "fill in leaves by D"
            # Cách triển khai đệ quy của chúng ta đã làm điều này khi nó xây dựng cây.
            # Lưu ý: Chúng ta huấn luyện mỗi cây trên TOÀN BỘ tập dữ liệu D (không dùng Bagging)
            # để bám sát chính xác logic của Algorithm 32.
            tree.fit(X, y) 
            self.forest.append(tree)
        print("...Huấn luyện rừng hoàn tất!")

    def predict(self, X):
        # Thu thập phiếu bầu từ tất cả các cây trong rừng
        tree_votes = []
        for tree in self.forest:
            tree_votes.append(tree.predict(X))
            
        # tree_votes bây giờ là một ma trận (K_trees, n_samples)
        # Chuyển vị nó để có ma trận (n_samples, K_trees)
        votes_per_sample = np.array(tree_votes).T
        
        # Algorithm 32, Dòng 5: Trả về phiếu bầu đa số
        final_predictions = []
        for sample_votes in votes_per_sample:
            vote_counts = Counter(sample_votes)
            final_predictions.append(vote_counts.most_common(1)[0][0])
            
        return np.array(final_predictions)


# --- Bước 4: Chương trình chính ---
if __name__ == "__main__":
    # 1. Tạo và chia dữ liệu "Hai Vầng trăng"
    X, y = make_moons(n_samples=500, noise=0.3, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 2. Huấn luyện Rừng Ngẫu nhiên "từ đầu" của chúng ta
    # Chúng ta xây 100 cây, mỗi cây có độ sâu tối đa là 10
    rf_model_scratch = MyRandomForest(K_trees=100, max_depth=10)
    rf_model_scratch.fit(X_train, y_train)

    # 3. Đánh giá mô hình
    y_pred = rf_model_scratch.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\nĐộ chính xác cuối cùng trên tập Test (từ code 'scratch'): {accuracy * 100:.2f}%")

    # 4. Trực quan hóa kết quả
    print("Đang vẽ biểu đồ đường biên quyết định...")

    def plot_decision_boundary(model, X, y):
        x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
        y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5
        xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.02),
                             np.arange(y_min, y_max, 0.02))
        
        Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
        Z = Z.reshape(xx.shape)
        
        plt.contourf(xx, yy, Z, cmap=plt.cm.RdYlBu, alpha=0.5)
        plt.scatter(X[:, 0], X[:, 1], c=y, cmap=plt.cm.RdYlBu, edgecolors='k')
        plt.title("Rừng Ngẫu nhiên (Từ Scratch - theo Algorithm 32)")
        plt.xlabel("Đặc trưng 1")
        plt.ylabel("Đặc trưng 2")
        plt.grid(True)
        plt.show()

    plot_decision_boundary(rf_model_scratch, X, y)