import numpy as np

def tanh(x):
    return np.tanh(x)

def tanh_derivative(x):
    return 1.0 - np.tanh(x)**2

class NeuronNetwork:
    def __init__(self, input_size, hidden_size, output_size):
        self.W_h = np.random.rand(input_size, hidden_size)*0.1
        self.b_h = np.zeros((1, hidden_size))   
        self.W_o = np.random.rand(hidden_size, output_size)*0.1
        self.b_o = np.zeros((1, output_size))
        

    def forward_pass(self, X):
        # Forward pass
        a_h = np.dot(X, self.W_h) + self.b_h
        h = tanh(a_h)

        a_o = np.dot(h, self.W_o) + self.b_o
        y_hat = a_o  # Linear activation for output layer

        return y_hat, h, a_h

    def backward_pass(self, X, y, y_hat, h, a_h):
        # Backward pass
        delta_o = (y_hat - y)  # Derivative of loss w.r.t. output

        grad_Wo = np.dot(h.T, delta_o)
        grad_bo = np.sum(delta_o, axis=0, keepdims=True)

        delta_h = np.dot(delta_o, self.W_o.T) * tanh_derivative(a_h)

        grad_Wh = np.dot(X.T, delta_h)
        grad_bh = np.sum(delta_h, axis=0, keepdims=True)

        return grad_Wh, grad_bh, grad_Wo, grad_bo
    
    def update_weights(self, grad_Wh, grad_bh, grad_Wo, grad_bo, learning_rate=0.01):
        # Update weights and biases
        self.W_h -= learning_rate * grad_Wh
        self.b_h -= learning_rate * grad_bh
        self.W_o -= learning_rate * grad_Wo
        self.b_o -= learning_rate * grad_bo

    def train(self, X, y, epochs=1000, learning_rate=0.01):
        for epoch in range(epochs):
            y_hat, h, a_h = self.forward_pass(X)

            loss = 0.5*np.mean((y - y_hat) ** 2)
            if epoch % 1000 == 0:
                print(f'Vòng lặp {epoch}, Mất mát: {loss:.6f}')
            
            grad_Wh, grad_bh, grad_Wo, grad_bo = self.backward_pass(X, y, y_hat, h, a_h)
            self.update_weights(grad_Wh, grad_bh, grad_Wo, grad_bo, learning_rate)

    def predict(self, X):
        y_hat, _, _ = self.forward_pass(X)
        return 1 if y_hat[0][0] >= 0.5 else 0
    
if __name__ == "__main__":
    # Example usage
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    y = np.array([[0], [1], [1], [0]])  # XOR problem

    nn = NeuronNetwork(input_size=2, hidden_size=3, output_size=1)
    print("Bắt đầu quá trình huấn luyện...")
    nn.train(X, y, epochs=10000, learning_rate=0.1)
    print("...Quá trình huấn luyện hoàn tất.")
    print("-"*30)

    print("Kiểm tra kết quả dự đoán sau khi huấn luyện:")
    for i in range(len(X)):
        input_data = X[i:i+1]
        prediction = nn.predict(input_data)
        print(f'Đầu vào: {input_data[0]}, Dự đoán đầu ra: {prediction}  (Đầu ra đúng: {y[i][0]})')