import math
import random
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

def sigmoid(z):
    return 1 / ( 1 + math.exp(-z) )

def forward_pass(w1, x1, w2, x2, b):
    z = w1 * x1 + w2 * x2 + b
    a = sigmoid(z)
    return a

def compute_loss(y_true, y_pred):
    epsilon = 10**(-12)
    a = min(max(y_pred, epsilon), 1 - epsilon) 
    loss = -(y_true * math.log(a) + (1 - y_true) * math.log(1 - a))
    return loss

def update_weights(w1, w2, b, x1, x2, y_true, y_pred, learning_rate):
    error = y_pred - y_true
    dw1 = error * x1
    dw2 = error * x2
    db = error

    w1 = w1 - learning_rate * dw1
    w2 = w2 - learning_rate * dw2
    b = b - learning_rate * db

    return w1, w2, b

def train(X, Y, epochs, learning_rate):
    w1 = random.uniform(-0.5, 0.5)
    w2 = random.uniform(-0.5, 0.5)
    b = random.uniform(-0.5, 0.5)

    for epoch in range(epochs):
        loss_y_true = []
        loss_y_pred = []

        weights1 = []
        weights2 = []
        bias = []

        for (x1, x2), y_true in zip(X, Y):
            y_pred = forward_pass(w1, x1, w2, x2, b)
            w1, w2, b = update_weights(w1, w2, b, x1, x2, y_true, y_pred, learning_rate)
            
            weights1.append(w1)
            weights2.append(w2)
            bias.append(b)
            loss_y_true.append(y_true)
            loss_y_pred.append(y_pred)
    
    return w1, w2, b

def predict(X, w1, w2, b):
    predictions = []
    for (x1, x2) in X:
        predictions.append(forward_pass(w1, x1, w2, x2, b))
    return predictions
        

x = np.linspace(0, 10, 2)
y =  2 * x + 1

train_points = [(0,0), (1,14), (2,7), (3,6), (4,20), (5,20), 
                (6,9), (7,1), (8,18), (9,4), (10, 10)]
train_truths = [0, 1, 1, 0, 1, 1, 0, 0, 1, 0, 0]

train_x, train_y = zip(*train_points)
plt.scatter(train_x, train_y, color='red', label='Train Points')
plt.legend()
plt.plot(x, y)
plt.xlabel("X-axis")
plt.ylabel("Y-axis")

(w1, w2, b) = train(train_points, train_truths, 500, 0.5)

test_points = [(0,0), (1,17), (4,15), (6,4), (7,20), (9,9)]
test_truths = [0, 1, 1, 0, 1, 0]
predictions = predict(test_points, w1, w2, b)

for i, prediction in enumerate(predictions):
    print("Prediction: ", round(prediction, 3), "Actual: ", test_truths[i])


test_x, test_y = zip(*test_points)
predicted_labels = [1 if p >= 0.5 else 0 for p in predictions]
plt.scatter(test_x, test_y, color='blue', marker='o', edgecolor='black', label='Test Points (Predicted)')

for (x, y, label) in zip(test_x, test_y, predicted_labels):
    plt.text(x, y, str(label), fontsize=9, ha='right', va='bottom')

plt.legend()
plt.savefig('plot.png')
