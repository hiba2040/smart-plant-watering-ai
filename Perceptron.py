class Perceptron:
    def __init__(self, learning_rate=0.1, epochs=20):
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.weights = [0.0, 0.0, 0.0]
        self.bias = 0.0
        self.errors_per_epoch = []
        self.accuracy_per_epoch = []

    def activation(self, value):
        if value >= 0:
            return 1
        return 0

    def predict_one(self, x):
        total = 0.0
        for i in range(len(x)):
            total += x[i] * self.weights[i]
        total += self.bias
        return self.activation(total)

    def predict(self, X):
        predictions = []
        for x in X:
            predictions.append(self.predict_one(x))
        return predictions

    def fit(self, X, y):
        for epoch in range(self.epochs):
            errors = 0

            for i in range(len(X)):
                x = X[i]
                true_label = y[i]

                predicted = self.predict_one(x)
                update = self.learning_rate * (true_label - predicted)

                for j in range(len(self.weights)):
                    self.weights[j] = self.weights[j] + update * x[j]

                self.bias = self.bias + update

                if predicted != true_label:
                    errors += 1

            self.errors_per_epoch.append(errors)

            predictions = self.predict(X)
            correct = 0
            for k in range(len(y)):
                if predictions[k] == y[k]:
                    correct += 1

            accuracy = correct / len(y)
            self.accuracy_per_epoch.append(accuracy)