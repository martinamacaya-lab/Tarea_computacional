class RandomForestRegressor:
    def __init__(self, *args, **kwargs):
        self.args = args
        self.kwargs = kwargs

    def fit(self, X, y):
        return self

    def predict(self, X):
        return X
