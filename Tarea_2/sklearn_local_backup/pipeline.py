class Pipeline:
    def __init__(self, steps, *args, **kwargs):
        self.steps = steps
        self.args = args
        self.kwargs = kwargs

    def fit(self, X, y=None):
        return self

    def predict(self, X):
        return X
