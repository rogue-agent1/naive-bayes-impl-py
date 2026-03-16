#!/usr/bin/env python3
"""Gaussian Naive Bayes classifier."""
import math
from collections import defaultdict

class GaussianNB:
    def fit(self, X, y):
        self.classes = list(set(y)); self.stats = {}; self.priors = {}
        n = len(y)
        for c in self.classes:
            xi = [X[i] for i in range(n) if y[i]==c]
            self.priors[c] = len(xi)/n
            d = len(X[0]); means = []; stds = []
            for j in range(d):
                vals = [x[j] for x in xi]
                mu = sum(vals)/len(vals)
                var = sum((v-mu)**2 for v in vals)/len(vals)
                means.append(mu); stds.append(max(math.sqrt(var), 1e-10))
            self.stats[c] = (means, stds)
    def predict(self, x):
        best_c, best_p = None, -float('inf')
        for c in self.classes:
            means, stds = self.stats[c]
            log_p = math.log(self.priors[c])
            for j in range(len(x)):
                log_p += -0.5*((x[j]-means[j])/stds[j])**2 - math.log(stds[j])
            if log_p > best_p: best_p = log_p; best_c = c
        return best_c

def main():
    X = [[1,1],[2,2],[3,3],[8,8],[9,9],[10,10]]; y = [0,0,0,1,1,1]
    nb = GaussianNB(); nb.fit(X, y)
    print(f"Predict [5,5]: {nb.predict([5,5])}, [2,2]: {nb.predict([2,2])}")

if __name__ == "__main__": main()
