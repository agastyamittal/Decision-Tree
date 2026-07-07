import numpy as np
from collections import Counter

def entropy(y):
    histo = np.bincount(y)
    ps = histo / len(y)
    return -np.sum([p*np.log2(p) for p in ps if p > 0])

class Node:
    def __init__(self, feature=None, threshold=None,left=None,right=None,*,value=None):
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value
    
    def is_leaf_node(self):
        return self.value is not None
    
class DecisionTree:
    def __init__(self, min_samples_split=2, max_depth=100, n_features=None):
        self.min_samples_split = min_samples_split
        self.max_depth = max_depth
        self.n_features = n_features
        self.root = None
        
    def fit(self, X, y):
        self.n_features = X.shape[1] if not self.n_features else min(self.n_features, X.shape[1])
        self.root = self._grow_tree(X, y)
        
    def _grow_tree(self, X, y, depth=0):
        n_samples, n_features = X.shape
        n_labels = len(np.unique(y))
        
        if(depth >= self.max_depth or n_labels == 1 or n_samples < self.min_samples_split):
            leaf_value = self._most_common_label(y)
            return Node(value=leaf_value)
        feature_ids = np.random.choice(n_features, self.n_features, replace=False)
        best_feature, best_thresh = self._best_criteria(X, y, feature_ids)
        left_ids, right_ids = self._split(X[:, best_feature], best_thresh)
        left = self._grow_tree(X[left_ids, :], y[left_ids], depth+1)
        right = self._grow_tree(X[right_ids, :], y[right_ids], depth+1)
        return Node(best_feature, best_thresh, left, right)
        
    def _best_criteria(self, X, y, feature_ids):
        best_gain = -1
        split_index, split_thresh = None, None
        for feature_idx in feature_ids:
            X_col = X[:, feature_idx]
            thresholds = np.unique(X_col)
            for threshold in thresholds:
                gain = self._info_gain(y, X_col, threshold)
                if(gain > best_gain):
                    best_gain = gain
                    split_index = feature_idx
                    split_thresh = threshold
        return split_index, split_thresh
    
    def _info_gain(self, y, X_col, threshold):
        parent_entropy = entropy(y)
        
        left_ids, right_ids = self._split(X_col, threshold)
        if len(left_ids) == 0 or len(right_ids) == 0:
            return 0
        n = len(y)
        nl = len(left_ids)
        nr = len(right_ids)
        el = entropy(y[left_ids])
        er = entropy(y[right_ids])
        child_entropy = (nl/n) * el + (nr/n) * er
        info_gain = parent_entropy - child_entropy
        return info_gain
        
      
    def _split(self, X_col, threshold):
        left_ids = np.argwhere(X_col <= threshold).flatten()
        right_ids = np.argwhere(X_col > threshold).flatten()
        return left_ids, right_ids
    
    def _most_common_label(self, y):
        counter = Counter(y)
        most_common = counter.most_common(1)[0][0]
        return most_common
                
    def predict(self, X):
        return np.array([self._traverse_tree(x, self.root) for x in X])
    
    def _traverse_tree(self, x, node):
        if node.is_leaf_node():
            return node.value
        if x[node.feature] <= node.threshold:
            return self._traverse_tree(x, node.left)
        return self._traverse_tree(x, node.right)