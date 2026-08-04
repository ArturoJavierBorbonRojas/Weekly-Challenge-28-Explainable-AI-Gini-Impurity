import numpy as np

# Weekly Challenge 28 Explainable AI Gini Impurity
# Author: Ing. Arturo Javier Borbon Rojas


def calculate_gini(y):
    """calculates the Gini Impurity of a given set of labels"""
    classes, counts = np.unique(y,return_counts=True)
    probabilities= counts/len(y)
    gini= 1.0 - np.sum(probabilities**2)
    return gini

def split_dataset(X,y,feature_index, threshold):
    """Splits the dataset based on a specific feature and threshold"""
    left_mask= X[:,feature_index] <=threshold
    right_mask=X[:, feature_index] > threshold
    return X[left_mask], y[left_mask], X[right_mask], y[right_mask]


def find_best_split(X,y):
    """Iterates through all features and values to find the split that minimizes GIni"""
    best_gini=float("inf")
    best_split=None
    n_samples, n_features= X.shape
    current_gini= calculate_gini(y)

    for feature_index in range(n_features):
        thresholds= np.unique(X[:,feature_index])
        for threshold in thresholds:
            X_left, y_left, X_right, y_right= split_dataset(X,y,feature_index, threshold)

            if len(y_left)==0 or len(y_right)==0:
                continue

            # calculate weighted Gini Impurity of the split
            n_left, n_right= len(y_left), len(y_right)
            gini_left, gini_right = calculate_gini(y_left), calculate_gini(y_right)
            weighted_gini= (n_left/ n_samples)* gini_left+ (n_right/n_samples)* gini_right

            if weighted_gini< best_gini:
                best_gini = weighted_gini
                best_split= {
                    "feature_index": feature_index,
                    "threshold": threshold,
                    "left_X": X_left, "left_y": y_left,
                    "right_X": X_right, "right_y": y_right,
                    "info_gain": current_gini-weighted_gini
                }

    return best_split



class DecisionTreeNode:
    def __init__(self, feature_index=None, threshold=None, left=None, right=None, value=None):
        self.feature_index = feature_index
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value # Class label if it's a leaf node

class DecisionTree:
    def __init__(self, max_depth=3):
        self.max_depth = max_depth
        self.root = None
        
    def fit(self, X, y, depth=0):
        """Recursively builds the decision tree."""
        n_samples, n_features = X.shape
        n_labels = len(np.unique(y))
        
        # Stopping criteria: pure node or max depth reached
        if n_labels == 1 or depth >= self.max_depth:
            leaf_value = np.argmax(np.bincount(y))
            return DecisionTreeNode(value=leaf_value)
            
        best_split = find_best_split(X, y)
        
        if best_split and best_split['info_gain'] > 0:
            print(f"Depth {depth}: Splitting on Feature {best_split['feature_index']} at <= {best_split['threshold']} (Info Gain: {best_split['info_gain']:.4f})")
            left_subtree = self.fit(best_split['left_X'], best_split['left_y'], depth + 1)
            right_subtree = self.fit(best_split['right_X'], best_split['right_y'], depth + 1)
            return DecisionTreeNode(best_split['feature_index'], best_split['threshold'], left_subtree, right_subtree)
            
        # If no information gain, create a leaf
        leaf_value = np.argmax(np.bincount(y))
        return DecisionTreeNode(value=leaf_value)
        
    def train(self, X, y):
        print("BUILDING DECISION TREE (Gini Impurity Engine)...")
        print("-" * 65)
        self.root = self.fit(X, y)
        print("-" * 65)
        
    def print_tree(self, node=None, indent=" "):
        """Visually prints the extracted logic rules."""
        if not node:
            node = self.root
        
        if node.value is not None:
            status = "At Risk (Dropout)" if node.value == 1 else " Safe (Retained)"
            print(f"{indent} ➔ Prediction: {status}")
        else:
            feature_names = ["Travel Distance (km)", "Total Absences"]
            feature = feature_names[node.feature_index]
            print(f"{indent}  If {feature} <= {node.threshold}:")
            self.print_tree(node.left, indent + "    ")
            print(f"{indent} Else ({feature} > {node.threshold}):")
            self.print_tree(node.right, indent + "    ")

# --- Synthetic Educational Dataset ---
# Features: [Travel Distance to Campus (km), Total Absences]
X_train = np.array([
    [2.5, 1], [5.0, 3], [12.0, 2], [8.0, 4],   # Safe students (Retained)
    [25.0, 12], [30.0, 8], [15.0, 15], [22.0, 10], # At-risk students (Dropout)
    [28.0, 2] # Long distance, but good attendance (Safe)
])

# Labels: 0 = Retained, 1 = Dropout
y_train = np.array([0, 0, 0, 0, 1, 1, 1, 1, 0])

# Train and visualize the Explainable AI model
tree = DecisionTree(max_depth=3)
tree.train(X_train, y_train)

print("\nEXTRACTED BUSINESS LOGIC (EXPLAINABLE AI):")
tree.print_tree()