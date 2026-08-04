# Weekly-Challenge-28-Explainable-AI-Gini-Impurity
# Explainable AI (Decision Tree from Scratch)

## Description
Continuing with my Monday Machine Learning series for Week 28, I tackled one of the most powerful algorithms for **Explainable AI (XAI)**: the **Decision Tree**. 

While many ML models operate as "black boxes" (where it is difficult to understand *why* the AI made a decision), Decision Trees are completely transparent. They extract human-readable "If/Then" logic rules directly from raw data. To prove this, I built the tree's recursive splitting engine entirely from scratch using NumPy, applying it to a predictive school dropout dataset based on travel distances and attendance records.

## How it works
The core of this algorithm is driven by **Gini Impurity**, a mathematical metric that measures how "mixed" a dataset is.
1. The algorithm evaluates every single feature (e.g., travel distance) and every possible threshold value.
2. For each split, it calculates the Gini Impurity of the resulting left and right groups:
   $$Gini = 1 - \sum (p_i)^2$$
   *(Where $p_i$ is the probability of an item belonging to a specific class).*
3. It selects the split that yields the highest **Information Gain** (the one that creates the "purest" child nodes).
4. This process repeats recursively until the groups are perfectly separated or a maximum depth is reached, creating the branches and leaves of the tree.

## Technical Highlights
* **Zero Black-Box Libraries:** The recursive splitting logic and Gini calculations are implemented entirely in base Python/NumPy.
* **Rule Extraction:** The model includes a console visualizer that prints the exact logical branches the AI discovered, translating raw math into actionable business logic.

##  Dependencies
* Python 3.14.3
* NumPy
