#2025-26 Copyright Beta ORI Inc. All Rights Reserved.

#Syed, Awase Khirni 


## Requirements

- Python 3.10+ (tested on 3.12)
- numpy, pandas, matplotlib, scikit-learn, scipy, PyYAML
- **torch (CPU build)** — required only by `MATH-003`; optional everywhere
  else: those modules guard the import and print "SKIPPED (torch
  unavailable)" while still exiting 0.

All datasets are synthetic (seed 42, documented in each module's section 4,
CC0) or scikit-learn bundled datasets (BSD-3). No network access is needed.
Tool-focused cards (git, virtual environments, shell, GPU, FP8, distributed
training) run safe, offline educational simulations in temporary
directories / CPU-only.

## 1.1 Mathematical & Programming Prerequisites (1–25)
1. Python syntax, data structures, and control flow
2. NumPy array operations and broadcasting
3. PyTorch tensors, autograd, and computation graphs
4. Linear algebra: vectors, matrices, dot products, matrix multiplication
5. Eigenvalues, eigenvectors, and matrix decompositions (SVD, QR)
6. Probability: random variables, distributions, expectation, variance
7. Bayes’ theorem and conditional probability
8. Information theory: entropy, cross-entropy, KL divergence
9. Calculus: derivatives, chain rule, partial derivatives, gradients
10. Optimization basics: gradient descent, learning rates, local minima
11. Vector calculus: Jacobians, Hessians, Taylor approximations
12. Numerical stability: floating point, underflow/overflow, log-sum-exp
13. Git version control and collaborative workflows
14. Virtual environments and dependency management
15. Command-line basics and shell scripting
16. JSON, YAML, and data serialization
17. Debugging and unit testing for ML code
18. Profiling Python code for bottlenecks
19. GPU fundamentals: CUDA, memory hierarchy, device placement
20. Mixed precision concepts: FP16, BF16, FP32
21. Basic statistics: mean, variance, sampling, hypothesis testing
22. Linear regression and logistic regression from scratch
23. Softmax and sigmoid functions
24. Regularization: L1, L2, dropout intuition
25. Bias–variance tradeoff and generalization
