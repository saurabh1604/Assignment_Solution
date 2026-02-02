# Assignment Solution

This directory contains the solution for the Linear Regression assignment.

## Files
- `solution.tex`: The LaTeX source code containing the detailed mathematical derivations and numerical results for parts (a) through (e).
- `solve_assignment.py`: A Python script that performs the numerical calculations (Hessian, Gradient, GD iterations, Binary Search, Golden Section search) to ensure accuracy.

## How to Verify
1. Run the Python script to see the calculated values:
   ```bash
   python3 solve_assignment.py
   ```
2. Compile the LaTeX file to get the PDF report:
   ```bash
   pdflatex solution.tex
   ```

## Key Findings
- **Data:** $x=[1,2,4,6,8], y=[3,5,9,13,17]$.
- **Part (a):** The Hessian matrix is calculated and its eigenvalues ($124.7, 1.3$) are positive, proving $J(w)$ is strictly convex.
- **Part (c):** Both constant ($\eta=0.05$) and decaying learning rates lead to **divergence** (Loss increases drastically) because the learning rates exceed the stability limit ($2/\lambda_{max} \approx 0.016$).
- **Part (e):**
    - Binary Search reduces the interval to $[0, 0.25]$ after 2 iterations.
    - Golden Section Search reduces the interval to $[0, 0.5625]$ after 2 iterations.
