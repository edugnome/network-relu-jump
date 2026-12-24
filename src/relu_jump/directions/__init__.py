"""Compare the action of fixed boundary blocks on different training directions.

The paper's ξ is the second-layer increment [Q | v] flattened by row, including
biases. response computes the relative error R(ξ); projection also uses the
first-layer increment P to measure alignment. comparisons changes ξ while
keeping the input, boundary point and operators fixed.
"""
