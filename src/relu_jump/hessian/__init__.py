"""One-sided limits of the mixed loss Hessian for a single labelled input.

Rows index first-layer parameters U. Columns index the second-layer weights and
biases [V | q], called V in the code. Flatten each matrix by neuron, with the
bias last in each row.

Each jump is the active limit minus the inactive limit. The paper's M, M_G and E
correspond to delta_h, delta_g and residual. The full and reduced calculations
use the same second-layer coordinates.
"""
