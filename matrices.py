"""
Finite-difference matrices used by the example models.

Grid
----
The interval [0, LENGTH] is split into N cells of width  h = LENGTH / N.
The unknowns live at the cell centres

        x_i = (i + 1/2) h,      i = 0, 1, ..., N-1.

In 2D the domain is the square [0, LENGTH]^2 with N x N cells.  The N*N
unknowns are stored in ONE long vector, row after row of the grid:

        k = i + N*j      <->      point (x_i, y_j)

so every operator (Laplacian, identity, ...) is an ordinary matrix that
multiplies this vector.

Boundary conditions
-------------------
The second difference at x_0 needs the value u_{-1} to the left of the
domain (and at x_{N-1} the value u_N to the right).  These "ghost" values
are replaced using the boundary condition:

    "neumann"   (zero flux, du/dx = 0):   u_{-1} =  u_0,      u_N =  u_{N-1}
    "periodic"                        :   u_{-1} =  u_{N-1},  u_N =  u_0
    "dirichlet" (u = 0 on the boundary):  u_{-1} = -u_0,      u_N = -u_{N-1}

Run this file on its own (python matrices.py) to print small examples.
"""
import numpy as np
import scipy.sparse as sp


def grid(dim, N, length):
    """Coordinates of the unknowns.

    1D: returns the vector x (length N).
    2D: returns (X, Y), two vectors of length N*N, in the same order as the unknowns.
    """
    h = length / N
    x = (np.arange(N) + 0.5) * h
    if dim == 1:
        return x
    X, Y = np.meshgrid(x, x)          # X[j, i] = x_i,  Y[j, i] = y_j
    return X.ravel(), Y.ravel()       # flatten row by row: k = i + N*j


def laplacian_1d(N, h, bc="neumann"):
    """(N x N) matrix approximating d^2/dx^2:   (u_{i-1} - 2 u_i + u_{i+1}) / h^2."""
    L = (np.diag(-2.0 * np.ones(N))            # main diagonal
         + np.diag(np.ones(N - 1), k=1)        # upper neighbour u_{i+1}
         + np.diag(np.ones(N - 1), k=-1))      # lower neighbour u_{i-1}

    # first and last row: the ghost values are replaced by the boundary condition
    if bc == "neumann":          # u_{-1} = u_0   ->  row 0 is (u_1 - u_0) / h^2
        L[0, 0] = -1.0
        L[-1, -1] = -1.0
    elif bc == "periodic":       # u_{-1} = u_{N-1}: the two ends are neighbours
        L[0, -1] = 1.0
        L[-1, 0] = 1.0
    elif bc == "dirichlet":      # u_{-1} = -u_0  ->  row 0 is (u_1 - 3 u_0) / h^2
        L[0, 0] = -3.0
        L[-1, -1] = -3.0
    else:
        raise ValueError(f"unknown boundary condition {bc!r}")

    # Store it as a sparse matrix: only the non-zero entries are kept in memory.
    # (Use L.toarray() to get an ordinary NumPy array back, e.g. to print it.)
    return sp.csr_matrix(L / h**2)


def laplacian_2d(N, h, bc="neumann"):
    """(N^2 x N^2) matrix approximating d^2/dx^2 + d^2/dy^2 (5-point stencil).

    kron(I, L1) applies L1 along x, i.e. inside every row of the grid;
    kron(L1, I) applies L1 along y, i.e. between neighbouring rows.
    """
    L1 = laplacian_1d(N, h, bc)
    I = sp.identity(N)
    return (sp.kron(I, L1) + sp.kron(L1, I)).tocsr()


def laplacian(dim, N, h, bc="neumann"):
    """Laplacian in 1 or 2 dimensions."""
    if dim == 1:
        return laplacian_1d(N, h, bc)
    if dim == 2:
        return laplacian_2d(N, h, bc)
    raise ValueError("dim must be 1 or 2")


if __name__ == "__main__":
    np.set_printoptions(linewidth=150)
    print("1D Laplacian, N = 5, h = 1, Neumann:")
    print(laplacian_1d(5, 1.0, "neumann").toarray())
    print("\n1D Laplacian, N = 5, h = 1, periodic:")
    print(laplacian_1d(5, 1.0, "periodic").toarray())
    print("\n2D Laplacian, N = 3 (9 unknowns), h = 1, Neumann:")
    print(laplacian_2d(3, 1.0, "neumann").toarray())
