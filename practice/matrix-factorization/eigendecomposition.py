import numpy as np

class EigenDecomposition:
    """
    Class to decompose a square matrix using eigendecomposition.

    Arguments:
        A: Matrix A
    """

    def __init__(self,A):
        self.A = A

    def apply(self) -> (np.ndarray, np.ndarray, np.ndarray):
        """
        Function to apply eigen decomposition

        returns: U, Sigma and U_inverse
        """

        eigenvalues, eigenvectors = np.linalg.eig(self.A)
        sorted_idx = np.argsort(eigenvalues)[::-1]
        sigma = np.diag(eigenvalues[sorted_idx])
        U = eigenvectors[:,sorted_idx]
        U_inverse = np.linalg.inv(U)
        return (U,sigma,U_inverse)


if __name__ == "__main__":

    
    rng = np.random.default_rng(seed = 44)
    A = rng.integers(11,55,25).reshape((5,5))
    decom = EigenDecomposition(A)
    U,sigma,U_inv = decom.apply()
    print(A)
    print('__________')
    print(np.real_if_close(U @ sigma @ U_inv).round(6))



