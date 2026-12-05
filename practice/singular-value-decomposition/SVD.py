import numpy as np 

class SVD:
    """
    Functionality class to implement Singular Value Decomposition on a dense matrix.
    
    Attributes:
        input_matrix: A numpy array of m x n (or m x m, n x n) integers or floats
    """

    def __init__(self,input_matrix: np.ndarray):
        self.A = input_matrix

    def __compute_gram(self):
        """
        Function to return gramian matrix by computing numpy A.T @ A
        """
        return self.A.T @ self.A
    
    def __compute_v_and_sigmas(self):
        """
        Function to compute V and sigma matrices
        """
        gram = self.__compute_gram()
        # eigh: gram is symmetric, so this always returns real values
        eigenvalues, eigenvectors = np.linalg.eigh(gram)
        # Sort eigenvalues in descending order
        idx_sorted = np.argsort(eigenvalues)[::-1]
        # Singular values are the square roots of the eigenvalues
        singular_values = np.sqrt(np.clip(eigenvalues[idx_sorted], 0, None))
        V = eigenvectors[:, idx_sorted]
        # Create m x n diagonal Sigma matrix; only min(m, n) singular values fit on its diagonal
        m, n = self.A.shape
        k = min(m, n)
        sigma = np.zeros((m, n))\
        sigma[:k, :k] = np.diag(singular_values[:k])
        return (V,sigma)


    def __compute_U(self,V,sigma):
        """
        Function to calculate U matrix
        """
        m = self.A.shape[0]
        U = np.zeros((m, m))
        for i in range(min(sigma.shape)):
            U[:,i] = (self.A @ V[:,i]) / sigma[i,i]
        return U

    def apply(self) -> np.ndarray:
        """
        Function to apply SVD on input_matrix


        Returns:
            S, sigma and V matrices
        """

        V,sigma = self.__compute_v_and_sigmas()
        U = self.__compute_U(V,sigma)
        return (U,sigma,V)


if __name__ == "__main__":
    rng = np.random.default_rng(seed=7)
    A = rng.integers(10,60,64).reshape(4,16).astype(np.float64)
    svd = SVD(A)
    U,s,V = svd.apply()
    print(U)
    print("----------")
    print(s)
    print("----------")
    print(V.T)
    print("-----------------")
    print(A)
    print("-----------------")
    print((U @ s @ V.T))







    