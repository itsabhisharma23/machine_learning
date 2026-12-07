import numpy as np 

class randomizedSVD:
    """
    Class to implement randomized SVD from scratch

    Arguments:
        input_matrix: m x n input matrix
        rank: target rank

    """

    def __init__(self, input_matrix, rank):
        self.A = input_matrix
        self.rank = rank


    def apply(self):
        """
        Function to apply randomized SVD
        """
        rng = np.random.default_rng(seed = 7)
        m,n = self.A.shape
        p = 10 # oversampling buffer
        target_dim = min(self.rank + p , n)
        # Generate the random matrix of shape n x target_dim
        Omega = rng.standard_normal((n, target_dim))

        Y = self.A @ Omega

        # QR Decomposition
        Q , _ = np.linalg.qr(Y)
        B = Q.T @ self.A

        # Apply SVD On tiny matrix
        U_tilda, sigma, Vt = np.linalg.svd(B, full_matrices = False)

        U = Q @ U_tilda

        return (U[:,:self.rank],sigma[:self.rank],Vt[:self.rank,:])


if __name__ == '__main__':

    rng = np.random.default_rng(seed = 7)
    A = rng.integers(11,66,64).reshape((8,8)).astype(np.float64)

    rSVD = randomizedSVD(A,5)
    U,sigma,Vt = rSVD.apply()

    print(U)
    print(sigma)
    print(Vt)

    print("------------------")

    U, sigma, Vt = np.linalg.svd(A)
    print(U[:,:5])
    print(sigma[:5])
    print(Vt[:5,:])



