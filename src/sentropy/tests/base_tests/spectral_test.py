from scipy.sparse import csr_matrix
from sentropy.exceptions import InvalidArgumentError, SpectralError
from sentropy.spectral import vendi_score
from sentropy.sentropy import sentropy
from numpy import array, allclose, inf as np_inf, identity, zeros, sum as np_sum, log as np_log, \
sqrt as np_sqrt, exp as np_exp, max as np_max, min as np_min, nan
from numpy.linalg import eigvals
from pandas import DataFrame
from pandas.testing import assert_frame_equal
from pytest import raises

def test_spectral_diversity():
    """Entropy forms of the Vendi score with identity similarity:
    at q=1 it is Shannon entropy; at q=-1, (1/2)·log Σ 1/p."""
    p = array([[1], [2], [3]]) / 6

    VE_1 = vendi_score(p, q=1, eff_no=False, level="overall")
    assert allclose(VE_1, -np_sum(p * np_log(p)))

    VE_2 = vendi_score(p, q=-1, eff_no=False, level="overall")
    assert allclose(VE_2, 0.5 * np_log(np_sum(1 / p)))

def test_vendi_sparse_sim():
    points = array([[0, 0], [1, 1], [-1, 2]])
    diff = points[:, None, :] - points[None, :, :]   # shape (3, 3, 2)
    dist = np_sqrt((diff ** 2).sum(axis=-1))         # shape (3, 3)
    sim = np_exp(-dist)
    sim_sparse = csr_matrix(sim)
    p = array([[1], [1], [1]]) / 3
    VE_dense = sentropy(p, similarity=sim, q=1, eff_no=False, measure='vendi')
    VE_sparse = sentropy(p, similarity=sim_sparse, q=1, eff_no=False, measure='vendi')
    assert allclose(VE_dense, VE_sparse)

def test_vendi_spectralerror():
    # define a dataset consisting of two amino-acid sequences
    elements = array(['CARDYW', 'CTRDYW', 'CAKDYW'])     # amino-acid sequences (reminiscent of human IGH CDR3s)
    P = array([20, 1, 1])                                # the first is present 20 times; the second two are each present once
    with raises(SpectralError, match='materialized similarity'): #because the similarity is not materialized
        sentropy(P, similarity=lambda i,j: len(i)-len(j), sfargs=elements, measure='vendi')

def test_vendi_spectralerror_size_mismatch():
    P = array([20, 1, 1])
    Z = identity(4)
    with raises(SpectralError):
        sentropy(P, similarity=Z, measure='vendi')

def test_vendi_no_positive_eigenvalues():
    P = array([20, 1, 1])
    Z = zeros((3, 3))
    with raises(SpectralError):
        sentropy(P, similarity=Z, measure='vendi')

def test_vendi_no_mixing_with_lcr():
    P = array([20, 1, 1])
    Z = array([[1,0.1,0.1],[0.1,1,0.1],[0.1,0.1,1]])
    with raises(InvalidArgumentError):
        sentropy(P, similarity=Z, measure=['alpha','vendi'])

def test_vendi_infinite_viewpoint():
    sim = array([[1.        , 0.24311673, 0.10687793],
       [0.24311673, 1.        , 0.10687793],
       [0.10687793, 0.10687793, 1.        ]])
    p = array([[1], [1], [1]]) / 3
    VE = sentropy(p, similarity=sim, q=1000, eff_no=False, measure='vendi')
    expected = -np_log(np_max(eigvals(sim)/np_sum(eigvals(sim))))
    assert allclose(VE, expected)

def test_vendi_negative_infinite_viewpoint():
    sim = array([[1.        , 0.24311673, 0.10687793],
       [0.24311673, 1.        , 0.10687793],
       [0.10687793, 0.10687793, 1.        ]])
    p = array([[1], [1], [1]]) / 3
    VE = sentropy(p, similarity=sim, q=-np_inf, eff_no=False, measure='vendi')
    expected = -np_log(np_min(eigvals(sim)/np_sum(eigvals(sim))))
    assert allclose(VE, expected)

def test_vendi_superset_df():
    points = array([[0, 0], [1, 1], [-1, 2]])
    diff = points[:, None, :] - points[None, :, :]   # shape (3, 3, 2)
    dist = np_sqrt((diff ** 2).sum(axis=-1))         # shape (3, 3)
    sim = np_exp(-dist)
    count1 = [1,1,1]
    count2 = [1,2,3]
    count = DataFrame({'subset 1': count1, 'subset 2': count2})
    result_df = sentropy(count, similarity=sim, eff_no=False, measure='vendi', level='both', return_dataframe=True)
    assert allclose(result_df.loc[0,'vendi'], 1.0375540865233082)
    result_no_df = sentropy(count, similarity=sim, eff_no=False, measure='vendi', level='both')
    assert allclose(result_no_df['overall'], result_df.loc[0, 'vendi'])

def test_vendi_score_torch_matches_numpy():
    counts = array([
        [10, 5],
        [5, 10],
    ])

    numpy_result = vendi_score(
        counts=counts,
        backend="numpy",
        return_dataframe=True,
    )

    torch_result = vendi_score(
        counts=counts,
        backend="torch",
        return_dataframe=True,
    )

    assert_frame_equal(
        torch_result,
        numpy_result,
        check_exact=False,
        rtol=1e-5,
        atol=1e-7,
    )

def test_vendi_returns_nan_for_empty_subset():
    counts = array([[1,0], [1,0], [1,0]])
    result = sentropy(counts, measure='vendi',level='both', return_dataframe=True)
    assert allclose(result['vendi'].to_numpy(), [3,3,nan], equal_nan=True)