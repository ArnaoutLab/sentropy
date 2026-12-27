from scipy.sparse import csr_matrix
from sentropy.exceptions import InvalidArgumentError, SpectralError
from sentropy.spectral import vendi_score
from sentropy.sentropy import sentropy
from numpy import allclose, array, diag, exp as np_exp, identity, inf as np_inf, log as np_log, \
max as np_max, min as np_min, nan, ones, sqrt as np_sqrt, sum as np_sum, zeros
from numpy.linalg import eigvals as np_eigvals
from pandas import DataFrame
from pandas.testing import assert_frame_equal
from pytest import raises, approx

def test_spectral_diversity():
    """Entropy forms of the Vendi score with identity similarity:
    at q=1 it is Shannon entropy; at q=-1, (1/2)·log Σ 1/p."""
    p = array([[1], [2], [3]]) / 6

    VE_1 = vendi_score(p, q=1, eff_no=False, level="overall")
    assert allclose(VE_1, -np_sum(p * np_log(p)))

    VE_2 = vendi_score(p, q=-1, eff_no=False, level="overall")
    assert allclose(VE_2, 0.5 * np_log(np_sum(1 / p)))


def test_vendi_basic():
    counts = array([[1],[2],[3]])
    Z = array([
    [1.0,0.5,0.2],
    [0.5,1.0,0.3],
    [0.2,0.3,1.0]])
    VS = sentropy(counts, similarity=Z, measure="vendi")
    VE = sentropy(counts, similarity=Z, measure="vendi", eff_no=False)
    Z_p = diag(np_sqrt([1/6,2/6,3/6])) @ Z @ diag(np_sqrt([1/6,2/6,3/6]))
    eigvals = np_eigvals(Z_p)
    expected_VE = np_sum(-eigvals*np_log(eigvals))
    expected_VS = np_exp(expected_VE)
    assert allclose(VS, expected_VS)
    assert allclose(VE, expected_VE)

def test_vendi_no_similarity():
    """The case where we do not pass any similarity matrix."""
    counts = array([[1],[2],[3]])
    VS = sentropy(counts, measure="vendi")
    p = counts/6
    expected_VS = np_exp(-np_sum(p*np_log(p)))
    assert allclose(VS, expected_VS)

def test_vendi_q_equal_2():
    """Vendi score at viewpoint=2 equals LCR normalized alpha with the
    elementwise-squared similarity matrix."""
    counts = array([[10,5],[5,10],[0,2]])
    Z = array([
        [1.0, 0.5, 0.2],
        [0.5, 1.0, 0.3],
        [0.2, 0.3, 1.0],
        ])
    VS = sentropy(counts, similarity=Z, measure='vendi', q=2, level='subset')
    VS1, VS2 = VS[0], VS[1]
    alpha = sentropy(counts, similarity=Z**2, measure='normalized_alpha', q=2,
                     level='subset', return_dataframe=True)
    alpha1, alpha2 = alpha['normalized_alpha'][0], alpha['normalized_alpha'][1]
    assert allclose(VS1, alpha1)
    assert allclose(VS2, alpha2)

    VE = sentropy(counts, similarity=Z, measure='vendi', q=2, level='subset',
                  eff_no=False, backend='torch')
    assert allclose(np_exp(VE[0].item()), VS1)
    assert allclose(np_exp(VE[1].item()), VS2)

def test_vendi_negative_and_fractional_q():
    """Test the Vendi score for negative viewpoint and non-integer viewpoint"""
    p = array([[1/6],[2/6],[3/6]])
    VE_1 = sentropy(p, measure="vendi", q=0.5, eff_no=False)
    VS_1 = sentropy(p, measure="vendi", q=0.5)
    expected_VS_1 = np_sum(np_sqrt(p))**2
    expected_VE_1 = np_log(expected_VS_1)
    assert allclose(VS_1, expected_VS_1)
    assert allclose(VE_1, expected_VE_1)

    VS_2 = sentropy(p, measure="vendi", q=-1)
    expected_VS_2 = np_sqrt(np_sum(1/p))
    assert allclose(VS_2, expected_VS_2)

def test_vendi_q_equal_zero():
    """Test the Vendi score at q=0"""
    P = ones(20)
    sim_matrix = ones((20,20))
    result_np = sentropy(P, similarity=sim_matrix, measure='vendi', q=0)
    result_torch = sentropy(P, similarity=sim_matrix, measure='vendi', q=0)
    assert result_np == approx(1)
    assert result_torch == approx(1)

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

def test_vendi_spectralerror_with_callable_similarity():
    # define a dataset consisting of two amino-acid sequences
    elements = array(['CARDYW', 'CTRDYW', 'CAKDYW'])     # amino-acid sequences (reminiscent of human IGH CDR3s)
    P = array([20, 1, 1])                                # the first is present 20 times; the second two are each present once
    with raises(SpectralError, match='materialized similarity'): #because the similarity is not materialized
        sentropy(P, similarity=lambda i,j: len(i)-len(j), sfargs=elements, measure='vendi')

def test_vendi_raises_with_multiple_qs():
    P = array([1,5,6])
    with raises(InvalidArgumentError):
        sentropy(P, measure='vendi', q=[0,1,2])

def test_vendi_spectralerror_size_mismatch():
    P = array([20, 1, 1])
    Z = identity(4)
    with raises(InvalidArgumentError):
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
    expected = -np_log(np_max(np_eigvals(sim)/np_sum(np_eigvals(sim))))
    assert allclose(VE, expected)

def test_vendi_negative_infinite_viewpoint():
    sim = array([[1.        , 0.24311673, 0.10687793],
       [0.24311673, 1.        , 0.10687793],
       [0.10687793, 0.10687793, 1.        ]])
    p = array([[1], [1], [1]]) / 3
    VE = sentropy(p, similarity=sim, q=-np_inf, eff_no=False, measure='vendi')
    expected = -np_log(np_min(np_eigvals(sim)/np_sum(np_eigvals(sim))))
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