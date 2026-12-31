from sentropy.sentropy import sentropy, interset_ordinariness
from sentropy.exceptions import InvalidArgumentError
from sentropy.similarity import (
    batch_similarity,
)
from numpy import allclose, array, exp as np_exp, identity, isinf, maximum, nan
from numpy.linalg import norm
from pandas import DataFrame
import torch
from pytest import raises, approx, mark

def test_sre_no_similarity():
    counts_1 = array([[9 / 25], [12 / 25], [4 / 25]])
    counts_2 = array([[1 / 3], [1 / 3], [1 / 3]])

    results_default_viewpoint = sentropy(
        counts_2, counts_1, q=[1], return_dataframe=True, level="both"
    )
    results_viewpoint_2 = sentropy(
        counts_2, counts_1, q=[2], return_dataframe=True, level="both"
    )

    assert allclose(results_default_viewpoint[0], 1.1023618416445828, atol=1e-8)
    assert allclose(
        results_default_viewpoint[0], results_default_viewpoint[1].iloc[0, 0], rtol=1e-5
    )
    assert results_viewpoint_2[0] > results_default_viewpoint[0]

def test_kl_divergence_is_infinite_when_p_not_supported_by_q():
    P = array([0.5, 0.5])
    Q = array([1.0, 0.0])

    result = sentropy(P, Q, eff_no=False)

    assert isinf(result)
    assert result > 0

def test_arguments_eff_no_and_which_in_sre():
    counts_1 = array([[9 / 25], [12 / 25], [4 / 25]])
    counts_2 = array([[1 / 3], [1 / 3], [1 / 3]])
    results_1 = sentropy(counts_1, counts_2, level="both")
    results_2 = sentropy(counts_1, counts_2)
    results_3 = sentropy(counts_1, counts_2, level="class")
    results_4 = sentropy(counts_1, counts_2, eff_no=False, level="both")

    assert results_2 == results_1[0]
    assert results_3 == results_1[1]
    assert allclose(results_4[0], 0.0853)


def test_sre_with_similarity_from_array():
    labels = [
        "owl",
        "eagle",
        "flamingo",
        "swan",
        "duck",
        "chicken",
        "turkey",
        "dodo",
        "dove",
    ]
    no_species = len(labels)
    S = identity(n=no_species)

    S[0][1:9] = (0.91, 0.88, 0.88, 0.88, 0.88, 0.88, 0.88, 0.88)  # owl
    S[1][2:9] = (0.88, 0.89, 0.88, 0.88, 0.88, 0.89, 0.88)  # eagle
    S[2][3:9] = (0.90, 0.89, 0.88, 0.88, 0.88, 0.89)  # flamingo
    S[3][4:9] = (0.92, 0.90, 0.89, 0.88, 0.88)  # swan
    S[4][5:9] = (0.91, 0.89, 0.88, 0.88)  # duck
    S[5][6:9] = (0.92, 0.88, 0.88)  # chicken
    S[6][7:9] = (0.89, 0.88)  # turkey
    S[7][8:9] = 0.88  # dodo
    # dove

    S = maximum(S, S.transpose())
    counts_1 = DataFrame({"Community": [1, 1, 1, 1, 1, 1, 1, 1, 1]}, index=labels)
    counts_2 = DataFrame({"Community": [1, 2, 1, 1, 1, 1, 1, 2, 1]}, index=labels)
    result_default_viewpoint = sentropy(
        counts_1, counts_2, similarity=S, q=1, return_dataframe=True, level="both"
    )
    assert allclose(result_default_viewpoint[0], 1.0004668803029282)

def test_sre_with_similarity_from_function():
    sfargs = array([[1, 2], [3, 4], [5, 6]])
    counts_1 = DataFrame({"community_1": [1, 1, 0], "community_2": [1, 0, 1]})
    counts_2 = DataFrame({"community_1": [2, 1, 0], "community_2": [2, 0, 1]})

    results = sentropy(
        counts_2, counts_1, similarity=lambda species_i, species_j: np_exp(-norm(species_i - species_j)), sfargs=sfargs, level="both", parallelize = False
    )

    assert allclose(results[0], 1.0655322169685402, atol=1e-8)

def test_sre_invalidargumenterror_size_mismatch():
    sfargs = array([[1, 2], [3, 4], [5, 6]])
    counts_1 = DataFrame({"community_1": [1, 1, 0, 2], "community_2": [1, 0, 1, 4]})
    counts_2 = DataFrame({"community_1": [2, 1, 0], "community_2": [2, 0, 1]})

    with raises(InvalidArgumentError, match='must describe the same species'):
        sentropy(
        counts_2, counts_1, similarity=lambda species_i, species_j: np_exp(-norm(species_i - species_j)), sfargs=sfargs, level="both", parallelize = False
    )

def test_empty_p_subset_gives_nan_row_for_sre():
    P = DataFrame({"a": [1, 1, 1], "b": [0, 0, 0]}, index=["cat", "dog", "bird"])
    Q = DataFrame({"c": [1, 1, 1]}, index = ["cat", "dog", "bird"])
    result = sentropy(P,Q,level='subset')
    expected = array([[1],[nan]])
    assert allclose(result, expected, equal_nan=True)
    overall_result = sentropy(P,Q)
    assert overall_result==1.0

def test_empty_q_subset_gives_nan_column_for_sre():
    P = DataFrame({"c": [1, 1, 1]})
    Q = DataFrame({"a": [1, 1, 1], "b": [0, 0, 0]})
    result = sentropy(P,Q,level='subset')
    expected = array([[1,nan]])
    assert allclose(result, expected, equal_nan=True)

@mark.parametrize("backend", ["numpy", "torch"])
@mark.parametrize(
    ("P", "Q", "q", "expected"),
    [(array([1, 1]), array([1, 100]), 30, 49.30728),
    (array([1, 1]), array([1, 1e6]), 60, 494160.736)],
)
def test_sre_extreme_q(P, Q, q, expected, backend):
    assert sentropy(P, Q, q=q, backend=backend) == approx(expected)

def test_sre_raises_when_species_labels_disagree():
    P = DataFrame({"a": [1, 1, 1], "b": [2, 3, 4]}, index=["cat", "dog", "bird"])
    Q = DataFrame({"c": [1, 1, 1]}, index = ["dog", "cat", "bird"])
    with raises(InvalidArgumentError):
        sentropy(P, Q)

def test_sce_no_similarity():
    actual_1 = sentropy(array([0.1,0.2,0.7]), array([0.5,0.25, 0.25]), measure="sce")
    expected_1 = 3.7321319661472296
    assert allclose(actual_1, expected_1)
    actual_2 = sentropy(array([0.1,0.2,0.7]), array([0.5,0.25, 0.25]), measure="sce", q=2)
    expected_2 = 3.6363636363636362
    assert allclose(actual_2, expected_2)

def test_cross_entropy_is_infinite_when_p_not_supported_by_q():
    P = array([0.5, 0.5])
    Q = array([1.0, 0.0])

    result = sentropy(P, Q, measure="sce", eff_no=False)

    assert isinf(result)
    assert result > 0

def test_sce_with_similarity_from_array():
    abundance_1 = {'basket_1': [12,3,0,0], 'basket_2': [0,0,4,4]}
    abundance_2 = {'basket_3': [5,0,6,0], 'basket_4': [0,2,0,7]}
    S = array([
        [1., 0.7, 0.1, 0.1],
        [0.7, 1., 0.1, 0.3],
        [0.1, 0.1, 1., 0.9],
        [0.1, 0.3, 0.9, 1.],
    ])
    actual = sentropy(abundance_1, abundance_2, similarity=S, measure="sce", level="class", eff_no=False)
    expected = array([[0.7374846 , 1.32147731], [0.57451801, 0.24724937]])

def test_empty_p_subset_gives_nan_row_for_sce():
    P = DataFrame({"a": [1, 1, 1], "b": [0, 0, 0]})
    Q = DataFrame({"c": [1, 1, 1]})
    result = sentropy(P,Q,level='subset', measure='sce')
    expected = array([[3],[nan]])
    assert allclose(result, expected, equal_nan=True)
    overall_result = sentropy(P,Q, measure='sce')
    assert overall_result==3.0

def test_empty_q_subset_gives_nan_column_for_sce():
    P = DataFrame({"c": [1, 1, 1]})
    Q = DataFrame({"a": [1, 1, 1], "b": [0, 0, 0]})
    result = sentropy(P,Q,level='subset', measure='sce')
    expected = array([[3,nan]])
    assert allclose(result, expected, equal_nan=True)

def test_two_input_raises_with_invalid_measur():
    P = DataFrame({"c": [1, 1, 1]})
    Q = DataFrame({"a": [1, 1, 1], "b": [0, 0, 0]})
    with raises(InvalidArgumentError):
        sentropy(P,Q,measure=['sre', 'sce'])
    with raises(InvalidArgumentError):
        sentropy(P,Q,measure='alpha')