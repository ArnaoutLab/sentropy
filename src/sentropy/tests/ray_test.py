from pytest import fixture, mark, importorskip, raises

ray = importorskip(
    "ray",
    reason="Ray is an optional dependency"
)

import numpy as np
import pandas as pd
import sys
import torch
from numpy import (
    sqrt,
    all as np_all,
    allclose,
    array,
    isfinite,
    zeros,
    empty,
    dot,
    random,
    inf
)

from numpy.random import default_rng
from numpy.linalg import norm

from pandas import DataFrame
from numpy.linalg import norm

from sentropy import Set, sentropy
from sentropy.backend import get_backend
from sentropy.ray import (
    SimilarityFromRayFunction,
    SimilarityFromSymmetricRayFunction,
    weighted_similarity_chunk_nonsymmetric
)
from sentropy.similarity import (
    SimilarityFromArray,
    SimilarityFromFunction,
    SimilarityFromSymmetricFunction,
    batch_similarity,
)

import sentropy.tests.mockray as mockray

from sentropy.tests.base_tests.similarity_test import (
    relative_abundance_3by2,
    relative_abundance_3by1,
    X_3by1,
    X_3by2,
)
from sentropy.exceptions import InvalidArgumentError
from sentropy.sentropy import sentropy, interset_ordinariness

def ray_fix(monkeypatch):
    monkeypatch.setattr(ray, "put", mockray.put)
    monkeypatch.setattr(ray, "get", mockray.get)
    monkeypatch.setattr(ray, "remote", mockray.remote)
    monkeypatch.setattr(ray, "wait", mockray.wait)


@fixture(autouse=True)
def setup(monkeypatch):
    ray_fix(monkeypatch)


MEASURES = (
    "alpha",
    "rho",
    "beta",
    "gamma",
    "normalized_alpha",
    "normalized_rho",
    "normalized_beta",
    "rho_hat",
)

abundances_large = array(
    [
        [45, 23],
        [4, 54],
        [23, 1],
        [623, 0],
        [23, 7],
        [23, 90],
        [1, 1],
        [34, 62],
        [13, 72],
        [23, 23],
        [72, 3],
        [62, 3],
        [623, 4],
        [234, 90],
        [23, 12],
        [96, 5],
        [6, 24],
        [6, 4],
        [65, 91],
        [345, 4],
        [23, 62],
        [62, 73],
        [23, 7],
        [23, 90],
        [1, 1],
        [34, 62],
        [13, 72],
        [23, 23],
        [72, 3],
        [62, 3],
        [623, 4],
        [234, 90],
        [23, 12],
        [13, 72],
        [23, 23],
        [72, 3],
        [62, 3],
        [623, 4],
        [234, 90],
        [23, 12],
        [96, 5],
        [6, 24],
        [6, 4],
        [65, 91],
        [345, 4],
        [23, 62],
        [62, 73],
        [23, 7],
        [23, 90],
        [1, 1],
        [34, 62],
        [13, 72],
        [23, 23],
        [72, 3],
        [62, 3],
        [623, 4],
        [234, 90],
        [23, 12],
        [96, 5],
        [6, 24],
        [6, 4],
        [65, 91],
        [345, 4],
        [23, 62],
        [62, 73],
        [23, 7],
    ]
)
X_large = array(
    [
        [6, 1, 1],
        [7, 34, 62],
        [8, 13, 72],
        [9, 23, 23],
        [11, 72, 3],
        [12, 62, 3],
        [13, 623, 4],
        [14, 234, 90],
        [34, 62, 3],
        [62, 43, 4],
        [23, 34, 90],
        [1, 23, 12],
        [2, 96, 5],
        [0, 45, 23],
        [1, 4, 54],
        [2, 23, 1],
        [3, 623, 0],
        [4, 23, 7],
        [5, 23, 90],
        [3, 6, 24],
        [5, 6, 4],
        [6, 65, 91],
        [34, 75, 4],
        [1, 23, 62],
        [2, 62, 73],
        [3, 23, 7],
        [15, 23, 12],
        [16, 96, 5],
        [17, 6, 24],
        [18, 6, 4],
        [19, 65, 91],
        [3, 45, 4],
        [20, 23, 62],
        [21, 62, 73],
        [22, 23, 7],
        [23, 84, 90],
        [14, 1, 1],
        [24, 34, 62],
        [25, 13, 72],
        [23, 75, 23],
        [26, 72, 3],
        [27, 62, 3],
        [62, 73, 4],
        [21, 34, 90],
        [21, 23, 12],
        [22, 13, 72],
        [45, 23, 23],
        [23, 72, 3],
        [24, 62, 3],
        [62, 63, 4],
        [24, 34, 90],
        [24, 23, 12],
        [45, 96, 5],
        [24, 6, 24],
        [25, 6, 4],
        [26, 65, 91],
        [35, 45, 4],
        [23, 23, 62],
        [27, 62, 73],
        [28, 23, 7],
        [29, 23, 90],
        [4, 1, 1],
        [29, 34, 62],
        [31, 13, 72],
        [32, 3, 23],
        [33, 2, 3],
    ]
)


def similarity_function(a, b):
    a = a / norm(a)
    b = b / norm(b)
    return dot(a, b)


@mark.parametrize(
    "x, y, expected",
    [
        (array([1, 2, 3]), array([1, 2, 3]), 1.0),
        (array([0, 1, 0]), array([2, 0, 0]), 0.0),
        (array([0, 1, 1]), array([0, 1, 0]), 1 / sqrt(2)),
        (array([0, 1, 1]), array([1, 1, 0]), 1 / 2),
    ],
)
def test_similarity_function(x, y, expected):
    assert allclose(similarity_function(x, y), expected)


@mark.parametrize(
    "relative_abundance, X, chunk_size",
    [
        (relative_abundance_3by2, X_3by2, 2),
        (relative_abundance_3by2, X_3by1, 1),
        (relative_abundance_3by1, X_3by2, 4),
        (relative_abundance_3by1, X_3by2, 2),
    ],
)
def test_weighted_abundances_from_function(relative_abundance, X, chunk_size):
    sim_matrix = zeros(shape=(X.shape[0], X.shape[0]))
    for i in range(X.shape[0]):
        for j in range(X.shape[0]):
            sim_matrix[i, j] = similarity_function(X[i], X[j])
    similarity1 = SimilarityFromArray(sim_matrix)
    expected = similarity1.weighted_abundances(relative_abundance=relative_abundance)
    similarities_out = empty(shape=(X.shape[0], X.shape[0]))
    similarity = SimilarityFromRayFunction(
        func=similarity_function,
        X=X,
        similarities_out=similarities_out,
    )
    weighted_abundances = similarity.weighted_abundances(
        relative_abundance=relative_abundance
    )
    assert allclose(weighted_abundances, expected)
    assert allclose(similarities_out, sim_matrix)


def test_comparisons():
    results = []
    for simclass in [
        SimilarityFromFunction,
        SimilarityFromRayFunction,
        SimilarityFromSymmetricFunction,
        SimilarityFromSymmetricRayFunction,
    ]:
        if "Ray" in simclass.__name__:
            similarity = simclass(
                func=similarity_function, X=X_large)
        else:
            similarity = simclass(func=similarity_function, X=X_large, chunk_size=4)
        m = Set(abundances_large, similarity)
        df = m.to_dataframe(qs=[0, 1, 2, 200], ms=MEASURES)
        results.append(df.drop(columns="level"))
    for result in results[1:]:
        assert allclose(results[0].to_numpy(), result.to_numpy())


def test_similarities_out():
    computed_similarity_matrices = []
    similarities_out = empty((X_large.shape[0], X_large.shape[0]))
    for simclass in [
        SimilarityFromFunction,
        SimilarityFromRayFunction,
        SimilarityFromSymmetricFunction,
        SimilarityFromSymmetricRayFunction,
    ]:
        if "Ray" in simclass.__name__:
            similarity = simclass(
                func=similarity_function,
                X=X_large,
                similarities_out=similarities_out,
            )
        else:
            similarity = simclass(
                func=similarity_function,
                X=X_large,
                chunk_size=7,
                similarities_out=similarities_out,
            )
        similarity.weighted_abundances(abundances_large)
        computed_similarity_matrices.append(similarities_out)
    for matrix in computed_similarity_matrices[1:]:
        assert allclose(computed_similarity_matrices[0], matrix)

# ── Helper ──────────────────────────────────────────────

def _dot_similarity(x, y):
    """Simple inner-product similarity for testing."""
    return float(dot(x, y))


# ── 1. SimilarityFromRayFunction with a reference set Y ──
def test_similarity_from_ray_function_with_Y():
    rng = random.default_rng(42)
    X, Y, abundance = rng.random((10, 3)), rng.random((4, 3)), rng.random((4, 2))
    Z = zeros((10, 4))
    obj = SimilarityFromRayFunction(_dot_similarity, X, similarities_out=Z, Y=Y)
    obj.chunk_size, obj.max_inflight_tasks = 2, 2  # triggers backpressure

    obj.validate_species(4)
    with raises(InvalidArgumentError):
        obj.validate_species(10)
    assert allclose(obj.weighted_abundances(abundance), X @ Y.T @ abundance)
    assert allclose(Z, X @ Y.T)


@mark.parametrize("table", [pd.Series, pd.DataFrame])
def test_interset_ordinariness_checks_labels(table):
    X = np.eye(2)
    Y = pd.DataFrame(np.eye(2), index=["cat", "dog"])

    result = interset_ordinariness(X, Y, table([9, 1], index=["cat", "dog"]), _dot_similarity)
    assert allclose(np.asarray(result).ravel(), [0.9, 0.1])
    for labels in (["dog", "cat"], ["cat", "cow"]):
        with raises(InvalidArgumentError):
            interset_ordinariness(X, Y, table([9, 1], index=labels), _dot_similarity)


def test_interset_ordinariness_unequal_sizes_and_duplicates():
    X = np.eye(2)[[0, 1, 0]]
    Y = pd.DataFrame(np.eye(2)[[0, 1, 1, 0]], index=list("abcd"))
    counts = pd.Series([1, 2, 3, 4], index=list("abcd"))

    result = interset_ordinariness(X, Y, counts, _dot_similarity)

    assert allclose(result, [0.5, 0.5, 0.5])


# ── 2. SimilarityFromRayFunction.weighted_abundances ────

def test_similarity_from_ray_function_backpressure():
    """Override max_inflight_tasks to 1 so backpressure fires on the
    very second chunk."""
    rng = random.default_rng(42)
    X = rng.random((10, 3))

    obj = SimilarityFromRayFunction(func=_dot_similarity, X=X)

    # Override to force small values
    obj.chunk_size = 2          # 5 chunks for 10 rows
    obj.max_inflight_tasks = 1  # backpressure after 1st future

    abundance = rng.random((10, 2))
    result = obj.weighted_abundances(abundance)

    assert result.shape == (10, 2)
    assert np_all(isfinite(result))


# ── 3. SimilarityFromSymmetricRayFunction.weighted_abundances

def test_similarity_from_symmetric_ray_function_backpressure():
    """Same strategy — override max_inflight_tasks and chunk_size."""
    rng = random.default_rng(42)
    X = rng.random((10, 3))

    obj = SimilarityFromSymmetricRayFunction(func=_dot_similarity, X=X)

    obj.chunk_size = 2
    obj.max_inflight_tasks = 1

    abundance = rng.random((10, 2))
    result = obj.weighted_abundances(abundance)

    assert result.shape == (10, 2)
    assert np_all(isfinite(result))

def test_weighted_similarity_chunk_nonsymmetric_with_dataframe_y():
    """Cover the `elif isinstance(Y, DataFrame): Y = Y.to_numpy()` branch."""
    backend = get_backend("numpy")
    rng = random.default_rng(42)

    X = DataFrame(rng.random((6, 3)))
    Y = DataFrame(rng.random((6, 3)))          # <-- DataFrame, not ndarray
    abundance = rng.random((6, 2))

    chunk_index, result, similarities = weighted_similarity_chunk_nonsymmetric(
        similarity=_dot_similarity,
        X=X,
        Y=Y,
        relative_abundance=abundance,
        backend=backend,
        chunk_size=6,        # single chunk covering all rows
        chunk_index=0,
        return_Z=True,
    )

    assert result.shape == (6, 2)
    assert similarities.shape == (6, 6)
    assert np_all(isfinite(result))

def test_batch_cosine_similarity_agrees_with_scalar_cosine_similarity_with_ray():
    rng = default_rng(0)
    n, d = 300, 16
    counts = rng.integers(1, 50, size=(n, 1))
    X = rng.uniform(0.1, 5.0, size=(n, d))   # nonneg features → cosine ∈ [0, 1]

    def cos_scalar(a, b):                               # scalar cosine similarity
        na, nb = norm(a), norm(b)
        return float(a @ b / (na * nb)) if na and nb else 0.0

    @batch_similarity
    def cos_batch(A, B):                                # rows of A x rows of B
        A = A / norm(A, axis=1, keepdims=True)
        B = B / norm(B, axis=1, keepdims=True)
        return A @ B.T

    val_scalar = sentropy(counts, similarity=cos_scalar, symmetric=True, 
        sfargs=X, measure="alpha", q=1, parallelize=True)
    val_batch = sentropy(counts, similarity=cos_batch, symmetric=True, 
        sfargs=X, measure="alpha", q=1, parallelize=True)
    assert allclose(val_scalar, val_batch)

    val_scalar_2 = sentropy(counts, similarity=cos_scalar, symmetric=False, 
        sfargs=X, measure="alpha", q=1, parallelize=True)
    val_batch_2 = sentropy(counts, similarity=cos_batch, symmetric=False, 
        sfargs=X, measure="alpha", q=1, parallelize=True)
    assert allclose(val_scalar_2, val_batch_2)


## functions in other file and requires ray
def test_arguments_symmetric_and_parallelize():
    sfargs = np.array([[1, 2], [3, 4], [5, 6]])

    def similarity_function(species_i, species_j):
        return 1 / (1 + np.linalg.norm(species_i - species_j))

    results_1 = sentropy(
        np.array([[1, 1], [1, 0], [0, 1]]),
        q=[1],
        similarity=similarity_function,
        sfargs=sfargs,
        chunk_size=10,
        parallelize=False,
        return_dataframe=True,
    )

    results_2 = sentropy(
        np.array([[1, 1], [1, 0], [0, 1]]),
        q=[1],
        similarity=similarity_function,
        sfargs=sfargs,
        chunk_size=10,
        return_dataframe=True,
    )

    results_3 = sentropy(
        np.array([[1, 1], [1, 0], [0, 1]]),
        q=[1],
        similarity=similarity_function,
        sfargs=sfargs,
        chunk_size=10,
        symmetric=True,
        parallelize=False,
        return_dataframe=True,
    )

    results_4 = sentropy(
        np.array([[1, 1], [1, 0], [0, 1]]),
        q=[1],
        similarity=similarity_function,
        sfargs=sfargs,
        chunk_size=10,
        symmetric=True,
        return_dataframe=True,
    )

    assert results_1.equals(results_2)
    assert results_1.equals(results_3)
    assert results_1.equals(results_4)

def test_sfargs_can_be_dataframe_with_index():
    counts = np.array([[1, 1], [1, 0], [0, 1]])
    def similarity_function(species_i, species_j):
        return 1 / (1 + np.linalg.norm(species_i - species_j))
    sfargs_arr = np.array([[1, 2], [3, 4], [5, 6]])
    sfargs_df = pd.DataFrame({'subset1': [1,3,5], 'subset2': [2,4,6]}, index=[0,1,2])

    result_1 = sentropy(
        counts,
        q=[1],
        similarity=similarity_function,
        sfargs=sfargs_arr,
        chunk_size=10,
        symmetric=True,
        return_dataframe=True,
    )

    result_2 = sentropy(
        counts,
        q=[1],
        similarity=similarity_function,
        sfargs=sfargs_df,
        chunk_size=10,
        symmetric=True,
        return_dataframe=True,
    )

    assert result_1.equals(result_2)

def test_raises_when_sfargs_index_does_not_match_species_names():
    counts = pd.DataFrame([[1, 1], [1, 0], [0, 1]], index=['cat','dog', 'bird'])
    def similarity_function(species_i, species_j):
        return 1 / (1 + np.linalg.norm(species_i - species_j))
    sfargs = pd.DataFrame({'subset1': [1,3,5], 'subset2': [2,4,6]}, index=['cat','bird','dog'])

    with raises(InvalidArgumentError):
        sentropy(
        counts,
        q=[1],
        similarity=similarity_function,
        sfargs=sfargs,
        chunk_size=10,
        symmetric=True,
        return_dataframe=True)

@mark.parametrize("symmetric", [False, True])
def test_similarity_function_without_ray(monkeypatch, symmetric):
    # Make `from sentropy import ray` fail, as on an install without Ray.
    monkeypatch.setitem(sys.modules, "sentropy.ray", None)
    monkeypatch.delattr(sys.modules["sentropy"], "ray", raising=False)

    with raises(ImportError, match="parallelize=False"):
        sentropy(
            np.array([3, 4]),
            similarity=lambda a, b: 1.0,
            sfargs=np.array([[0.0], [1.0]]),
            symmetric=symmetric,
        )    

def test_sre_with_similarity_from_function():
    sfargs = np.array([[1, 2], [3, 4], [5, 6]])
    counts_1 = pd.DataFrame({"community_1": [1, 1, 0], "community_2": [1, 0, 1]})
    counts_2 = pd.DataFrame({"community_1": [2, 1, 0], "community_2": [2, 0, 1]})

    results = sentropy(
        counts_2, counts_1, similarity=lambda species_i, species_j: np.exp(-np.linalg.norm(species_i - species_j)), sfargs=sfargs, level="both"
    )

    assert np.allclose(results[0], 1.0655322169685402, atol=1e-8)

def test_sre_invalidargumenterror_size_mismatch():
    sfargs = np.array([[1, 2], [3, 4], [5, 6]])
    counts_1 = pd.DataFrame({"community_1": [1, 1, 0, 2], "community_2": [1, 0, 1, 4]})
    counts_2 = pd.DataFrame({"community_1": [2, 1, 0], "community_2": [2, 0, 1]})

    with raises(InvalidArgumentError, match='must describe the same species'):
        sentropy(
        counts_2, counts_1, similarity=lambda species_i, species_j: np.exp(-np.linalg.norm(species_i - species_j)), sfargs=sfargs, level="both"
    )

def test_interset_ordinariness():
    # Three objects in X whose ordinariness we want to calculate.
    X = np.array([
        [1.0, 0.0],
        [0.0, 1.0],
        [0.7, 0.7],
    ])

    # Four objects in the reference set Y.
    Y = np.array([
        [1.0, 0.0],
        [0.9, 0.1],
        [0.0, 1.0],
        [0.1, 0.9],
    ])

    # Raw counts for the four elements of Y.
    Y_counts = np.array([100, 50, 25, 25])

    ordinariness = interset_ordinariness(
        X=X,
        Y=Y,
        Y_abundance=Y_counts,
        similarity=lambda x,y : np.dot(x,y), 
    )
    expected = np.array([0.7375, 0.2625, 0.7   ])
    assert np.allclose(ordinariness, expected)

def test_interset_ordinariness_uniqueness():
    X = np.array([
        [0],
        [1],
        [0],
        [2],
    ])

    Y = np.array([
        [0],
        [1],
        [0], 
        [2],
        [1],
    ])

    Y_abundance = np.array([2, 1, 3, 4, 2,])


    result = interset_ordinariness(
        X=X,
        Y=Y,
        Y_abundance=Y_abundance,
        similarity=lambda x, y: 1 if x == y else 0,
        backend="numpy",
        device="cpu",
    )
    expected = np.array([5/12, 3/12, 5/12, 4/12])
    assert np.allclose(result, expected)

    result2 = interset_ordinariness(
        X=torch.Tensor(X),
        Y=torch.Tensor(Y),
        Y_abundance=torch.Tensor(Y_abundance),
        similarity=lambda x, y: 1 if x == y else 0,
        backend="torch",
        device="cpu",
    )
    expected2 = torch.as_tensor(expected, dtype=result2.dtype, device=result2.device)
    assert torch.allclose(result2, expected2)

@mark.parametrize("backend", ["numpy", "torch"])
def test_interset_ordinariness_empty_subset(backend):
    X = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]])  # includes a duplicate
    Y = np.array([[1.0, 0.0], [0.0, 1.0]])
    # Columns: non-empty, empty, non-empty
    Y_counts = np.array([[3, 0, 1], [1, 0, 0]])

    def similarity(x, y):
        return float((x * y).sum())

    result = interset_ordinariness(X, Y, Y_counts, similarity, backend=backend, device="cpu")
    expected = np.array([
        [0.75, np.nan, 1.0],
        [0.25, np.nan, 0.0],  # a true zero stays zero
        [0.75, np.nan, 1.0],
    ])
    assert np.allclose(np.asarray(result), expected, equal_nan=True)

@mark.parametrize("backend", ["numpy", "torch"])
@mark.parametrize(
    "Y_counts",
    [[0, 0], [[0, 0], [0, 0]], [3, -1], [1, np.nan], [1, np.inf]],
)
def test_interset_ordinariness_invalid_counts_raise(backend, Y_counts):
    X = np.array([[1.0, 0.0], [0.0, 1.0]])

    with raises(InvalidArgumentError):
        interset_ordinariness(
            X, X, np.array(Y_counts), lambda a, b: 0.5, backend=backend, device="cpu"
        )

def test_y_abundance_length_mismatch_raises():
    """Y_abundance with 5 counts against Y with 4 rows must raise
    InvalidArgumentError, naming both sizes."""
    X = np.ones((3, 2))
    Y = np.ones((4, 2))          # 4 reference rows ...
    w = np.ones(5)                # ... but 5 abundances
    sim = lambda a, b: 0.5

    with raises(
        InvalidArgumentError, match=r"5 .*4 rows|4 rows.*5"
    ):
        interset_ordinariness(X, Y, w, sim)

def test_symmetric_similarity_function():
    LCR = (
    "alpha",
    "rho",
    "beta",
    "gamma",
    "normalized_alpha",
    "normalized_rho",
    "normalized_beta",
    "rho_hat",
    "beta_hat",
    )
    X = array([[1, 2], [3, 4], [5, 6]])

    set1 = Set(
        array([[1, 1], [1, 0], [0, 1]]),
        similarity=lambda species_i, species_j: 1 / (1 + norm(species_i - species_j)),
        X=X,
        chunk_size=10,
        parallelize = True
    )

    set2 = Set(
        array([[1, 1], [1, 0], [0, 1]]),
        similarity=lambda species_i, species_j: 1 / (1 + norm(species_i - species_j)),
        X=X,
        chunk_size=10,
        symmetric=True,
        parallelize = True

    )

    assert set1.to_dataframe(qs=[0, 1, inf], ms=LCR).equals(set2.to_dataframe(qs=[0, 1, inf], ms=LCR))


def test_property1():
    """
    Test elementary property 1 from L&C:
    Symmetry. Diversity is unchanged by the order in which the species happen to be listed.
    """
    X = DataFrame(
        {
            "red": [255, 245, 245, 213, 44],
            "green": [0, 108, 236, 227, 13],
            "blue": [0, 66, 66, 120, 92],
            "core": [100, 0, 0, 100, 0],
            "round": [90, 95, 20, 50, 90],
        },
        index=["apple", "orange", "banana", "pear", "blueberry"],
    )
    communities = DataFrame(
        {"bowl": [3, 1, 5, 1, 0], "fridge": [1, 4, 0, 1, 20]},
        index=["apple", "orange", "banana", "pear", "blueberry"],
    )

    num_species = communities.shape[0]
    viewpoints = [0, 1, 2, 4, 88, inf]
    measures = [
        "alpha",
        "rho",
        "beta",
        "gamma",
        "normalized_alpha",
        "normalized_rho",
        "normalized_beta",
        "rho_hat",
    ]

    def get_result():
        superset = Set(
            communities, similarity=lambda species_i, species_j: 1 / (1 + norm(species_i - species_j) / 100), X=X.to_numpy(), 
            symmetric=True, parallelize = True
        )
        return superset.to_dataframe(qs=viewpoints, ms=measures).set_index(
            ["level", "viewpoint"]
        )

    df1 = get_result()
    X = X.sort_index()
    communities = communities.sort_index()
    df2 = get_result()
    assert allclose(df1.to_numpy(), df2.to_numpy())