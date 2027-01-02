"""Tests for diversity.set."""

from dataclasses import dataclass, field
from numpy import allclose, array, identity, inf as np_inf, log as np_log, maximum, ndarray, sum as np_sum
from numpy.linalg import norm
from numpy.random import default_rng
from pandas import DataFrame, concat
from pandas.testing import assert_frame_equal
from pytest import mark, raises, approx
from scipy.sparse import coo_matrix
from sentropy.exceptions import InvalidArgumentError

from sentropy.abundance import Abundance
from sentropy.similarity import (
    batch_similarity,
    SimilarityIdentity,
    SimilarityFromArray,
)
from sentropy import Set, sentropy
from sentropy.set import build_similarity
from sentropy.tests.base_tests.similarity_test import similarity_array_3by3_1
import torch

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

subsets_names = ["subset_1", "subset_2"]
counts_3by2 = DataFrame([[1, 5], [3, 0], [0, 1]], columns=subsets_names)
counts_6by2 = DataFrame(
    [[1, 0], [1, 0], [1, 0], [0, 1], [0, 1], [0, 1]],
    columns=subsets_names,
)


@dataclass
class FrequencySet6by2:
    description = "frequency-sensitive set; 6 species, 2 subsets"
    viewpoint: float = 0.0
    counts: DataFrame = field(default_factory=lambda: counts_6by2)
    similarity: None = None
    set_similarity: None = None
    subset_similarity: None = None
    normalized_subset_similarity: None = None
    subset_results: DataFrame = field(
        default_factory=lambda: DataFrame(
            {
                "level": subsets_names,
                "viewpoint": [0.0, 0.0],
                "alpha": [6.0, 6.0],
                "rho": [1.0, 1.0],
                "beta": [1.0, 1.0],
                "gamma": [6.0, 6.0],
                "normalized_alpha": [3.0, 3.0],
                "normalized_rho": [0.5, 0.5],
                "normalized_beta": [2.0, 2.0],
                "rho_hat": [0.0, 0.0],
                "beta_hat": [1.0, 1.0],
            },
        )
    )
    set_results: DataFrame = field(
        default_factory=lambda: DataFrame(
            {
                "level": ["overall"],
                "viewpoint": [0.0],
                "alpha": [6.0],
                "rho": [1.0],
                "beta": [1.0],
                "gamma": [6.0],
                "normalized_alpha": [3.0],
                "normalized_rho": [0.5],
                "normalized_beta": [2.0],
                "rho_hat": [0.0],
                "beta_hat": [1.0],
            },
            index=[0],
        )
    )


@dataclass
class FrequencySet3by2:
    description = "frequency-sensitive set; 3 species, 2 subsets"
    viewpoint: float = 2.0
    counts: DataFrame = field(default_factory=lambda: counts_3by2)
    similarity: None = None
    set_similarity: None = None
    subset_similarity: None = None
    normalized_subset_similarity: None = None
    subset_results: DataFrame = field(
        default_factory=lambda: DataFrame(
            {
                "level": subsets_names,
                "viewpoint": [2.0, 2.0],
                "alpha": [4.0, 2.30769231],
                "rho": [1.26315789, 1.16129032],
                "beta": [0.79166667, 0.86111111],
                "gamma": [2.66666667, 1.93548387],
                "normalized_alpha": [1.6, 1.38461538],
                "normalized_rho": [0.50526316, 0.69677419],
                "normalized_beta": [1.97916667, 1.43518519],
                "rho_hat": [0.263158, 0.161290],
                "beta_hat": [0.583333, 0.722222],
            }
        )
    )
    set_results: DataFrame = field(
        default_factory=lambda: DataFrame(
            {
                "level": ["overall"],
                "viewpoint": [2.0],
                "alpha": [2.7777777777777777],
                "rho": [1.2],
                "beta": [0.8319209039548022],
                "gamma": [2.173913043478261],
                "normalized_alpha": [1.4634146341463414],
                "normalized_rho": [0.6050420168067228],
                "normalized_beta": [1.612461673236969],
                "rho_hat": [0.190840],
                "beta_hat": [0.659420],
            },
            index=[0],
        )
    )


@dataclass
class SimilaritySet6by2:
    description = "similarity-sensitive set; 6 species, 2 subsets"
    viewpoint: float = 0.0
    counts: DataFrame = field(default_factory=lambda: counts_6by2)
    similarity: ndarray = field(
        default_factory=lambda: array(
            [
                [1.0, 0.5, 0.5, 0.7, 0.7, 0.7],
                [0.5, 1.0, 0.5, 0.7, 0.7, 0.7],
                [0.5, 0.5, 1.0, 0.7, 0.7, 0.7],
                [0.7, 0.7, 0.7, 1.0, 0.5, 0.5],
                [0.7, 0.7, 0.7, 0.5, 1.0, 0.5],
                [0.7, 0.7, 0.7, 0.5, 0.5, 1.0],
            ]
        )
    )
    set_similarity: ndarray = field(
        default_factory=lambda: array(
            [
                [0.68333333],
                [0.68333333],
                [0.68333333],
                [0.68333333],
                [0.68333333],
                [0.68333333],
            ]
        )
    )
    subset_similarity: ndarray = field(
        default_factory=lambda: array(
            [
                [0.33333333, 0.35],
                [0.33333333, 0.35],
                [0.33333333, 0.35],
                [0.35, 0.33333333],
                [0.35, 0.33333333],
                [0.35, 0.33333333],
            ],
        ),
    )
    normalized_subset_similarity: ndarray = field(
        default_factory=lambda: array(
            [
                [0.66666667, 0.7],
                [0.66666667, 0.7],
                [0.66666667, 0.7],
                [0.7, 0.66666667],
                [0.7, 0.66666667],
                [0.7, 0.66666667],
            ]
        )
    )
    subset_results: DataFrame = field(
        default_factory=lambda: DataFrame(
            {
                "level": subsets_names,
                "viewpoint": [0.0, 0.0],
                "alpha": [3.0, 3.0],
                "rho": [2.05, 2.05],
                "beta": [0.487805, 0.487805],
                "gamma": [1.463415, 1.463415],
                "normalized_alpha": [1.5, 1.5],
                "normalized_rho": [1.025, 1.025],
                "normalized_beta": [0.97561, 0.97561],
                "rho_hat": [1.05, 1.05],
                "beta_hat": [-0.02439, -0.02439],
            }
        )
    )
    set_results: DataFrame = field(
        default_factory=lambda: DataFrame(
            {
                "level": ["overall"],
                "viewpoint": [0.0],
                "alpha": [3.0],
                "rho": [2.05],
                "beta": [0.487805],
                "gamma": [1.463415],
                "normalized_alpha": [1.5],
                "normalized_rho": [1.025],
                "normalized_beta": [0.97561],
                "rho_hat": [1.05],
                "beta_hat": [-0.02439],
            },
            index=[0],
        )
    )


@dataclass
class SimilaritySet3by2:
    description = "similarity-sensitive set; 3 species, 2 subsets"
    viewpoint: float = 2.0
    counts: DataFrame = field(default_factory=lambda: counts_3by2)
    similarity: ndarray = field(default_factory=lambda: array(similarity_array_3by3_1))
    set_similarity: ndarray = field(
        default_factory=lambda: array([[0.76], [0.62], [0.22]])
    )
    subset_similarity: ndarray = field(
        default_factory=lambda: array(
            [
                [0.25, 0.51],
                [0.35, 0.27],
                [0.07, 0.15],
            ]
        ),
    )
    normalized_subset_similarity: ndarray = field(
        default_factory=lambda: array(
            [
                [0.625, 0.85],
                [0.875, 0.45],
                [0.175, 0.25],
            ]
        )
    )
    subset_results: DataFrame = field(
        default_factory=lambda: DataFrame(
            {
                "level": subsets_names,
                "viewpoint": [2.0, 2.0],
                "alpha": [3.07692308, 2.22222222],
                "rho": [1.97775446, 1.48622222],
                "beta": [0.50562394, 0.67284689],
                "gamma": [1.52671756, 1.49253731],
                "normalized_alpha": [1.23076923, 1.33333333],
                "normalized_rho": [0.79110178, 0.89173333],
                "normalized_beta": [1.26405985, 1.12141148],
                "rho_hat": [0.977754, 0.486222],
                "beta_hat": [0.011247877758913116, 0.345694],
            }
        )
    )
    set_results: DataFrame = field(
        default_factory=lambda: DataFrame(
            {
                "level": ["overall"],
                "viewpoint": [2.0],
                "alpha": [2.5],
                "rho": [1.6502801833927663],
                "beta": [0.5942352817544037],
                "gamma": [1.5060240963855422],
                "normalized_alpha": [1.2903225806451613],
                "normalized_rho": [0.8485572790897555],
                "normalized_beta": [1.1744247216675028],
                "rho_hat": [0.608604],
                "beta_hat": [0.026811],
            },
            index=[0],
        )
    )


set_data = (
    FrequencySet6by2(),
    FrequencySet3by2(),
    SimilaritySet6by2(),
    SimilaritySet3by2(),
)


@mark.parametrize(
    "data, expected",
    list(
        zip(
            set_data,
            (
                SimilarityIdentity,
                SimilarityIdentity,
                SimilarityFromArray,
                SimilarityFromArray,
            ),
        ),
    ),
)
def test_set(data, expected):
    set = Set(counts=data.counts, similarity=data.similarity)
    assert isinstance(set, Set)
    assert isinstance(set.abundance, Abundance)
    assert isinstance(set.similarity, expected)


@mark.parametrize("m", LCR)
@mark.parametrize("data", set_data)
def test_set_diversity(data, m):
    set = Set(counts=data.counts, similarity=data.similarity)
    set_diversity = set.set_diversity(m=m, q=data.viewpoint)
    assert allclose(set_diversity, data.set_results[m])


def test_effno_argument_in_set_diversity():
    superset_1 = Set(counts=array([[1], [0], [0], [0]]))
    set_diversity_1 = superset_1.set_diversity(m="alpha", q=1, eff_no=False)

    superset_2 = Set(counts=array([[1], [1], [1], [1]]))
    set_diversity_2 = superset_2.set_diversity(m="alpha", q=1, eff_no=False)

    assert set_diversity_1 == 0
    assert allclose(set_diversity_2, 1.38629)


@mark.parametrize("m", LCR)
@mark.parametrize("data", set_data)
def test_subset_diversity(data, m):
    superset = Set(counts=data.counts, similarity=data.similarity)
    subset_diversity = superset.subset_diversity(m=m, q=data.viewpoint)
    assert allclose(subset_diversity, data.subset_results[m])


def test_effno_argument_in_subset_diversity():
    superset_1 = Set(counts=array([[1], [0], [0], [0]]))
    subset_diversity_1 = superset_1.subset_diversity(m="alpha", q=1, eff_no=False)

    superset_2 = Set(counts=array([[1], [1], [1], [1]]))
    subset_diversity_2 = superset_2.subset_diversity(m="alpha", q=1, eff_no=False)

    assert subset_diversity_1 == 0
    assert allclose(subset_diversity_2, 1.38629)


def test_effno_argument_in_subset_diversity_2():
    # This time, we'll call the set_diversity function first, which computes the subset diversities
    # anyway and store them in memory. Then we'll call the subset_diversity, which will simply look up
    # the previously stored values.

    superset = Set(counts=array([[1, 1], [0, 1], [0, 1], [0, 1]]))
    superset.set_diversity(m="normalized_alpha", q=1)

    subset_normalized_alpha = superset.subset_diversity(
        m="normalized_alpha", q=1, eff_no=False
    )
    subset_beta = superset.subset_diversity(
        m="beta", q=1, eff_no=False
    )
    subset_normalized_beta = superset.subset_diversity(
        m="normalized_beta", q=1, eff_no=False
    )
    subset_beta_hat = superset.subset_diversity(
        m="beta_hat", q=1, eff_no=False
    )
    subset_rho_hat = superset.subset_diversity(
        m="rho_hat", q=1, eff_no=False
    )

    assert allclose(subset_normalized_alpha, [0, 1.38629])
    assert allclose(subset_beta, [-0.69314718, -0.1732868])
    assert allclose(subset_normalized_beta, [0.91629073, 0.04985676])
    assert allclose(subset_beta_hat, [-np_inf, -0.38302943])
    assert allclose(subset_rho_hat, [ 0., -1.66491302])


def test_subset_diversity_invalid_measure():
    with raises(InvalidArgumentError):
        Set(counts=counts_3by2).subset_diversity(m="omega", q=0)


@mark.parametrize("data", set_data)
def test_subsets_to_dataframe(data):
    superset = Set(
        counts=data.counts, similarity=data.similarity, subsets_names=subsets_names
    )
    subsets_df = superset.subsets_to_dataframe(data.viewpoint, ms=LCR)
    assert_frame_equal(subsets_df, data.subset_results, rtol=1e-4, atol=1e-8)


@mark.parametrize("data", set_data)
def test_metacommunities_to_dataframe(data):
    superset = Set(counts=data.counts, similarity=data.similarity)
    set_df = superset.set_to_dataframe(q=data.viewpoint, ms=LCR)
    assert_frame_equal(set_df, data.set_results, rtol=1e-4, atol=1e-8)


@mark.parametrize("data", set_data)
def test_to_dataframe(data):
    superset = Set(
        counts=data.counts, similarity=data.similarity, subsets_names=subsets_names
    )
    expected = concat([data.set_results, data.subset_results]).reset_index(drop=True)
    assert_frame_equal(superset.to_dataframe(qs=[data.viewpoint], ms=LCR, level="both"), expected, rtol=1e-4, atol=1e-8)


@mark.parametrize("data", set_data)
def test_select_measures(data):
    superset = Set(counts=data.counts, similarity=data.similarity)
    selected_measures = [
        "alpha",
        "gamma",
        "normalized_rho",
    ]
    expected_columns = selected_measures + ["level", "viewpoint"]
    df = superset.to_dataframe(qs=[data.viewpoint], ms=selected_measures)
    for col in df:
        assert col in expected_columns
    for col in expected_columns:
        assert col in df


def test_effective_counts():
    """
    Test that:
    * passing None, an instance of SimilarityIdentity, or an identity matrix gives the same results
    * normalized_alpha for each subset is appropriate for effective species count for each viewpoint:
      - raw species count at q = 0
      - 1/(proportion of largest species) at q = infinity
      - intermediate values of q yield intermediate values
    * giving the species some similiarity changes all the effective species counts
    """
    counts = DataFrame(
        {"A": [1, 2, 3, 4, 5], "B": [10, 5, 5, 0, 0]},
        index=["apple", "orange", "banana", "pear", "blueberry"],
    )
    viewpoints = [0, 1, 2, 3, 4, 99, np_inf]
    first_df = None
    for sim in [None, SimilarityIdentity(), identity(5)]:
        m = Set(counts, sim, subsets_names=["A", "B"])
        df = m.to_dataframe(ms=["alpha", "normalized_alpha"], qs=viewpoints, level="both")
        df = df.set_index(["level", "viewpoint"])
        if first_df is None:
            first_df = df
        else:
            for col in first_df:
                for ind in first_df.index:
                    assert df.loc[ind][col] == first_df.loc[ind][col]
        assert df.loc[("A", 0)]["normalized_alpha"] == 5.0
        assert df.loc[("A", np_inf)]["normalized_alpha"] == 3.0
        assert df.loc[("B", 0)]["normalized_alpha"] == 3.0
        assert df.loc[("B", np_inf)]["normalized_alpha"] == 2.0
        for subset in ["A", "B"]:
            for i in range(1, len(viewpoints)):
                assert (
                    df.loc[(subset, viewpoints[i - 1])]["normalized_alpha"]
                    >= df.loc[(subset, viewpoints[i])]["normalized_alpha"]
                )
    sim = identity(5)
    for i, j, val in [
        (1, 0, 0.5),
        (1, 2, 0.4),
        (0, 2, 0.4),
        (3, 4, 0.1),
    ]:
        sim[i, j] = sim[j, i] = val
    m = Set(counts, sim, subsets_names=["A", "B"])
    df = m.to_dataframe(qs=viewpoints, ms=LCR, level="both")
    df = df.set_index(["level", "viewpoint"])
    for col in first_df:
        for ind in first_df.index:
            assert df.loc[ind][col] < first_df.loc[ind][col]
    for subset in ["A", "B"]:
        for i in range(1, len(viewpoints)):
            assert (
                df.loc[(subset, viewpoints[i - 1])]["normalized_alpha"]
                >= df.loc[(subset, viewpoints[i])]["normalized_alpha"]
            )


def test_symmetric_similarity_function():
    X = array([[1, 2], [3, 4], [5, 6]])

    set1 = Set(
        array([[1, 1], [1, 0], [0, 1]]),
        similarity=lambda species_i, species_j: 1 / (1 + norm(species_i - species_j)),
        X=X,
        chunk_size=10,
        parallelize = False
    )

    set2 = Set(
        array([[1, 1], [1, 0], [0, 1]]),
        similarity=lambda species_i, species_j: 1 / (1 + norm(species_i - species_j)),
        X=X,
        chunk_size=10,
        symmetric=True,
        parallelize = False

    )

    assert set1.to_dataframe(qs=[0, 1, np_inf], ms=LCR).equals(set2.to_dataframe(qs=[0, 1, np_inf], ms=LCR))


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
    viewpoints = [0, 1, 2, 4, 88, np_inf]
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
            symmetric=True, parallelize = False
        )
        return superset.to_dataframe(qs=viewpoints, ms=measures).set_index(
            ["level", "viewpoint"]
        )

    df1 = get_result()
    X = X.sort_index()
    communities = communities.sort_index()
    df2 = get_result()
    assert allclose(df1.to_numpy(), df2.to_numpy())


def test_property2(tmp_path):
    """
    Test elementary property 2 from L&C:
    Absent species. Diversity is unchanged by adding a new species of abundance 0.
    This test also tests passing a pandas dataframe or a path to a file for the similarity matrix.
    """
    labels_2b = (
        "ladybug",
        "bee",
        "butterfly",
        "lobster",
        "fish",
        "turtle",
        "parrot",
        "llama",
        "orangutan",
    )
    no_species_2b = len(labels_2b)
    S_2b = identity(n=no_species_2b)
    # fmt: off
    S_2b[0][1:9] = (0.60, 0.55, 0.45, 0.25, 0.22, 0.23, 0.18, 0.16)  # ladybug
    S_2b[1][2:9] = (      0.60, 0.48, 0.22, 0.23, 0.21, 0.16, 0.14)  # bee
    S_2b[2][3:9] = (            0.42, 0.27, 0.20, 0.22, 0.17, 0.15)  # bu’fly
    S_2b[3][4:9] = (                  0.28, 0.26, 0.26, 0.20, 0.18)  # lobster
    S_2b[4][5:9] = (                        0.75, 0.70, 0.66, 0.63)  # fish
    S_2b[5][6:9] = (                              0.85, 0.70, 0.70)  # turtle
    S_2b[6][7:9] = (                                    0.75, 0.72)  # parrot
    S_2b[7][8:9] = (                                          0.85)  # llama
    pass                                                             # orangutan
    # fmt: on

    S_2b = maximum(S_2b, S_2b.transpose())
    S_2b_df = DataFrame(
        {labels_2b[i]: S_2b[i] for i in range(no_species_2b)}, index=labels_2b
    )

    counts = DataFrame({"Community 2b": [1, 1, 1, 1, 1, 1, 1, 1, 0]}, index=labels_2b)
    viewpoints = [0, 1, 2, 3, 4, 5, np_inf]
    superset = Set(counts, similarity=S_2b_df)
    df1 = superset.to_dataframe(qs=viewpoints, ms=LCR).set_index(["level", "viewpoint"])
    counts = counts[counts["Community 2b"] > 0]
    S_2b = S_2b[:-1, :-1]
    S_2b_df = DataFrame(
        {labels_2b[i]: S_2b[i] for i in range(no_species_2b - 1)}, index=labels_2b[:-1]
    )
    csv_path = tmp_path / "S_2b_df_after_removing_zero_abundance_species.csv"
    S_2b_df.to_csv(csv_path, index=False)
    superset = Set(counts, similarity=str(csv_path))
    df2 = superset.to_dataframe(qs=viewpoints, ms=LCR).set_index(["level", "viewpoint"])
    assert allclose(df1.to_numpy(), df2.to_numpy())


def test_property3():
    """
    Test elementary property 3 from L&C:
    Identical species. If two species are identical, then merging them into one leaves the diversity unchanged.
    """
    labels = ["zucchini", "pumpkin", "eggplant", "aubergine"]
    no_species = len(labels)
    sim = identity(no_species)
    # fmt: off
    sim[0][1:4] = (0.5, 0.3, 0.3)
    sim[1][2:4] = (     0.3, 0.3)
    sim[2][3:4] = (          1.0)
    # fmt: on
    sim = maximum(sim, sim.T)
    counts = DataFrame(
        {"A": [3, 2, 4, 0], "B": [0, 4, 0, 5], "C": [1, 1, 1, 1]}, index=labels
    )
    viewpoints = [0, 1, 2, 3, 4, 5, 90, np_inf]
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
    superset = Set(counts, sim)
    df1 = superset.to_dataframe(qs=viewpoints, ms=measures).set_index(
        ["level", "viewpoint"]
    )
    labels = labels[:-1]
    sim = sim[:-1, :-1]
    counts = DataFrame({"A": [3, 2, 4], "B": [0, 4, 5], "C": [1, 1, 2]}, index=labels)
    superset = Set(counts, sim)
    df2 = superset.to_dataframe(qs=viewpoints, ms=measures).set_index(
        ["level", "viewpoint"]
    )
    assert allclose(df1.to_numpy(), df2.to_numpy(), equal_nan=True)


def test_figure_1():
    """
    Test that we get the results described in L&C pp. 482-483 (figure 1)
    """
    before_counts = array([[1], [3], [6]])
    before_sim = None
    naive_counts = array([[1], [3], [3], [3]])
    naive_sim = None
    nonnaive_counts = naive_counts
    nonnaive_sim = array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0.9], [0, 0, 0.9, 1]])
    before = Set(before_counts, before_sim)
    naive = Set(naive_counts, naive_sim)
    nonnaive = Set(nonnaive_counts, nonnaive_sim)
    for q in [0, 1, 2, 3, 4, 5, np_inf]:
        before_alpha = before.set_diversity(q=q, m="alpha")
        naive_alpha = naive.set_diversity(q=q, m="alpha")
        nonnaive_alpha = nonnaive.set_diversity(q=q, m="alpha")
        assert (naive_alpha - before_alpha) >= 1.0 - 1e-9
        assert (naive_alpha - nonnaive_alpha) > 0.9
        assert naive_alpha <= 4.0
        assert before_alpha <= 3.0 + 1e-9
        assert (nonnaive_alpha - before_alpha) < 0.2

def test_build_similarity_file_without_chunk_size():
    with raises(
        ValueError,
        match="chunk_size cannot be None"
    ):
        build_similarity(
            similarity="similarity.csv",
            chunk_size=None,
        )

def test_build_similarity_callable_without_X():
    with raises(
        ValueError,
        match="X cannot be None"
    ):
        build_similarity(
            similarity=lambda x,y: 1.0,
            X=None,
        )

def test_build_similarity_callable_without_chunk_size():
    X = array([[1., 0.], [0., 1.]])

    with raises(
        ValueError,
        match="chunk_size cannot be None"
    ):
        build_similarity(
            similarity=lambda x,y: 1.0,
            X=X,
            chunk_size=None,
        )

def test_subsets_to_dataframe_torch():
    counts = array([
        [10, 5],
        [5, 10],
    ])

    diversity_set = Set(
        counts=counts,
        backend="torch",
    )

    result = diversity_set.subsets_to_dataframe(
        q=1,
        ms=["alpha"],
    )

    assert result.shape[0] == 2
    assert "alpha" in result.columns

def test_single_output():
    P = array([0.7, 0.3])
    D1 = sentropy(P)
    assert allclose(D1, 1.84202)
    H1 = sentropy(P, eff_no=False)
    assert allclose(H1, np_log(D1))

def test_abundance_as_dict():
    # a dataset with two classes, "apples" and "oranges"
    C1 = array([5, 3, 0, 0])  # apples; e.g. 5 McIntosh and 3 gala
    C2 = array([0, 0, 6, 2])  # oranges; e.g. 6 navel and 2 cara cara
    P = {"apples": C1, "oranges": C2}  # package the classes as P
    S = array(
        [  # similarities of all elements, including between classes
            [
                1.0,
                0.8,
                0.2,
                0.1,
            ],  #    note here the non-zero similarity between apples and oranges
            [0.8, 1.0, 0.1, 0.3],
            [0.2, 0.1, 1.0, 0.9],
            [0.1, 0.3, 0.9, 1.0],
        ]
    )

    D1Z = sentropy(P, similarity=S, measure="normalized_rho", level="both")
    R1 = D1Z(which="apples")  # note, q=1. is the default
    R2 = D1Z(which="oranges")
    R3 = D1Z(which="overall")
    assert allclose(R1, 0.59125)
    assert allclose(R2, 0.58613)
    assert allclose(R3, 0.58868)
    D1Z = sentropy(
        P, similarity=S, level="overall", q=[0, 1, np_inf], measure="normalized_rho"
    )
    R4 = D1Z(q=1)
    assert allclose(R4, R3)
    D1Z = sentropy(
        P, similarity=S, level="subset", q=[0, 1, np_inf], measure="normalized_rho"
    )
    R5 = D1Z(q=1, which="oranges", measure="normalized_rho")
    assert allclose(R5, R2)

def test_inequalities():
    # Check most inequalities in Table S2.1 of Reeve's paper "how to partition diversity" https://arxiv.org/pdf/1404.6520.

    counts = array([[1, 0], [0, 1], [1, 1], [2, 3]])
    similarity = array(
        [[1, 0.5, 0, 0], [0.5, 1, 0, 0], [0, 0, 1, 0.1], [0, 0, 0.1, 1]]
    )
    N, S = counts.shape[1], counts.shape[0]
    weights = np_sum(counts, axis=0).astype(float)
    weights /= np_sum(weights)
    diversity_indices = sentropy(
        counts, q=[1], measure=LCR, similarity=similarity, level="both"
    ).raw_dict

    assert 1 <= diversity_indices["overall_alpha_q=1"] <= N * S
    assert (1 / weights <= diversity_indices["subset_alpha_q=1"]).all() & (
        diversity_indices["subset_alpha_q=1"] <= S / weights
    ).all()
    assert (1 <= diversity_indices["subset_normalized_alpha_q=1"]).all() & (
        diversity_indices["subset_normalized_alpha_q=1"] < S
    ).all()
    assert (1 <= diversity_indices["overall_normalized_alpha_q=1"]) & (
        diversity_indices["overall_normalized_alpha_q=1"] < S
    )
    assert (1 <= diversity_indices["subset_rho_q=1"]).all()
    assert 1 <= diversity_indices["overall_rho_q=1"]
    assert (diversity_indices["subset_beta_q=1"] <= 1).all()
    assert 0 < diversity_indices["overall_beta_q=1"] <= 1
    assert (weights <= diversity_indices["subset_normalized_rho_q=1"]).all()
    assert 0 <= diversity_indices["overall_normalized_rho_q=1"]
    assert (diversity_indices["subset_normalized_beta_q=1"] <= 1 / weights).all()
    assert diversity_indices["overall_normalized_beta_q=1"] <= N
    assert (1 <= diversity_indices["subset_gamma_q=1"]).all() & (
        diversity_indices["subset_gamma_q=1"] <= S / weights
    ).all()
    assert 1 <= diversity_indices["overall_gamma_q=1"] <= S
    assert (
        diversity_indices["subset_gamma_q=1"] <= diversity_indices["subset_alpha_q=1"]
    ).all()
    assert (
        diversity_indices["overall_gamma_q=1"] <= diversity_indices["overall_alpha_q=1"]
    )

def test_return_dataframe():
    # Check the inequalities in Table S2.1 of Reeve's paper that hold in the naive type model (the ones marked with asterisks)
    counts = array([[1, 3], [3, 1], [1, 1], [2, 3]])
    N, S = counts.shape[1], counts.shape[0]
    weights = np_sum(counts, axis=0).astype(float)
    weights /= np_sum(weights)
    df = sentropy(counts, q=[1], measure=LCR, return_dataframe=True, level="both")

    assert (df["rho"][1:].to_numpy() <= 1 / weights).all()
    assert df["rho"][0] <= N
    assert (weights <= df["beta"][1:].to_numpy()).all()
    assert (df["normalized_rho"][1:] <= 1).all()
    assert df["normalized_rho"][0] <= 1
    assert (1 <= df["normalized_beta"][1:]).all()
    assert 1 <= df["normalized_beta"][0]
    assert df["alpha"][0] <= N * df["gamma"][0]
    assert df["normalized_alpha"][0] <= df["gamma"][0]

def test_torch_backend():
    # a dataset with two classes, "apples" and "oranges"
    P1 = array([12, 3, 0, 0])                  # apples; e.g. 12 Granny Smith and 3 McIntosh (but no oranges)
    P2 = array([0,  0, 4, 4])                  # oranges; e.g. 4 navel and 4 cara cara (but no apples) 
    P  = {"apples": P1, "oranges": P2}            # package the classes as P
    S = array([                                # similarities of all elements, regardless of class
      [1.,  0.7, 0.0, 0.0],                       #    note here the non-zero similarity between apples and oranges
      [0.7, 1.,  0.1, 0.3],
      [0.0, 0.1, 1.,  0.9],
      [0.0, 0.3, 0.9, 1. ],
      ])
    D1Z = sentropy(P, similarity=S,
                   level="subset",                # level="class" is identical; an alias/synonym
                   measure="normalized_rho", backend="torch")
    R1 = D1Z(which="apples")                      # note, no need to pass a measure or a viewpoint
    R2 = D1Z(which="oranges")                     # because D1Z only computed 1 measure and 1 viewpoint anyway

    assert torch.allclose(R1, torch.tensor([0.6695], dtype=R1.dtype), rtol=1e-3, atol=1e-4)
    assert torch.allclose(R2, torch.tensor([0.3750], dtype=R2.dtype), rtol=1e-3, atol=1e-4)

def test_sparse_similarity():
    P = array([12, 3, 1, 1])
    S = array([[1,0.7,0,0],[0.7,1,0,0],[0,0,1,0.9],[0,0,0.9,1]])
    # Three arrays for COO format
    row_idx = [0, 0, 1, 1, 2, 2, 3, 3]      # row positions
    col_idx = [0, 1, 0, 1, 2, 3, 2, 3]      # column positions  
    data    = [1.0, 0.7, 0.7, 1.0, 1.0, 0.9, 0.9, 1.0]  # the actual values

    # Build COO matrix, then convert to CSR
    S_coo = coo_matrix((data, (row_idx, col_idx)), shape=(4, 4))
    S_csr = S_coo.tocsr()  # Convert to CSR for efficient row slicing/multiplication

    answer1 = sentropy(P, similarity=S)
    answer2 = sentropy(P, similarity=S_coo)
    answer3 = sentropy(P, similarity=S_csr)

    assert allclose(answer1, answer2)
    assert allclose(answer2, answer3)

def test_batch_cosine_similarity_agrees_with_scalar_cosine_similarity():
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
        sfargs=X, measure="alpha", q=1, parallelize=False)
    val_batch = sentropy(counts, similarity=cos_batch, symmetric=True, 
        sfargs=X, measure="alpha", q=1, parallelize=False)
    assert allclose(val_scalar, val_batch)

    val_scalar_2 = sentropy(counts, similarity=cos_scalar, symmetric=False, 
        sfargs=X, measure="alpha", q=1, parallelize=False)
    val_batch_2 = sentropy(counts, similarity=cos_batch, symmetric=False, 
        sfargs=X, measure="alpha", q=1, parallelize=False)
    assert allclose(val_scalar_2, val_batch_2)


def test_nearly_empty_subset():
    counts = array([[0,3e10],[0,3e10],[1,0],[1,0],[1,0]])
    result = sentropy(counts, measure='gamma', return_dataframe=True,q=0)
    assert allclose(result['gamma'].to_numpy(), 5)

def test_including_of_empty_subset_compatible_with_excluding():
    P_w_empty_subset = array([[5, 0, 2, 2, 0], [3, 0, 0, 5, 0], [1, 1, 4, 10, 0]])
    P_wout_empty_subset = array([[5, 0, 2, 2], [3, 0, 0, 5], [1, 1, 4, 10]])
    MEASURES = ["alpha", "rho", "beta", "gamma", "normalized_alpha", "normalized_rho", "normalized_beta"]
    result_w_empty_subset = sentropy(P_w_empty_subset, measure=MEASURES, return_dataframe=True, level='both')
    result_wout_empty_subset = sentropy(P_wout_empty_subset, measure=MEASURES, return_dataframe=True, level='both')
    assert_frame_equal(result_w_empty_subset.dropna().reset_index(drop=True), \
        result_wout_empty_subset.reset_index(drop=True))

def test_empty_subset_not_counted_in_hat_measures():
    counts = {"a": array([1, 2, 0]), "b": array([0, 1, 3])}
    padded = {**counts, "empty": array([0, 0, 0])}
    for measure in ["rho_hat", "beta_hat"]:
        expected = sentropy(counts, measure=measure, return_dataframe=True)
        result = sentropy(padded, measure=measure, return_dataframe=True)
        assert allclose(result[measure][0], expected[measure][0])

@mark.parametrize(
    "index, columns",
    [
        (['cat', 'dog', 'fish'], ['cat', 'dog', 'fish']),
        (None, ['cat', 'dog', 'fish']),
        (['dog', 'cat', 'bird'], ['dog', 'cat', 'bird']),
        (['cat', 'dog', 'bird'], ['cat', 'fish', 'bird'])
    ]
)
def test_raises_when_species_labels_disagree(index, columns):
    counts = DataFrame(
        {'subset1': [1, 2, 3], 'subset2': [4, 5, 6]},
        index=['cat', 'dog', 'bird'],
    )
    sim_matrix = DataFrame(
        [[1, 0.1, 0.1], [0.1, 1, 0.1], [0.1, 0.1, 1]],
        index=index,
        columns=columns,
    )
    with raises(InvalidArgumentError):
        sentropy(counts, similarity=sim_matrix)

def test_similarity_rom_file_with_index_column_gives_correct_result(tmp_path):
    counts = DataFrame({'community': [1, 15, 20]}, index=['cat', 'dog', 'bird'])
    labeled_Z = DataFrame([[1, 0.1, 0.1],[0.1, 1, 0.1],[0.1, 0.1, 1]], columns=['cat', 'dog', 'bird'], index=['cat', 'dog', 'bird'])
    labeled_Z.to_csv(tmp_path / 'labeled_Z.csv')
    result1 = sentropy(counts, similarity=labeled_Z, return_dataframe=True)
    result2 = sentropy(counts, similarity=str(tmp_path / "labeled_Z.csv"), return_dataframe=True)
    assert_frame_equal (result1, result2)

def test_raises_with_typo_in_level():
    P = array([[1,2,3],[4,5,6],[7,8,9]])
    with raises(InvalidArgumentError):
        sentropy(P, level='overal') #typo, instead of 'overall'
