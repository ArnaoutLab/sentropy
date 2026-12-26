"""Tests for diversity.__main__."""

from argparse import Namespace

from numpy import inf, allclose, array
from pandas import DataFrame, read_csv
from pytest import fixture, mark, raises
from pathlib import Path

from sentropy.__main__ import main
from sentropy.exceptions import InvalidArgumentError
from sentropy.parameters import configure_arguments
import pickle

LCR_MEASURES = (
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

MAIN_TEST_CASES = [
    {
        "description": "disjoint communities; uniform counts; uniform inter-community similarities; viewpoint 0.",
        "args": Namespace(
            input_filepath=["counts.tsv"],
            output_filepath="diversities.tsv",
            similarity="similarities.tsv",
            q=[0],
            log_level="WARNING",
            chunk_size=1,
            measure=None,
            level="both",
            eff_no=1,
            backend="numpy",
            device="cpu",
        ),
        "input_filecontents": (
            "subset_1\tsubset_2\n" "1\t0\n" "1\t0\n" "1\t0\n" "0\t1\n" "0\t1\n" "0\t1\n"
        ),
        "similarities_filecontents": (
            "species_1\tspecies_2\tspecies_3\tspecies_4\tspecies_5\tspecies_6\n"
            "1.0\t0.5\t0.5\t0.7\t0.7\t0.7\n"
            "0.5\t1.0\t0.5\t0.7\t0.7\t0.7\n"
            "0.5\t0.5\t1.0\t0.7\t0.7\t0.7\n"
            "0.7\t0.7\t0.7\t1.0\t0.5\t0.5\n"
            "0.7\t0.7\t0.7\t0.5\t1.0\t0.5\n"
            "0.7\t0.7\t0.7\t0.5\t0.5\t1.0\n"
        ),
        "output_filecontents": (
            "level\tviewpoint\talpha\n"
            "overall\t0\t3.0000\n"
            "subset_1\t0\t3.0000\n"
            "subset_2\t0\t3.0000\n"
        ),
    },
    {
        "description": "overlapping communities; non-uniform counts; non-uniform inter-community similarities; viewpoint 2.",
        "args": Namespace(
            input_filepath=["foo_counts.tsv"],
            output_filepath="bar_counts.tsv",
            similarity="baz_similarities.tsv",
            q=[2, 101, 102, inf],
            log_level="WARNING",
            chunk_size=1,
            measure=LCR_MEASURES,
            level="both",
            eff_no=1,
            backend="numpy",
            device="cpu",
        ),
        "input_filecontents": ("subset_1\tsubset_2\n" "2\t5\n" "3\t0\n" "0\t1\n"),
        "similarities_filecontents": (
            "species_1\tspecies_2\tspecies_3\n"
            "1.0\t0.5\t0.1\n"
            "0.5\t1.0\t0.2\n"
            "0.1\t0.2\t1.0\n"
        ),
        "output_filecontents": (
            "level\tviewpoint\talpha\trho\tbeta\tgamma\tnormalized_alpha\tnormalized_rho\tnormalized_beta\trho_hat\tbeta_hat\n"
            "overall\t2.0000\t2.6304\t1.7678\t0.5627\t1.4649\t1.3253\t0.8898\t1.1235\t0.7562\t0.0742\n"
            "subset_1\t2.0000\t2.8947\t1.9194\t0.5210\t1.4745\t1.3158\t0.8724\t1.1462\t0.9194\t0.0420\n"
            "subset_2\t2.0000\t2.4444\t1.6587\t0.6029\t1.4570\t1.3333\t0.9047\t1.1053\t0.6587\t0.2058\n"
            "overall\t101.0000\t2.1739\t1.5705\t0.5987\t1.2849\t1.1858\t0.7713\t1.1816\t0.5645\t0.1894\n"
            "subset_1\t101.0000\t2.7641\t1.6836\t0.5940\t1.2908\t1.2564\t0.7653\t1.3067\t0.6836\t0.1879\n"
            "subset_2\t101.0000\t2.1608\t1.5610\t0.6406\t1.2814\t1.1786\t0.8515\t1.1744\t0.5610\t0.2812\n"
            "overall\t102.0000\t2.1569\t1.5333\t0.5970\t1.2791\t1.1765\t0.7614\t1.1957\t0.5333\t0.1940\n"
            "subset_1\t102.0000\t2.7500\t1.6750\t0.5970\t1.2791\t1.2500\t0.7614\t1.3134\t0.6750\t0.1940\n"
            "subset_2\t102.0000\t2.1569\t1.5333\t0.6522\t1.2791\t1.1765\t0.8364\t1.1957\t0.5333\t0.3043\n"
            "overall\tinf\t2.1569\t1.5333\t0.5970\t1.2791\t1.1765\t0.7614\t1.1957\t0.5333\t0.1940\n"
            "subset_1\tinf\t2.7500\t1.6750\t0.5970\t1.2791\t1.2500\t0.7614\t1.3134\t0.6750\t0.1940\n"
            "subset_2\tinf\t2.1569\t1.5333\t0.6522\t1.2791\t1.1765\t0.8364\t1.1957\t0.5333\t0.3043\n"
        ),
    },
    {
        "description": "Test chunk_size.",
        "args": Namespace(
            input_filepath=["foo_counts.tsv"],
            output_filepath="bar_counts.tsv",
            similarity="baz_similarities.tsv",
            q=[2, 101, 102, inf],
            log_level="WARNING",
            chunk_size=2,
            measure=LCR_MEASURES,
            level="both",
            eff_no=1,
            backend="numpy",
            device="cpu",
        ),
        "input_filecontents": ("subset_1\tsubset_2\n" "2\t5\n" "3\t0\n" "0\t1\n"),
        "similarities_filecontents": (
            "species_1\tspecies_2\tspecies_3\n"
            "1.0\t0.5\t0.1\n"
            "0.5\t1.0\t0.2\n"
            "0.1\t0.2\t1.0\n"
        ),
        "output_filecontents": (
            "level\tviewpoint\talpha\trho\tbeta\tgamma\tnormalized_alpha\tnormalized_rho\tnormalized_beta\trho_hat\tbeta_hat\n"
            "overall\t2.0000\t2.6304\t1.7678\t0.5627\t1.4649\t1.3253\t0.8898\t1.1235\t0.7562\t0.0742\n"
            "subset_1\t2.0000\t2.8947\t1.9194\t0.5210\t1.4745\t1.3158\t0.8724\t1.1462\t0.9194\t0.0420\n"
            "subset_2\t2.0000\t2.4444\t1.6587\t0.6029\t1.4570\t1.3333\t0.9047\t1.1053\t0.6587\t0.2058\n"
            "overall\t101.0000\t2.1739\t1.5705\t0.5987\t1.2849\t1.1858\t0.7713\t1.1816\t0.5645\t0.1894\n"
            "subset_1\t101.0000\t2.7641\t1.6836\t0.5940\t1.2908\t1.2564\t0.7653\t1.3067\t0.6836\t0.1879\n"
            "subset_2\t101.0000\t2.1608\t1.5610\t0.6406\t1.2814\t1.1786\t0.8515\t1.1744\t0.5610\t0.2812\n"
            "overall\t102.0000\t2.1569\t1.5333\t0.5970\t1.2791\t1.1765\t0.7614\t1.1957\t0.5333\t0.1940\n"
            "subset_1\t102.0000\t2.7500\t1.6750\t0.5970\t1.2791\t1.2500\t0.7614\t1.3134\t0.6750\t0.1940\n"
            "subset_2\t102.0000\t2.1569\t1.5333\t0.6522\t1.2791\t1.1765\t0.8364\t1.1957\t0.5333\t0.3043\n"
            "overall\tinf\t2.1569\t1.5333\t0.5970\t1.2791\t1.1765\t0.7614\t1.1957\t0.5333\t0.1940\n"
            "subset_1\tinf\t2.7500\t1.6750\t0.5970\t1.2791\t1.2500\t0.7614\t1.3134\t0.6750\t0.1940\n"
            "subset_2\tinf\t2.1569\t1.5333\t0.6522\t1.2791\t1.1765\t0.8364\t1.1957\t0.5333\t0.3043\n"
        ),
    },
]


class TestMain:
    """Tests __main__.main."""

    def write_file(self, path, contents):
        """Writes contents into file at path."""
        with open(path, "w") as file:
            file.write(contents)

    @mark.parametrize("test_case", MAIN_TEST_CASES)
    def test_main(self, test_case, tmp_path):
        """Tests __main__.main."""
        test_case["args"].input_filepath[
            0
        ] = f"{tmp_path}/{test_case['args'].input_filepath[0]}"
        test_case["args"].similarity = f"{tmp_path}/{test_case['args'].similarity}"
        test_case["args"].output_filepath = (
            f"{tmp_path}/{test_case['args'].output_filepath}"
        )

        self.write_file(
            test_case["args"].input_filepath[0],
            test_case["input_filecontents"],
        )
        self.write_file(
            test_case["args"].similarity,
            test_case["similarities_filecontents"],
        )
        main(test_case["args"])
        with open(test_case["args"].output_filepath, "r") as file:
            output_filecontents = file.read()
        print(output_filecontents)
        print(test_case["output_filecontents"])
        assert output_filecontents == test_case["output_filecontents"]


def test_main_with_2_counts(tmp_path):
    args = Namespace(
        input_filepath=[
            Path(__file__).parent / "test_material/counts_2b_1.csv",
            Path(__file__).parent / "test_material/counts_2b_2.csv",
        ],
        similarity=read_csv(Path(__file__).parent / "test_material/S_2b.csv"),
        q=[1],
        measure=None,
        chunk_size=1,
        level="both",
        eff_no=True,
        backend="numpy",
        device="cpu",
        output_filepath=tmp_path / "output.pkl",
        log_level="WARNING",
    )

    main(args)

    with open(tmp_path / "output.pkl", "rb") as file:
        result = pickle.load(file)

    assert result[0] == 1
    assert allclose(result[1], [[1.661012, 1.548891], [1.431594, 1.556117]])

def make_args(argv): # pragma: no cover
    """Parse a command-line-style argument list the same way __main__ does."""
    return configure_arguments().parse_args(argv)


@fixture
def counts_file(tmp_path):
    """Two-subset counts CSV: 3 species x 2 subsets, comma-delimited."""
    path = tmp_path / "counts.csv"
    path.write_text("A,B\n10,5\n5,2\n2,1\n")
    return path

def test_main_vendi(tmp_path):
    counts_file = tmp_path / "counts.csv"
    similarity_file = tmp_path / "similarity.csv"
    counts_file.write_text("A,B\n2,4\n4,0\n0,6\n")
    similarity_file.write_text("ladybug,bee,fish\n1,0.6,0.22\n0.6,1,0.27\n0.22,0.27,1\n")
    results_file = tmp_path / "results.tsv"
    argv = ["-i", str(counts_file), "-similarity", str(similarity_file), "-measure", "vendi", "-o", str(results_file)]
    args = configure_arguments().parse_args(argv)
    main(args)
    with open(results_file, "r") as file:
        results = file.read()
    expected = ("level\tviewpoint\tvendi\n"
                "overall\t1\t2.5411\n"
                "A\t1\t1.5818\n"
                "B\t1\t1.9141\n")
    assert results==expected

def test_main_vendi_cannot_be_combined(counts_file):
    argv = ["-i", str(counts_file), "-measure", "vendi", "alpha"]
    args = configure_arguments().parse_args(argv)
    with raises(SystemExit, match="cannot be combined"):
        main(args)

def test_main_vendi_nonsquare_similarity_matrix(tmp_path):
    counts_file = tmp_path / "counts.csv"
    similarity_file = tmp_path / "similarity.csv"
    counts_file.write_text("A,B\n2,4\n4,0\n0,6\n")
    similarity_file.write_text("ladybug,bee,fish\n1,0.6,0.22\n0.6,1,0.27\n0.22,0.27,1\n0.15,0.1,0.2\n")
    argv = ["-i", str(counts_file), "-similarity", str(similarity_file), "-measure", "vendi"]
    args = configure_arguments().parse_args(argv)
    with raises(SystemExit, match="does not contain a square matrix"):
        main(args)

def test_main_one_file_rejects_invalid_measure(tmp_path):
    fa = tmp_path / "counts_a.csv"
    fa.write_text("A,B\n10,5\n5,2\n")

    argv = ["-i", str(fa), "-measure", "sce"]
    args = configure_arguments().parse_args(argv)
    with raises(SystemExit, match="must be one or more of"):
        main(args)

def test_main_two_files_rejects_non_sre_sce(tmp_path):
    fa = tmp_path / "counts_a.csv"
    fb = tmp_path / "counts_b.csv"
    fa.write_text("A,B\n10,5\n5,2\n")
    fb.write_text("A,B\n7,3\n2,4\n")

    argv = ["-i", str(fa), str(fb), "-measure", "alpha"]
    args = configure_arguments().parse_args(argv)
    with raises(SystemExit, match="exactly one of"):
        main(args)

def test_main_two_files_rejects_both_sre_sce(tmp_path):
    fa = tmp_path / "counts_a.csv"
    fb = tmp_path / "counts_b.csv"
    fa.write_text("A,B\n10,5\n5,2\n")
    fb.write_text("A,B\n7,3\n2,4\n")

    argv = ["-i", str(fa), str(fb), "-measure", "sre", "sce"]
    args = configure_arguments().parse_args(argv)
    with raises(SystemExit, match="With two input files, -measure accepts exactly one"):
        main(args)

def test_main_sre(tmp_path):
    counts_file = tmp_path / "counts.csv"
    counts_file.write_text("A,B\n2,4\n4,0\n0,6\n")
    results_file = tmp_path / "results.pkl"
    argv = ["-i", str(counts_file), str(counts_file), "-o", str(results_file), "-measure", "sre", "-level", "subset"]
    args = configure_arguments().parse_args(argv)
    main(args)
    with open(results_file, 'rb') as file:
        results = pickle.load(file)
    expected = array([[1, inf],[inf, 1]])
    assert allclose(results.to_numpy(), expected)

def test_main_rejects_no_counts():
    argv = ["-i", "a.csv", "b.csv", "c.csv"]
    args = configure_arguments().parse_args(argv)
    with raises(SystemExit, match="Expected exactly one or two input files"):
        main(args)

def test_main_validates_species_names(tmp_path):
    Z = DataFrame([[1, 0.1, 0.1],[0.1, 1, 0.1],[0.1, 0.1, 1]], columns = ['cat', 'dog', 'bird'], index=['cat', 'bird', 'dog'])
    counts = DataFrame({'community': [1,15,20]}, index=['cat', 'dog', 'bird'])
    Z.to_csv(tmp_path / "similarity.csv")
    counts.to_csv(tmp_path / "counts.csv")
    with raises(InvalidArgumentError):
        argv = ["-i", str(tmp_path/"counts.csv"), "-similarity", str(tmp_path/"similarity.csv")]
        args = configure_arguments().parse_args(argv)
        main(args)

def test_main_with_single_column_count_file(tmp_path):
    counts_file = tmp_path / "counts.csv"
    counts_file.write_text("count\n5\n3\n2\n")
    results_file = tmp_path / "result.csv"
    argv = ["-i", str(counts_file), "-o", str(results_file)]
    args = configure_arguments().parse_args(argv)
    main(args)
    with open(results_file, 'r') as file:
        results = file.read()
    expected = ("level\tviewpoint\talpha\n"
                "overall\t1\t2.8001\n"
                "count\t1\t2.8001\n"
                )
    assert results==expected