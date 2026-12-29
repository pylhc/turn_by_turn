from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from turn_by_turn.constants import PRINT_PRECISION
from turn_by_turn.errors import DataTypeError
from turn_by_turn.io import read_tbt, write_lhc_ascii, write_tbt
from turn_by_turn.structures import TbtData, TransverseData

INPUTS_DIR = Path(__file__).parent / "inputs"
ASCII_PRECISION = 0.6 / np.power(10, PRINT_PRECISION)  # not 0.5 due to rounding issues


@pytest.mark.parametrize("datatype", ["invalid", "not_supported"])
def test_tbt_read_raises_on_invalid_datatype(_sdds_file, caplog, datatype):
    with pytest.raises(DataTypeError):
        _ = read_tbt(_sdds_file, datatype=datatype)

    for record in caplog.records:
        assert record.levelname == "ERROR"


@pytest.mark.parametrize("datatype", ["invalid", "not_supported"])
def test_tbt_write_raises_on_invalid_datatype(_sdds_file, caplog, datatype):
    with pytest.raises(DataTypeError):
        write_tbt(_sdds_file, tbt_data=None, datatype=datatype)

    for record in caplog.records:
        assert record.levelname == "ERROR"


def test_tbt_write_read_sdds_binary(_sdds_file, _test_file):
    origin = read_tbt(_sdds_file)
    write_tbt(_test_file, origin)
    new = read_tbt(f"{_test_file}.sdds")
    compare_tbt(origin, new, no_binary=False)


@pytest.mark.parametrize("bunch, plane", [(0, "Y"), (1, "X"), (1, "Y")])
def test_sdds_preserves_bpm_traces(tmp_path, bunch, plane):
    x = pd.DataFrame([[20.0, 21.0], [10.0, 11.0]], index=["BPM2", "BPM1"])
    matrices = [TransverseData(x, -x), TransverseData(x + 100, -x - 100)]
    reversed_rows = matrices[bunch][plane].iloc[::-1]
    setattr(matrices[bunch], plane, reversed_rows)
    data = TbtData(matrices, nturns=2, bunch_ids=[7, 3])
    path = tmp_path / "reordered.sdds"

    write_tbt(path, data)
    loaded = read_tbt(path)

    np.testing.assert_array_equal(loaded.bunch_ids, [7, 3])
    for i, matrix in enumerate(loaded.matrices):
        pd.testing.assert_frame_equal(matrix.X, x + 100 * i)
        pd.testing.assert_frame_equal(matrix.Y, -x - 100 * i)
    assert matrices[bunch][plane].index.tolist() == ["BPM1", "BPM2"]


def test_sdds_preserves_aligned_repeated_bpms(tmp_path):
    x = pd.DataFrame([[1.0, 2.0], [3.0, 4.0]], index=["BPM", "BPM"])
    data = TbtData([TransverseData(x, -x)], nturns=2)
    path = tmp_path / "repeated.sdds"
    write_tbt(path, data)
    compare_tbt(data, read_tbt(path), no_binary=False)


@pytest.mark.parametrize(
    "names, turns",
    [(["A", "C"], 2), (["A", "A"], 2), (["A"], 2), (["A", "B"], 1)],
)
def test_sdds_rejects_incompatible_plane(tmp_path, names, turns):
    x = pd.DataFrame([[1.0, 2.0], [3.0, 4.0]], index=["A", "B"])
    y = pd.DataFrame(-1.0, index=names, columns=range(turns))
    path = tmp_path / "incompatible.sdds"
    with pytest.raises(ValueError, match="Y"):
        write_tbt(path, TbtData([TransverseData(x, y)], nturns=2))
    assert not path.exists()


def test_tbt_write_read_sdds_binary_with_noise(_sdds_file, _test_file):
    origin = read_tbt(_sdds_file)
    write_tbt(_test_file, origin, noise=2)
    new = read_tbt(f"{_test_file}.sdds")

    with pytest.raises(AssertionError):  # should be different
        compare_tbt(origin, new, no_binary=False)


def test_tbt_write_read_ascii(_sdds_file, _test_file):
    origin = read_tbt(_sdds_file)
    write_lhc_ascii(_test_file, origin)
    new = read_tbt(_test_file)
    compare_tbt(origin, new, no_binary=True)


# ----- Helpers ----- #


def compare_tbt(
    origin: TbtData,
    new: TbtData,
    no_binary: bool,
    max_deviation=ASCII_PRECISION,
    is_tracking_data: bool = False,
) -> None:
    assert new.nturns == origin.nturns
    assert new.nbunches == origin.nbunches
    assert new.bunch_ids == origin.bunch_ids
    for index in range(origin.nbunches):
        # In matrices are either TransverseData or TrackingData and we can get all the fields from the `fieldnames` classmethod
        for field in origin.matrices[0].fieldnames():
            assert np.all(new.matrices[index][field].index == origin.matrices[index][field].index)
            origin_mat = origin.matrices[index][field].to_numpy()
            new_mat = new.matrices[index][field].to_numpy()
            if no_binary:
                assert np.nanmax(np.abs(origin_mat - new_mat)) < max_deviation
            else:
                assert np.all(origin_mat == new_mat)


def create_data(phases, nbpm, function, noise: float = 0, seed: int = None) -> np.ndarray:
    rng = np.random.default_rng(seed=seed)
    return np.ones((nbpm, len(phases))) * function(phases) + noise * rng.standard_normal(
        size=(nbpm, len(phases))
    )


@pytest.fixture()
def _test_file(tmp_path) -> Path:
    return tmp_path / "test_file"


@pytest.fixture()
def _sdds_file() -> Path:
    return INPUTS_DIR / "test_file.sdds"


def test_sdds_turn_alignment(tmp_path):
    x = pd.DataFrame([[10.0, 11.0]], index=["BPM"])
    data = TbtData([TransverseData(x, -x.iloc[:, ::-1])], nturns=2)
    path = tmp_path / "turns.sdds"
    write_tbt(path, data)
    np.testing.assert_array_equal(read_tbt(path).matrices[0].Y.to_numpy(), -x.to_numpy())
