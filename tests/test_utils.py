from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tests.test_lhc_and_general import INPUTS_DIR, compare_tbt, create_data
from turn_by_turn import read_tbt, write_tbt
from turn_by_turn.constants import PLANES
from turn_by_turn.errors import ExclusiveArgumentsError
from turn_by_turn.structures import TbtData, TransverseData
from turn_by_turn.utils import add_noise, add_noise_to_tbt, generate_average_tbtdata


def test_noise_addition():
    array = create_data(np.linspace(-np.pi, np.pi, 2000, endpoint=False), 1, np.sin).flatten()
    noised = add_noise(array, noise=0)
    np.testing.assert_array_equal(array, noised)

    noised = add_noise(array, sigma=0)
    np.testing.assert_array_equal(array, noised)

    noised = add_noise(array, noise=5)
    assert np.std(array) != np.std(noised)
    with pytest.raises(AssertionError):
        np.testing.assert_array_equal(array, noised)

    noised = add_noise(array, sigma=1)
    assert np.std(array) != np.std(noised)
    with pytest.raises(AssertionError):
        np.testing.assert_array_equal(array, noised)


def test_noise_addition_to_tbt():
    nturns = 1000
    nbpms = 500
    nbunches = 10

    original = TbtData(
        nturns=nturns,
        matrices=[
            TransverseData(
                X=pd.DataFrame(
                    index=[f"BPM{i}" for i in range(nbpms)],
                    data=create_data(
                        np.linspace(-np.pi, np.pi, nturns, endpoint=False), nbpms, np.sin
                    ),
                ),
                Y=pd.DataFrame(
                    index=[f"BPM{i}" for i in range(nbpms)],
                    data=create_data(
                        np.linspace(-np.pi, np.pi, nturns, endpoint=False), nbpms, np.cos
                    ),
                ),
            )
            for _ in range(nbunches)
        ],
    )

    noised = add_noise_to_tbt(original, noise=0)
    compare_tbt(original, noised, no_binary=False)

    noise = 5
    noised = add_noise_to_tbt(original, noise=noise, seed=14783)
    for m_original, m_noised in zip(original.matrices, noised.matrices):
        for df_original, df_noised in ((m_original.X, m_noised.X), (m_original.Y, m_noised.Y)):
            with pytest.raises(AssertionError):
                np.testing.assert_array_equal(df_original.to_numpy(), df_noised.to_numpy())
            df_noise = df_original - df_noised
            av_deviation_std = (df_noise.std() - noise).mean()
            av_mean = df_noise.mean().mean()
            assert np.abs(av_deviation_std) < 0.02
            assert np.abs(av_mean) < 0.02
            # debugging:
            # print(av_deviation_std)
            # print(av_mean)


@pytest.mark.parametrize("seed", [1236, 6749, 23495564])
def test_noise_addition_with_seed(seed):
    array = create_data(np.linspace(-np.pi, np.pi, 2000, endpoint=False), 1, np.sin).flatten()

    noised_1 = add_noise(array, sigma=5, seed=seed)
    noised_2 = add_noise(array, sigma=5, seed=seed)
    np.testing.assert_array_equal(noised_1, noised_2)  # should be equal with same noise seed

    noised_3 = add_noise(array, noise=5, seed=seed * 5)
    with pytest.raises(AssertionError):  # Should be different with different seeds
        np.testing.assert_array_equal(noised_1, noised_3)


def test_add_noise_raises_on_both_arguments():
    array = create_data(np.linspace(-np.pi, np.pi, 2000, endpoint=False), 1, np.sin).flatten()
    with pytest.raises(ExclusiveArgumentsError):
        _ = add_noise(array, noise=5, sigma=1)


def test_average_tbtdata_with_single_plane_bpms():
    data = TbtData(
        matrices=[
            TransverseData(
                X=pd.DataFrame([[1, 2]], index=["BPH"]),
                Y=pd.DataFrame([[3, 4], [5, 6]], index=["BPV1", "BPV2"]),
            ),
            TransverseData(
                X=pd.DataFrame([[3, 4]], index=["BPH"]),
                Y=pd.DataFrame([[11, 12], [9, 10]], index=["BPV2", "BPV1"]),
            ),
        ],
        nturns=2,
    )

    averaged = generate_average_tbtdata(data).matrices[0]

    pd.testing.assert_frame_equal(averaged.X, pd.DataFrame([[2.0, 3.0]], index=["BPH"]))
    pd.testing.assert_frame_equal(
        averaged.Y, pd.DataFrame([[6.0, 7.0], [8.0, 9.0]], index=["BPV1", "BPV2"])
    )


def test_average_preserves_shared_bpm_order_on_disk(tmp_path: Path) -> None:
    data = read_tbt(INPUTS_DIR / "test_file.sdds")
    original_y = data.matrices[0].Y
    data.matrices[0].Y = original_y.iloc[::-1]

    averaged = generate_average_tbtdata(data)
    path = tmp_path / "average.sdds"
    write_tbt(path, averaged)

    pd.testing.assert_frame_equal(read_tbt(path).matrices[0].Y, original_y, check_exact=True)


def test_average_keeps_partially_shared_bpms() -> None:
    x = pd.DataFrame([[1.0], [2.0]], index=["BPH", "BPM"])
    y = pd.DataFrame([[3.0], [4.0]], index=["BPM", "BPV"])
    data = TbtData(matrices=[TransverseData(X=x, Y=y)], nturns=1)

    averaged = generate_average_tbtdata(data).matrices[0]

    pd.testing.assert_frame_equal(averaged.X, x)
    pd.testing.assert_frame_equal(averaged.Y, y)


def test_average_includes_bpms_missing_from_some_bunches() -> None:
    x = pd.DataFrame([[1.0, 2.0]], index=["A"])
    y1 = pd.DataFrame([[3.0, 4.0], [5.0, np.nan]], index=["C", "A"])
    y2 = pd.DataFrame([[7.0, 8.0], [9.0, 10.0]], index=["A", "B"])
    data = TbtData([TransverseData(x, y1), TransverseData(x, y2)], nturns=2)

    averaged = generate_average_tbtdata(data).matrices[0]

    expected = pd.DataFrame([[3.0, 4.0], [6.0, 8.0], [9.0, 10.0]], index=["C", "A", "B"])
    pd.testing.assert_frame_equal(averaged.Y, expected)


@pytest.mark.parametrize("datatype", ["lhc", "madng"])
def test_shared_bpm_writer_aligns_y(tmp_path: Path, caplog, datatype: str) -> None:
    x = pd.DataFrame([[1.0, 2.0], [3.0, 4.0]], index=["A", "B"])
    y = pd.DataFrame([[5.0, 6.0], [7.0, 8.0], [9.0, 10.0]], index=["C", "B", "A"])
    data = TbtData([TransverseData(x, y), TransverseData(x * 2, y.iloc[::-1] * 2)], nturns=2)
    path = tmp_path / "shared.sdds"

    write_tbt(path, data, datatype=datatype)
    loaded = read_tbt(path, datatype=datatype)

    assert "Omitting Y-only BPMs: ['C']" in caplog.text
    for before, after in zip(data.matrices, loaded.matrices, strict=True):
        pd.testing.assert_frame_equal(after.X, before.X)
        pd.testing.assert_frame_equal(after.Y, before.Y.loc[before.X.index])


@pytest.mark.parametrize("datatype", ["lhc", "madng"])
def test_shared_bpm_writer_rejects_missing_y(tmp_path: Path, datatype: str) -> None:
    x = pd.DataFrame([[1.0], [2.0]], index=["A", "B"])
    data = TbtData([TransverseData(x, x.loc[["B"]])], nturns=1)
    with pytest.raises(ValueError, match="Missing Y data for X BPMs.*A"):
        write_tbt(tmp_path / "missing.sdds", data, datatype=datatype)


def test_average_duplicate_bpms_require_identical_order() -> None:
    x = pd.DataFrame([[1.0], [2.0], [3.0]], index=["A", "A", "B"])
    data = TbtData([TransverseData(x, x), TransverseData(x, x)], nturns=1)
    pd.testing.assert_frame_equal(generate_average_tbtdata(data).matrices[0].Y, x)
    data.matrices[1].Y = x.iloc[::-1]
    with pytest.raises(ValueError, match="duplicate BPM names"):
        generate_average_tbtdata(data)


def test_compare_average_tbtdata():
    npart = 10
    rng = np.random.default_rng()
    data = {
        plane: np.concatenate(
            [
                [
                    create_data(
                        np.linspace(1, 10, 10, endpoint=False, dtype=int),
                        2,
                        (lambda x: rng.standard_normal(len(x))),
                    )
                ]
                for _ in range(npart)
            ],
            axis=0,
        )
        for plane in PLANES
    }

    origin = TbtData(
        matrices=[
            TransverseData(
                X=pd.DataFrame(index=["IBPMA1C", "IBPME2R"], data=data["X"][i], dtype=float),
                Y=pd.DataFrame(index=["IBPMA1C", "IBPME2R"], data=data["Y"][i], dtype=float),
            )
            for i in range(npart)
        ],
        bunch_ids=range(npart),
        nturns=10,
    )

    new = TbtData(
        matrices=[
            TransverseData(
                X=pd.DataFrame(
                    index=["IBPMA1C", "IBPME2R"],
                    data=np.mean(data["X"], axis=0),
                    dtype=float,
                ),
                Y=pd.DataFrame(
                    index=["IBPMA1C", "IBPME2R"],
                    data=np.mean(data["Y"], axis=0),
                    dtype=float,
                ),
            )
        ],
        bunch_ids=[1],
        nturns=10,
    )

    compare_tbt(generate_average_tbtdata(origin), new, no_binary=False)
