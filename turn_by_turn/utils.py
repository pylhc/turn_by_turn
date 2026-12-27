"""
Utils
-----

Utility functions for convenience operations on turn-by-turn data objects in this package.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from turn_by_turn.constants import PLANE_TO_NUM, PLANES
from turn_by_turn.errors import ExclusiveArgumentsError
from turn_by_turn.structures import DataType, TbtData, TransverseData

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

LOGGER = logging.getLogger(__name__)


def generate_average_tbtdata(tbtdata: TbtData) -> TbtData:
    """
    Takes a ``TbtData`` object and returns another containing the averaged matrices over all
    bunches/particles at all used BPMs.

    Each field includes all its BPMs in first-seen order, using X order for matching
    sets of unique names. Each turn is averaged over the bunches with a measurement
    at that BPM. Missing BPMs, missing turns and NaNs do not contribute to the mean.

    Args:
        tbtdata (TbtData): input TbtData object from measurements.

    Returns:
        A new TbtData object with the averaged matrices.
    """
    data = tbtdata.matrices
    datatype = type(data[0])
    averaged = {}
    for field in datatype.fieldnames():
        bpm_names = data[0][field].index
        for bunch in data[1:]:
            bpm_names = bpm_names.union(bunch[field].index, sort=False)
        if field != "X":
            x_names = averaged["X"].index
            if x_names.is_unique and bpm_names.is_unique and set(x_names) == set(bpm_names):
                bpm_names = x_names
        averaged[field] = pd.DataFrame(
            index=bpm_names,
            data=get_averaged_data(bpm_names, data, field, tbtdata.nturns),
            dtype=float,
        )
    new_matrices = [datatype(**averaged)]
    return TbtData(new_matrices, bunch_ids=[1], nturns=tbtdata.nturns, meta=tbtdata.meta.copy())


def _align_bpms(
    frame: pd.DataFrame, names: pd.Index, field: str, *, for_export: bool
) -> pd.DataFrame:
    """Match rows by name, allowing positional duplicates only for identical indices."""
    if frame.index.equals(names):
        return frame
    if not names.is_unique or not frame.index.is_unique:
        raise ValueError(f"Cannot align {field} with duplicate BPM names in different orders.")
    if for_export:
        missing = names.difference(frame.index, sort=False)
        if len(missing):
            raise ValueError(f"Missing {field} data for X BPMs: {missing.tolist()}")
        if len(frame) > len(names):
            if field == "X":
                raise ValueError("All bunches must have the same X BPMs for a shared BPM list.")
            LOGGER.warning(
                "This format uses the X BPM list. Omitting Y-only BPMs: %s",
                frame.index.difference(names, sort=False).tolist(),
            )
    return frame.reindex(names)


def get_averaged_data(
    bpm_names: Sequence[str], matrices: Sequence[DataType], plane: str, turns: int
) -> np.ndarray:
    """
    Average data from a given plane from the matrices of a ``TbtData``.

    Args:
        bpm_names (Sequence[str]): Names of the BPMs to average data for.
        matrices (Sequence[DataType]): matrices from a ``TbtData`` object.
        plane (str): name of the given plane to average in.
        turns (int): number of turns in the provided data.

    Returns:
        A numpy array with the averaged data for the given bpms.
    """
    bpm_data: np.ndarray = np.empty((len(bpm_names), len(matrices), turns))
    bpm_data.fill(np.nan)

    names = pd.Index(bpm_names)
    for i, bunch in enumerate(matrices):
        frame = _align_bpms(bunch[plane], names, plane, for_export=False)
        bpm_data[:, i, : frame.shape[1]] = frame.to_numpy()

    return np.nanmean(bpm_data, axis=1)


def matrices_to_array(tbt_data: TbtData) -> np.ndarray:
    """
    Convert  the matrices of a ``TbtData`` object to a numpy array.

    Args:
        tbt_data (TbtData): ``TbtData`` object to convert the data from.

    Returns:
        A numpy array with shape (2, n_bpms, nbunches, nturns) containing the matrices data,
        where the first dimension corresponds to planes (X=0, Y=1).
    """
    LOGGER.debug("Getting number of BPMs from the measurement data.")
    names = tbt_data.matrices[0].X.index
    n_bpms = names.size
    data = np.empty((2, n_bpms, tbt_data.nbunches, tbt_data.nturns), dtype=float)

    LOGGER.debug("Converting matrices data ")
    for index, bunch in enumerate(tbt_data.matrices):
        for plane in PLANES:
            frame = _align_bpms(bunch[plane], names, plane, for_export=True)
            data[PLANE_TO_NUM[plane], :, index, :] = frame.to_numpy()
    return data


def add_noise(
    data: np.ndarray,
    noise: float | None = None,
    sigma: float | None = None,
    seed: int | np.random.Generator | None = None,
) -> np.ndarray:
    """
    Returns the given data with added noise. Noise is generated as a standard normal distribution (mean=0,
    standard deviation=1) with the size of the input data, and scaled by a factor before being added to
    the provided data. Said factor can either be provided, or calculated from the input data's own standard
    deviation.

    Args:
        data (np.ndarray): your input data.
        noise (float | None): the scaling factor applied to the generated noise.
        sigma (float | None): if provided, then that number times the standard deviation of the input data will
            be used as scaling factor for the generated noise.
        seed(int | np.random.Generator | None): Seed for the random number generator. Can be an integer or an np.random.Generator instance.

    Returns:
        A new numpy array with added noise to the provided data.
    """
    if (noise is None and sigma is None) or (noise is not None and sigma is not None):
        raise ExclusiveArgumentsError("noise", "sigma")

    scaling = noise if sigma is None else sigma * np.std(data, dtype=np.float64)
    return np.array(data + scaling * np.random.default_rng(seed).standard_normal(data.shape))


def add_noise_to_tbt(
    data: TbtData,
    noise: float | None = None,
    sigma: float | None = None,
    seed: int | np.random.Generator | None = None,
) -> TbtData:
    """
    Returns a new copy of the given TbT data with added noise.
    The noise is generated by :func:`turn_by_turn.utils.add_noise` from a single rng,
    i.e. the noise is not repeated on each dataframe.

    Args:
        data (TbtData): your input TbT-data.
        noise (float | None): the scaling factor applied to the generated noise.
        sigma (float | None): if provided, then that number times the standard deviation of the input data will
            be used as scaling factor for the generated noise.
        seed(int | np.random.Generator | None): Seed for the random number generator. Can be an integer or an np.random.Generator instance.

    Returns:
        A copy of the TbtData with noised data on all matrices.
    """
    rng = np.random.default_rng(seed)  # as we don't want to use the same noise on all dataframes
    return TbtData(
        matrices=[
            TransverseData(
                X=pd.DataFrame(
                    index=m.X.index, data=add_noise(m.X.to_numpy(), noise, sigma, seed=rng)
                ),
                Y=pd.DataFrame(
                    index=m.Y.index, data=add_noise(m.Y.to_numpy(), noise, sigma, seed=rng)
                ),
            )
            for m in data.matrices
        ],
        bunch_ids=data.bunch_ids,
        nturns=data.nturns,
        meta=data.meta.copy(),
    )


def numpy_to_tbt(
    names: np.ndarray, matrix: np.ndarray, datatype: DataType = TransverseData
) -> TbtData:
    """
    Converts turn by turn matrices and names into a ``TbTData`` object.

    Args:
        names (np.ndarray): Numpy array of BPM names.
        matrix (np.ndarray): 4D Numpy array [quantity, BPM, particle/bunch No., turn No.]
            quantities in order [x, y].
        datatype (DataType): The type of data to be converted to in the matrices. Either
            ``TransverseData`` (which implies reading ``X`` and ``Y`` fields) or
            ``TrackingData`` (which implies reading all 8 fields). Defaults to
            ``TransverseData``.

    Returns:
        A ``TbtData`` object loaded with the matrices in the provided numpy arrays.
    """
    # get list of TbTFile from 4D matrix ...
    _, _, nbunches, nturns = matrix.shape
    matrices = []
    indices = []
    for idx_bunch in range(nbunches):
        matrices.append(
            datatype(  # datatype is directly the class to load data into (TransverseData or TrackingData)
                **{  # for each field in the datatype, load the corresponding matrix
                    field: pd.DataFrame(index=names, data=matrix[idx_field, :, idx_bunch, :])
                    for idx_field, field in enumerate(datatype.fieldnames())
                }
            )
        )
        indices.append(idx_bunch)
    return TbtData(matrices=matrices, bunch_ids=indices, nturns=nturns)


def all_elements_equal(iterable: Iterable) -> bool:
    """
    Check if all elements in an iterable are equal.
    WARNING: Does not necessarily work with floating point numbers.

    Args:
        iterable (Iterable): an iterable to check.

    Returns:
        bool: ``True`` if all elements are equal, ``False`` otherwise.
    """
    first = next(iter(iterable))
    return all(x == first for x in iterable)
