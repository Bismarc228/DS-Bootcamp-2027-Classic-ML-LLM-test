"""Optional adapter for the native LightGBM build used in the original v3 run."""

import ctypes as ct

import numpy as np


def predict(path, x, z, group, y, rounds):
    lib = ct.CDLL(str(path.resolve()))
    lib.LGBM_GetLastError.restype = ct.c_char_p
    params = (
        "objective=lambdarank metric=None verbosity=-1 num_threads=4 num_leaves=15 "
        "min_data_in_leaf=180 lambda_l2=5 learning_rate=0.055 feature_fraction=0.85 "
        f"max_bin=127 seed=42 categorical_feature={x.columns.get_loc('category')} "
        "label_gain=0,1,2,3 max_position=10 lambdarank_truncation_level=10"
    ).encode()

    def call(name, *args):
        if getattr(lib, "LGBM_" + name)(*args):
            raise RuntimeError(lib.LGBM_GetLastError().decode())

    def dataset(frame, target, sizes, ref=None):
        data = np.ascontiguousarray(frame, dtype="float32")
        handle = ct.c_void_p()
        call(
            "DatasetCreateFromMat",
            ct.c_void_p(data.ctypes.data),
            0,
            len(data),
            data.shape[1],
            1,
            params,
            ref,
            ct.byref(handle),
        )
        for key, values, kind, dtype in [
            (b"label", target, 0, "float32"),
            (b"group", sizes, 2, "int32"),
        ]:
            array = np.ascontiguousarray(values, dtype=dtype)
            call(
                "DatasetSetField",
                handle,
                key,
                ct.c_void_p(array.ctypes.data),
                len(array),
                kind,
            )
        return handle

    train, valid, booster = None, None, ct.c_void_p()
    try:
        train = dataset(x, y, np.bincount(group))
        valid = dataset(z, np.zeros(len(z)), [len(z)], train)
        call("BoosterCreate", train, params, ct.byref(booster))
        call("BoosterAddValidData", booster, valid)
        done = ct.c_int()
        for _ in range(rounds):
            call("BoosterUpdateOneIter", booster, ct.byref(done))
        output = np.empty(len(z), dtype="float64")
        length = ct.c_int64()
        call(
            "BoosterGetPredict",
            booster,
            1,
            ct.byref(length),
            ct.c_void_p(output.ctypes.data),
        )
        if length.value != len(z):
            raise ValueError("Unexpected LightGBM prediction count")
        return output
    finally:
        if booster:
            call("BoosterFree", booster)
        for handle in (valid, train):
            if handle is not None:
                call("DatasetFree", handle)
