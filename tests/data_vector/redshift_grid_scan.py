"""Measure the Roman Fourier joint redshift-grid refinement at one fixed point.

Run from Cocoa/ with its environment active. This changes only the redshift
node multiplier; it records both the fit-score change and prediction distance.
"""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

os.environ["OMP_NUM_THREADS"] = os.environ.get("COCOA_TEST_OMP_THREADS", "4")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cocoa_test_utils as u
import numpy as np
from shared_test_units.projection_suites import _check_fixed_physics, _interface


def measure(output: Path) -> None:
    u.require_cocoa_environment()
    u.verify_frozen()
    case = u.EXAMPLES["example2"]
    like_name = case["likelihood"]
    ci = _interface(u)
    rows = []
    vectors = []
    precision = None
    point = None
    frozen_data = None
    for factor in (1, 2, 4, 8, 16):
        info = u.load_frozen_info(example="example2", tatt=False)
        block = info["likelihood"][like_name]
        block["accuracyboost"] = 1.0
        block["pk_z_refinement"] = factor
        _check_fixed_physics(info)
        with u.make_model(info) as model:
            like = model.likelihood[like_name]
            assert like.accuracyboost == 1.0
            assert like.pk_z_refinement == factor
            new_precision = np.asarray(ci.get_inv_cov_masked(), dtype=float)
            if precision is None:
                precision = new_precision
            else:
                np.testing.assert_array_equal(new_precision, precision)
            if point is None:
                point = u.build_point(model=model, example="example2", tatt=False)
            assert set(point) == set(model.parameterization.sampled_params())
            result = model.logposterior(point, cached=False)
            assert np.isfinite(result.logpost)
            vector = np.asarray(ci.compute_data_vector_masked(), dtype=float)
            data = np.asarray(ci.get_dv_masked(), dtype=float)
            assert np.isfinite(vector).all() and vector.shape == data.shape
            if frozen_data is None:
                frozen_data = data
            else:
                np.testing.assert_array_equal(data, frozen_data)
            residual = vector - data
            score = float(residual @ precision @ residual)
            np.testing.assert_allclose(score, -2 * result.loglike, atol=2e-5, rtol=2e-5)
            rows.append({"redshift_multiplier": factor, "fit_chi2": score})
            vectors.append(vector)
            print(f"grid x{factor}: fit chi2 {score:.9g}", flush=True)
    base_score = rows[0]["fit_chi2"]
    x8 = vectors[3]
    finest = vectors[-1]
    for row, vector in zip(rows, vectors, strict=True):
        delta = vector - vectors[0]
        row["fit_chi2_change_from_x1"] = row["fit_chi2"] - base_score
        row["prediction_distance_from_x1"] = float(delta @ precision @ delta)
        delta = vector - x8
        row["prediction_distance_from_x8"] = float(delta @ precision @ delta)
        delta = vector - finest
        row["prediction_distance_from_x16"] = float(delta @ precision @ delta)
    output.parent.mkdir(parents=True, exist_ok=True)
    residuals = np.asarray(vectors) - frozen_data
    products = residuals @ precision
    np.savez_compressed(output.with_suffix(".npz"),
                        multipliers=[r["redshift_multiplier"] for r in rows],
                        residuals=residuals, precision_products=products)
    record = {
        "comparison": "Roman Fourier 3x2pt NLA, same synthetic data, physical point and covariance",
        "fixed_controls": {"accuracyboost": 1.0},
        "varied_control": "pk_z_refinement",
        "camb": {k: info["theory"]["camb"]["extra_args"][k]
                 for k in ("halofit_version", "nnu", "standard_neutrino_neff")},
        "frozen_manifest_sha256": sha256(Path(u.MANIFEST_FILE).read_bytes()).hexdigest(),
        "point": point,
        "rows": rows,
        "precision_sha256": sha256(precision.tobytes()).hexdigest(),
        "residuals_and_precision_products": output.with_suffix(".npz").name,
    }
    output.write_text(json.dumps(record, indent=2) + "\n")
    print(f"saved {output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    measure(parser.parse_args().output)
