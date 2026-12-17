"""Roman Fourier inputs for the shared survey test drivers."""

SETTINGS = {
    "covariance": {
        "adapter": "roman_fourier_covariance",
        "source": "EXAMPLE_EVALUATE_COVARIANCE.yaml",
        "joint": False,
        "matched_derivatives": False,
        "cluster_precision": False,
        "highest": (3, 2, 32, 3, 75),
    },
    "derivative_case": (3, "combo_3x2pt"),
    "bounded_proposal": False,
    "redshift_physical_covariance": True,
    "block_cases": {},
    "block_probe_overrides": {},
    "projection_gg_cap": "strict",
    "fisher_reference_suffix": None,
    "two_by_two_parent_examples": {},
    "two_by_two_parent_sampler": 2,
    "fisher_keep_dark_energy": False,
    "fisher_amplitude_benchmark": None,
    "fisher_remove_amplitude_cut": False,
    "bias_fisher": {},
    "bias_production": None,
    "bias_fourier_layout": True,
    "benchmarks": (
        ("benchmark.yaml", "shear", "cosmic_shear"),
        ("3x2pt/benchmark.yaml", "w0wa_3x2pt", "combo_3x2pt"),
    ),
    "live_e5": (),
}
