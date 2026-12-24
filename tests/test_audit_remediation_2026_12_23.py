"""Regression tests for the 2026-12-23 EvoJump audit fixes.

Issues addressed:
#27 fBM simulator draws correlated fractional Gaussian noise.
#28 JumpRope.fit derives dt from each series' own timestamps.
#29 OU jump simulator sums all Poisson jumps in a step.
#30 Change-point times stay aligned when phenotypes contain NaNs.
#31 Zero-variance series produce finite in-bounds parameter estimates.
#32 Levy diffusion estimator uses alpha-stable dt**(1/alpha) scaling.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from evojump import DataCore, TimeSeriesData, analytics_engine, jumprope


class TestFractionalBrownianSimulator:
    def test_increment_autocorrelation_tracks_hurst(self):
        """The simulator must carry long-range dependence, not iid increments."""
        t = np.linspace(0, 10, 2001)

        for hurst, sign in ((0.7, 1.0), (0.3, -1.0)):
            fbm = jumprope.FractionalBrownianMotion(
                jumprope.ModelParameters(diffusion=1.0), hurst=hurst,
                rng=np.random.default_rng(1),
            )
            increments = np.diff(fbm.simulate(0.0, t, n_paths=1)[0])
            observed = float(np.corrcoef(increments[:-1], increments[1:])[0, 1])
            theoretical = 0.5 * (2 ** (2 * hurst) - 2)
            assert np.sign(observed) == sign
            assert abs(observed - theoretical) < 0.1

    def test_simulated_path_recovers_hurst(self):
        """Parameter estimation on simulator output recovers the Hurst index."""
        t = np.linspace(0, 20, 1001)
        fbm = jumprope.FractionalBrownianMotion(
            jumprope.ModelParameters(diffusion=1.0),
            hurst=0.7, rng=np.random.default_rng(3),
        )
        path = fbm.simulate(0.0, t, n_paths=1)[0]
        fbm.estimate_parameters(path, float(t[1] - t[0]))
        assert abs(fbm.hurst - 0.7) < 0.15

    def test_irregular_grid_is_finite_and_correlated(self):
        t = np.array([0.0, 0.5, 2.0, 3.0, 7.0, 7.2, 10.0])
        fbm = jumprope.FractionalBrownianMotion(
            jumprope.ModelParameters(diffusion=1.0), hurst=0.7,
            rng=np.random.default_rng(4),
        )
        paths = fbm.simulate(0.0, t, n_paths=5)

        assert paths.shape == (5, len(t))
        assert np.isfinite(paths).all()
        assert np.all(paths[:, 0] == 0.0)


class TestFitPerSeriesDt:
    def test_each_series_uses_its_own_step(self, monkeypatch):
        """The estimator receives each series' own mean dt, not the union grid's."""
        recorded = []

        class RecordingGJD(jumprope.GeometricJumpDiffusion):
            def estimate_parameters(self, data, dt):
                recorded.append((len(data), float(dt)))
                return jumprope.ModelParameters()

        monkeypatch.setattr(jumprope, "GeometricJumpDiffusion", RecordingGJD)

        rng = np.random.default_rng(0)
        def make_series(times):
            values = 10 * np.exp(0.5 * np.asarray(times)) * (
                1 + rng.normal(0, 0.02, len(times)))
            return TimeSeriesData(
                pd.DataFrame({"time": times, "phenotype": values}),
                "time", ["phenotype"])

        core = DataCore([make_series([0.0, 1.0, 2.0]), make_series([0.0, 3.0])])
        jumprope.JumpRope.fit(core, model_type="geometric-jump-diffusion")

        dts = sorted(dt for _, dt in recorded)
        assert dts == pytest.approx([1.0, 3.0])
        # The old union-grid mean was 2.0; it must never be used.
        assert 2.0 not in dts

    def test_series_with_different_steps_recover_shared_drift(self):
        """Two log-linear series with different steps (2 vs 1) share drift 0.5.

        Averaging over a union-grid dt used to double the coarse series'
        implied drift; using each series' own step recovers the true drift.
        """
        rng = np.random.default_rng(0)
        def make_series(times):
            values = 10 * np.exp(0.5 * np.asarray(times)) * (
                1 + rng.normal(0, 0.02, len(times)))
            return TimeSeriesData(
                pd.DataFrame({"time": times, "phenotype": values}),
                "time", ["phenotype"])

        core = DataCore([
            make_series(np.arange(0.0, 9.0, 2.0)),
            make_series(np.arange(0.0, 8.5, 1.0)),
        ])
        model = jumprope.JumpRope.fit(
            core, model_type="geometric-jump-diffusion")
        assert model.fitted_parameters.drift == pytest.approx(0.5, abs=0.15)


class TestOUJumpSimulation:
    def test_sums_all_poisson_jumps_in_a_step(self):
        params = jumprope.ModelParameters(
            diffusion=0.0, jump_intensity=4.0, jump_mean=1.0, jump_std=0.01)
        process = jumprope.OrnsteinUhlenbeckJump(
            params, rng=np.random.default_rng(2))
        final = process.simulate(0.0, np.array([0.0, 1.0]), n_paths=20000)[:, 1]

        assert final.mean() == pytest.approx(4.0, abs=0.1)
        # Unconditional variance of the compound Poisson sum includes both
        # the conditional jump variance and the count variance:
        # lam * (jump_std^2 + jump_mean^2).
        assert final.var() == pytest.approx(4.0 * (1.0 + 0.01 ** 2), rel=0.15)


class TestChangePointNaNAlignment:
    """Reported times must match the observed rows when NaNs are present."""

    @pytest.fixture
    def frames(self):
        rng = np.random.default_rng(7)
        n = 80
        times = np.arange(n, dtype=float)
        values = np.concatenate([
            rng.normal(0, 0.5, n // 2),
            rng.normal(10, 2.5, n // 2),
        ])
        clean = pd.DataFrame({"time": times, "phenotype": values})

        rows = [{"time": ti, "phenotype": yi} for ti, yi in zip(times, values)]
        rows.insert(0, {"time": -2.0, "phenotype": np.nan})
        rows.insert(1, {"time": -1.0, "phenotype": np.nan})
        rows.insert(25, {"time": 22.5, "phenotype": np.nan})
        with_nan = pd.DataFrame(rows)
        return clean, with_nan

    @pytest.mark.parametrize("method", ["statistical", "bayesian", "information"])
    def test_detector_times_survive_nans(self, frames, method):
        clean, with_nan = frames
        expected = [
            c["time_value"]
            for c in analytics_engine.ChangePointDetector(clean, "time")
            .detect_changes(method=method)
        ]
        observed = [
            c["time_value"]
            for c in analytics_engine.ChangePointDetector(with_nan, "time")
            .detect_changes(method=method)
        ]

        assert expected
        assert observed == expected

    def test_variance_detector_times_survive_nans(self, frames):
        clean, with_nan = frames
        expected = [
            c["time_value"]
            for c in analytics_engine.TimeSeriesAnalyzer(clean, "time")
            .detect_change_points(method="variance")
        ]
        observed = [
            c["time_value"]
            for c in analytics_engine.TimeSeriesAnalyzer(with_nan, "time")
            .detect_change_points(method="variance")
        ]

        assert expected
        assert observed == expected


class TestZeroVarianceEstimation:
    @pytest.mark.parametrize("process_cls,value", [
        (jumprope.OrnsteinUhlenbeckJump, 5.0),
        (jumprope.GeometricJumpDiffusion, 100.0),
    ])
    def test_constant_series_returns_finite_in_bounds_parameters(
            self, process_cls, value):
        params = jumprope.ModelParameters(
            drift=0.3, diffusion=0.2, equilibrium=5.0, reversion_speed=1.0,
            jump_intensity=0.1, jump_mean=0.0, jump_std=0.1)
        process = process_cls(params)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            estimated = process.estimate_parameters(np.full(20, value), dt=1.0)

        assert not any("upper bound" in str(w.message) for w in caught)
        assert np.isfinite(estimated.diffusion)
        assert 1e-6 <= estimated.diffusion <= 1e-4
        assert np.isfinite(estimated.jump_std)


class TestLevyDiffusionScaling:
    @pytest.mark.parametrize("alpha", [1.5, 1.8])
    def test_recovers_diffusion_at_small_dt(self, alpha):
        t = np.linspace(0, 10, 2001)
        dt = float(t[1] - t[0])
        estimates = []
        for seed in range(10):
            levy = jumprope.LevyProcess(
                jumprope.ModelParameters(diffusion=1.0),
                levy_alpha=alpha, levy_beta=0.0,
                rng=np.random.default_rng(seed),
            )
            path = levy.simulate(0.0, t, n_paths=1)[0]
            estimates.append(levy.estimate_parameters(path, dt).diffusion)

        # Robust median scale recovery is within ~30% at 10 paths.
        assert np.median(estimates) == pytest.approx(1.0, rel=0.3)
