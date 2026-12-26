"""
JumpRope Engine: Jump-Diffusion Modeling for Developmental Trajectories

This module implements jump-diffusion modeling for developmental trajectories.
It processes temporal phenotypic data to estimate drift parameters, diffusion coefficients,
and jump intensities characterizing developmental transitions. The engine supports multiple
stochastic process models including Ornstein-Uhlenbeck processes with jumps, geometric
jump-diffusion, compound Poisson processes, fractional Brownian motion, Cox-Ingersoll-Ross
processes, and Levy processes.

Classes:
    JumpRope: Main class for jump-diffusion modeling
    StochasticProcess: Base class for stochastic process models
    OrnsteinUhlenbeckJump: Ornstein-Uhlenbeck process with jumps
    GeometricJumpDiffusion: Geometric jump-diffusion process
    CompoundPoisson: Compound Poisson process
    FractionalBrownianMotion: Fractional Brownian motion with long-range dependence
    CoxIngersollRoss: CIR process for mean-reverting non-negative processes
    LevyProcess: Levy process with stable distributions

Examples:
    >>> # Fit jump rope model to data
    >>> model = JumpRope.fit(data, model_type='jump-diffusion')
    >>> # Fit fractional Brownian motion
    >>> model = JumpRope.fit(data, model_type='fractional-brownian', hurst=0.7)
    >>> # Fit CIR process
    >>> model = JumpRope.fit(data, model_type='cir')
    >>> # Generate trajectories
    >>> trajectories = model.generate_trajectories(n_samples=100)
    >>> # Estimate parameters
    >>> params = model.estimate_parameters()
"""

import math
from math import lgamma
import numpy as np
import pandas as pd
from scipy import stats, optimize, integrate
from scipy.stats import norm
import warnings
from typing import Dict, List, Optional, Union, Tuple, Any, Callable
from dataclasses import dataclass, field, replace
import logging
from abc import ABC, abstractmethod
import pickle
import copy
from pathlib import Path

logger = logging.getLogger(__name__)

from dataclasses import dataclass, field, replace
@dataclass
class ModelParameters:
    """Container for model parameters.

    Units/conventions:

    drift
        per-unit-time drift of the state (or log-state for geometric models).
    diffusion
        innovation scale in STANDARD-DEVIATION units, consistently across all
        process classes. For OU/GJD/CIR/Levy the per-step innovation standard
        deviation is ``diffusion * sqrt(dt)`` (Levy: ``diffusion * dt**(1/alpha)``);
        for fractional Brownian motion the increment standard deviation is
        ``diffusion * dt**hurst``.
    """
    drift: float = 0.0
    diffusion: float = 1.0
    jump_intensity: float = 0.0
    jump_mean: float = 0.0
    jump_std: float = 1.0
    equilibrium: float = 0.0
    reversion_speed: float = 1.0
    bounds: Optional[Tuple[float, float]] = None
    correlation_matrix: Optional[np.ndarray] = None

class StochasticProcess(ABC):
    """Base class for stochastic process models."""

    def __init__(self, parameters: ModelParameters):
        """Initialize stochastic process with parameters."""
        self.parameters = parameters

    @abstractmethod
    def simulate(self, x0: float, t: np.ndarray, n_paths: int = 1) -> np.ndarray:
        """Simulate stochastic process trajectories."""
        pass

    @abstractmethod
    def log_likelihood(self, data: np.ndarray, dt: float) -> float:
        """Compute log-likelihood of observed data."""
        pass

    @abstractmethod
    def estimate_parameters(self, data: np.ndarray, dt: float) -> ModelParameters:
        """Estimate model parameters from data."""
        pass


class OrnsteinUhlenbeckJump(StochasticProcess):
    """Ornstein-Uhlenbeck process with Poisson jumps."""

    def __init__(self, parameters: ModelParameters, rng: Optional[np.random.Generator] = None):
        """Initialize Ornstein-Uhlenbeck process with jumps."""
        super().__init__(parameters)
        self.process_name = "Ornstein-Uhlenbeck with Jumps"
        self.rng = rng or np.random.default_rng()

    def simulate(self, x0: float, t: np.ndarray, n_paths: int = 1) -> np.ndarray:
        """Simulate Ornstein-Uhlenbeck process with jumps."""
        dt = np.diff(t)
        n_steps = len(t) - 1
        paths = np.zeros((n_paths, len(t)))
        paths[:, 0] = x0

        for i in range(n_paths):
            x = x0
            for j in range(n_steps):
                # Continuous part (Ornstein-Uhlenbeck)
                drift = (self.parameters.equilibrium - x) * self.parameters.reversion_speed * dt[j]
                diffusion = self.parameters.diffusion * np.sqrt(dt[j]) * self.rng.normal()

                # Jump part (Poisson process): each of the k jumps is an
                # independent Gaussian draw, matching the likelihood mixture.
                jump_occurred = self.rng.poisson(self.parameters.jump_intensity * dt[j])
                if jump_occurred > 0:
                    jump_size = self.rng.normal(
                        self.parameters.jump_mean, self.parameters.jump_std,
                        size=jump_occurred,
                    ).sum()
                else:
                    jump_size = 0.0

                x = x + drift + diffusion + jump_size
                paths[i, j + 1] = x

        return paths

    def log_likelihood(self, data: np.ndarray, dt: float) -> float:
        """Compute exact one-step log-likelihood for OU + compound Poisson jumps.

        The one-step transition density is the full Poisson mixture over jump
        counts k = 0..k_max with mean ``jump_intensity * dt``: the continuous part
        contributes a Gaussian
        increment around the OU mean, and k Gaussian jumps are added on top
        (N(k*jump_mean, k*jump_std^2)). All mixture components are summed in
        log space for numerical stability. The mixture is truncated at k_max
        jumps per step, which is negligible whenever jump_intensity*dt << k_max.
        """
        if len(data) < 2:
            return 0.0

        lam = max(self.parameters.jump_intensity, 0.0) * dt
        k_max = 20
        ks = np.arange(k_max + 1)
        if lam > 0:
            # math.lgamma(k+1) == log(k!) and stays valid on numpy>=2.0
            log_pmf = ks * np.log(lam) - lam - np.array([lgamma(k + 1.0) for k in ks])
        else:
            log_pmf = np.where(ks == 0, 0.0, -np.inf)
        log_pmf = np.asarray(log_pmf, dtype=float)

        mu0 = data[:-1] + (self.parameters.equilibrium - data[:-1]) * self.parameters.reversion_speed * dt
        sigma = self.parameters.diffusion * np.sqrt(dt)
        jump_mean = self.parameters.jump_mean
        jump_var = self.parameters.jump_std ** 2

        # Mixture component for k jumps: increment ~ N(OU mean + k*jump_mean,
        # sigma^2 + k*jump_std^2); components are evaluated for every step at
        # once (rows = steps, columns = jump counts).
        x = np.asarray(data[1:], dtype=float)
        mu_k = mu0[:, None] + ks[None, :] * jump_mean
        var_k = sigma ** 2 + ks[None, :] * jump_var
        with np.errstate(divide='ignore', over='ignore', invalid='ignore'):
            comp_ll = np.where(
                var_k > 0,
                norm.logpdf(x[:, None], mu_k, np.sqrt(np.maximum(var_k, 1e-300))),
                np.where(x[:, None] == mu_k, 0.0, -np.inf),
            )
            step_ll = np.logaddexp.reduce(log_pmf + comp_ll, axis=1)

        return float(np.sum(step_ll))

    def estimate_parameters(self, data: np.ndarray, dt: float) -> ModelParameters:
        """Estimate parameters using maximum likelihood."""
        def objective(params):
            # Evaluate on a throwaway copy so the optimizer never mutates
            # self.parameters mid-search (fit() may reuse this process across
            # several time series, and a failed fit must return pre-fit values).
            equilibrium, reversion_speed, diffusion, jump_intensity, jump_mean, jump_std = params
            candidate = replace(
                self.parameters,
                equilibrium=equilibrium,
                reversion_speed=reversion_speed,
                diffusion=diffusion,
                jump_intensity=jump_intensity,
                jump_mean=jump_mean,
                jump_std=jump_std,
            )
            probe = copy.copy(self)
            probe.parameters = candidate
            return -probe.log_likelihood(data, dt)

        # Initial parameter guess. The scale floor keeps the bounds valid for
        # constant/zero-variance series (std == 0) instead of producing an
        # invalid (0.001, 0.0) bound tuple; NaN input still propagates so the
        # optimizer reports a failure as before.
        scale = float(np.std(data))
        lower_scale = 1e-6
        upper_scale = max(scale * 10, 1e-4)
        initial_guess = [
            np.clip(np.mean(data), np.min(data), np.max(data)),  # equilibrium
            1.0,            # reversion_speed
            np.clip(scale, lower_scale, upper_scale),   # diffusion
            0.1,            # jump_intensity
            0.0,            # jump_mean
            np.clip(scale, lower_scale, upper_scale),   # jump_std
        ]

        # Parameter bounds
        bounds = [
            (np.min(data), np.max(data)),  # equilibrium
            (0.001, 10.0),                # reversion_speed
            (lower_scale, upper_scale),   # diffusion
            (0.0, 1.0),                   # jump_intensity
            (-5 * scale, 5 * scale),      # jump_mean
            (lower_scale, upper_scale),   # jump_std
        ]

        try:
            result = optimize.minimize(objective, initial_guess, bounds=bounds, method='L-BFGS-B')
            if result.success:
                equilibrium, reversion_speed, diffusion, jump_intensity, jump_mean, jump_std = result.x
                return ModelParameters(
                    equilibrium=equilibrium,
                    reversion_speed=reversion_speed,
                    diffusion=diffusion,
                    jump_intensity=jump_intensity,
                    jump_mean=jump_mean,
                    jump_std=jump_std
                )
            else:
                warnings.warn("Parameter estimation failed, using initial values")
                return replace(self.parameters)
        except Exception as e:
            warnings.warn(f"Parameter estimation error: {e}")
            return replace(self.parameters)


class GeometricJumpDiffusion(StochasticProcess):
    """Geometric jump-diffusion process.

    Note: the one-step density used by log_likelihood is a TWO-component
    (no-jump / single-jump) truncation of the full compound-Poisson mixture;
    multiple jumps within one step are absorbed into the single-jump component."""

    def __init__(self, parameters: ModelParameters, rng: Optional[np.random.Generator] = None):
        """Initialize geometric jump-diffusion process."""
        super().__init__(parameters)
        self.process_name = "Geometric Jump-Diffusion"
        self.rng = rng or np.random.default_rng()

    def simulate(self, x0: float, t: np.ndarray, n_paths: int = 1) -> np.ndarray:
        """Simulate geometric jump-diffusion process."""
        dt = np.diff(t)
        n_steps = len(t) - 1
        paths = np.zeros((n_paths, len(t)))
        paths[:, 0] = x0

        for i in range(n_paths):
            x = x0
            for j in range(n_steps):
                # Jump part (compound Poisson) — multiplicative before diffusion
                jump_occurred = self.rng.poisson(self.parameters.jump_intensity * dt[j])
                if jump_occurred > 0:
                    jump_factor = self.rng.lognormal(self.parameters.jump_mean, self.parameters.jump_std)
                    x = x * jump_factor

                # Continuous part (geometric Brownian motion)
                drift = self.parameters.drift * x * dt[j]
                diffusion = self.parameters.diffusion * x * np.sqrt(dt[j]) * self.rng.normal()
                x = x + drift + diffusion
                paths[i, j + 1] = max(x, 0.001)  # Ensure positive values

        return paths

    def log_likelihood(self, data: np.ndarray, dt: float) -> float:
        """Compute log-likelihood for geometric jump-diffusion."""
        if len(data) < 2:
            return 0.0

        log_likelihood = 0.0
        p0 = np.exp(-self.parameters.jump_intensity * dt)
        mu = self.parameters.drift * dt
        sigma = self.parameters.diffusion * np.sqrt(dt)

        for i in range(1, len(data)):
            if data[i-1] <= 0 or data[i] <= 0:
                continue

            # Log-return lr = log(data[i]/data[i-1]). Under simulate(), the
            # multiplicative jump factor f (log f ~ N(jump_mean, jump_std^2))
            # is applied BEFORE the Gaussian step, so under exactly one jump
            # lr ~ N(mu + jump_mean, sigma^2 + jump_std^2). Both mixture
            # components are densities over the log-return, so no Jacobian
            # term is needed.
            log_return = np.log(data[i] / data[i-1])

            if sigma > 0:
                comps = [
                    np.log(max(p0, 1e-300)) + norm.logpdf(log_return, mu, sigma),
                    np.log(max(1.0 - p0, 1e-300)) + norm.logpdf(
                        log_return, mu + self.parameters.jump_mean,
                        np.sqrt(sigma ** 2 + self.parameters.jump_std ** 2)),
                ]
                log_likelihood += np.logaddexp.reduce(comps)

        return log_likelihood

    def estimate_parameters(self, data: np.ndarray, dt: float) -> ModelParameters:
        """Estimate parameters for geometric jump-diffusion."""
        def objective(params):
            # Evaluate on a throwaway copy so the optimizer never mutates
            # self.parameters mid-search (fit() may reuse this process across
            # several time series, and a failed fit must return pre-fit values).
            drift, diffusion, jump_intensity, jump_mean, jump_std = params
            candidate = replace(
                self.parameters,
                drift=drift,
                diffusion=diffusion,
                jump_intensity=jump_intensity,
                jump_mean=jump_mean,
                jump_std=jump_std,
            )
            probe = copy.copy(self)
            probe.parameters = candidate
            return -probe.log_likelihood(data, dt)

        # Calculate log-returns
        log_returns = []
        for i in range(1, len(data)):
            if data[i-1] > 0 and data[i] > 0:
                log_returns.append(np.log(data[i] / data[i-1]))

        if not log_returns:
            return self.parameters

        log_returns = np.array(log_returns)

        # Initial parameter guess. The scale floor keeps the bounds valid for
        # constant positive data (zero log-return spread).
        scale = float(np.std(log_returns))
        lower_scale = 1e-6
        upper_scale = max(scale * 10, 1e-4)
        initial_guess = [
            np.clip(np.mean(log_returns) / dt, -5.0, 5.0),  # drift
            np.clip(scale / np.sqrt(dt), lower_scale, upper_scale),  # diffusion
            0.1,                            # jump_intensity
            0.0,                            # jump_mean
            np.clip(scale, lower_scale, upper_scale),   # jump_std
        ]

        # Parameter bounds
        bounds = [
            (-5.0, 5.0),                    # drift
            (lower_scale, upper_scale),     # diffusion
            (0.0, 1.0),                     # jump_intensity
            (-2.0, 2.0),                    # jump_mean
            (lower_scale, upper_scale)      # jump_std
        ]

        try:
            result = optimize.minimize(objective, initial_guess, bounds=bounds, method='L-BFGS-B')
            if result.success:
                drift, diffusion, jump_intensity, jump_mean, jump_std = result.x
                return ModelParameters(
                    drift=drift,
                    diffusion=diffusion,
                    jump_intensity=jump_intensity,
                    jump_mean=jump_mean,
                    jump_std=jump_std
                )
            else:
                warnings.warn("Parameter estimation failed, using initial values")
                return replace(self.parameters)
        except Exception as e:
            warnings.warn(f"Parameter estimation error: {e}")
            return replace(self.parameters)


class CompoundPoisson(StochasticProcess):
    """Compound Poisson process."""

    def __init__(self, parameters: ModelParameters, rng: Optional[np.random.Generator] = None):
        """Initialize compound Poisson process."""
        super().__init__(parameters)
        self.process_name = "Compound Poisson"
        self.rng = rng or np.random.default_rng()

    def simulate(self, x0: float, t: np.ndarray, n_paths: int = 1) -> np.ndarray:
        """Simulate compound Poisson process."""
        paths = np.zeros((n_paths, len(t)))
        paths[:, 0] = x0

        for i in range(n_paths):
            x = x0
            for j in range(1, len(t)):
                # Generate jumps
                n_jumps = self.rng.poisson(self.parameters.jump_intensity * (t[j] - t[j-1]))
                for _ in range(n_jumps):
                    jump_size = self.rng.normal(self.parameters.jump_mean, self.parameters.jump_std)
                    x += jump_size
                paths[i, j] = x

        return paths

    def log_likelihood(self, data: np.ndarray, dt: float) -> float:
        """Exact log-likelihood for compound Poisson with Gaussian jump sizes.

        Per-step increments follow a Poisson-Gaussian mixture (Skellam-like
        continuous limit): sum the Poisson-weighted Gaussian mixture over jump
        counts 0..k_max in log space, with mean ``jump_intensity * dt``.
        """
        if len(data) < 2:
            return 0.0

        lam = max(self.parameters.jump_intensity, 0.0) * dt
        k_max = 20
        # Precompute log poisson pmf for k = 0..k_max
        ks = np.arange(k_max + 1)
        # math.lgamma(k+1) == log(k!) and stays valid on numpy>=2.0
        # (np.math was removed there).
        log_pmf = ks * np.log(max(lam, 1e-300)) - lam - np.array(
            [lgamma(k + 1.0) for k in ks]) if lam > 0 else np.where(ks == 0, 0.0, -np.inf)
        log_pmf = np.asarray(log_pmf, dtype=float)

        log_likelihood = 0.0
        for i in range(1, len(data)):
            inc = data[i] - data[i-1]
            # increment given k jumps: N(k*jump_mean, k*jump_std^2)
            comps = []
            for k in ks:
                if log_pmf[k] == -np.inf:
                    continue
                if k == 0:
                    if abs(inc) < 1e-15:
                        comps.append(log_pmf[k])
                    else:
                        comps.append(-np.inf)
                else:
                    sd = self.parameters.jump_std * np.sqrt(k)
                    comps.append(log_pmf[k] + norm.logpdf(inc, k * self.parameters.jump_mean, sd))
            log_likelihood += np.logaddexp.reduce(comps)

        return float(log_likelihood)

    def estimate_parameters(self, data: np.ndarray, dt: float) -> ModelParameters:
        """Estimate parameters for compound Poisson process."""
        # Simple estimation based on jump frequency and sizes
        differences = np.diff(data)

        # Estimate jump intensity
        jump_intensity = len(differences[differences != 0]) / len(differences) / dt

        # Estimate jump parameters
        jump_sizes = differences[differences != 0]
        if len(jump_sizes) > 0:
            jump_mean = np.mean(jump_sizes)
            jump_std = np.std(jump_sizes)
        else:
            jump_mean = 0.0
            jump_std = 1.0

        return ModelParameters(
            jump_intensity=jump_intensity,
            jump_mean=jump_mean,
            jump_std=jump_std
        )


class FractionalBrownianMotion(StochasticProcess):
    """Fractional Brownian Motion with Hurst parameter for long-range dependence."""
    
    def __init__(self, parameters: ModelParameters, hurst: float = 0.7,
                 rng: Optional[np.random.Generator] = None):
        """Initialize fractional Brownian motion process."""
        super().__init__(parameters)
        self.process_name = "Fractional Brownian Motion"
        self.rng = rng or np.random.default_rng()
        self.hurst = hurst  # Hurst parameter (0.5 = standard Brownian, >0.5 = persistent, <0.5 = anti-persistent)
    
    def simulate(self, x0: float, t: np.ndarray, n_paths: int = 1) -> np.ndarray:
        """Simulate fractional Brownian motion using Davies-Harte method."""
        n_steps = len(t)
        paths = np.zeros((n_paths, n_steps))
        paths[:, 0] = x0
        
        for i in range(n_paths):
            # Generate correlated increments using covariance structure
            increments = self._generate_fbm_increments(n_steps - 1, t)
            paths[i, 1:] = x0 + np.cumsum(increments)
        
        return paths
    
    def _generate_fbm_increments(self, n_steps: int, t: np.ndarray) -> np.ndarray:
        """Generate fractional Gaussian noise increments (correlated).

        Uses Davies-Harte circulant embedding on uniform grids and an exact
        Cholesky draw of the increment covariance matrix on irregular grids.
        In both cases the marginal increment std is ``diffusion * dt**hurst``
        and the cross-increment covariance is that of fBM, so the simulated
        paths carry long-range dependence consistent with ``log_likelihood``.
        """
        dt = np.diff(t)
        if n_steps <= 0:
            return np.zeros(0)

        if np.allclose(dt, dt[0], rtol=1e-9, atol=1e-15):
            increments = self._davies_harte_fgn(n_steps, float(dt[0]))
        else:
            increments = self._cholesky_fbm_increments(t)

        return self.parameters.drift * dt + increments

    def _fgn_autocovariance(self, lags: np.ndarray, dt: float) -> np.ndarray:
        """fGn autocovariance at integer lags for a uniform step ``dt``."""
        lags = np.asarray(lags, dtype=float)
        h2 = 2.0 * self.hurst
        return 0.5 * self.parameters.diffusion ** 2 * dt ** h2 * (
            np.abs(lags + 1.0) ** h2
            - 2.0 * np.abs(lags) ** h2
            + np.abs(lags - 1.0) ** h2
        )

    def _davies_harte_fgn(self, n: int, dt: float) -> np.ndarray:
        """Sample ``n`` fGn increments via Davies-Harte circulant embedding."""
        m = 1
        while m < 2 * n:
            m *= 2
        while True:
            r = self._fgn_autocovariance(np.arange(n), dt)
            c = np.zeros(m)
            c[:n] = r
            if n > 1:
                c[m - n + 1:] = r[1:][::-1]
            eigenvalues = np.real(np.fft.fft(c))
            # Grow the embedding until the circulant matrix is non-negative
            # definite (up to floating-point noise).
            if eigenvalues.min() >= -1e-10 * max(eigenvalues.max(), 1.0):
                break
            if m >= 2 ** 20:
                break
            m *= 2
        eigenvalues = np.maximum(eigenvalues, 0.0)
        noise = self.rng.normal(size=m) + 1j * self.rng.normal(size=m)
        # noise components have E|z|^2 = 2, so sqrt(eig / m) yields the exact
        # circulant covariance c (variance r(0)).
        fgn = np.real(np.fft.fft(np.sqrt(eigenvalues / m) * noise))[:n]
        return fgn

    def _cholesky_fbm_increments(self, t: np.ndarray) -> np.ndarray:
        """Exact fBM increments on an irregular grid via the covariance matrix."""
        h2 = 2.0 * self.hurst
        sigma2 = self.parameters.diffusion ** 2
        starts = t[:-1]
        ends = t[1:]
        cov = 0.5 * sigma2 * (
            np.abs(ends[:, None] - starts[None, :]) ** h2
            + np.abs(starts[:, None] - ends[None, :]) ** h2
            - np.abs(ends[:, None] - ends[None, :]) ** h2
            - np.abs(starts[:, None] - starts[None, :]) ** h2
        )
        cov = 0.5 * (cov + cov.T)
        n = len(starts)
        jitter = 0.0
        for _ in range(6):
            try:
                factor = np.linalg.cholesky(cov + jitter * np.eye(n))
                return factor @ self.rng.normal(size=n)
            except np.linalg.LinAlgError:
                jitter = max(1e-12, jitter * 10.0)
        # Last resort for numerically singular covariance: independent draws
        # with the correct marginal scale.
        return np.sqrt(np.maximum(np.diag(cov), 0.0)) * self.rng.normal(size=n)
    
    def log_likelihood(self, data: np.ndarray, dt: float) -> float:
        """Compute log-likelihood for fractional Brownian motion.

        The multivariate normal likelihood is evaluated on the fBM
        **increments** ``np.diff(data)``, with mean ``drift * dt`` and the
        increment covariance

        ``Cov(i, j) = 0.5 * diffusion**2 * (|e_i - s_j|**(2H) +
        |s_i - e_j|**(2H) - |e_i - e_j|**(2H) - |s_i - s_j|**(2H))``

        where ``s_i = i * dt`` and ``e_i = (i + 1) * dt``. Every increment has
        the same marginal variance ``diffusion**2 * dt**(2H)``.
        """
        increments = np.diff(data)
        n = len(increments)
        if n == 0:
            return 0.0

        h2 = 2.0 * self.hurst
        sigma2 = self.parameters.diffusion ** 2
        starts = np.arange(n, dtype=float) * dt
        ends = starts + dt
        cov_matrix = 0.5 * sigma2 * (
            np.abs(ends[:, None] - starts[None, :]) ** h2
            + np.abs(starts[:, None] - ends[None, :]) ** h2
            - np.abs(ends[:, None] - ends[None, :]) ** h2
            - np.abs(starts[:, None] - starts[None, :]) ** h2
        )
        cov_matrix = 0.5 * (cov_matrix + cov_matrix.T)

        try:
            # Multivariate normal log-likelihood
            sign, logdet = np.linalg.slogdet(cov_matrix)
            if sign <= 0:
                return -np.inf
            inv_cov = np.linalg.inv(cov_matrix)
            residuals = increments - self.parameters.drift * dt
            ll = -0.5 * (n * np.log(2 * np.pi) + logdet +
                         residuals @ inv_cov @ residuals)
            return float(ll)
        except np.linalg.LinAlgError:
            return -np.inf
    
    def estimate_parameters(self, data: np.ndarray, dt: float) -> ModelParameters:
        """Estimate parameters including Hurst exponent."""
        increments = np.diff(data)
        
        # Estimate drift
        drift = np.mean(increments) / dt if len(increments) > 0 else 0.0
        
        # Estimate Hurst parameter using variance method
        # Var[X(t)] = sigma^2 * t^(2H)
        if len(data) > 10:
            lags = np.arange(1, min(len(data) // 2, 20))
            variances = np.array([np.var(data[lag:] - data[:-lag]) for lag in lags])
            # Keep (lag, var) pairs aligned: only drop lags whose variance is
            # zero, never rebuild the lag axis from the surviving count.
            positive = variances > 0
            lags_kept = lags[positive]
            vars_kept = variances[positive]

            if len(vars_kept) > 2:
                # Fit log-log relationship
                log_lags = np.log(lags_kept * dt)
                log_vars = np.log(vars_kept)

                # Remove inf/nan values
                valid = np.isfinite(log_lags) & np.isfinite(log_vars)
                if np.sum(valid) > 2:
                    hurst_est = np.polyfit(log_lags[valid], log_vars[valid], 1)[0] / 2
                    self.hurst = np.clip(hurst_est, 0.1, 0.9)

        # Estimate diffusion coefficient (std-scale: Var[increment]
        # = diffusion^2 * dt^(2H))
        var_increments = np.var(increments) if len(increments) > 0 else 1.0
        diffusion = max(np.sqrt(var_increments) / (dt ** self.hurst), 1e-6)

        return ModelParameters(drift=drift, diffusion=diffusion)

class CoxIngersollRoss(StochasticProcess):
    """Cox-Ingersoll-Ross process for mean-reverting non-negative processes."""
    
    def __init__(self, parameters: ModelParameters, rng: Optional[np.random.Generator] = None):
        """Initialize CIR process."""
        super().__init__(parameters)
        self.process_name = "Cox-Ingersoll-Ross"
        self.rng = rng or np.random.default_rng()
    
    def simulate(self, x0: float, t: np.ndarray, n_paths: int = 1) -> np.ndarray:
        """Simulate CIR process using Euler-Maruyama scheme."""
        dt = np.diff(t)
        n_steps = len(t) - 1
        paths = np.zeros((n_paths, len(t)))
        paths[:, 0] = max(x0, 0.001)  # Ensure positive initial value
        
        for i in range(n_paths):
            x = paths[i, 0]
            for j in range(n_steps):
                # CIR dynamics: dx = kappa(theta - x)dt + sigma * sqrt(x) * dW
                drift_term = self.parameters.reversion_speed * (
                    self.parameters.equilibrium - x) * dt[j]
                diffusion_term = self.parameters.diffusion * np.sqrt(max(x, 0)) * np.sqrt(dt[j]) * self.rng.normal()
                
                x = max(x + drift_term + diffusion_term, 0.001)  # Ensure positivity
                paths[i, j + 1] = x
        
        return paths
    
    def log_likelihood(self, data: np.ndarray, dt: float) -> float:
        """Compute log-likelihood for CIR process."""
        increments = np.diff(data)
        ll = 0.0
        
        for i in range(len(increments)):
            x = data[i]
            dx = increments[i]
            
            # Expected increment
            expected_dx = self.parameters.reversion_speed * (
                self.parameters.equilibrium - x) * dt
            
            # Variance of increment
            var_dx = self.parameters.diffusion ** 2 * max(x, 0.001) * dt
            
            # Normal approximation for likelihood
            ll += -0.5 * np.log(2 * np.pi * var_dx) - 0.5 * ((dx - expected_dx) ** 2) / var_dx
        
        return ll
    
    def estimate_parameters(self, data: np.ndarray, dt: float) -> ModelParameters:
        """Estimate CIR parameters using moment matching."""
        # Calculate sample moments
        mean_x = np.mean(data)
        var_x = np.var(data)
        
        # Estimate equilibrium level
        equilibrium = mean_x
        
        # Estimate reversion speed using autocorrelation
        if len(data) > 2:
            autocorr = np.corrcoef(data[:-1], data[1:])[0, 1]
            reversion_speed = -np.log(max(autocorr, 0.01)) / dt
        else:
            reversion_speed = 1.0
        
        # Estimate diffusion coefficient
        # Var(X) ≈ sigma^2 * theta / (2*kappa)
        diffusion = np.sqrt(2 * reversion_speed * var_x / max(equilibrium, 0.001))
        
        return ModelParameters(
            equilibrium=equilibrium,
            reversion_speed=max(reversion_speed, 0.01),
            diffusion=max(diffusion, 0.01)
        )


class LevyProcess(StochasticProcess):
    """Levy process with independent increments and infinite divisibility."""
    
    def __init__(self, parameters: ModelParameters, levy_alpha: float = 1.5, levy_beta: float = 0.0,
                 rng: Optional[np.random.Generator] = None):
        """Initialize Levy process."""
        super().__init__(parameters)
        self.process_name = "Levy Process"
        self.rng = rng or np.random.default_rng()
        self.levy_alpha = levy_alpha  # Stability parameter (0 < alpha <= 2)
        self.levy_beta = levy_beta    # Skewness parameter (-1 <= beta <= 1)
    
    def simulate(self, x0: float, t: np.ndarray, n_paths: int = 1) -> np.ndarray:
        """Simulate Levy process using stable distribution increments."""
        dt = np.diff(t)
        n_steps = len(t) - 1
        paths = np.zeros((n_paths, len(t)))
        paths[:, 0] = x0
        
        for i in range(n_paths):
            x = x0
            for j in range(n_steps):
                # Generate stable distribution increment
                increment = self._stable_increment(dt[j])
                x += increment
                paths[i, j + 1] = x
        
        return paths
    
    def _stable_increment(self, dt: float) -> float:
        """Generate increment from stable distribution."""
        # Chambers-Mallows-Stuck method for stable distribution
        alpha = self.levy_alpha
        beta = self.levy_beta
        
        # Generate uniform and exponential random variables
        u = self.rng.uniform(-np.pi / 2, np.pi / 2)
        w = self.rng.exponential(1.0)
        
        if alpha == 1:
            # Cauchy case
            s = np.tan(u)
        else:
            # General case
            b = np.arctan(beta * np.tan(np.pi * alpha / 2)) / alpha
            s = ((np.sin(alpha * (u + b)) / (np.cos(u) ** (1 / alpha))) * 
                 ((np.cos(u - alpha * (u + b)) / w) ** ((1 - alpha) / alpha)))
        
        # Scale by time and parameters
        return self.parameters.drift * dt + self.parameters.diffusion * (dt ** (1 / alpha)) * s
    
    def log_likelihood(self, data: np.ndarray, dt: float) -> float:
        """Compute the log-likelihood of a Levy process.

        Increments are evaluated under the alpha-stable law that
        :meth:`simulate` draws from: ``S_alpha(1, beta, 0)`` in the S1
        parameterization, shifted by ``drift * dt`` and scaled by
        ``diffusion * dt**(1/alpha)``. This is the same ``dt**(1/alpha)``
        convention as :meth:`_stable_increment` and
        :meth:`estimate_parameters` (never a Gaussian ``sqrt(dt)`` scale).
        """
        increments = np.diff(data)
        if len(increments) == 0:
            return 0.0

        alpha = float(self.levy_alpha)
        beta = float(self.levy_beta)
        scale = self.parameters.diffusion * (dt ** (1.0 / alpha))
        if not np.isfinite(scale) or scale <= 0:
            return -np.inf

        logpdf = stats.levy_stable.logpdf(
            increments, alpha, beta,
            loc=self.parameters.drift * dt, scale=scale
        )
        return float(np.sum(logpdf))
    
    def estimate_parameters(self, data: np.ndarray, dt: float) -> ModelParameters:
        """Estimate Levy process parameters.

        The scale convention matches :meth:`simulate`: stable increments have
        scale ``diffusion * dt**(1/alpha)`` (NOT a Gaussian ``sqrt(dt)``
        scaling), with the stable scale recovered from the increment MAD
        through the alpha-dependent quantile of the unit stable law.
        """
        increments = np.diff(data)
        
        # Estimate drift
        drift = np.mean(increments) / dt
        
        # Median absolute deviation of the increments (scale proxy)
        mad = np.median(np.abs(increments - np.median(increments)))
        
        # Estimate stability parameter via the empirical characteristic
        # function: for alpha-stable increments |phi(t)| = exp(-c * t^alpha),
        # so alpha is the slope of log(-log|phi(t)|) against log(t). Unlike a
        # log-log variance regression — which diverges for alpha < 2 because
        # stable increments have infinite theoretical variance — this remains
        # valid across the full stability range.
        if len(increments) > 10:
            centered = increments - np.median(increments)
            robust_scale = max(mad / 0.6745, 1e-12)
            # Probe frequencies where the empirical CF is informative
            # (|phi| safely inside (0, 1)).
            t_grid = np.linspace(0.2, 4.0, 24) / robust_scale
            phi = np.array([np.mean(np.exp(1j * t * centered)) for t in t_grid])
            abs_phi = np.abs(phi)
            usable = (abs_phi > 1e-3) & (abs_phi < 0.999)
            if np.sum(usable) > 2:
                log_t = np.log(t_grid[usable])
                log_tail = np.log(-np.log(abs_phi[usable]))
                finite = np.isfinite(log_t) & np.isfinite(log_tail)
                if np.sum(finite) > 2:
                    alpha_est = np.polyfit(log_t[finite], log_tail[finite], 1)[0]
                    self.levy_alpha = float(np.clip(alpha_est, 0.5, 2.0))

        alpha = float(np.clip(self.levy_alpha, 1e-3, 2.0))
        mad_scale = self._stable_mad_scale(alpha, self.levy_beta)
        diffusion = mad / (mad_scale * dt ** (1.0 / alpha)) if mad_scale > 0 else mad

        return ModelParameters(drift=drift, diffusion=diffusion)

    @staticmethod
    def _stable_mad_scale(alpha: float, beta: float) -> float:
        """MAD of the unit-scale standard stable law S_alpha(1, beta, 0).

        ``simulate`` draws S_alpha with characteristic function
        ``exp(-|t|^alpha)`` and multiplies it by ``diffusion * dt**(1/alpha)``,
        so dividing the observed MAD by this factor and by
        ``dt**(1/alpha)`` recovers ``diffusion``.
        """
        try:
            if abs(beta) < 1e-8:
                # Symmetric: MAD = 75th percentile of the centered law.
                return float(stats.levy_stable.ppf(0.75, alpha, 0.0))
            median = float(stats.levy_stable.ppf(0.5, alpha, beta))
            def gap(q):
                lo = float(stats.levy_stable.cdf(median - q, alpha, beta))
                hi = float(stats.levy_stable.cdf(median + q, alpha, beta))
                return (hi - lo) - 0.5
            return float(optimize.brentq(gap, 1e-6, 100.0))
        except Exception:
            return 0.6745


class _RestrictedUnpickler(pickle.Unpickler):
    """Unpickler limited to model classes and safe serialization helpers."""

    _ALLOWED_MODULE_PREFIXES = (
        "evojump.jumprope",
        "numpy",
        "builtins",
        "copyreg",
        "collections",
    )

    def find_class(self, module: str, name: str) -> object:
        allowed = any(
            module == prefix or module.startswith(prefix + ".")
            for prefix in self._ALLOWED_MODULE_PREFIXES
        )
        if not allowed or (module == "builtins" and name in {"eval", "exec", "compile", "open", "getattr", "setattr", "delattr", "__import__"}):
            raise pickle.UnpicklingError(f"disallowed pickle global: {module}.{name}")
        return super().find_class(module, name)


class JumpRope:
    """Main class for jump-diffusion modeling."""

    def __init__(self,
                 stochastic_process: StochasticProcess,
                 time_points: np.ndarray,
                 initial_conditions: Optional[Dict[str, float]] = None):
        """Initialize JumpRope model."""
        self.stochastic_process = stochastic_process
        self.time_points = time_points
        self.initial_conditions = initial_conditions or {}
        self.fitted_parameters: Optional[ModelParameters] = None
        self.trajectories: Optional[np.ndarray] = None

        logger.info(f"Initialized JumpRope with {stochastic_process.process_name}")

    @classmethod
    def fit(cls,
            data_core,
            model_type: str = 'jump-diffusion',
            time_points: Optional[np.ndarray] = None,
            rng: Optional[np.random.Generator] = None,
            seed: Optional[int] = None,
            **kwargs) -> 'JumpRope':
        """
        Fit stochastic process model to data.

        Parameters:
            data_core: DataCore instance with training data
            model_type: Type of stochastic process ('jump-diffusion', 'ornstein-uhlenbeck', 'compound-poisson')
            time_points: Optional time points for evaluation
            **kwargs: Additional model parameters

        Returns:
            Fitted JumpRope instance

        Notes:
            Each time series is fitted using the mean step of its own observed
            timestamps (not the union grid across series). The one-step
            estimators assume approximately uniform sampling within a series;
            strongly irregular sampling is only approximated by that mean step.
        """
        logger.info(f"Fitting {model_type} model to data")

        if not any(len(ts.data) > 0 for ts in data_core.time_series_data):
            raise ValueError("Cannot fit model: all time series data are empty")

        # Determine time points
        if time_points is None:
            all_time_points = []
            for ts in data_core.time_series_data:
                all_time_points.extend(ts.time_points)
            time_points = np.sort(np.unique(all_time_points))

        # Extract model-specific parameters
        hurst = kwargs.pop('hurst', 0.7)
        levy_alpha = kwargs.pop('levy_alpha', 1.5)
        levy_beta = kwargs.pop('levy_beta', 0.0)
        
        # Create initial parameters with remaining kwargs
        initial_params = ModelParameters(**kwargs)

        # Shared generator for reproducibility
        generator = rng if rng is not None else (
            np.random.default_rng(seed) if seed is not None else np.random.default_rng())

        # Select and initialize stochastic process
        if model_type == 'ornstein-uhlenbeck':
            stochastic_process = OrnsteinUhlenbeckJump(initial_params, rng=generator)
        elif model_type == 'geometric-jump-diffusion':
            stochastic_process = GeometricJumpDiffusion(initial_params, rng=generator)
        elif model_type == 'compound-poisson':
            stochastic_process = CompoundPoisson(initial_params, rng=generator)
        elif model_type == 'fractional-brownian':
            stochastic_process = FractionalBrownianMotion(initial_params, hurst=hurst, rng=generator)
        elif model_type == 'cir':
            stochastic_process = CoxIngersollRoss(initial_params, rng=generator)
        elif model_type == 'levy':
            stochastic_process = LevyProcess(initial_params, levy_alpha=levy_alpha, levy_beta=levy_beta, rng=generator)
        else:  # Default to jump-diffusion (Ornstein-Uhlenbeck with jumps)
            stochastic_process = OrnsteinUhlenbeckJump(initial_params, rng=generator)

        # Create JumpRope instance
        model = cls(stochastic_process, time_points)

        # Fit parameters to each time series
        fitted_params_list = []
        for ts in data_core.time_series_data:
            # Get phenotype data for each time point that this series actually
            # observed, keeping the matching timestamps. The step size for the
            # series is therefore derived from its own sampling, not from the
            # union grid (which averaged dt across incompatible schedules).
            phenotype_data = []
            observed_times = []
            for t in time_points:
                if t in ts.data[ts.time_column].values:
                    row = ts.data[ts.data[ts.time_column] == t]
                    if not row.empty:
                        # Give each observation equal weight at this time point.
                        avg_phenotype = row[ts.phenotype_columns].mean(axis=1).mean()
                        phenotype_data.append(avg_phenotype)
                        observed_times.append(float(t))

            if len(phenotype_data) >= 2:
                # Interim uniform-grid contract: estimators take one scalar dt
                # per series, so use the mean step of the series' own observed
                # timestamps. Strongly irregular series still need regularized
                # (or per-step dt) estimation to avoid bias.
                dt = float(np.mean(np.diff(observed_times)))
                if dt > 0:
                    fitted_params = stochastic_process.estimate_parameters(
                        np.array(phenotype_data), dt
                    )
                    fitted_params_list.append(fitted_params)

        # Aggregate parameters across time series
        if fitted_params_list:
            model.fitted_parameters = cls._aggregate_parameters(fitted_params_list)
        else:
            model.fitted_parameters = initial_params

        logger.info("Model fitting completed")
        return model

    @staticmethod
    def _aggregate_parameters(param_list: List[ModelParameters]) -> ModelParameters:
        """Aggregate parameters across multiple fits."""
        # Simple averaging of parameters
        n_params = len(param_list)
        aggregated = ModelParameters()

        aggregated.drift = np.mean([p.drift for p in param_list])
        aggregated.diffusion = np.mean([p.diffusion for p in param_list])
        aggregated.jump_intensity = np.mean([p.jump_intensity for p in param_list])
        aggregated.jump_mean = np.mean([p.jump_mean for p in param_list])
        aggregated.jump_std = np.mean([p.jump_std for p in param_list])
        aggregated.equilibrium = np.mean([p.equilibrium for p in param_list])
        aggregated.reversion_speed = np.mean([p.reversion_speed for p in param_list])

        return aggregated

    def generate_trajectories(self, n_samples: int = 100, x0: Optional[float] = None,
                              seed: Optional[int] = None) -> np.ndarray:
        """Generate sample trajectories from the fitted model."""
        if self.fitted_parameters is None:
            # Unfitted model: simulate directly from the process's own
            # parameters (documented contract for prior-configuration runs).
            if hasattr(self.stochastic_process, 'parameters'):
                self.fitted_parameters = self.stochastic_process.parameters
            else:
                raise ValueError(
                    "Model parameters not fitted. Call fit() first.")

        if seed is not None and hasattr(self.stochastic_process, 'rng'):
            self.stochastic_process.rng = np.random.default_rng(seed)

        if x0 is None:
            # Use mean of initial conditions or 0
            x0 = self.initial_conditions.get('x0', 0.0)

        logger.info(f"Generating {n_samples} trajectories")

        # Update stochastic process with fitted parameters
        self.stochastic_process.parameters = self.fitted_parameters

        # Generate trajectories
        trajectories = self.stochastic_process.simulate(x0, self.time_points, n_samples)

        self.trajectories = trajectories
        logger.info("Trajectory generation completed")

        return trajectories

    def compute_cross_sections(self, time_point_idx: int) -> np.ndarray:
        """Compute cross-sectional distribution at a specific time point."""
        if self.trajectories is None:
            raise ValueError("No trajectories available. Call generate_trajectories() first.")

        return self.trajectories[:, time_point_idx]

    def estimate_jump_times(self, threshold_multiplier: float = 5.0) -> List[float]:
        """Estimate times of developmental jumps.

        A step is flagged as a potential jump when its absolute increment
        exceeds ``median + threshold_multiplier * 1.4826 * MAD`` of all
        increments pooled across trajectories — an absolute robust-scale
        threshold, so pure-diffusion paths produce (almost) no false
        positives instead of the ~5% guaranteed by a per-path percentile.
        """
        if self.trajectories is None:
            raise ValueError("No trajectories available. Call generate_trajectories() first.")

        # Robust absolute threshold from all increments across paths
        all_differences = np.abs(np.diff(self.trajectories, axis=1)).ravel()
        med = np.median(all_differences)
        mad = np.median(np.abs(all_differences - med))
        scale = 1.4826 * mad
        if scale <= 0:
            scale = np.std(all_differences)
        if scale <= 0:
            # Degenerate (all increments identical): nothing can exceed the
            # center, so there is no evidence of any jump.
            logger.info("Estimated 0 potential jump times")
            return []
        threshold = med + threshold_multiplier * scale

        jump_times = []
        for i in range(self.trajectories.shape[0]):
            trajectory = self.trajectories[i, :]
            differences = np.abs(np.diff(trajectory))

            # Find large differences (potential jumps)
            jump_indices = np.where(differences > threshold)[0]

            if len(jump_indices) > 0:
                jump_time_points = self.time_points[jump_indices]
                jump_times.extend(jump_time_points.tolist())

        # Remove duplicates and sort
        jump_times = sorted(list(set(jump_times)))
        logger.info(f"Estimated {len(jump_times)} potential jump times")

        return jump_times

    def save(self, file_path: Path) -> None:
        """Save model to file (pickle format).

        Caveats:
            - Pickle is a Python-specific, version-sensitive format: models
              saved with one version of this code may fail to load, or load
              with silently broken internals, after ModelParameters or
              StochasticProcess layouts change. Re-fit and re-save models
              after upgrading.
            - NEVER load pickle files from untrusted sources: unpickling
              executes arbitrary code embedded in the file.
        """
        with open(file_path, 'wb') as f:
            pickle.dump(self, f)
        logger.info(f"Model saved to {file_path}")

    @classmethod
    def load(cls, file_path: Path) -> 'JumpRope':
        """Load a model from a pickle file written by :meth:`save`.

        Loading uses a restricted unpickler that only permits JumpRope's own
        classes and the NumPy/builtin helpers present in a legitimate
        checkpoint. Files that request arbitrary globals or callables are
        refused instead of executing code.

        Caveat: pickle files are still not portable across code versions; see
        the caveats in :meth:`save`.
        """
        with open(file_path, 'rb') as f:
            model = _RestrictedUnpickler(f).load()
        if not isinstance(model, JumpRope):
            raise pickle.UnpicklingError("checkpoint does not contain a JumpRope model")
        logger.info(f"Model loaded from {file_path}")
        return model


