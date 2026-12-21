# EvoJump API guide

Use the [Sphinx API reference](../api_reference.rst) for signatures and class
members. The [Sphinx quickstart](../quickstart.rst) shows the numerical
trajectory workflow. The [package metadata](../../pyproject.toml) declares
Python support (`>=3.11,<3.15`) and installs the `evojump-cli` entry point.

## Python interfaces

These entry points are available directly from `evojump`. The
[package exports](../../src/evojump/__init__.py) list the top-level names.

| Task | Entry points and behavior | Implementation |
|---|---|---|
| Load time-series data | `DataCore.load_from_csv` returns a `DataCore`. The default time column is `time`. `TimeSeriesData` and `MetadataManager` cover series data and metadata. | [datacore.py](../../src/evojump/datacore.py) |
| Work with simulated numerical paths | `JumpRope.fit` builds a model from a `DataCore`. `ModelParameters` holds process parameters. `generate_trajectories` returns and stores an array indexed by path and time, with an optional seed. | [jumprope.py](../../src/evojump/jumprope.py) |
| Summarize paths at one time | `LaserPlaneAnalyzer.analyze_cross_section` uses the nearest model grid time and returns a `CrossSectionResult` containing the distribution fit, moments, quantiles, and bootstrap intervals. Generate trajectories first. | [laserplane.py](../../src/evojump/laserplane.py) |
| Analyze time series | `AnalyticsEngine` takes a pandas DataFrame or a `DataCore`. `analyze_time_series` returns a `TimeSeriesResult` with trends, seasonality, change points, forecasts, and model-fit diagnostics. | [analytics_engine.py](../../src/evojump/analytics_engine.py) |
| Plot trajectories | `TrajectoryVisualizer` uses `PlotConfig`. `plot_trajectories` takes a model with generated trajectories and returns a Matplotlib figure by default or a Plotly figure with `interactive=True`. | [trajectory_visualizer.py](../../src/evojump/trajectory_visualizer.py) |

The package also exports `EvolutionSampler` and `PopulationStatistics`.
The Sphinx reference covers module-level interfaces such as
`evojump.jumprope.OrnsteinUhlenbeckJump` and
`evojump.trajectory_visualizer.AnimationController`. Use the documented
module paths for those names. Underscore-prefixed helpers are implementation
details.

## Command line

Use `evojump-cli --help` or `python -m evojump.cli --help` for the
installed parser's options. Both enter `evojump.cli.main`. For an actual
command invocation, its exit codes are 0 for success, 1 for processing
failure, and 2 for usage error. [CLI source](../../src/evojump/cli.py)
