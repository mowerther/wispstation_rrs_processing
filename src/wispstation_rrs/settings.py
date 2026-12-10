"""Settings of a run, shared by the batch processing and the command line."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Settings:
    """Settings of a run. The criteria and windows default to the settings of the paper.

    threec          3C implementation, ``jax`` (Werther) or ``o25`` (Pitarch)
    threec_options  keyword options of the implementation (see ``wispstation_rrs.threec``)
    window_min      matchup window around an overpass (minutes)
    illum_window_min
                    window of the illumination MAPE around an overpass or a measurement (minutes)
    context_min     measurements within this time of an overpass are listed in the pairs table
                    (at least the matchup window)
    rh, water_temp, pressure
                    defaults for measurements without a meteo row (pressure None: barometric
                    pressure at the station altitude)
    meteo_tolerance_min
                    a measurement takes the nearest meteo row within this time (minutes)
    sensors         sensors of the band Rrs (None: every sensor with a band response file)
    min_coverage    minimum share of the band response covered by the spectrum
    qwip_max        limit of the absolute QWIP score
    mape_max        limit of the illumination MAPE (%)
    sza_max         limit of the solar zenith angle (None: no limit)
    fit             ``all`` measurements or only those in a matchup ``window``
    workers         number of worker processes of the 3C fits
    resume          take the 3C results of earlier runs from the cache
    plots           write the plots
    progress        show progress bars
    fixed_edmax_window
                    pool EdMax over 15 days each side of every date, as the paper processing.
                    False (default): a date with fewer than 15 days of data after it reaches
                    further back by the missing days
    """

    threec: str = "jax"
    threec_options: dict = field(default_factory=dict)
    window_min: float = 15.0
    illum_window_min: float = 15.0
    context_min: float = 60.0
    rh: float = 60.0
    water_temp: float = 20.0
    pressure: float | None = None
    meteo_tolerance_min: float = 90.0
    sensors: tuple | None = None
    min_coverage: float = 0.99
    qwip_max: float = 0.2
    mape_max: float = 20.0
    sza_max: float | None = None
    fit: str = "all"
    workers: int = 2
    resume: bool = True
    plots: bool = True
    progress: bool = True
    fixed_edmax_window: bool = False

    def illumination(self):
        """The :class:`~wispstation_rrs.qc.IlluminationSettings` that follow from these settings."""
        from .qc.illumination import IlluminationSettings

        return IlluminationSettings(overpass_window_min=float(self.illum_window_min),
                                    mape_threshold=float(self.mape_max),
                                    extend_before=not self.fixed_edmax_window)
