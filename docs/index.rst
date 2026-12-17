.. Alfred documentation master file, created by
   sphinx-quickstart on Mon Jan 12 13:51:36 2026.
   You can adapt this file completely to your liking, but it should at least
   contain the root `toctree` directive.



Alfred
======

``Alfred`` (the **A**\wesome **L**\ibrary **F**\or **R**\obust **E**\xoplanet **D**\etection) is a package designed for flexible, user-friendly 
exoplanet detection and characterization.

Key Features:

* Joint transit, radial velocity, and Gaia epoch astrometry fitting for arbitrary systems of exoplanets
* Simultaneous light curve detrending with Gaussian processes
* Optional simultaneous stellar SED fitting
* Flexible, user-defined priors
* Easy-to-understand initialization files, with tailored GUIs for each file
* Support for photometry and RVs from multiple instruments

At its core, ``Alfred`` is built around `batman <https://lkreidberg.github.io/batman/docs/html/index.html>`_
(for transit modelling), a small numerical solver for Kepler's equation (for RV and Gaia astrometry modeling), `isochrones <https://isochrones.readthedocs.io/en/latest/index.html#>`_ (for stellar modelling),
and MCMC fitting with `emcee <https://emcee.readthedocs.io/en/stable/>`_ or `zeus <https://zeus-mcmc.readthedocs.io/en/latest/index.html>`_. ``Alfred`` handles all the busy-work behind the scenes,
while ``batman`` and friends do all the heavy-lifting, allowing you to focus on the science.

If you find any bugs or want to request a feature, please create an issue on the GitHub `here <https://github.com/maxkroft/Alfred/issues>`_. If you are interested in contributing, please reach out to `Max <https://maxkroft.github.io/>`_.

Attribution
+++++++++++

* If you use ``Alfred`` in your work, please cite `Kroft et al. 2026 <https://iopscience.iop.org/article/10.3847/2515-5172/ae9165>`_.
* We also recommend citing the papers for whichever sampler you use:

  * ``emcee`` - `Foreman-Mackey et al. 2013 <https://ui.adsabs.harvard.edu/abs/2013PASP..125..306F/abstract>`_.
  * ``zeus`` - `Karamanis and Beutler 2020 <https://ui.adsabs.harvard.edu/abs/2020arXiv200206212K/abstract>`_ and `Karamanis, Beutler, and Peacock 2021 <https://ui.adsabs.harvard.edu/abs/2021MNRAS.508.3589K/abstract>`_.
  
* Additionally, if you do any transit fitting, please cite ``batman`` with `Kreidberg 2015 <https://ui.adsabs.harvard.edu/abs/2015PASP..127.1161K/abstract>`_.
* Finally, if you do any stellar fitting, please cite ``isochrones`` with `Morton 2015 <https://ui.adsabs.harvard.edu/abs/2015ascl.soft03010M/abstract>`_.

User Guide
++++++++++


.. toctree::
   :maxdepth: 2

   installation
   quickstart.ipynb
   tutorials
   api


Future Features Wishlist
++++++++++++++++++++++++

* Custom prior distributions
* Gaussian Process support in RV fitting
* Transit depth and duration variations
* Support for other limb darkening parameterizations
* More physically realistic TTV modeling

Changelog
+++++++++

**1.3.5 (2026-December-17)**

* Added secondary convergence diagnostic that helps when autocorrelation stagnates due to banana shaped covariances.
* Improved plotting with regards to linear parameters.
* Updated how Gaia files are loaded in, checking more flags.
* Minor bug fixes.

**1.3.4 (2026-December-15)**

* Fixed a critical bugs that crashed transit only fits.

**1.3.3 (2026-December-4)**

* Added adjustable thinning for flat samples as an option to fit.
* Astrometry + transit coupling through log(rhostar) parameter is no longer enforced, and is set through fit_rhostar in fit.
* Minor bug fixes.

**1.3.2 (2026-December-3)**

* Critical fix to loading an existing init star file to the GUI.

**1.3.1 (2026-December-3)**

* Update to better support standard Gaia DR4 epoch astrometry formatting for a single object.
* Improvements to astrometry plotting.

**1.3.0 (2026-November-18)**

* Now supports fitting Gaia DR4 epoch astrometry simultaneous with everything else!

   * Uses a cython compiled function based on Thiele-Innes elements to speed up the model, similar to the RV model.
   * Can read in epoch astrometry from the standard DR4 format, or a user defined table.
   * This means there is a new init_gaia file and Init_gaia GUI.
   * Produces two plots, one showing the along scan offset model that is directly fit, the other showing the on-sky orbit.
   * Note: when fitting Gaia astrometry with transit data, log(rhostar) and rstar are fit to anchor the two together, and log(a/rs) is not fit.

* New option to fit a single log(rhostar) for all transiting planets rather than individual log(a/rs).
* Linear parameters for RV and Gaia modeling are now computed with least squares, rather than sampled.

   * This includes systemic velocity and its derivatives, RV offsets, and RA* and Dec offsets and proper motion.
   * These can still have priors on them or be fixed to a specific value.

* Plots now show 100 random draws rather than error envelopes.
* Massive speed-up to importing ``alred``.
* Many other small changes and bug fixes to accomodate all this.

**1.2.1 (2026-November-01)**

* Fixed issue with zeus in requirements.

**1.2.0 (2026-September-08)**

* Added an alternative sampler, the ``zeus`` ensemble slice sampler.
* Changed fitting to stop automatically upon convergence, based on the autocorrelation time.
* Also added the option for fractional burn-ins rather than a set number of steps.
* No longer uses Gelman-Rubin statistics, as those are not technically valid for ensemble samplers.

**1.1.5 (2026-August-28)**

* Fixed critical typo in make results

**1.1.4 (2026-August-21)**

* Re-released so logo would appear on PyPi.

**1.1.3 (2026-August-21)**

* Some fixes to the GUIs on Windows 11. Updated the quickstart guide for the GUIs.

**1.1.2 (2026-August-19)**

* Added support for parallel MCMC sampling. Users can manually set the number of cores to use, or automatically determine the optimal number by setting the parallel option to 'auto' in the fit function.

**1.1.1 (2026-July-28)**

* Better handling of empty columns in init files.
* Added default rows for empty init files.
* Add units to the InitPriorsGUI.
* Updated how gamma and RV offsets are initialized, removed subtracting mean of RV data before fitting.

**1.1.0 (2026-July-23)**

* Added GUIs to replace init file text prompts on creation and editing. Each init file type has its own tailored GUI that can be brought up by calling the init file object.

**1.0.2 (2026-July-14)**

* Corrected typo that altered a/Rs derived quantities.

**1.0.1 (2026-June-23)**

* Bug fixes.

**1.0.0 (2026-June-10)**

* Initial release.