# Massive Stars at Extreme Heights above the Galactic Plane
 This repository contains scripts, datasets, and figures related to research on massive stars at extreme heights above the Galactic plane. The research began as a Master's thesis research, and will be continued after by me, R. G. R. Ruppert.

![Fig 1. A Hertzsprung-Russell diagram of all ALS III stars (purple) as well as highlighted XGLOs, color coded to their respective spectral type. All stars are corrected for interstellar extinction and projected in the same manner as in [Pantaleoni Gonzalez et al. (2025)](https://doi.org/10.1093/mnras/staf1409), with 10kK and 20kK extinction tracks, the ZAMS line, and isochrones of solar metallicity included (dashed red lines). Markings on the extinction tracks correspond to A~V~ = 0, 2, 4, 6, and 8 mag.](Figures/HRD_and_Types_corrected.pdf)

## candidateFinder.py
 This file is the first of two main files in this research, using the positional and kinematic measurements to convert to physical distances and speeds in 3D space. From this file, the first csv datafile 'XGLOs_details.csv' is written, containing all measured values on the 90 XGLOs from the ALS III catalogue and measured Gaia DR3 RVs, as well as the spectral type and any peculiar properties from SIMBAD and calculated properties, like peculiar velocities corrected for differential Galactic rotation and LSR motion, NIR-method and dustmap method extinctions, isochrone fitted age from both methods, and a BONNSAI age if available.
 
## traceBackXGLOs.py
 This file is the second main file, using the previously made 'XGLOs_details.csv' and the Galactic potential to trace back the trajectories to the Galactic plane, and saving this travel time (ToF), along with peculiar ejection velocity, ejection location and Galactocentric ejection radius in the file 'XGLOs_details_additions.csv'.
 
## MC storage files
 Files storing Monte Carlo sampled simulation results are stored in MC_*.csv files, with ages from isochrone fitted to uncorrected photometry stored in *=AgeSamples, ages from isochrone fitted to photometry corrected for 2MASS J-H excess NIR extinction in *=_correctedAV_2MASS_customAV, and corrected for dustmap extinction in *=_corrected_sfdmap2. The Monte Carlo sampled trajectories of these stars stored in *=TraceBackSamples. Due to the filesize, this file has been split up into 3 sections in order to be able to upload them (< 100 MB).

![Fig 2. The difference in age estimations and their respective ToFs, with datapoints color coded to spectral type. The blue region represent ejection at birth, where the age estimation roughly equals the respective ToF, the green region represents 'post-birth' ejection stars, stars which were ejected > 20 Myr after formation, and the red region represents 'pre-birth' ejected stars, stars which have been ejected < 20 Myr before formation, which is impossible. The red histogram on the left shows that the bulk of the population is distributed around age - ToF = 0, i.e. that the star is as old as how long it has been traveling. 61 out of 90 XGLOs are located in this blue region where ages are approximately equal within uncertainties, with the mode of the distribution near -4 Myr. 12 XGLOs do not approach age = ToF within their 1-σ uncertainties. The magnitude of the uncertainty is foremost dominated by the uncertainty on 2MASS photometry.](Figures/ageDifference.pdf)

## XGLO Figure
 The files also include figures of the research, like a video of a simulation of XGLO trajectories over time, spatial distributions, and other figures also seen in the paper that is being written about this research.

![Fig 3. A mosaic of all XGLO positions (blue dot), trajectories, along with the most likely origin location (green cross), 1-σ, 2-σ, and 3σ confidence regions (blue, orange, and red, respectively) based on KDEs from ~7300 MC samples, and with a grid with a size of 5x5 kpc. Black dashed rings are drawn at Galactocentric radii of 3, 8, and 20 kpc. Trajectories are integrated in the galpy MWPotential2014 potential. The availability of radial velocities (65 of 90) is shown in Table A.3 in Appendix A.](Figures/XGLO_MOSAIC.png)

![Fig 4. A panel of 3 frames from a video found [here](https://github.com/Rem3663/Massive-Stars-at-Extreme-Heights-above-the-Galactic-Plane/blob/main/Figures/3D_track_XGLO.mp4}) of combined trajectory simulations over time, showing positions of XGLOs (yellow), their trajectories from the Galactic plane (navy) Sgr A* (black star), the Sun (black), rings at Galactocentric radii of 3, 8 and 20 kpc (black), and spiral arm models (purple) from [Reid et al. (2019)](https://doi.org/10.3847/1538-4357/ab4a11), shown at times t-55.7 Myr, t-27.4 Myr and t-0.0 Myr back in time.](Figures/panel.pdf)

## Other
 There are a number of other csv files here, all containing info on the XGLOs in question, like BONNSAI_results.csv, storing the masses and ages (if available) of XGLOs, and gaiaData_RV.csv, storing a DR3 query result on radial velocities of all XGLOs in available.
 
![Fig 5. A top-down XY spatial distribution of all ALS III stars (small) and XGLOs (large), color coded to planar elevation, above (red dots) and below (blue squared), with positional errors for XGLOs, with added spiral arm models [(Reid et al. 2019)](https://doi.org/10.3847/1538-4357/ab4a11). Angles in the figure denote the Galactic latitudes toward that direction. Note that 80\% of XGLOs lie within the solar circle.](Figures/SpatialDistr_MAP.pdf)

##
## Used packages
 Used python packages include:
 - [numpy](https://numpy.org/) (Harris, C. R., et al. 2020, [Nature, 585, 357])(https://doi.org/10.1038/s41586-020-2649-2)
 - [matplotlib](https://matplotlib.org/) [(Hunter, J. D. 2007, [MCSE, 9, 90])(https://doi.org/10.1109/MCSE.2007.55)
 - [astropy](https://www.astropy.org/) (The Astropy Collaboration et al. 2022, [ApJ, 935, 167])(https://doi.org/10.3847/1538-4357/ac7c74)
 - [astroquery](https://docs.astropy.org/projects/astroquery/en/latest/) (Ginsburg, A., et al. 2019, [AJ, 157, 98])(https://doi.org/10.3847/1538-3881/aafc33)
 - [scipy](https://scipy.org/) (Virtanen, P., et al. 2020, [Nat Methods, 17, 261])(https://doi.org/10.1038/s41592-019-0686-2)
 - [SpiralMap](https://pypi.org/project/SpiralMap/) (Prusty, A. K. & Khanna, S. 2026, [arXiv e-print, 2506.11383 [astro-ph.IM]])(https://doi.org/10.48550/arXiv.2506.11383)
 - dustmaps;
 * [old (2D)](https://pypi.org/project/sfdmap2/}) (Schlegel, D. J., et al. 1998, [ApJ, 500, 525])(https://doi.org/10.1086/305772)
 * and [new (3D)](https://pypi.org/project/mwdust/1.1/) (Bovy, J., et al. 2016, [ApJ, 818, 130])(https://doi.org/10.3847/0004-637X/818/2/130)
 - [galpy](https://www.galpy.org/) (Bovy, J. 2015, [ApJS, 216, 29])(https://doi.org/10.1088/0067-0049/216/2/29)
 
 
 
 
 
 