# Massive Stars at Extreme Heights above the Galactic Plane
 This repository contains scripts, datasets, and figures related to research on massive stars at extreme heights above the Galactic plane. The research began as a Master's thesis research, and will be continued after by me, R. G. R. Ruppert.

![Fig 1.](Figures/HRD_and_Types_corrected.pdf)

## candidateFinder.py
 This file is the first of two main files in this research, using the positional and kinematic measurements to convert to physical distances and speeds in 3D space. From this file, the first csv datafile 'XGLOs_details.csv' is written, containing all measured values on the 90 XGLOs from the ALS III catalogue and measured Gaia DR3 RVs, as well as the spectral type and any peculiar properties from SIMBAD and calculated properties, like peculiar velocities corrected for differential Galactic rotation and LSR motion, NIR-method and dustmap method extinctions, isochrone fitted age from both methods, and a BONNSAI age if available.
 
## traceBackXGLOs.py
 This file is the second main file, using the previously made 'XGLOs_details.csv' and the Galactic potential to trace back the trajectories to the Galactic plane, and saving this travel time (ToF), along with peculiar ejection velocity, ejection location and Galactocentric ejection radius in the file 'XGLOs_details_additions.csv'.
 
## MC storage files
 Files storing Monte Carlo sampled simulation results are stored in MC_*.csv files, with ages from isochrone fitted to uncorrected photometry stored in *=AgeSamples, ages from isochrone fitted to photometry corrected for 2MASS J-H excess NIR extinction in *=_correctedAV_2MASS_customAV, and corrected for dustmap extinction in *=_corrected_sfdmap2. The Monte Carlo sampled trajectories of these stars stored in *=TraceBackSamples. Due to the filesize, this file has been split up into 3 sections in order to be able to upload them (< 100 MB).

![Fig 2.](Figures/ageDifference.pdf)

## XGLO Figure
 The files also include figures of the research, like a video of a simulation of XGLO trajectories over time, spatial distributions, and other figures also seen in the paper that is being written about this research.

![Fig 3.](Figures/XGLO_MOSAIC.png)

![Fig 4.](Figures/panel.pdf)

## Other
 There are a number of other csv files here, all containing info on the XGLOs in question, like BONNSAI_results.csv, storing the masses and ages (if available) of XGLOs, and gaiaData_RV.csv, storing a DR3 query result on radial velocities of all XGLOs in available.
 
![Fig 5.](Figures/SpatialDistr_MAP.pdf)
