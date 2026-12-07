### Code by Rembrand Ruppert, BSc (now MSc)
### Master thesis 2025-2026, under prof. dr. Lex Kaper
### As well as the paper Ruppert & Kaper, 2026 (in prep.)
### Massive Stars at Extreme Heights above the Galactic Plane


# This code aims to read ALS3 and GAIA DR3 and SIMBAD data,
# finding outliers far from the galactic plane, and their peculiar velocities,
# corrected for galactic rotation and our LSR movement,
# after which details are stored for the outliers





# import things
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
import pandas as pd
from astropy.io import fits
from astroquery.gaia import Gaia
import astropy.units as u
from astropy.constants import G
from astropy.coordinates import SkyCoord, Galactocentric
from astroquery.gaia import Gaia
from tqdm import tqdm
from scipy.optimize import curve_fit
import csv
from scipy.stats import gaussian_kde
from scipy.interpolate import interpn, LinearNDInterpolator
import matplotlib.colors as colors
from matplotlib.colors import Normalize
import matplotlib.cm as cm
import os
import csv
from scipy import interpolate, stats
from astroquery.gaia import Gaia
from astroquery.simbad import Simbad
from galpy.util import conversion
from galpy.potential import NFWPotential, vcirc
from galpy.potential.mwpotentials import MWPotential2014, McMillan17
from galpy.orbit import Orbit
import SpiralMap as sp
from SpiralMap import polar_style
import time
from sfdmap2 import sfdmap
import extinction
import mwdust



#%%

#print("Hello world", np.pi)

# set parsec size in meters for future ease of use
pc = 30856775814913673 # [m]
deg = 1

# get basic galactic values for positions and sizes
MW_Radius = 30000/2 # https://imagine.gsfc.nasa.gov/features/cosmic/milkyway_info.html
Distance_SagA_Sun = 8277 # https://arxiv.org/pdf/2307.11821

# https://arxiv.org/pdf/1602.07702 for all below
GP_Thickness_Thin = 300
GP_Thickness_Thick = 900
Bulge_Thickness = 1500
Halo_Thickness = 282000
Sun_GP_Elevation = 25
b_c = -0.046 * deg
gamma_tilt = 0.13 * deg


### From the dataset obtained from;
#- https://gosc.cab.inta-csic.es/galactic-o-star-catalog -#
### UPDATED:
#- https://als.cab.inta-csic.es/als-description -#




def readALS3data(filename, ratioValue=None):
    # open data query
    dataset = fits.open(f'{filename}.fits')
    hedr = dataset[0].header
    data = dataset[1].data
    cols = dataset[1].columns
    
    # show all column names
    print(cols.names)
    
    # make lists to print
    names = data['GAIA'][0]
    print(f'Full ALS III dataset: {len(names)} entries')
    RAs = data['RA'][0]
    DECs = data['DEC'][0]
    PRLXs = data['PI'][0] # in mili arcsec
    e_PRLXs = data['SPI'][0]
    RUWE = data['RUWE'][0]
    DISTs = data['DMED'][0] # in parsec
    e_DISTs_min = data['SDM'][0]
    e_DISTs_plus = data['SDP'][0]
    LONGs = data['LONG'][0]
    LATs = data['LAT'][0]
    eLONGs = np.zeros(len(data['LONG'][0]))
    eLATs = np.zeros(len(data['LAT'][0]))
    Gmag = data['GCOR'][0]
    Gmag_err = data['SG'][0]
    Gmag_BP = data['BP'][0]
    Gmag_BP_err = data['SBP'][0]
    Gmag_RP = data['RP'][0]
    Gmag_RP_err = data['SRP'][0]
    Gmag_ABS = data['GABS'][0]
    Gmag_ABS_err = data['SGABS'][0]
    Jmag = data['J'][0]
    Jmag_err = data['SJ'][0]
    Hmag = data['H'][0]
    Hmag_err = data['SH'][0]
    Kmag = data['KS'][0]
    Kmag_err = data['SKS'][0]
    PM_long = data['PMLON'][0]
    PM_long_err = data['SPMLON'][0]
    PM_lat = data['PMLAT'][0]
    PM_lat_err = data['SPMLAT'][0]
    
    #print(names, len(names))
    
    # get a list of entries where distance is not known, == 0.0
    NoDistKnown = np.where(DISTs == 0)[0]
    NoGAIA_ID = np.where(names == '')[0]
    #print(NoDistKnown)
    
    # create distance mask,
    # distance known => True
    # and not known => False
    DistMask = np.ones(len(DISTs), dtype=bool)
    DistMask[NoDistKnown] = False
    # and add the name filter
    # set candidated without GAIA ID to False
    DistMask[NoGAIA_ID] = False
    
    #print(names[np.where(names == '566161042770823808')[0]])
    
    # update lists to where only entries are used where a distance is known
    d_updatedNames = names[DistMask,...]
    d_updatedRAs = RAs[DistMask,...]
    d_updatedDECs = DECs[DistMask,...]
    d_updatedPRLXs = PRLXs[DistMask,...]
    d_updatede_PRLXs = e_PRLXs[DistMask,...]
    d_updatedRUWE = RUWE[DistMask,...]
    d_updatedDISTs = DISTs[DistMask,...]
    d_updatede_DISTs_min = e_DISTs_min[DistMask,...]
    d_updatede_DISTs_plus = e_DISTs_plus[DistMask,...]
    d_updatedLONGs = LONGs[DistMask,...]
    d_updatedLATs = LATs[DistMask,...]
    d_updatede_LONGs = eLONGs[DistMask,...]
    d_updatede_LATs = eLATs[DistMask,...]
    d_updatedGmag = Gmag[DistMask,...]
    d_updatedGmag = Gmag[DistMask,...]
    d_updatedGmag_err = Gmag_err[DistMask,...]
    d_updatedGmag_BP = Gmag_BP[DistMask,...]
    d_updatedGmag_BP_err = Gmag_BP_err[DistMask,...]
    d_updatedGmag_RP = Gmag_RP[DistMask,...]
    d_updatedGmag_RP_err = Gmag_RP_err[DistMask,...]
    d_updatedGmag_ABS = Gmag_ABS[DistMask,...]
    d_updatedGmag_ABS_err = Gmag_ABS_err[DistMask,...]
    d_updatedJmag = Jmag[DistMask,...]
    d_updatedJmag_err = Jmag_err[DistMask,...]
    d_updatedHmag = Hmag[DistMask,...]
    d_updatedHmag_err = Hmag_err[DistMask,...]
    d_updatedKmag = Kmag[DistMask,...]
    d_updatedKmag_err = Kmag_err[DistMask,...]
    d_updatedPM_long = PM_long[DistMask,...]
    d_updatedPM_long_err = PM_long_err[DistMask,...]
    d_updatedPM_lat = PM_lat[DistMask,...]
    d_updatedPM_lat_err = PM_lat_err[DistMask,...]
    
    # new (extra) mask;
    # check the ratio between parallax and parallax error,
    # filter on a ratio of 5 and 10, and use this moving forward
    # ratio: parallax / parallax_err
    
    # get ratio
    prlxRatio = d_updatedPRLXs / d_updatede_PRLXs
    
    
    # now make a mask, with a specified cutoff (3, 5, 10, etc)
    # anything UNDER this value will be discarded
    
    # set default value of 5 if not specified
    if ratioValue == None:
        ratioValue = 5
    
    if ratioValue > 0:
        tooLowRatio = np.where(prlxRatio <= ratioValue)[0]
        
        # create distance mask,
        # distance known => True
        # and not known => False
        ratioMask = np.ones(len(d_updatedDISTs), dtype=bool)
        ratioMask[tooLowRatio] = False
    
    
        # now update lists again, this time using the ratio mask
        updatedNames = d_updatedNames[ratioMask,...]
        updatedRAs = d_updatedRAs[ratioMask,...]
        updatedDECs = d_updatedDECs[ratioMask,...]
        updatedPRLXs = d_updatedPRLXs[ratioMask,...]
        updatede_PRLXs = d_updatede_PRLXs[ratioMask,...]
        updatedRUWE = d_updatedRUWE[ratioMask,...]
        updatedDISTs = d_updatedDISTs[ratioMask,...]
        updatede_DISTs_min = d_updatede_DISTs_min[ratioMask,...]
        updatede_DISTs_plus = d_updatede_DISTs_plus[ratioMask,...]
        updatedLONGs = d_updatedLONGs[ratioMask,...]
        updatedLATs = d_updatedLATs[ratioMask,...]
        updatede_LONGs = d_updatede_LONGs[ratioMask,...]
        updatede_LATs = d_updatede_LATs[ratioMask,...]
        updatedGmag = d_updatedGmag[ratioMask,...]
        updatedGmag_err = d_updatedGmag_err[ratioMask,...]
        updatedGmag_BP = d_updatedGmag_BP[ratioMask,...]
        updatedGmag_BP_err = d_updatedGmag_BP_err[ratioMask,...]
        updatedGmag_RP = d_updatedGmag_RP[ratioMask,...]
        updatedGmag_RP_err = d_updatedGmag_RP_err[ratioMask,...]
        updatedGmag_ABS = d_updatedGmag_ABS[ratioMask,...]
        updatedGmag_ABS_err = d_updatedGmag_ABS_err[ratioMask,...]
        updatedJmag = d_updatedJmag[ratioMask,...]
        updatedJmag_err = d_updatedJmag_err[ratioMask,...]
        updatedHmag = d_updatedHmag[ratioMask,...]
        updatedHmag_err = d_updatedHmag_err[ratioMask,...]
        updatedKmag = d_updatedKmag[ratioMask,...]
        updatedKmag_err = d_updatedKmag_err[ratioMask,...]
        updatedPM_long = d_updatedPM_long[ratioMask,...]
        updatedPM_long_err = d_updatedPM_long_err[ratioMask,...]
        updatedPM_lat = d_updatedPM_lat[ratioMask,...]
        updatedPM_lat_err = d_updatedPM_lat_err[ratioMask,...]
    
    else:
        updatedNames = d_updatedNames
        updatedRAs = d_updatedRAs
        updatedDECs = d_updatedDECs
        updatedPRLXs = d_updatedPRLXs
        updatede_PRLXs = d_updatede_PRLXs
        updatedRUWE = d_updatedRUWE
        updatedDISTs = d_updatedDISTs
        updatede_DISTs_min = d_updatede_DISTs_min
        updatede_DISTs_plus = d_updatede_DISTs_plus
        updatedLONGs = d_updatedLONGs
        updatedLATs = d_updatedLATs
        updatede_LONGs = d_updatede_LONGs
        updatede_LATs = d_updatede_LATs
        updatedGmag = d_updatedGmag
        updatedGmag_err = d_updatedGmag_err
        updatedGmag_BP = d_updatedGmag_BP
        updatedGmag_BP_err = d_updatedGmag_BP_err
        updatedGmag_RP = d_updatedGmag_RP
        updatedGmag_RP_err = d_updatedGmag_RP_err
        updatedGmag_ABS = d_updatedGmag_ABS
        updatedGmag_ABS_err = d_updatedGmag_ABS_err
        updatedJmag = d_updatedJmag
        updatedJmag_err = d_updatedJmag_err
        updatedHmag = d_updatedHmag
        updatedHmag_err = d_updatedHmag_err
        updatedKmag = d_updatedKmag
        updatedKmag_err = d_updatedKmag_err
        updatedPM_long = d_updatedPM_long
        updatedPM_long_err = d_updatedPM_long_err
        updatedPM_lat = d_updatedPM_lat
        updatedPM_lat_err = d_updatedPM_lat_err
    
    
    # also, make an empty list for spectral types, to fill in at a later point
    updatedSpecTypes = np.array([None] * (len(updatedNames)))
    
    # close file to prevent memory leaks
    dataset.close()
    
    return updatedNames, updatedRAs, updatedDECs, updatedPRLXs, updatede_PRLXs, updatedRUWE, updatedDISTs, updatede_DISTs_min, updatede_DISTs_plus, updatedLONGs, updatedLATs, updatede_LONGs, updatede_LATs, updatedGmag, updatedGmag_err, updatedGmag_BP, updatedGmag_BP_err, updatedGmag_RP, updatedGmag_RP_err, updatedGmag_ABS, updatedGmag_ABS_err, updatedJmag, updatedJmag_err, updatedHmag, updatedHmag_err, updatedKmag, updatedKmag_err, updatedPM_long, updatedPM_long_err, updatedPM_lat, updatedPM_lat_err, updatedSpecTypes


ratioValue = 5
updatedNames, updatedRAs, updatedDECs, updatedPRLXs, updatede_PRLXs, updatedRUWE, updatedDISTs, updatede_DISTs_min, updatede_DISTs_plus, updatedLONGs, updatedLATs, updatede_LONGs, updatede_LATs, updatedGmag, updatedGmag_err, updatedGmag_BP, updatedGmag_BP_err, updatedGmag_RP, updatedGmag_RP_err, updatedGmag_ABS, updatedGmag_ABS_err, updatedJmag, updatedJmag_err, updatedHmag, updatedHmag_err, updatedKmag, updatedKmag_err, updatedPM_long, updatedPM_long_err, updatedPM_lat, updatedPM_lat_err, updatedSpecTypes = readALS3data('ALS3', ratioValue)


# plot all stars and use color to show how far away from us they are
'''
fig = plt.figure()
ax = fig.add_subplot(projection="aitoff")
plt.grid(True)
#plt.title("Distance to ALS III O-type stars", y=1.1)
ax.invert_xaxis()
plt.scatter(updatedLONGs, updatedLATs, c=updatedDISTs/1000, cmap='gnuplot', vmin=0,vmax=30, s=1, edgecolors='none')
plt.colorbar(location='bottom', aspect=50, label=r'd$_{med}$ [$kpc$]')
plt.xticks(size=4)
plt.yticks(size=4)
plt.savefig('Figures/candidateFinder/O_star_ALS3C_aitoff_distance.png', dpi=200)
plt.show()
#'''


# perform calculations to determine how high above the galactic plane all stars are
# begin with the distance list
# we know how far from the galactic center we are, and how high above/in the plane we are,
# so use that to determine the elevation for other stars
# use galactic latitude angle and distance
# to determine the actual distance from the galactic plane
PlaneElevation = updatedDISTs * np.abs(np.sin(np.radians(updatedLATs)))
PlaneElevation_nonABS = updatedDISTs * np.sin(np.radians(updatedLATs))
# and also get the errors on elevation
# z = a*b      ; (e_z/z)**2 = (e_a/a)**2 + (e_b/b)**2
# z = sin(a)   ; e_z = cos(a) * e_a
# z = a*sin(b) ; (e_z/z)**2 = (e_a/a)**2 + (cos(b)*e_b/sin(b))**2

PlaneElevatione_min = ((updatede_DISTs_min/updatedDISTs)**2 + (np.cos(np.radians(updatedLATs))*updatede_LATs/np.sin(np.radians(updatedLATs)))**2)**0.5 * PlaneElevation
PlaneElevatione_plus = ((updatede_DISTs_plus/updatedDISTs)**2 + (np.cos(np.radians(updatedLATs))*updatede_LATs/np.sin(np.radians(updatedLATs)))**2)**0.5 * PlaneElevation
#PlaneElevatione_min = updatede_DISTs_min * np.sin(np.radians(updatedLATs))
#PlaneElevatione_plus = updatede_DISTs_plus * np.sin(np.radians(updatedLATs))

# and take distance to star into account, so that a star 100 pc away with a 5 pc error (5/100)
# is weighed less heavily than a star 5 pc away with the same error (5/5 = 1)
# ratio wise, -> weight = err_d / d
errorRatio = updatedPRLXs / updatede_PRLXs

# correct longitudes to plot as all aitoff milky way maps
aitoff_LONGs = updatedLONGs * -1
aitoff_LONGs[aitoff_LONGs < -180] += 360


# EXTRA: get galactic coordinates of main constellations for a better view what stars are where
# (and also possibly single stars like polaris)
constNames = ['Andromeda', 'Aquarius', 'Aries', 'Hercules', 'Leo', 'Libra', 'LMC', 'Orion', 'Ursa Major', 'Polaris', 'Phoenix', 'SMC', 'Sextantis', 'Puppis']
constLONGs = [121, 52, 145, 57, 220, 345, 280, 205, 140, 123.28, 300, 303, 245, 252]
plottableConstLONGs = np.array(constLONGs) * -1
plottableConstLONGs[plottableConstLONGs < -180] += 360
contsLATs = [-21, -51, -35, 38, 58, 35, -34, -17, 56, 26.46, -71, -44, 44, -9]





"""

# test for when I set the error ratio cutoff to 0,
# what the distribution is of stars above the threshold altitude and their error ratios

plt.scatter(PlaneElevation, updatedPRLXs / updatede_PRLXs)
plt.hlines([1,3,5], xmin=0,xmax=10000, color='k')
plt.yscale('log')
plt.xlim(750,4000)
plt.ylim(0.1,100)
plt.text(2500, 20, '90 XGLOs, ratio > 5')
plt.text(2600, 3.4, '183 XGLOs, ratio > 3')
plt.text(2600, 1.5, '276 XGLOs, ratio > 1')
plt.text(2500, 0.3, '297 XGLOs, ratio > 0.1')
plt.xlabel(r'Z$_{GP}$ [pc]')
plt.ylabel(r'$\pi \; / \; \sigma_{\pi}$')
plt.savefig(f'Figures/candidateFinder/errRatioDist_alt.pdf', dpi=200)
plt.show()

# andjust as a function of distance, not planar elevation
plt.scatter(updatedDISTs/1000, updatedPRLXs / updatede_PRLXs, s=2, edgecolor='none')
plt.hlines([1,3,5], xmin=0,xmax=100000, color='k')
plt.yscale('log')
plt.xlim(0,45)
plt.ylim(0.1,100)
plt.xlabel(r'd$_{med.}$ [kpc]')
plt.ylabel(r'$\pi \; / \; \sigma_{\pi}$')
plt.savefig(f'Figures/candidateFinder/errRatioDist_dist.pdf', dpi=200)
plt.show()

# also, make a selection and show how many stars within 1 sigma or 3 sigma would be above 750 pc

minAlt = PlaneElevation - PlaneElevatione_min
defAbove = np.where(minAlt > 750)[0]
for i in [0.1,1,3,5]:
    defAbove_X = np.where(updatedPRLXs[defAbove] / updatede_PRLXs[defAbove] > i)[0]
    print(f'{len(defAbove_X)} stars are above 750 pc with a ratio of {i}')
plt.scatter(minAlt[defAbove], updatedPRLXs[defAbove] / updatede_PRLXs[defAbove])
plt.hlines([1,3,5], xmin=0,xmax=10000, color='k')
plt.yscale('log')
plt.xlim(750,4000)
plt.ylim(0.1,100)
plt.text(2500, 20, '61 stars, ratio > 5')
plt.text(2600, 3.4, '130 stars, ratio > 3')
plt.text(2600, 1.5, '206 stars, ratio > 1')
plt.text(2500, 0.3, '220 stars, ratio > 0.1')
plt.xlabel(r'Z$_{GP}$ [pc]')
plt.ylabel(r'$\pi \; / \; \sigma_{\pi}$')
plt.savefig(f'Figures/candidateFinder/starsAbove.pdf', dpi=200)
plt.show()

#"""




#%%

# function to calculate scale hieght
def stellarScaleHeight(z, S_0, H):
    return S_0 * np.exp(-z/H)


def computeScaleHeight(heightSampleList, plot_img = False, img_title = ""):
    # get histogram
    binsToUse = 42
    hist, bin_edges = np.histogram(heightSampleList, bins=binsToUse)
    #hist, bin_edges = np.histogram(PlaneElevation, bins=binsToUse)
    
    # get bin centers and stellar length densities
    bin_widths = bin_edges[1:] - bin_edges[:-1]
    #print(bin_widths)
    bin_centers = (bin_edges[1:] + bin_edges[:-1]) / 2
    stellarDensities = hist / bin_widths # [stars / pc]

    # fit datapoints to retrieve S_0 and H
    popt, pcov = curve_fit(stellarScaleHeight, bin_centers, stellarDensities, p0=[80, 60])
    perr = np.sqrt(np.diag(pcov))
    #print(popt, perr)
    
    
    baseValue = popt[0]
    baseValue_err = perr[0]
    scaleHeight = popt[1]
    scaleHeight_err = perr[1]
    

    # if the option is selected, make image of fit and data
    if plot_img == True:    
        # make graph from fit results
        fitHeight_x = np.linspace(0, 2000)
        fitHeight_y = stellarScaleHeight(fitHeight_x, *popt)
        
        
        # plot histogram and scale height function toghether
        fig, (ax1, ax2) = plt.subplots(2,1, sharex=True, gridspec_kw={'height_ratios': [10, 2]})
        fig.subplots_adjust(hspace=0.1)
        
        ax1.set_title("O Star Scale Height")
        #ax1.errorbar(dataX, dataY, yerr = errorY, fmt = 'None', marker = None, elinewidth = 1, zorder = 0)
        #ax1.hist(xdata, bins=xbins, density=True, histtype='step', label='density')
        ax1.scatter(bin_centers, stellarDensities, color='red', s=3, zorder = 100, label='ALS III stars')
        ax1.plot(fitHeight_x, fitHeight_y, color='blue',label=r'S=S$_{0}$e$^{(-z/H)}$: S$_0$=%5.1f, H=%5.1f' % tuple(popt))
        
        #ax1.set_ylim(limY[0], limY[1])
        ax1.set_xlim(0, 1500)
        ax1.set_ylabel("O star density [stars/pc]")
        ax1.legend()
        
        # plot residuals
        residuals = stellarDensities - stellarScaleHeight(bin_centers, *popt)
        #ax2.errorbar(dataX, residuals_lin, yerr = errorY, fmt = 'None', marker = None, elinewidth = 1, zorder = 0)
        ax2.scatter(bin_centers, residuals, color='blue', s=3, zorder = 100)
        ax2.plot([0,1500],[0,0], color='gray', linestyle=":")
        #ax2.set_ylim(min(residuals) + min(residuals)/4, max(residuals) + max(residuals)/4)
        ax2.set_xlim(0, 1500)
        ax2.set_xlabel(r'Z$_{GP}$ [$pc$]')
        ax2.set_ylabel("residuals")
        plt.savefig(f'Figures/candidateFinder/{img_title}_scaleHeight.pdf', dpi=200)
        plt.show()
    
    return baseValue, baseValue_err, scaleHeight, scaleHeight_err





#%%
# do a selection of stars based on a found scale height

# first, make a histogram with certain bin ranges, containing x amount of stars each
# determine the density profile of each datapoint (stars per parsec)
# get the center of these bins and make a graph with this exponentially decreasing density

# all distances of stars within the highest above the plane
sampleElevation = max(PlaneElevation)
# get indexes where the elevation is above X parsec
sample = np.where(updatedDISTs <= sampleElevation)[0]
z_sample = updatedDISTs[sample] * np.cos(np.radians(np.multiply(np.add(updatedLATs[sample], -90), -1)))

# as this is a Gaussian-ish dataset, both below and above the plane,
# so we split it up in a dataset bove the plane and a dataset below the plane
# also, if there is not a single value above or below, return None
z_sample_upper = [elevation for elevation in z_sample if elevation > 0]
z_sample_lower = [elevation for elevation in z_sample if elevation < 0]
# also for simplicity, do the lower values times -1 to make values positive
# and that the scale height computation does not nhave to be altered
z_sample_lower = np.multiply(z_sample_lower, -1)

"""
plt.hist(z_sample, bins=500)
#plt.title(f'Sample of {len(z_sample)} stars, within {round(sampleElevation,2)}pc')
plt.xlabel(r'D$_{GP}$ [pc]')
plt.ylabel('star count per bin')
plt.show()

plt.hist(z_sample_upper, bins=400, alpha=0.5, label='sampleabove galactic plane')
plt.hist(z_sample_lower, bins=400, alpha=0.5, label='sample below galactic plane')
#plt.title('symmetries between upper and lower diffusion of stars')
plt.xlabel(r'D$_{GP}$ [pc]')
plt.ylabel('star count per bin')
plt.xlim(0,600)
plt.legend()
plt.show()
"""

# now compute scale heights for both upper and lower samples
#baseValue_u, baseValue_err_u, scaleHeight_u, scaleHeight_err_u = computeScaleHeight(z_sample_upper, True, "ALS3_O_star_upper")
#baseValue_l, baseValue_err_l, scaleHeight_l, scaleHeight_err_l = computeScaleHeight(z_sample_lower, True, "ALS3_O_star_lower")


# loop over different outer limits for the sample, and show fit results for each

sampleLimitList = np.linspace(1900, 90, 42)
scaleHeightsUpper = []
scaleHeightsUpper_e = []
scaleHeightsLower = []
scaleHeightsLower_e = []

for i in sampleLimitList:
    sample = np.where(updatedDISTs <= i)[0]
    z_sample = updatedDISTs[sample] * np.cos(np.radians(np.multiply(np.add(updatedLATs[sample], -90), -1)))
    z_sample_upper = [elevation for elevation in z_sample if elevation > 0]
    z_sample_lower = [elevation for elevation in z_sample if elevation < 0]
    z_sample_lower = np.multiply(z_sample_lower, -1)
    
    baseValue_u, baseValue_err_u, scaleHeight_u, scaleHeight_err_u = computeScaleHeight(z_sample_upper, False, "ALS_III_O_star")
    baseValue_l, baseValue_err_l, scaleHeight_l, scaleHeight_err_l = computeScaleHeight(z_sample_lower, False, "ALS_III_O_star")
    scaleHeightsUpper.append(scaleHeight_u)
    scaleHeightsUpper_e.append(scaleHeight_err_u)
    scaleHeightsLower.append(scaleHeight_l)
    scaleHeightsLower_e.append(scaleHeight_err_l)


plt.errorbar(sampleLimitList, scaleHeightsUpper, yerr=scaleHeightsUpper_e, fmt='-o', linewidth=0.5, markersize=2, capsize=1, capthick=1, elinewidth=1, label='sample above galactic plane')
plt.errorbar(sampleLimitList, scaleHeightsLower, yerr=scaleHeightsLower_e, fmt='-o', linewidth=0.5, markersize=2, capsize=1, capthick=1, elinewidth=1, label='sample below galactic plane')
plt.errorbar(sampleLimitList, np.add(scaleHeightsUpper, scaleHeightsLower)/2, yerr=np.add(scaleHeightsUpper_e, scaleHeightsLower_e)/2, color='r', fmt='--o', linewidth=0.5, markersize=1.5, capsize=0.67, capthick=0.67, elinewidth=0.67, label='average of both samples')
plt.vlines([300], ymin=-10, ymax=110, color='k', linewidth=1, linestyle='--', label='proposed limit, 300pc')
#plt.title("scale heights for different distance limits")
plt.xlabel("maximum sample distance [pc]")
plt.ylabel("scale height [pc]")
plt.grid()
plt.legend()
plt.xlim(0,2000)
plt.ylim(0,100)
plt.savefig('Figures/candidateFinder/scaleHeight_sampleLimits.pdf', dpi=200)
plt.show()

# get a value from this for the scale height of ALS3 stars
scaleHeight_ALS3s = (np.median(scaleHeightsUpper) + np.median(scaleHeightsLower))/2
scaleHeight_ALS3s_e = (np.median(scaleHeightsUpper_e)**2 + np.median(scaleHeightsLower_e)**2)**0.5
print(scaleHeight_ALS3s, scaleHeight_ALS3s_e)


print(f'{len(np.where(PlaneElevation > scaleHeight_ALS3s)[0])} stars of the total {len(PlaneElevation)} ({np.round(100*(len(np.where(PlaneElevation > scaleHeight_ALS3s)[0]))/(len(PlaneElevation)),3)}%) in the ALS III catalogue are above the {np.round(scaleHeight_ALS3s,2)} pc scale height threshold.')


#%%

# for top X furthest stars, give GAIA name
#topXelevation = 1000    # [pc]
#topXelevation = 3 * scaleHeight_ALS3s
outsideScaleHeight = 100/8.57 # how many scale hieghts something is considered 'outside' earths atmosphere
topXelevation = outsideScaleHeight * scaleHeight_ALS3s
# 5 sigma is about 1% left, 10 sigma is ~ 0.0045% left
# 3 gave roughly 1700 stars, 5 gave roughly 650, and 10 gave 140
# anything above 3 times the scale height seems to be 'free' of the galactic plane

# and show how this scale height compares to the actual data distributions
sampleElevation = max(PlaneElevation)
# get indexes where the elevation is above X parsec
sample = np.where(updatedDISTs <= sampleElevation)[0]
z_sample = updatedDISTs[sample] * np.cos(np.radians(np.multiply(np.add(updatedLATs[sample], -90), -1)))

# as this is a Gaussian-ish dataset, both below and above the plane,
# so we split it up in a dataset bove the plane and a dataset below the plane
# also, if there is not a single value above or below, return None
z_sample_upper = [elevation for elevation in z_sample if elevation > 0]
z_sample_lower = [elevation for elevation in z_sample if elevation < 0]
# also for simplicity, do the lower values times -1 to make values positive
# and that the scale height computation does not nhave to be altered
z_sample_lower = np.multiply(z_sample_lower, -1)
scaleHeightFound_x = np.linspace(0,2000,100)
startingValue = (np.histogram(z_sample_upper, bins=500)[0][0] + np.histogram(z_sample_lower, bins=500)[0][0])/2
scaleHeightFound_y = stellarScaleHeight(scaleHeightFound_x, startingValue, scaleHeight_ALS3s)
plt.hist(z_sample_upper, bins=500, label='sample above galactic plane', alpha=0.5)
plt.hist(z_sample_lower, bins=500, label='sample below galactic plane', alpha=0.5)
plt.plot(scaleHeightFound_x, scaleHeightFound_y, color='k', label=f'schale height fit, H={round(scaleHeight_ALS3s,2)}±{round(scaleHeight_ALS3s_e,2)}pc')
plt.vlines(scaleHeight_ALS3s, ymin=0, ymax=200, linewidth=1, linestyle='--', color='k')
plt.text(scaleHeight_ALS3s+10, 130,f'{np.round(scaleHeight_ALS3s,2)} pc', fontsize=8)
#plt.title("symmetries between upper and lower diffusion of stars")
plt.xlabel(r"$Z_{GP}$ [pc]")
plt.ylabel("star count")
plt.grid()
#plt.legend()
plt.xlim(0,600)
plt.ylim(0,200)
plt.savefig('Figures/candidateFinder/scaleHeight_fittedResult.pdf', dpi=200)
plt.show()


# get indexes where the elevation is above X parsec
gaiaText = np.where(PlaneElevation >= topXelevation)[0]
#print(gaiaText)
#print(PlaneElevation[gaiaText])

# custom sizes to make stars near the plane smaller,
# away from the plane larger to distinguish better
sizeMask = 0.05 + (3 * np.divide(PlaneElevation, 2000))**2

# get sky positions from the above list
gaiaNames = updatedNames[gaiaText]
gaiaHeights = PlaneElevation[gaiaText]
gaiaLONGs = aitoff_LONGs[gaiaText]
gaiaLATs = updatedLATs[gaiaText]
gaiaSizes = sizeMask[gaiaText]
gaiaErr = updatedPRLXs[gaiaText] / updatede_PRLXs[gaiaText]

# get G, G_RP and G_BP magnitudes
topG = updatedGmag_ABS[gaiaText]
topGRP = updatedGmag_RP[gaiaText]
topGBP = updatedGmag_BP[gaiaText]
# and the errors
topG_err = updatedGmag_ABS_err[gaiaText]
topGRP_err = updatedGmag_RP_err[gaiaText]
topGBP_err = updatedGmag_BP_err[gaiaText]
# get BP-RP color
topGcolor = topGBP - topGRP
Gcolor = updatedGmag_BP - updatedGmag_RP
# and errors on star selection BP-RP colors
# use error propogation, absolute mag already is in the data and calculated
topGcolor_err = ((topGBP_err)**2 + (topGRP_err)**2)**0.5
Gcolor_err = ((updatedGmag_BP_err)**2 + (updatedGmag_RP_err)**2)**0.5

print(f"After removing entries without parallax data and entries with a relative error of {round(100/ratioValue,0)}% or smaller (i.e. error ratio > {ratioValue}), we keep a usable ALS III dataset of:\n{len(updatedLATs)} stars.")
print(f"When analyzing how many stars are located {round(topXelevation/1000,3)}kpc beyond the Galactic plane, we keep:\n{len(gaiaNames)} stars.")

#print(gaiaNames)
#print(np.where(gaiaNames == '566161042770823808'))




#%%


# plot all stars and use color to show how high above the galactic plane they are
fig = plt.figure()
ax = fig.add_subplot(projection="aitoff")
plt.grid(True, linewidth=0.2)
#plt.title(f"Distance of ALS III OB-type stars from the Galactic Plane, error ratio > {ratioValue}", y=1.1)
ax.invert_xaxis()

###
#- DONT FORGET TO TURN ANGLES FROM DEGREES INTO RADIANS -#
# and subtract 180d / 1 pi so that longitudes plot correctly
###
distLabel = r'Z$_{GP}$'
plt.scatter(np.radians(aitoff_LONGs), np.radians(updatedLATs), c=PlaneElevation/1000, cmap='gnuplot', vmin=0,vmax=2, s=sizeMask, edgecolors='none')
plt.colorbar(location='bottom', aspect=50, label=r'Z$_{GP}$ [$kpc$]')
for i in range(len(constNames)):
    plt.text(np.radians(plottableConstLONGs[i]), np.radians(contsLATs[i]), f' {constNames[i]}', size=6)
    plt.scatter(np.radians(plottableConstLONGs[i]), np.radians(contsLATs[i]), c='green', s=10, marker='x', linewidth=0.42)
#for j in range(len(gaiaNames)):
#    plt.text(np.radians(gaiaLONGs[j]), np.radians(gaiaLATs[j]), f'    {distLabel} = {round(gaiaHeights[j]/1000,3)}kpc', size=1.25)
plt.xticks(np.radians([-150, -120, -90, -60, -30, 0, 30, 60, 90, 120, 150]), ([150, 120, 90, 60, 30, 0, 330, 300, 270, 240, 210]), size=6)
plt.yticks(size=6)
#plt.legend()
#plt.subplots_adjust(left=0.1, right=0.1)
plt.savefig('Figures/candidateFinder/planeElevation.pdf', dpi=500)
plt.show()



# error plot, showing what distances have high errors on them
errLabel = r'$\pi \; / \; \sigma_{\pi}$'
fig = plt.figure()
ax = fig.add_subplot(projection="aitoff")
plt.grid(True, linewidth=0.2)
#plt.title("Error on distance of ALS III OB-type stars from the Galactic Plane", y=1.1)
ax.invert_xaxis()
plt.scatter(np.radians(aitoff_LONGs), np.radians(updatedLATs), c=errorRatio, cmap='gnuplot', vmin=ratioValue, vmax=20, s=sizeMask, edgecolor='none')
plt.colorbar(location='bottom', aspect=50, label=r'$\pi \; / \; \sigma_{\pi}$')
for i in range(len(constNames)):
    plt.text(np.radians(plottableConstLONGs[i]), np.radians(contsLATs[i]), f' {constNames[i]}', size=6)
    plt.scatter(np.radians(plottableConstLONGs[i]), np.radians(contsLATs[i]), c='green', s=10, marker='x', linewidths=0.42)
#for j in range(len(gaiaNames)):
#    plt.text(np.radians(gaiaLONGs[j]), np.radians(gaiaLATs[j]), f'    {errLabel} = {round(gaiaErr[j])}', size=1.25)
plt.xticks(np.radians([-150, -120, -90, -60, -30, 0, 30, 60, 90, 120, 150]), ([150, 120, 90, 60, 30, 0, 330, 300, 270, 240, 210]), size=6)
plt.yticks(size=6)
#plt.subplots_adjust(left=0.1, right=0.1)
plt.savefig('Figures/candidateFinder/planeElevation_ErrRatio.pdf', dpi=500)
plt.show()




#%%


# calculate and plot a 360 3d map of stars and their position
# using distance (d), galactic longitude (l) and latitude (b)
# for reference, long goes from 0 - 360, lat from -90 - +90
# transform from spherical to cartesian
# (d, b, l) <=> (x, y, z)
# x = d * cos(l) * sin(b)
# y = d * sin(l) * sin(b)
# z = d * cos(l)

def cartesianConversion(distance, l, b):
    """
    Determines cartesian positions with given distances and galactic coordinates
    l: 0 - 360
    b: -90 - 90
    """
    x = distance * np.cos(np.radians(l)) * np.sin(np.radians(np.multiply(np.add(b, -90), -1)))
    y = distance * np.sin(np.radians(l)) * np.sin(np.radians(np.multiply(np.add(b, -90), -1)))
    z = distance * np.cos(np.radians(np.multiply(np.add(b, -90), -1)))
    
    return x, y, z


def cartesianConversion_withErr(distance, l, b, dist_err):
    """
    Determines cartesian positions with given distances and galactic coordinates
    NOW with added uncertainties, as this is needed, and also a quite simple conversion
    Errors must be in the input form of [err_lower, err_upper], if it is a single value,
    this will be altered to fit the format
    l: 0 - 360
    b: -90 - 90
    """
    x = distance * np.cos(np.radians(l)) * np.sin(np.radians(np.multiply(np.add(b, -90), -1)))
    y = distance * np.sin(np.radians(l)) * np.sin(np.radians(np.multiply(np.add(b, -90), -1)))
    z = distance * np.cos(np.radians(np.multiply(np.add(b, -90), -1)))
    
    x_e_min = dist_err[0] * np.cos(np.radians(l)) * np.sin(np.radians(np.multiply(np.add(b, -90), -1)))
    y_e_min = dist_err[0] * np.sin(np.radians(l)) * np.sin(np.radians(np.multiply(np.add(b, -90), -1)))
    z_e_min = dist_err[0] * np.cos(np.radians(np.multiply(np.add(b, -90), -1)))
    
    x_e_plus = dist_err[1] * np.cos(np.radians(l)) * np.sin(np.radians(np.multiply(np.add(b, -90), -1)))
    y_e_plus = dist_err[1] * np.sin(np.radians(l)) * np.sin(np.radians(np.multiply(np.add(b, -90), -1)))
    z_e_plus = dist_err[1] * np.cos(np.radians(np.multiply(np.add(b, -90), -1)))
    
    x_err = [x_e_min, x_e_plus]
    y_err = [y_e_min, y_e_plus]
    z_err = [z_e_min, z_e_plus]
    
    return x, y, z, x_err, y_err, z_err

x_map, y_map, z_map, x_map_e, y_map_e, z_map_e = cartesianConversion_withErr(updatedDISTs, updatedLONGs, updatedLATs, [updatede_DISTs_min, updatede_DISTs_plus])
#x_map = updatedDISTs * np.cos(np.radians(updatedLONGs)) * np.sin(np.radians(np.multiply(np.add(updatedLATs, -90), -1)))
#y_map = updatedDISTs * np.sin(np.radians(updatedLONGs)) * np.sin(np.radians(np.multiply(np.add(updatedLATs, -90), -1)))
#z_map = updatedDISTs * np.cos(np.radians(np.multiply(np.add(updatedLATs, -90), -1)))

# get few known locations to add into the 3D map, like the MW core, SMC/LMC, andromeda, etc.

MW_core = [8277 * np.cos(0) * np.sin(np.radians(np.add(0, 90))), 8277 * np.cos(np.radians(90)) * np.sin(np.radians(np.add(0, 90))), 8277 * np.cos(np.radians(np.add(0, 90)))]
# 302.79, -44.30
SMC = [62440 * np.cos(np.radians(302.79)) * np.sin(np.radians(np.add(-44.30, 90))), 62440 * np.cos(np.radians(302.79)) * np.sin(np.radians(np.add(-44.30, 90))), 62440 * np.cos(np.radians(np.add(-44.30, 90)))]
# 280.46, -32.89
LMC = [49970 * np.cos(np.radians(280.46)) * np.sin(np.radians(np.add(-32.89, 90))), 49970 * np.cos(np.radians(280.46)) * np.sin(np.radians(np.add(-32.89, 90))), 49970 * np.cos(np.radians(np.add(-32.89, 90)))]

misc_object_names = ['Sgr A*', 'SMC', 'LMC']
misc_object_coords = [MW_core, SMC, LMC]


# from top star indices, get top star distances positions
x_names, y_names, z_names = cartesianConversion(updatedDISTs[gaiaText], updatedLONGs[gaiaText], updatedLATs[gaiaText])
#x_names = updatedDISTs[gaiaText] * np.cos(np.radians(updatedLONGs[gaiaText])) * np.sin(np.radians(np.multiply(np.add(updatedLATs[gaiaText], -90), -1)))
#y_names = updatedDISTs[gaiaText] * np.sin(np.radians(updatedLONGs[gaiaText])) * np.sin(np.radians(np.multiply(np.add(updatedLATs[gaiaText], -90), -1)))
#z_names = updatedDISTs[gaiaText] * np.cos(np.radians(np.multiply(np.add(updatedLATs[gaiaText], -90), -1)))

#print(len(x_names), len(y_names), len(z_names), len(gaiaText))

#%%

# look at ALS3 dimensional symmetries (or lack thereof)
# and make a selection of stars where the distribution is relatively symmetric still
# unlike for example where there are less stars in z than in x and y

# make a selection based on distance / parallax^-1
# and do the same analysis

sampleElevation = topXelevation

# get indexes where the elevation is above X parsec
sample = np.where(updatedDISTs <= sampleElevation)[0]

x_sample, y_sample, z_sample = cartesianConversion(updatedDISTs[sample], updatedLONGs[sample], updatedLATs[sample])
#x_sample = updatedDISTs[sample] * np.cos(np.radians(updatedLONGs[sample])) * np.sin(np.radians(np.multiply(np.add(updatedLATs[sample], -90), -1)))
#y_sample = updatedDISTs[sample] * np.sin(np.radians(updatedLONGs[sample])) * np.sin(np.radians(np.multiply(np.add(updatedLATs[sample], -90), -1)))
#z_sample = updatedDISTs[sample] * np.cos(np.radians(np.multiply(np.add(updatedLATs[sample], -90), -1)))



fig, (ax1, ax2, ax3) = plt.subplots(1,3, figsize=(12,3.5))
plt.subplots_adjust(wspace=0.4, bottom=0.2)

#plt.suptitle('ALS III spatial distribution')
# make 2d plots of the distribution


ax1.scatter(20, 20, c='royalblue', edgecolor='firebrick', s=10,linewidth=1, label='ALS III stars')
ax1.scatter(20, 20, c='b', edgecolor='r', label='XGLOs')
ax1.scatter(y_map/1000, z_map/1000, c=PlaneElevation_nonABS, cmap='coolwarm', vmin=-topXelevation/4, vmax=topXelevation/4, s=0.2, edgecolor='none')
ax1.scatter(y_map[gaiaText]/1000, z_map[gaiaText]/1000, c=PlaneElevation_nonABS[gaiaText], cmap='bwr', vmin=-2000, vmax=2000, s=2, edgecolor='k', linewidth=0.4, zorder=10)
# now add spatial errors in y and z, retrieved from parallax error
y_XGLO = y_map[gaiaText]
z_XGLO = z_map[gaiaText]
y_XGLO_e = [y_map_e[0][gaiaText],y_map_e[1][gaiaText]]
z_XGLO_e = [z_map_e[0][gaiaText],z_map_e[1][gaiaText]]
for i in range(len(x_map[gaiaText])):
    line_y = np.array([y_XGLO[i] - y_XGLO_e[0][i], y_XGLO[i] + y_XGLO_e[1][i]])
    line_z = np.array([z_XGLO[i] - z_XGLO_e[0][i], z_XGLO[i] + z_XGLO_e[1][i]])
    ax1.plot(line_y/1000, line_z/1000, color='k', linewidth=0.5, zorder=5)
#plt.scatter(y_sample, z_sample, s=0.5)
#plt.gca().set_aspect('equal')
ax1.set_xlim(-10,10)
ax1.set_ylim(-3,3)
ax1.scatter([0],[0], s=10, c='k')
ax1.text(0.2,0.05,'Sgr A*', fontsize=5)

ax1.set_ylabel(r'Z$_{GP}$ [kpc]')
ax1.set_xlabel(r'Y$_{GP}$ [kpc]')
ax1.grid()

ax2.scatter(20, 20, c='royalblue', edgecolor='firebrick', s=10,linewidth=1, label='ALS III stars')
ax2.scatter(20, 20, c='b', edgecolor='r', label='XGLOs')
ax2.scatter(x_map/1000, z_map/1000, c=PlaneElevation_nonABS, cmap='coolwarm', vmin=-topXelevation/4, vmax=topXelevation/4, s=0.2, edgecolor='none')
ax2.scatter(x_map[gaiaText]/1000, z_map[gaiaText]/1000, c=PlaneElevation_nonABS[gaiaText], cmap='bwr', vmin=-2000, vmax=2000, s=2, edgecolor='k', linewidth=0.4, zorder=10)
# now add spatial errors in x and z, retrieved from parallax error
x_XGLO = x_map[gaiaText]
z_XGLO = z_map[gaiaText]
x_XGLO_e = [x_map_e[0][gaiaText],x_map_e[1][gaiaText]]
z_XGLO_e = [z_map_e[0][gaiaText],z_map_e[1][gaiaText]]
for i in range(len(x_map[gaiaText])):
    line_x = np.array([x_XGLO[i] - x_XGLO_e[0][i], x_XGLO[i] + x_XGLO_e[1][i]])
    line_z = np.array([z_XGLO[i] - z_XGLO_e[0][i], z_XGLO[i] + z_XGLO_e[1][i]])
    ax2.plot(line_x/1000, line_z/1000, color='k', linewidth=0.5, zorder=5)
#plt.scatter(x_sample, z_sample, s=0.5)
#plt.gca().set_aspect('equal')
#ax2.arrow(8.5, 0, 1.3, 0, length_includes_head=True,head_width=0.1, head_length=0.3, color='k')
ax2.scatter([8.34],[0], s=10, c='k')
ax2.text(7.8,0.1, 'Sgr A*', fontsize=5)
ax2.set_xlim(-10,10)
ax2.set_ylim(-3,3)
ax2.set_ylabel(r'Z$_{GP}$ [kpc]')
ax2.set_xlabel(r'X$_{GP}$ [kpc]')
ax2.grid()

# and also one with R from Sgr A* instead of X or Y
Sag_A_str = [8.34*1000,0]
# compute Rs from X and Y
R_map = ((x_map-Sag_A_str[0])**2 + (y_map-Sag_A_str[1])**2)**0.5
# fix later
#R_map_e = [((x_map_e[0])**2 + (y_map_e[0])**2)**0.5, ((x_map_e[1])**2 + (y_map_e[1])**2)**0.5]
#R_map_e = [((((x_map/R_map)**2)*x_map_e[0]**2) + (((y_map/R_map)**2)*y_map_e[0]**2))**0.5, ((((x_map/R_map)**2)*x_map_e[1]**2) + (((y_map/R_map)**2)*y_map_e[1]**2))**0.5]

x_min = x_map - x_map_e[0]
x_plus = x_map + x_map_e[1]
y_min = y_map - y_map_e[0]
y_plus = y_map + y_map_e[1]
r_min = ((x_min-Sag_A_str[0])**2 + (y_min-Sag_A_str[1])**2)**0.5
r_plus = ((x_plus-Sag_A_str[0])**2 + (y_plus-Sag_A_str[1])**2)**0.5
R_map_e = np.array([r_min, r_plus])

ax3.scatter(20, 20, c='royalblue', edgecolor='firebrick', s=10,linewidth=1, label='ALS III stars')
ax3.scatter(20, 20, c='b', edgecolor='r', label='XGLOs')
ax3.scatter(R_map/1000, z_map/1000, c=PlaneElevation_nonABS, cmap='coolwarm', vmin=-topXelevation/4, vmax=topXelevation/4, s=0.2, edgecolor='none')
ax3.scatter(R_map[gaiaText]/1000, z_map[gaiaText]/1000, c=PlaneElevation_nonABS[gaiaText], cmap='bwr', vmin=-2000, vmax=2000, s=2, edgecolor='k', linewidth=0.4, zorder=10)
# now add spatial errors in R and z, retrieved from parallax error
r_XGLO = R_map[gaiaText]
z_XGLO = z_map[gaiaText]
r_XGLO_e = [R_map_e[0][gaiaText],R_map_e[1][gaiaText]]
z_XGLO_e = [z_map_e[0][gaiaText],z_map_e[1][gaiaText]]
for i in range(len(x_map[gaiaText])):
    line_r = np.array([r_XGLO_e[0][i],r_XGLO_e[1][i]])
    line_z = np.array([z_XGLO[i] - z_XGLO_e[0][i], z_XGLO[i] + z_XGLO_e[1][i]])
    ax3.plot(line_r/1000, line_z/1000, color='k', linewidth=0.5, zorder=5)
#plt.scatter(x_sample, z_sample, s=0.5)
#plt.gca().set_aspect('equal')
ax3.scatter([0],[0],s=10,c='k')
ax3.text(0.1,0.1,'Sgr A*', fontsize=5)
ax3.set_xlim(0,15)
ax3.set_ylim(-3,3)
ax3.set_ylabel(r'Z$_{GP}$ [kpc]')
ax3.set_xlabel(r'R [kpc]')
ax3.grid()

ax1.legend(fontsize=5)
ax2.legend(fontsize=5)
ax3.legend(fontsize=5)

plt.savefig('Figures/candidateFinder/SpatialDistr_X_Y_R.pdf', dpi=500)
plt.show()



plt.scatter(20, 20, c='royalblue', edgecolor='firebrick', s=10,linewidth=1, label='ALS III stars')
plt.scatter(20, 20, c='b', edgecolor='r', label='XGLOs')
plt.scatter(R_map/1000, z_map/1000, c=PlaneElevation_nonABS, cmap='coolwarm', vmin=-topXelevation/4, vmax=topXelevation/4, s=0.2, edgecolor='none')
plt.scatter(R_map[gaiaText]/1000, z_map[gaiaText]/1000, c=PlaneElevation_nonABS[gaiaText], cmap='bwr', vmin=-2000, vmax=2000, s=2, edgecolor='k', linewidth=0.4, zorder=10)
for i in range(len(x_map[gaiaText])):
    line_r = np.array([r_XGLO_e[0][i],r_XGLO_e[1][i]])
    line_z = np.array([z_XGLO[i] - z_XGLO_e[0][i], z_XGLO[i] + z_XGLO_e[1][i]])
    plt.plot(line_r/1000, line_z/1000, color='k', linewidth=0.5, zorder=5)
#plt.scatter(x_sample, z_sample, s=0.5)
#plt.gca().set_aspect('equal')
plt.scatter([0],[0],s=20,c='k')
plt.text(0.2,0.2,'Sgr A*', fontsize=8)
plt.xlim(0,15)
plt.ylim(-3,3)
plt.ylabel(r'Z$_{GP}$ [kpc]')
plt.xlabel(r'R [kpc]')
plt.grid()

plt.savefig('Figures/candidateFinder/SpatialDistr_R.pdf', dpi=200)
plt.show()

#%%


#for i in range(len(gaiaText)):
#    print(f'Gaia DR3 {updatedNames[i]}; RA: {(updatedRAs[i])}, DEC: {(updatedDECs[i])}')

# for sorting and making XGLO IDs, reorder it so that it is in ascending RA

def RA_StringToFloat(RA_string):
    """
    Converts the string formatted RA or dec (hh:mm:ss) to a float value (0.0-360.0)
    """
    RA_hrs = int(RA_string[0:2])
    RA_min = int(RA_string[3:5])
    RA_sec = float(RA_string[6:])
    RA_float = RA_hrs + (RA_min/60) + (RA_sec/3600)
    return RA_float

# make a list of all RA converted to floats
XGLO_RA_floats = []
for i in range(len(gaiaText)):
    RA_search_index = gaiaText[i]
    XGLO_RA_floats.append(RA_StringToFloat(updatedRAs[RA_search_index]))
    #print(updatedRAs[RA_search_index], RA_StringToFloat(updatedRAs[RA_search_index]))
XGLO_RA_floats = np.array(XGLO_RA_floats)

# now sort these, and keep it to sort XGLOs and export
# indices of RAs, sorted in ascending order, so [lowest RA index, ... highest RA index]
# so in [49 48  4  5  2  3 ...], index 49 has the lowest RA, the second lowest RA is on index 48, etc
RA_idx = XGLO_RA_floats.argsort().argsort()
XGLO_IDs = RA_idx + 1

# now, the value indicated per index is what ID that index is, so index 0 is 10,
# so the XGLO in the list is XGLO 10, as its the 10th lowest RA
print(XGLO_IDs)

plt.scatter(XGLO_IDs, XGLO_RA_floats)
plt.show()

#for i in range(90):
#    print(i+1, XGLO_RA_floats[RA_idx][i])


#%%


fig, ax = plt.subplots(figsize=(5,5))
#plt.title('ALS III spatial distribution')
# make 2d plots of the distribution

# add spiral arms to top down view
spirals = sp.main_(Rsun=8.34,print_=False)
#use_model = 'GaiaPVP_cont_2022' # denisty plot, use on top of star distribution, not spiral arms
use_model = 'Reid_2019'
use_arm = 'all'
plotattrs = {'plot':True,'coordsys':'HC','markersize':1,'markSunGC':True,'polarproj':False,'linewidth':2.5}
spirals.readout(plotattrs,model=use_model,arm=use_arm)

ax.scatter(20, 20, c='royalblue', edgecolor='firebrick', s=10,linewidth=1, label='ALS III stars')
ax.scatter(20, 20, c='b', edgecolor='r', label='XGLOs')

#ax.scatter(x_map/1000, y_map/1000, c=PlaneElevation_nonABS, marker=markerStyles, cmap='coolwarm', vmin=-topXelevation/4, vmax=topXelevation/4, s=2, edgecolor='none', zorder=5)
#ax.scatter(x_map[gaiaText]/1000, y_map[gaiaText]/1000, c=PlaneElevation_nonABS[gaiaText], marker=markerStyles[gaiaText], cmap='bwr', vmin=-2000, vmax=2000, edgecolor='k', linewidth=0.8, s=15, zorder=10)
# made two per original, to do different marker types for visibility, circles above the plane and squares below
ax.scatter(x_map[np.where(PlaneElevation_nonABS <= 0.0)[0]]/1000, y_map[np.where(PlaneElevation_nonABS <= 0.0)[0]]/1000, c=PlaneElevation_nonABS[np.where(PlaneElevation_nonABS <= 0.0)[0]], marker='s', cmap='coolwarm', vmin=-topXelevation/4, vmax=topXelevation/4, s=2, edgecolor='none', zorder=5)
ax.scatter(x_map[np.where(PlaneElevation_nonABS > 0.0)[0]]/1000, y_map[np.where(PlaneElevation_nonABS > 0.0)[0]]/1000, c=PlaneElevation_nonABS[np.where(PlaneElevation_nonABS > 0.0)[0]], marker='o', cmap='coolwarm', vmin=-topXelevation/4, vmax=topXelevation/4, s=2, edgecolor='none', zorder=5)
ax.scatter(x_map[gaiaText][np.where(PlaneElevation_nonABS[gaiaText] <= 0.0)[0]]/1000, y_map[gaiaText][np.where(PlaneElevation_nonABS[gaiaText] <= 0.0)[0]]/1000, c=PlaneElevation_nonABS[gaiaText][np.where(PlaneElevation_nonABS[gaiaText] <= 0.0)[0]], marker='s', cmap='bwr', vmin=-2000, vmax=2000, edgecolor='k', linewidth=0.8, s=15, zorder=10)
ax.scatter(x_map[gaiaText][np.where(PlaneElevation_nonABS[gaiaText] > 0.0)[0]]/1000, y_map[gaiaText][np.where(PlaneElevation_nonABS[gaiaText] > 0.0)[0]]/1000, c=PlaneElevation_nonABS[gaiaText][np.where(PlaneElevation_nonABS[gaiaText] > 0.0)[0]], marker='o', cmap='bwr', vmin=-2000, vmax=2000, edgecolor='k', linewidth=0.8, s=15, zorder=10)
# now add spatial errors in x and y, retrieved from parallax error
x_XGLO = x_map[gaiaText]
y_XGLO = y_map[gaiaText]
x_XGLO_e = [x_map_e[0][gaiaText],x_map_e[1][gaiaText]]
y_XGLO_e = [y_map_e[0][gaiaText],y_map_e[1][gaiaText]]
for i in range(len(x_map[gaiaText])):
    line_x = np.array([x_XGLO[i] - x_XGLO_e[0][i], x_XGLO[i] + x_XGLO_e[1][i]])
    line_y = np.array([y_XGLO[i] - y_XGLO_e[0][i], y_XGLO[i] + y_XGLO_e[1][i]])
    ax.plot(line_x/1000, line_y/1000, color='k', linewidth=0.7, zorder=5)
#plt.scatter(x_sample, y_sample, s=0.5)
#plt.gca().set_aspect('equal')
ax.set_xlim(-10,10)
ax.set_ylim(-10,10)
ax.set_ylabel(r'Y$_{GP}$ [kpc]')
ax.set_xlabel(r'X$_{GP}$ [kpc]')

#ax.legend()


# draw a longitudinal direction grid on top, so visualise what l is where
# dot indicating the Sun
ax.scatter([0],[0], c='k', s=1, edgecolor='none', zorder=12)
# draw lines (full inside the circle, dashed outside)
ax.plot([0,0],[-4,4], color='k', linewidth=0.42, zorder=7)
ax.plot([-4,4],[0,0], color='k', linewidth=0.42, zorder=7)
ax.plot([-4*(2)**0.5/2,4*(2)**0.5/2],[-4*(2)**0.5/2,4*(2)**0.5/2], color='k', linewidth=0.42, zorder=7)
ax.plot([4*(2)**0.5/2,-4*(2)**0.5/2],[-4*(2)**0.5/2,4*(2)**0.5/2], color='k', linewidth=0.42, zorder=7)
ax.plot([0,0],[-10,10], color='k', linewidth=0.42, linestyle='--', zorder=7)
ax.plot([-10,10],[0,0], color='k', linewidth=0.42, linestyle='--', zorder=7)
ax.plot([-10,10],[-10,10], color='k', linewidth=0.42, linestyle='--', zorder=7)
ax.plot([10,-10],[-10,10], color='k', linewidth=0.42, linestyle='--', zorder=7)
# draw circle where lines end
ax.plot(4*np.cos(np.linspace(0,2*np.pi,100)),4*np.sin(np.linspace(0,2*np.pi,100)), color='k', linewidth=0.42, zorder=20)

# draw text displaying l
ls = [0,45,90,135,180,225,270,315]
xs = 4*np.cos(np.linspace(0,2*np.pi,9))[:-1] * 1.25
ys = 4*np.sin(np.linspace(0,2*np.pi,9))[:-1] * 1.25
degSymbol = r'$\degree$'
for i in range(len(ls)):
    ax.text(xs[i],ys[i],f'{ls[i]}{degSymbol}', rotation=0,horizontalalignment='center',verticalalignment='center', fontsize=7, zorder=200)

# plot Sgr A*
ax.scatter([8.34],[0.0], s=20, c='k', edgecolor='none')
ax.text(7.4,0.42, ' Sgr A*', fontsize=10)

plt.savefig('Figures/candidateFinder/SpatialDistr_MAP.pdf', bbox_inches='tight', dpi=500)
plt.show()



#%%

# also make a plot showing distance and magnitude in g band

plt.scatter(updatedDISTs/1000, updatedGmag, s=1, c=errorRatio, cmap='plasma', vmin=ratioValue, vmax=20, edgecolor='none')
plt.scatter(updatedDISTs[gaiaText]/1000, updatedGmag[gaiaText], s=10, c=errorRatio[gaiaText], vmin=ratioValue, vmax=20, cmap='plasma', edgecolor='k')
plt.xlabel('d$_{med}$ [kpc]')
plt.ylabel('G [mag]')
plt.colorbar(label=r'$\pi \; / \; \sigma_{\pi}$')
plt.savefig('Figures/candidateFinder/distance_Gband_mag.pdf', dpi=200)
plt.show()

# one showing parallax over magnitude (same ish but different)
plt.scatter(updatedPRLXs, updatedGmag, s=1, c=errorRatio, cmap='plasma', vmin=ratioValue, vmax=20, edgecolor='none')
plt.scatter(updatedPRLXs[gaiaText], updatedGmag[gaiaText], s=10, c=errorRatio[gaiaText], vmin=ratioValue, vmax=20, cmap='plasma', edgecolor='k')
plt.xlabel('d$_{med}$ [pc]')
plt.ylabel('G [mag]')
#plt.xlim(0.00001,30)
plt.xscale('log')
plt.colorbar(label=r'$\pi \; / \; \sigma_{\pi}$')
plt.savefig('Figures/candidateFinder/parallax_Gband_mag.pdf', dpi=200)
plt.show()

# and one showing the spatial distribution and magnitudes
plt.scatter(updatedLONGs, updatedLATs, s=1, c=updatedGmag, cmap='plasma', vmin=6, vmax=14, edgecolor='none')
plt.scatter(updatedLONGs[gaiaText], updatedLATs[gaiaText], s=10, c=updatedGmag[gaiaText], cmap='plasma', vmin=6, vmax=14, edgecolor='k')
plt.xlabel('l [d]')
plt.ylabel('b [d]')
plt.colorbar(label=r'G [mag]')
plt.savefig('Figures/candidateFinder/position_Gband_mag.pdf', dpi=200)
plt.show()


fig = plt.figure()
ax = fig.add_subplot(projection="aitoff")
plt.grid(True, linewidth=0.2)
#plt.title(f"Gaia G band magnitudes of ALS III OB-type stars", y=1.1)
ax.invert_xaxis()

###
#- DONT FORGET TO TURN ANGLES FROM DEGREES INTO RADIANS -#
# and subtract 180d / 1 pi so that longitudes plot correctly
###
distLabel = r'Z$_{GP}$'
plt.scatter(np.radians(aitoff_LONGs), np.radians(updatedLATs), c=updatedGmag, cmap='gnuplot', vmin=6,vmax=14, s=sizeMask, edgecolors='none')
plt.scatter(np.radians(aitoff_LONGs)[gaiaText], np.radians(updatedLATs)[gaiaText], c=updatedGmag[gaiaText], cmap='gnuplot', vmin=6,vmax=14, s=10, edgecolors='k')
plt.colorbar(location='bottom', aspect=50, label=r'G [mag]')
for i in range(len(constNames)):
    plt.text(np.radians(plottableConstLONGs[i]), np.radians(contsLATs[i]), f' {constNames[i]}', size=6)
    plt.scatter(np.radians(plottableConstLONGs[i]), np.radians(contsLATs[i]), c='green', s=10, marker='x', linewidth=0.42)
#for j in range(len(gaiaNames)):
#    plt.text(np.radians(gaiaLONGs[j]), np.radians(gaiaLATs[j]), f'    {distLabel} = {round(gaiaHeights[j]/1000,3)}kpc', size=1.25)
plt.xticks(np.radians([-150, -120, -90, -60, -30, 0, 30, 60, 90, 120, 150]), ([150, 120, 90, 60, 30, 0, 330, 300, 270, 240, 210]), size=6)
plt.yticks(size=6)
#plt.legend()
#plt.subplots_adjust(left=0.1, right=0.1)
plt.savefig('Figures/candidateFinder/stellarBrightness_Gband.pdf', dpi=500)
plt.show()




#%%

# make a density distribution of stars above scale height when set off againts R

# make a histogram distribution from 0 to 15 kpc
# one for all stars, and one for stars above x scale heights
# same plot as above, but with box car mean
# (density made visible)
pixel_borders_R = np.linspace(4,16,12+1)
pixel_borders_R_fine = np.linspace(4,16,12+1)
pixel_borders_Z = np.linspace(-3,3,1+1)
starDensityPlot, xedges, yedges = np.histogram2d(R_map/1000, PlaneElevation_nonABS/1000, bins=(pixel_borders_R, pixel_borders_Z))
starDensityPlot = starDensityPlot.T
#print(np.max(starDensityPlot))
# for log colormapping, replace all zero values with 10**-30
starDensityPlot[starDensityPlot == 0] = 10**(-30)

starDensityPlot_fine, xedges_fine, yedges_fine = np.histogram2d(R_map/1000, PlaneElevation_nonABS/1000, bins=(pixel_borders_R_fine, pixel_borders_Z))
starDensityPlot_fine = starDensityPlot_fine.T
starDensityPlot_fine[starDensityPlot_fine == 0] = 10**(-30)

fig, ax = plt.subplots(2, sharex=True, gridspec_kw={'height_ratios': [10, 2]})
plt.subplots_adjust(wspace=0, hspace=0)
#fig.suptitle('Stellar density, all stars')
im = ax[0].imshow(starDensityPlot, interpolation='nearest', origin='lower', aspect='auto', extent=[xedges[0], xedges[-1], yedges[0], yedges[-1]], cmap='bone', zorder=0)
ax[0].scatter(20, 20, c='royalblue', edgecolor='firebrick', s=10,linewidth=1, label='ALS III stars')
ax[0].scatter(20, 20, c='b', edgecolor='r', label='XGLOs')
ax[0].text(8.34,0,r'$\odot$', fontsize=4, horizontalalignment='center',verticalalignment='center')
ax[0].scatter(R_map/1000, z_map/1000, c=PlaneElevation_nonABS, cmap='coolwarm', vmin=-topXelevation/4, vmax=topXelevation/4, s=0.2, edgecolor='none')
ax[0].scatter(R_map[gaiaText]/1000, z_map[gaiaText]/1000, c=PlaneElevation_nonABS[gaiaText], cmap='bwr', vmin=-topXelevation, vmax=topXelevation, s=3, edgecolor='k', linewidth=0.2)
#plt.scatter([0],[0],s=10,c='k')
#plt.text(0.1,0.1,'Sgr A*', fontsize=5)
#fig.colorbar(im, ax=ax, label='star density')
ax[0].set_xlim(4,16)
ax[0].set_ylim(-3,3)
ax[0].set_ylabel(r'Z$_{GP}$ [kpc]')
ax[1].set_xlabel(r'R [kpc]')
ax[0].grid()
ax[0].legend(fontsize=5)
ax[1].plot(xedges_fine[:-1]+(xedges_fine[1] - xedges_fine[0])/2, starDensityPlot_fine[0])
ax[1].set_ylabel(r'$N_{stars}$')
ax[1].set_xlim(4,16)
ax[1].set_yticks([0,2000,4000])
ax[1].set_ylim(-500,6000)
ax[1].grid()
plt.savefig('Figures/candidateFinder/DensityDistr_R_all_1D.pdf', dpi=200)
plt.show()





candidateDensityPlot, xedges, yedges = np.histogram2d(R_map[gaiaText]/1000, PlaneElevation_nonABS[gaiaText]/1000, bins=(pixel_borders_R, pixel_borders_Z))
candidateDensityPlot = candidateDensityPlot.T
#print(np.max(starDensityPlot))
# for log colormapping, replace all zero values with 10**-30
candidateDensityPlot[candidateDensityPlot == 0] = 10**(-30)

candidateDensityPlot_fine, xedges_fine, yedges_fine = np.histogram2d(R_map[gaiaText]/1000, PlaneElevation_nonABS[gaiaText]/1000, bins=(pixel_borders_R_fine, pixel_borders_Z))
candidateDensityPlot_fine = candidateDensityPlot_fine.T
candidateDensityPlot_fine[candidateDensityPlot_fine == 0] = 10**(-30)

fig, ax = plt.subplots(2, sharex=True, gridspec_kw={'height_ratios': [10, 2]})
plt.subplots_adjust(wspace=0, hspace=0)
#fig.suptitle('Stellar density, candidate stars')
im = ax[0].imshow(candidateDensityPlot, interpolation='nearest', origin='lower', aspect='auto', extent=[xedges[0], xedges[-1], yedges[0], yedges[-1]], cmap='bone', zorder=0)
ax[0].scatter(20, 20, c='royalblue', edgecolor='firebrick', s=10,linewidth=1, label='ALS III stars')
ax[0].scatter(20, 20, c='b', edgecolor='r', label='XGLOs')
ax[0].text(8.34,0,r'$\odot$', fontsize=4, horizontalalignment='center',verticalalignment='center')
ax[0].scatter(R_map/1000, z_map/1000, c=PlaneElevation_nonABS, cmap='coolwarm', vmin=-topXelevation/4, vmax=topXelevation/4, s=0.2, edgecolor='none')
ax[0].scatter(R_map[gaiaText]/1000, z_map[gaiaText]/1000, c=PlaneElevation_nonABS[gaiaText], cmap='bwr', vmin=-topXelevation, vmax=topXelevation, s=3, edgecolor='k', linewidth=0.2)
#plt.scatter([0],[0],s=10,c='k')
#plt.text(0.1,0.1,'Sgr A*', fontsize=5)
#fig.colorbar(im, ax=ax, label='star density')
ax[0].set_xlim(4,16)
ax[0].set_ylim(-3,3)
ax[0].set_ylabel(r'Z$_{GP}$ [kpc]')
ax[1].set_xlabel(r'R [kpc]')
ax[0].grid()
ax[0].legend(fontsize=5)
ax[1].plot(xedges_fine[:-1]+(xedges_fine[1] - xedges_fine[0])/2, candidateDensityPlot_fine[0])
ax[1].set_ylabel(r'$N_{candidates}$')
ax[1].set_xlim(4,16)
ax[1].set_yticks([0,10,20])
ax[1].set_ylim(-3,30)
ax[1].grid()
plt.savefig('Figures/candidateFinder/DensityDistr_R_highOnly_1D.pdf', dpi=200)
plt.show()






# get the ratio between all stars and only candidate, showing the duscrepancy between the two
candidateDensityPlot_norm = np.divide(candidateDensityPlot, np.max(candidateDensityPlot))
starDensityPlot_norm = np.divide(starDensityPlot, np.max(starDensityPlot))
candidateDensityPlot_fine_norm = np.divide(candidateDensityPlot_fine, np.max(candidateDensityPlot_fine))
starDensityPlot_fine_norm = np.divide(starDensityPlot_fine, np.max(starDensityPlot_fine))
star_candidate_ratio = candidateDensityPlot_norm - starDensityPlot_norm
star_candidate_ratio_fine = candidateDensityPlot_fine_norm - starDensityPlot_fine_norm


fig, ax = plt.subplots(2, sharex=True, gridspec_kw={'height_ratios': [10, 2]})
plt.subplots_adjust(wspace=0, hspace=0)
#fig.suptitle('Stellar density, candidate "void"')
im = ax[0].imshow(star_candidate_ratio, interpolation='nearest', origin='lower', aspect='auto', extent=[xedges[0], xedges[-1], yedges[0], yedges[-1]], cmap='bone', zorder=0)
ax[0].scatter(20, 20, c='royalblue', edgecolor='firebrick', s=10,linewidth=1, label='ALS III stars')
ax[0].scatter(20, 20, c='b', edgecolor='r', label='XGLOs')
ax[0].text(8.34,0,r'$\odot$', fontsize=4, horizontalalignment='center',verticalalignment='center')
ax[0].scatter(R_map/1000, z_map/1000, c=PlaneElevation_nonABS, cmap='coolwarm', vmin=-topXelevation/4, vmax=topXelevation/4, s=0.2, edgecolor='none')
ax[0].scatter(R_map[gaiaText]/1000, z_map[gaiaText]/1000, c=PlaneElevation_nonABS[gaiaText], cmap='bwr', vmin=-topXelevation, vmax=topXelevation, s=3, edgecolor='k', linewidth=0.2)
#plt.scatter([0],[0],s=10,c='k')
#plt.text(0.1,0.1,'Sgr A*', fontsize=5)
#fig.colorbar(im, ax=ax, label='candidate overdensity')
ax[0].set_xlim(4,16)
ax[0].set_ylim(-3,3)
ax[0].set_ylabel(r'Z$_{GP}$ [kpc]')
ax[1].set_xlabel(r'R [kpc]')
ax[0].grid()
ax[0].legend(fontsize=5)
ax[1].plot(xedges_fine[:-1]+(xedges_fine[1] - xedges_fine[0])/2, star_candidate_ratio_fine[0])
ax[1].set_ylabel(r'$\eta_{ratio, norm.}$')
ax[1].set_xlim(4,16)
ax[1].set_yticks([-0.5,0,0.5])
ax[1].set_ylim(-0.8,1.1)
ax[1].grid()
plt.savefig('Figures/candidateFinder/DensityDistr_R_ratio_1D.pdf', dpi=200)
plt.show()




#%%


# now do this, but divided into pie slices, getting stars / kpc^2 densities

# create a grid, dividing into slices with an angle of 30 degrees, but changeable
slice_amount = 24 # number of slides, angle at Sgr A* of 180/amount of slices
binning_begin = 0
binning_end = 15
bin_size = 2 # kpc

# define binning for density calculations
bin_borders_R = np.linspace(binning_begin,binning_end,int((binning_end-binning_begin) / bin_size) +1)

# now, as all stars are within x < 8.34, we can just use our half
# so split the 180 degrees up into the amount of chunks specified
sliceAngle_list = np.linspace(-np.pi,np.pi,slice_amount+1) # angles at edges of each slice
#print(sliceAngle_list)

# and get areas of bins in kpc^2
circle_part = (np.pi / slice_amount) / 2*np.pi # part of the circle used due to pie slice angle
inner_area = circle_part * np.pi * bin_borders_R[1:]**2
outer_area = circle_part * np.pi * bin_borders_R[:-1]**2
bin_area = inner_area - outer_area
#print(bin_area)

# use x_map, y_map, z_map to determine at what angle the are from Sgr A*
galCenter_angle = np.arctan2(y_map/1000, x_map/1000 -8.34)


# make an array of this selection
sliceX = x_map/1000
sliceY = y_map/1000


#now, per slice, calculate the amount of stars in each bin of x kpc
# here, R is already corrected from pc to kpc
sliceR = ((sliceX-Sag_A_str[0]/1000)**2 + (sliceY-Sag_A_str[1]/1000)**2)**0.5

# all stars
starAmount, xedges, yedges = np.histogram2d(sliceR, galCenter_angle, bins=(bin_borders_R, sliceAngle_list))
starAmount = starAmount.T
# candidates
candidateAmount, xedges, yedges = np.histogram2d(sliceR[gaiaText], galCenter_angle[gaiaText], bins=(bin_borders_R, sliceAngle_list))
candidateAmount = candidateAmount.T

# now didive each row of the histogram by the area to get stars / kpc^2
starDenisty = starAmount / bin_area
candidateDenisty = candidateAmount / bin_area

# and get the ratio of normalised densities
densityRatio = np.divide(candidateDenisty, np.max(candidateDenisty)) - np.divide(starDenisty, np.max(starDenisty))

# cartesian plots
"""
#plt.title('all stars')
plt.imshow(starDenisty, interpolation='nearest', origin='lower', aspect='auto', extent=[xedges[0], xedges[-1], yedges[0], yedges[-1]], cmap='bone_r', vmin=0, vmax=100, zorder=0)
plt.xlabel('R [kpc]')
plt.ylabel('angle [rads]')
plt.grid(linewidth=0.25)
plt.show()

#plt.title('candidate stars')
plt.imshow(candidateDenisty, interpolation='nearest', origin='lower', aspect='auto', extent=[xedges[0], xedges[-1], yedges[0], yedges[-1]], cmap='bone_r', vmin=0, vmax=0.42, zorder=0)
plt.xlabel('R [kpc]')
plt.ylabel('angle [rads]')
plt.grid(linewidth=0.25)
plt.show()

#plt.title('candidate stars')
plt.imshow(densityRatio, interpolation='nearest', origin='lower', aspect='auto', extent=[xedges[0], xedges[-1], yedges[0], yedges[-1]], cmap='bwr', vmin=-1, vmax=1, zorder=0)
plt.xlabel('R [kpc]')
plt.ylabel('angle [rads]')
plt.grid(linewidth=0.25)
plt.show()
#"""


# polar plots
R, A = np.meshgrid(bin_borders_R, sliceAngle_list)
# flip angle mesh, as it is inverted, going the wrong direction
# add density polar plot
fig, ax = plt.subplots(subplot_kw=dict(projection="polar"), figsize=(5,5))
#fig.suptitle('Density of all stars')
pc = ax.pcolormesh(A, R, starDenisty, cmap='bone_r', vmin=0, vmax=100)
ax.scatter(galCenter_angle, sliceR, s=0.1, c=PlaneElevation_nonABS, cmap='coolwarm', vmin=-topXelevation/4, vmax=topXelevation/4, edgecolor='none')
ax.scatter(galCenter_angle[gaiaText], sliceR[gaiaText], c=PlaneElevation_nonABS[gaiaText], cmap='bwr', vmin=-topXelevation, vmax=topXelevation, edgecolor='k', linewidth=0.5, s=3)
ax.grid(linewidth=0.25)
ax.set_thetamin(90)
ax.set_thetamax(270)
fig.colorbar(pc, label=r'$\rho_{stars}$ [stars kpc$^{-2}$]')
plt.savefig('Figures/candidateFinder/DensityDistr_R_all_2D.pdf', dpi=200)
plt.show()

fig, ax = plt.subplots(subplot_kw=dict(projection="polar"), figsize=(5,5))
#fig.suptitle('Density of candidate stars')
pc = ax.pcolormesh(A, R, candidateDenisty, cmap='bone_r', vmin=0, vmax=0.42)
ax.scatter(galCenter_angle, sliceR, s=0.1, c=PlaneElevation_nonABS, cmap='coolwarm', vmin=-topXelevation/4, vmax=topXelevation/4, edgecolor='none')
ax.scatter(galCenter_angle[gaiaText], sliceR[gaiaText], c=PlaneElevation_nonABS[gaiaText], cmap='bwr', vmin=-topXelevation, vmax=topXelevation, edgecolor='k', linewidth=0.5, s=3)
ax.grid(linewidth=0.25)
ax.set_thetamin(90)
ax.set_thetamax(270)
fig.colorbar(pc, label=r'$\rho_{candidates}$ [stars kpc$^{-2}$]')
plt.savefig('Figures/candidateFinder/DensityDistr_R_highOnly_2D.pdf', dpi=200)
plt.show()

fig, ax = plt.subplots(subplot_kw=dict(projection="polar"), figsize=(5,5))
pc = ax.pcolormesh(A, R, densityRatio, cmap='bwr', vmin=-0.5, vmax=0.5)
#fig.suptitle('Density ratio')
#ax.scatter(galCenter_angle, sliceR, s=0.1, c='k', edgecolor='none')
#ax.scatter(galCenter_angle[gaiaText], sliceR[gaiaText], c=PlaneElevation_nonABS[gaiaText], cmap='bwr', vmin=-topXelevation, vmax=topXelevation, edgecolor='k', linewidth=0.5, s=3)

ax.scatter(galCenter_angle[np.where(PlaneElevation_nonABS <= 0.0)[0]], sliceR[np.where(PlaneElevation_nonABS <= 0.0)[0]], s=0.1, marker='s', c='k', edgecolor='none')
ax.scatter(galCenter_angle[np.where(PlaneElevation_nonABS > 0.0)[0]], sliceR[np.where(PlaneElevation_nonABS > 0.0)[0]], s=0.1, marker='o', c='k', edgecolor='none')
ax.scatter(galCenter_angle[gaiaText][np.where(PlaneElevation_nonABS[gaiaText] <= 0.0)[0]], sliceR[gaiaText][np.where(PlaneElevation_nonABS[gaiaText] <= 0.0)[0]], c=PlaneElevation_nonABS[gaiaText][np.where(PlaneElevation_nonABS[gaiaText] <= 0.0)[0]], marker='s', cmap='bwr', vmin=-topXelevation, vmax=topXelevation, edgecolor='k', linewidth=0.5, s=3)
ax.scatter(galCenter_angle[gaiaText][np.where(PlaneElevation_nonABS[gaiaText] > 0.0)[0]], sliceR[gaiaText][np.where(PlaneElevation_nonABS[gaiaText] > 0.0)[0]], c=PlaneElevation_nonABS[gaiaText][np.where(PlaneElevation_nonABS[gaiaText] > 0.0)[0]], marker='o', cmap='bwr', vmin=-topXelevation, vmax=topXelevation, edgecolor='k', linewidth=0.5, s=3)

ax.grid(linewidth=0.25)
ax.set_thetamin(90)
ax.set_thetamax(270)
#ax.set_xlabel(r'$\alpha_{GC}$ [deg]')
#ax.set_label(r'R$_{GC}$ [kpc]')
fig.colorbar(pc, label=r'normalised overdensity [norm($\rho_{all}$) - norm($\rho_{cand.}$)]', pad=0)
plt.savefig('Figures/candidateFinder/DensityDistr_R_ratio_2D.pdf', bbox_inches='tight', dpi=300)
plt.show()


# combine these polar plots with spiral arm models and star position scatterplots
# plug in these into what I have is impossible, so include everything into the polar plots





#%%


# now try to get it into the spatial plot
# now, plot it onto a spatial, top-down map (x,y)
fig, ax = plt.subplots(figsize=(5,5))
#plt.title('ALS III spatial and density distribution')
# make 2d plots of the distribution

# add spiral arms to top down view
spirals = sp.main_(Rsun=8.34,print_=False)
#use_model = 'GaiaPVP_cont_2022' # denisty plot, use on top of star distribution, not spiral arms
use_model = 'Reid_2019'
use_arm = 'all'
plotattrs = {'plot':True,'coordsys':'HC','markersize':1,'markSunGC':True,'polarproj':False,'linewidth':5}
spirals.readout(plotattrs,model=use_model,arm=use_arm)

ax.scatter(20, 20, c='royalblue', edgecolor='firebrick', s=10,linewidth=1, label='ALS III stars')
ax.scatter(20, 20, c='b', edgecolor='r', label='XGLOs')
ax.scatter(x_map/1000, y_map/1000, c=PlaneElevation_nonABS, cmap='coolwarm', vmin=-topXelevation/4, vmax=topXelevation/4, s=4, edgecolor='none', zorder=5)
ax.scatter(x_map[gaiaText]/1000, y_map[gaiaText]/1000, c=PlaneElevation_nonABS[gaiaText], cmap='bwr', vmin=-topXelevation, vmax=topXelevation, edgecolor='k', linewidth=1, s=20, zorder=10)
#plt.scatter(x_sample, y_sample, s=0.5)
#plt.gca().set_aspect('equal')
ax.set_xlim(-10,10)
ax.set_ylim(-10,10)
ax.set_ylabel(r'Y$_{GP}$ [kpc]')
ax.set_xlabel(r'X$_{GP}$ [kpc]')

ax.legend()


# draw a longitudinal direction grid on top, so visualise what l is where
# dot indicating the Sun
ax.scatter([0],[0], c='k', s=2, edgecolor='none', zorder=12)
# draw lines (full inside the circle, dashed outside)
ax.plot([0,0],[-4,4], color='k', linewidth=1, zorder=7)
ax.plot([-4,4],[0,0], color='k', linewidth=1, zorder=7)
ax.plot([-4*(2)**0.5/2,4*(2)**0.5/2],[-4*(2)**0.5/2,4*(2)**0.5/2], color='k', linewidth=1, zorder=7)
ax.plot([4*(2)**0.5/2,-4*(2)**0.5/2],[-4*(2)**0.5/2,4*(2)**0.5/2], color='k', linewidth=1, zorder=7)
ax.plot([0,0],[-10,10], color='k', linewidth=1, linestyle='--', zorder=7)
ax.plot([-10,10],[0,0], color='k', linewidth=1, linestyle='--', zorder=7)
ax.plot([-10,10],[-10,10], color='k', linewidth=1, linestyle='--', zorder=7)
ax.plot([10,-10],[-10,10], color='k', linewidth=1, linestyle='--', zorder=7)
# draw circle where lines end
ax.plot(4*np.cos(np.linspace(0,2*np.pi,100)),4*np.sin(np.linspace(0,2*np.pi,100)), color='k', linewidth=1, zorder=20)

# draw text displaying l
ls = [0,45,90,135,180,225,270,315]
xs = 4*np.cos(np.linspace(0,2*np.pi,9))[:-1] * 1.25
ys = 4*np.sin(np.linspace(0,2*np.pi,9))[:-1] * 1.25
degSymbol = r'$\degree$'
for i in range(len(ls)):
    ax.text(xs[i],ys[i],f'{ls[i]}{degSymbol}', rotation=0,horizontalalignment='center',verticalalignment='center', fontsize=10, zorder=20)

# plot Sgr A*
ax.scatter([8.34],[0.0], s=20, c='k', edgecolor='none')
ax.text(8.34,0, ' Sgr A*', fontsize=10)

#plt.savefig('Figures/candidateFinder/DensityDistr_R_all.png', dpi=500)
plt.show()




#%%




# plot galactic longitude and height above plane
plt.scatter([-42], [0], c='r', s=10, edgecolor='none', label='ALS III stars')
plt.scatter([-42], [0], c='maroon', s=30, edgecolor='none', label='XGLOs')
plt.errorbar(updatedLONGs, PlaneElevation_nonABS, color='r', yerr=[PlaneElevatione_min, PlaneElevatione_plus], fmt='o', markeredgecolor='none', markersize=0.1, capsize=0.1, capthick=0.1, elinewidth=0.1)
plt.errorbar(updatedLONGs[gaiaText], PlaneElevation_nonABS[gaiaText], color='maroon', yerr=[PlaneElevatione_min[gaiaText], PlaneElevatione_plus[gaiaText]], fmt='o', markeredgecolor='none', markersize=1, capsize=0.25, capthick=0.25, elinewidth=0.25)
plt.scatter(updatedLONGs, PlaneElevation_nonABS, c='r', s=0.3, edgecolor='none')
plt.hlines([-topXelevation, topXelevation], xmin=0, xmax=360, color='k', linestyle='--', label=f'{round(topXelevation/scaleHeight_ALS3s,1)} scale heights')
#plt.title('distance of ALS III stars from the galactic plane')
plt.xlabel(r'$l$ [$^{\circ}$]')
plt.ylabel(r'Z$_{GP}$ [pc]')
plt.xticks([0,60,120,180,240,300,360], [0,60,120,180,240,300,360])
plt.ylim(-2200,2200)
plt.xlim(0,360)
plt.grid()
plt.tight_layout()
#plt.legend()
plt.savefig('Figures/candidateFinder/ALS3_galactic_place_distances.pdf', dpi=200)
plt.show()





# same plot as above, but with box car mean
# (density made visible)
pixel_borders_x = np.linspace(0,360, 12+1)
pixel_borders_y = np.linspace(-2000,2000,8+1)
densityPlot, xedges, yedges = np.histogram2d(updatedLONGs, PlaneElevation_nonABS, bins=(pixel_borders_x, pixel_borders_y))
densityPlot = densityPlot.T
# for log colormapping, replace all zero values with 10**-30
densityPlot[densityPlot == 0] = 10**(-30)
# now renormalise this to a box car running mean, by subtracting the expected density
density_mean_l = np.median(densityPlot, axis=1)
density_mean_D_GP = np.median(densityPlot, axis=0)

# remove vertical mean (mean over all longitudes as function of distance)
bcrm = densityPlot - density_mean_l[:,None]



fig, ax = plt.subplots()
plt.scatter([-42], [0], c='k',s=6, edgecolor='none', label='ALS III stars')
plt.scatter([-42], [0], c='maroon',s=30, edgecolor='none', label='XGLOs')
#im = plt.imshow(densityPlot, interpolation='nearest', origin='lower', aspect='auto', extent=[xedges[0], xedges[-1], yedges[0], yedges[-1]], cmap='inferno_r', norm=colors.LogNorm(vmin=0.2, vmax=np.max(densityPlot)), zorder=0)
im = plt.imshow(bcrm, interpolation='nearest', origin='lower', aspect='auto', extent=[xedges[0], xedges[-1], yedges[0], yedges[-1]], cmap='bwr', vmin=-400, vmax=400, zorder=0)
plt.errorbar(updatedLONGs, PlaneElevation_nonABS, color='k', yerr=[PlaneElevatione_min, PlaneElevatione_plus], fmt='o', markeredgecolor='none', markersize=0.1, capsize=0.1, capthick=0.1, elinewidth=0.1)
plt.scatter(updatedLONGs, PlaneElevation_nonABS, c='k', s=0.1, edgecolor='none')
#plt.title('density distribution of ALS III stars')
plt.errorbar(updatedLONGs[gaiaText], PlaneElevation_nonABS[gaiaText], color='maroon', yerr=[PlaneElevatione_min[gaiaText], PlaneElevatione_plus[gaiaText]], fmt='o', markeredgecolor='none', markersize=1, capsize=0.25, capthick=0.25, elinewidth=0.25)
plt.hlines([-topXelevation, topXelevation], xmin=0, xmax=360, color='k', linestyle='--', label=f'{round(topXelevation/scaleHeight_ALS3s,1)} scale heights')
plt.xlabel(r'$l$ [$^{\circ}$]')
plt.ylabel(r'Z$_{GP}$ [pc]')
plt.xticks([0,60,120,180,240,300,360], [0,60,120,180,240,300,360])
plt.ylim(-2200,2200)
plt.xlim(0,360)
plt.colorbar(im, ax=ax, label='overdensity, corrected for median height distribution')
plt.legend()
plt.tight_layout()
plt.grid()
plt.savefig('Figures/candidateFinder/ALS3_galactic_place_distances_mean.pdf', dpi=200)
plt.show()




#%%

fig, ax = plt.subplots()
plt.scatter([-42], [0], c='k',s=6, edgecolor='none', label='ALS III stars')
plt.scatter([-42], [0], c='maroon',s=30, edgecolor='none', label='XGLOs')
#im = plt.imshow(densityPlot, interpolation='nearest', origin='lower', aspect='auto', extent=[xedges[0], xedges[-1], yedges[0], yedges[-1]], cmap='inferno_r', norm=colors.LogNorm(vmin=0.2, vmax=np.max(densityPlot)), zorder=0)
im = plt.imshow(bcrm, interpolation='nearest', origin='lower', aspect='auto', extent=[xedges[0], xedges[-1], yedges[0], yedges[-1]], cmap='bwr', vmin=-400, vmax=400, zorder=0)
plt.errorbar(updatedLONGs, PlaneElevation_nonABS, color='k', yerr=[PlaneElevatione_min, PlaneElevatione_plus], fmt='o', markeredgecolor='none', markersize=0.1, capsize=0.1, capthick=0.1, elinewidth=0.1)
plt.scatter(updatedLONGs, PlaneElevation_nonABS, c='k', s=0.1, edgecolor='none')
#plt.title('density distribution of ALS III stars')
plt.errorbar(updatedLONGs[gaiaText], PlaneElevation_nonABS[gaiaText], color='maroon', yerr=[PlaneElevatione_min[gaiaText], PlaneElevatione_plus[gaiaText]], fmt='o', markeredgecolor='none', markersize=1, capsize=0.25, capthick=0.25, elinewidth=0.25)
plt.hlines([-topXelevation, topXelevation], xmin=0, xmax=360, color='k', linestyle='--', label=f'{round(topXelevation/scaleHeight_ALS3s,1)} scale heights')
plt.xlabel(r'$l$ [$^{\circ}$]')
plt.ylabel(r'Z$_{GP}$ [pc]')
plt.xticks([0,60,120,180,240,300,360], [0,60,120,180,240,300,360])
plt.ylim(-2200,2200)
plt.xlim(0,360)
plt.colorbar(im, ax=ax, label='overdensity, corrected for median height distribution')
plt.legend()
plt.tight_layout()
plt.grid()
plt.savefig('Figures/candidateFinder/ALS3_galactic_place_distances_mean.pdf', dpi=200)
plt.show()




#%%
# plot resulting 3d map
# Create a figure and 3D axis
#'''

# create spiral arms to draw from models
# with data on arm models from source code:

# now get x and y positions form this data to interpolate and use in 3d
# with a specific width of each arm to draw (width/radius around interpolation)
# 360d is to positive side of galactic core, y=0, 180d is toward Sol, 90d is upward, x=0

# decide which to use, then run the generation again
# arm = [angle_array, r_array]
# Taylor Cordes 1992
gal_arms_TC1992 = [[[164, 200, 240, 280, 290, 315, 330], 
                    [3.53, 3.76, 4.44, 5.24, 5.36, 5.81, 5.81]], 
                   [[63, 120, 160, 200, 220, 250, 288], 
                    [3.76, 4.56, 4.79, 5.70, 6.49, 7.29, 8.20]], 
                   [[52, 120, 170, 180, 200, 220, 252], 
                    [4.90, 6.27, 6.49, 6.95, 8.20, 8.89, 9.57]], 
                   [[20, 70, 100, 160, 180, 200, 223], 
                    [5.92, 7.06, 7.86, 9.68, 10.37, 11.39, 12.08]]]
gal_arm_colors_TC1992 = ['yellow','green','blue','purple']
gal_arm_names = ['Arm1', 'Arm2', 'Arm3', 'Arm4']

# Reid 2019
gal_arms_R2019 = [['3-kpc', 15, -4.2, -4.2, 3.52, 15, 18, 0.18], 
                  ['Norma', 18, -1, 19.5, 4.46, 5, 54, 0.14], 
                  ['Sct-Cen', 23, 14.1, 12.1, 4.91, 0, 104, 0.23], 
                  ['Sgr-Car', 24, 17.1, 1, 6.04, 2, 97, 0.27], 
                  ['Local', 9, 11.4, 11.4, 8.26, -8, 34, 0.31], 
                  ['Perseus', 40, 10.3, 8.7, 8.87, -23, 115, 0.35], 
                  ['Outer', 18, 3, 9.4, 12.24, -16, 71, 0.65]]
gal_arm_colors_R2019 = ['pink', 'brown', 'purple', 'red', 'green', 'orange', 'blue']



# function to do this for each arm
def getArmPositions(arm, N, modelToUse = None):
    """
    Creates x and y values to use in 3D plots for different models for a specific arm
    in 2D figures, the default plotting tool is sufficient
    (source = spiralMap package)
    """
    # Taylor & Cordes, 1992 model
    # from an array which is shaped as follows:
    # [[[arm1 angles], [arm1 Rs]], [[arm2 angles], [arm2 Rs]], ...]
    if modelToUse == None or modelToUse == 'TC1992':
        # create detailed angle array, from end to end
        arm_angles = np.linspace(arm[0][0], arm[0][-1], N)
        # see angle as x, r as y, cos we need unknown r (y) values
        angle_interp = interpolate.interp1d(arm[0], arm[1])
        rs = angle_interp(arm_angles)
        # transform to galactic x and y
        arm_x = rs * np.cos(np.radians(arm_angles)) + 8.34
        arm_y = rs * np.sin(np.radians(arm_angles))
    
    # Reid 2019 model
    # from an array which is shaped as follows:
    # [[name, beta_kink, pitch_low, pitch_high, R_kink, beta_min, beta_max, width], [arm2], ...]
    # and follows the following formula:
    # R(β) = R_kink * exp[-(β - β_kink) * tan(pitch)]
    # where pitch changes at β_kink
    elif modelToUse == 'R2019':
        #R(beta) == R_kink * np.exp(-(beta - beta_kink) * tan(pitch))
        
        # the following code is from the spiralMap sourcecode,
        # and possibly slightly adapted to fit my needs for plotting
        beta_kink = np.radians(arm[1])
        pitch_low = np.radians(arm[2])
        pitch_high = np.radians(arm[3])
        R_kink = arm[4]
        beta_min = arm[5]
        beta_max = arm[6]
        width = arm[7]
        beta = np.linspace(beta_min,beta_max,N)
        beta_min = np.radians(beta_min)
        beta_max = np.radians(beta_max)
        beta = np.radians(beta)
        pitch = np.zeros(beta.size) + np.nan
        indl = np.where(beta < beta_kink)[0]; pitch[indl] = pitch_low
        indr = np.where(beta > beta_kink)[0]; pitch[indr] = pitch_high
        tmp1 = (beta - beta_kink)*(np.tan(pitch))
        tmp2 = np.exp(-tmp1)
        
        # arm positions
        R = R_kink*tmp2
        arm_x = -R*(np.cos(beta)) + 8.34
        arm_y = R*(np.sin(beta))

        # width of each arm (optional)
        R2 = (R_kink+(width*0.5))*tmp2
        x2 = -R2*(np.cos(beta))  + 8.34
        y2 = R2*(np.sin(beta))
        R1 = (R_kink-(width*0.5))*tmp2
        x1 = -R1*(np.cos(beta)) + 8.34
        y1 = R1*(np.sin(beta))

    return arm_x, arm_y


# plot all arms in 2d
# T&C 1992
for i in range(len(gal_arms_TC1992)):
    arm_x, arm_y = getArmPositions(gal_arms_TC1992[i], 100)
    
    plt.plot(arm_x, arm_y, color=gal_arm_colors_TC1992[i])
    #plt.title('arm model test - Taylor & Cordes (1992)')
plt.show()

# Reid 2019
for i in range(len(gal_arms_R2019)):
    arm_x, arm_y = getArmPositions(gal_arms_R2019[i], 100, modelToUse='R2019')
    
    plt.plot(arm_x, arm_y, color=gal_arm_colors_R2019[i])
    #plt.title('arm model test - Reid (2019)')
plt.show()



#%%

"""
# magnitude of stars measured vs error in parallax
plt.scatter(updatedGmag, updatede_PRLXs, s=1)
#plt.title('Parallax error compared to G band magnitude')
plt.xlabel(r'$m_{G}$')
plt.ylabel(r'$\sigma_{\pi}$ [mas]')
plt.savefig('Figures/candidateFinder/Gmag_parallax.png', dpi=200)
plt.show()



# magnitude vs distance
plt.scatter(updatedGmag, updatedDISTs, s=1)
#plt.title('G band magnitude compared to measured distance')
plt.ylabel(r'$G_{abs}$')
plt.xlabel(r'd$_{med}$ [pc]')
plt.savefig('Figures/candidateFinder/distance_Gmag.png', dpi=200)
plt.show()
"""

#%%

# plot elevation histogram, and estimate scale height
"""
# first, make a histogram with certain bin ranges, containing x amount of stars each
# determine the density profile of each datapoint (stars per parsec)
# get the center of these bins and make a graph with this exponentially decreasing density

# get histogram
binsToUse = 42
hist, bin_edges = np.histogram(PlaneElevation, bins=binsToUse)

# get bin centers and stellar length densities
bin_widths = bin_edges[1:] - bin_edges[:-1]
#print(bin_widths)
bin_centers = (bin_edges[1:] + bin_edges[:-1]) / 2
stellarDensities = hist / bin_widths # [stars / pc]

# fit datapoints to retrieve S_0 and H
popt, pcov = curve_fit(stellarScaleHeight, bin_centers, stellarDensities, p0=[6000, 100])
#print(popt)

# make graph from fit results
fitHeight_x = np.linspace(0, 2000)
fitHeight_y = stellarScaleHeight(fitHeight_x, *popt)


# plot histogram and scale height function toghether
fig, (ax1, ax2) = plt.subplots(2,1, sharex=True, gridspec_kw={'height_ratios': [10, 2]})
fig.subplots_adjust(hspace=0.1)

ax1.set_title("ALS3 Star Scale Height")
#ax1.errorbar(dataX, dataY, yerr = errorY, fmt = 'None', marker = None, elinewidth = 1, zorder = 0)
#ax1.hist(xdata, bins=xbins, density=True, histtype='step', label='density')
ax1.scatter(bin_centers, stellarDensities, color='red', s=3, zorder = 100, label='ALS3 Data')
ax1.plot(fitHeight_x, fitHeight_y, color='blue',label=r'S=S$_{0}$e$^{(-z/H)}$: S$_0$=%5.1f, H=%5.1f' % tuple(popt))

#ax1.set_ylim(limY[0], limY[1])
ax1.set_xlim(0, 1500)
ax1.set_ylabel("O star density [stars/pc]")
ax1.legend()

# plot residuals
residuals = stellarDensities - stellarScaleHeight(bin_centers, *popt)
#ax2.errorbar(dataX, residuals_lin, yerr = errorY, fmt = 'None', marker = None, elinewidth = 1, zorder = 0)
ax2.scatter(bin_centers, residuals, color='blue', s=3, zorder = 100)
ax2.plot([0,1500],[0,0], color='gray', linestyle=":")
ax2.set_ylim(min(residuals) + min(residuals)/4, max(residuals) + max(residuals)/4)
ax2.set_xlim(0, 1500)
ax2.set_xlabel(r'Z$_{GP}$ [$pc$]')
ax2.set_ylabel("residuals")
plt.savefig('Figures/candidateFinder/ALS3_O_star_scaleHeight.png', dpi=200)
plt.show()
"""


#%%

# extract GAIA DR3 query data, and prepare it to make HRD
# with absolute G band mag and BP-RP color

# gaia quesy header:
#solution_id,designation,source_id,ra,ra_error,dec,dec_error,parallax,parallax_error,parallax_over_error,pm,pmra,pmra_error,pmdec,pmdec_error,ruwe,phot_g_mean_mag,phot_bp_mean_mag,phot_rp_mean_mag,bp_rp,radial_velocity,radial_velocity_error,l,b
# designation = f'GAIA DR3 {source_id}'
def readGAIACSV(fileName):
    datafile = open(f"GAIA_data/{fileName}.csv", 'r', encoding='utf8')
    row = 0
    
    solution_id = []
    designation = []
    source_id = []
    ra = []
    ra_error = []
    dec = []
    dec_error = []
    parallax = []
    parallax_error = []
    parallax_over_error = []
    pm = []
    pmra = []
    pmra_error = []
    pmdec = []
    pmdec_error = []
    ruwe = []
    phot_g_mean_mag = []
    phot_g_mag_abs = []
    phot_bp_mean_mag = []
    phot_rp_mean_mag = []
    bp_rp = []
    radial_velocity = []
    radial_velocity_error = []
    l = []
    b = []
    ebpminrp_gspphot = []
    
    for row_count in datafile:
        # make this value > 0 to skip the header, and > 1 to also skip Sol
        if row > 1:
            # store data
            data_split = row_count.split(',')

            # there are missing values in this file, so give all these empty cells a zero value
            for i in range(len(data_split)):
                if data_split[i] == '' or data_split[i] == '""' or data_split[i] == '\n':
                    data_split[i] = '0'
            
            #print(data_split)
            # use a filter to only get good data
            # "relative parallax uncertainty better than 10%
            #  low extinction stars (E(B-V)<0.015)
            #  together with astrometric and photometric quality filters"   
            ### ^ THIS IS DONE WHEN OBTAINING DATA FROM THE ARCHIVE ^ ###
            solution_id.append(int(data_split[0]))
            designation.append(str(data_split[1]))
            source_id.append(int(data_split[2]))
            ra.append(float(data_split[3]))
            ra_error.append(float(data_split[4]))
            dec.append(float(data_split[5]))
            dec_error.append(float(data_split[6]))
            parallax.append(float(data_split[7]))
            parallax_error.append(float(data_split[8]))
            parallax_over_error.append(float(data_split[9]))
            pm.append(float(data_split[10]))
            pmra.append(float(data_split[11]))
            pmra_error.append(float(data_split[12]))
            pmdec.append(float(data_split[13]))
            pmdec_error.append(float(data_split[14]))
            ruwe.append(float(data_split[15]))
            phot_g_mean_mag.append(float(data_split[16]))
            phot_g_mag_abs.append(float(data_split[16]) -5 * np.log10(1000/float(data_split[7])) + 5)
            phot_bp_mean_mag.append(float(data_split[17]))
            phot_rp_mean_mag.append(float(data_split[18]))
            bp_rp.append(float(data_split[19]))
            radial_velocity.append(float(data_split[20]))
            radial_velocity_error.append(float(data_split[21]))
            l.append(float(data_split[22]))
            b.append(float(data_split[23]))
            ebpminrp_gspphot.append(float(data_split[24]))
        
        row = row + 1
    
    data_all = [solution_id, designation, source_id, ra, ra_error, dec, dec_error, parallax, parallax_error, parallax_over_error, pm, pmra, pmra_error, pmdec, pmdec_error, ruwe, phot_g_mean_mag, phot_g_mag_abs, phot_bp_mean_mag, phot_rp_mean_mag, bp_rp, radial_velocity, radial_velocity_error, l, b, ebpminrp_gspphot]
    return data_all



gaia_DR3_nearby_data = readGAIACSV('GAIA_DR3_QUERY_1000pc_10sigma_no_reddening_and_ruwe')


#%%

# get a list of example stars, to test if the tracks are correct
expl_NAME = ['HD 46223', 'HD 303308', 'Zeta Puppis', 'Mintaka', '10 Lacertae', 'V* V1671 Cyg', 'HD 175640', 'HD002857', 'Thuban']
expl_type = ['O4V', 'O4.5V', 'O4I', 'O9.5II', 'O9V', 'B2V', 'B9III', 'A2IV', 'A0III']
expl_G = [7.1998, 8.0746, 2.2543, 2.2488, 4.8255, 7.4279, 6.1876, 9.9367, 3.6524]
expl_GBP = [7.3067, 8.1506, 2.7991, 2.6664, 4.714, 7.3250, 6.1593, 10.0378, 3.657]
expl_GRP = [6.9517, 7.8645, 2.5707, 2.4963, 5.0169, 7.5882, 6.2053, 9.7243, 3.6295]
expl_PRLX = [0.6968, 0.4432, 3.01, 4.71, 2.192, 1.6704, 6.3201, 1.3968, 12.5156] # mas
expl_DIST = 1000 / np.array(expl_PRLX) # pc
# get plottable values
expl_G_abs = np.array(expl_G) - 5 * np.log10(np.array(expl_DIST)) + 5
expl_COLOR = np.array(expl_GBP) - np.array(expl_GRP)

#print(expl_G_abs, expl_COLOR)
#print(expl_DIST)

#%%
# get spectral type of stars with photometry
# stars are OB candidates, but what does that mean / how to confirm they are OB stars

def MtoL(M):
    """
    Returns a value of solar luminosity for the given absolute gaia G band magnitude
    """
    return 10**(-0.4 * (M - 4.614))

def LtoM(L):
    """
    Returns a value of absolute gaia G band magnitude for the given solar luminosity
    """
    # CORRECTING MAGNITUDE ARRAYS MUST BE INCREASING FOR INTERP TO FUNCTION
    # magnitude of the evo tracks converted from L/Lsol
    #modelMags = [3,1.25,0,-0.8,-2.3,-3.5,-5.5,-7,-10]
    modelMags = [-7,-1.9,-0.8,1.2,3]
    # magnitude of the isochrone models (actual)
    #actualMags = [3.25,1.5,0.6,0.25,-0.5,-1.4,-2.5,-3.75,-5.2]
    actualMags = [-4,-0.5,0.3,1.6,3.25]
    corrMags = np.array(actualMags) - np.array(modelMags)
    # use the test mag differences above to correct the value
    M_value = 4.614 - 2.512*np.log10(L)
    M_corr = np.interp(M_value, actualMags, corrMags)
    M_actual = M_value + M_corr
    return M_actual


'''
def colorToT_Jordi(CXP):
    """
    Returns the effective temperature for a given GBP-GRP color,
    based on the paper by Jordi et al. (2010)
    """
    # https://www.aanda.org/articles/aa/pdf/2010/15/aa15441-10.pdf
    # log(Teff) = 3.999 − 0.654*(CXP) + 0.709*(CXP**2) − 0.316*(CXP**3)
    # this only works for colors < 1.5
    if CXP < 1.25:
        return 10**( 3.999 - 0.654*(CXP) + 0.709*(CXP**2) - 0.316*(CXP**3) )
    
    # Curtis et al. (2020) --- for GAIA DR2 colors     0.55 > GBP-GRP > 3.25
    # https://pure.au.dk/ws/portalfiles/portal/221046366/Curtis_2020_ApJ_904_140.pdf
    elif CXP >= 1.25 and CXP < 3.25:
        return -416.585+39700.0*CXP-84190.5*CXP**2+85203.9*CXP**3-48225.9*CXP**4+15598.5*CXP**5-2694.76*CXP**6+192.865*CXP**7
    #−416.585 39780.0 −84190.5 85203.9 −48225.9 15598.5 −2694.76 192.865
    # these are constants used in the polynomial in this article
    
    # what works for C > 3.25
    # ill just use a polynomial,
    # as the errors in this region are rather large due to birghtness and reddening
    else:
        return 4000-500*CXP+80*CXP**2-5*CXP**3
'''

def colorToT(CXP):
    """
    Returns a Teff from a specific gaia GBP-GRP color, based on paper polynomial models
    """
    #return 10**( 3.999 - 0.654*(CXP) + 0.709*(CXP**2) - 0.316*(CXP**3) )
    # 10**( 4 - 0.4*(CXP) + 0.4*(CXP**2) - 1.2*(CXP**3) + (CXP-0.23)**2 )
    return np.where(CXP < 0.55, 10**( 3.999 - 0.654*(CXP) + 0.709*(CXP**2) - 0.316*(CXP**3) ),
                np.where(CXP < 0.8, 10**( 3.999 - 0.654*(CXP) + 0.709*(CXP**2) - 0.316*(CXP**3) ),
                    np.where(CXP < 3.21, -416.585+39700.0*CXP-84190.5*CXP**2+85203.9*CXP**3-48225.9*CXP**4+15598.5*CXP**5-2694.76*CXP**6+192.865*CXP**7,
                             4700-800*CXP+80*CXP**2-5*CXP**3)))



def TeffToBPmRP(Teff):
    """
    Returns a value of gaia BP-RP color for the given effective temperature,
    based on a list of values known for both variables
    """
    # input the known Teff for specific GBP-GRP values
    colorList = np.linspace(-2,6,1000)
    TeffList = colorToT(colorList)


    # interpolate these and get a Teff for the specified color
    interpolation = interpolate.interp1d(TeffList,colorList,fill_value='extrapolate')
    BPmRP = interpolation(Teff)
    
    return BPmRP

def CtoT(C):
    """
    Converts GBP-GRP color to Teff, used to make a secondary HRD axis
    """
    return colorToT(C)

def TtoC(T):
    """
    Converts Teff to GBP-GRP color, used to make a secondary HRD axis
    """
    return TeffToBPmRP(T)


#%%

# test the colorToT function, as its experimental and combines
# 3 different functions for color to Teff conversion
cToT_test_x = np.linspace(-0.5,5,1000)
cToT_test_y = colorToT(cToT_test_x)

"""
# and plot
plt.plot(cToT_test_x, cToT_test_y)
#plt.title('Testplot correlation GAIA Teff - color')
plt.xlabel('GRP-GBP')
plt.ylabel('Teff')
plt.show()
"""


#%%

# make density colormapping from datapoints
data , x_e, y_e = np.histogram2d( gaia_DR3_nearby_data[20],gaia_DR3_nearby_data[17], bins = [4000,4000], density = True )
z = interpn( ( 0.5*(x_e[1:] + x_e[:-1]) , 0.5*(y_e[1:]+y_e[:-1]) ) , data , np.vstack([gaia_DR3_nearby_data[20],gaia_DR3_nearby_data[17]]).T , method = "splinef2d", bounds_error = False)
z[np.where(np.isnan(z))] = 0.0

# sort datapoints, looks better color wise
idx = z.argsort()
HRD_x = np.array(gaia_DR3_nearby_data[20])[idx]
HRD_y = np.array(gaia_DR3_nearby_data[17])[idx]
HRD_c = z[idx]



#%%

# from PARSEC V1.2, get al tracks for stars and prepare them for plotting
# using tracks where metallicity Z = 0.01
# in these files, store L and Teff,
# convert those to M_G and G_BP - G_RP to plot them after

# MODELL, MASS, AGE, LOG_L, LOG_TE, LOG_R, LOG_RAT, M_CORE_HE, M_CORE_C, H_CEN, HE_CEN, C_cen, O_cen, LX, LY, LC, LNEUTR, L_GRAV, H_SUP, HE_SUP, C_SUP, N_SUP, O_SUP, PHASE
# star age is stored in collumn [0], log_10 L in [3], and log_10 Teff in [4]
#PARSEC_folder = 'PARSEC_Z01_tracks/Z0.01Y0.267/'

# UPDATE: made a new directory with specific trakcs, with Gaia photometry added through YBC
# https://sec.center/YBC/ // https://doi.org/10.1051/0004-6361/201936612 
#PARSEC_folder = 'PARSEC_Z01_tracks/YBC_corrected/Z0.014Y0.273/'
#PARSEC_folder = 'PARSEC_Z01_tracks/YBC_corrected/Z0.02Y0.284/'
PARSEC_folder = 'PARSEC_Z01_tracks/YBC_corrected/Z0.01Y0.267/'

# extract all data from each file, and store as 1 subarray per file
# so if we had 4 files, the main data array would be len 4, with [i] being file i
# once we have that, use masses taken from the filename (float(filename[massStringIndex]))
# to make a list of masses, indexes corresponding to the main data bundle
# then, for evolutionary tracks, select a few based on mass
# and for isochrones, use everything

# get all files
folderFiles = os.listdir(PARSEC_folder)
# sort the names by length, so that the ADD and HB files are discarded
allFiles = []
for i in folderFiles:
    if len(i) <= 36:
        allFiles.append(i)



# get all data from files
fullPARSECdataset = []
fullPARSECdatasetMasses = []
for i in allFiles:
    # create empty list for data from 1 file to store in
    PARSECdata = []
    # open .dat file
    with open(f'{PARSEC_folder}{i}', 'r') as file:
        for line in file:
            # now to properly retrieve the data out of these space seperated values,
            # first split the data on space, then eliminate all empty subarrays
            splitLine = line.split(' ')
            cleanLine = [empty for empty in splitLine if empty]
            # clear up the \n at the end of each line
            cleanLine[-1] = cleanLine[-1][:-1]
            # now before storing, check if the current line is header or data
            # if its data, convert into floats before storing
            # if its the header, dont store
            if cleanLine[0] != 'MODELL':
                # also filter by stellar phase, just only storing until the TAMS phase
                # phase 4-5 is the beginning of ZAMS,
                # 5-6 is main sequence,
                # 7 denotes TAMS
                # but now im not sure anymore, as the data jumps quiite agressively
                if float(cleanLine[23]) > 4:# and float(cleanLine[23]) < 9:
                    PARSECdata.append(np.array(cleanLine, dtype=float))

    # now add that entire datafile to the full dataset array
    fullPARSECdataset.append(PARSECdata)
    
    # also get the mass of the current file and store that for later use
    #print((i[-11:-4]))
    fullPARSECdatasetMasses.append(float(i[-11:-4]))
    #print(PARSECdata[0])
    #print(len(PARSECdata))


# now that we have all data, move to using it


#%%

# using the new CMD version of PARSEC data, we need a new way of reading it to use it,
# as the data of all masses and timestamps are in one file

def readOutCMDfile(filePath):
    # create variables to use in reading out the file
    i = 1
    dataStarted = False
    CMDdata = []
    # read the file
    with open(f'{filePath}', 'r') as file:
        for line in file:
            # convert one long line of strings into an array of space seperated elements
            dataLine = line.split(' ')
            # remove \n
            dataLine[-1] = dataLine[-1][:-1]
            # remove '' elements
            dataLine = list(filter(None, dataLine))
    
            # track if the datafile has started displaying a header,
            # signaling when the data will begin
            if dataLine[0] == '#' and dataLine[1] == 'Zini' and dataStarted == False:
                dataStarted = True
    
            # keep track when the file will begin displaying data to ssavve,
            # and when the end of the file is reached
            if dataStarted == True:
                CMDdata.append(dataLine)
            
            # if ending is reached, break loop
            if dataLine[0] == '#isochrone':
                break
    
    
            # go to next line index
            i += 1
    
    # remove the last array, as this is the closing line in the datafile and useless
    CMDdata.pop(-1)
    
    #print(CMDdata)
    
    # now split the data up into timesteps, one subarray per timestep
    ISOdata = []
    
    j = -1
    for i in range(len(CMDdata)):
        if CMDdata[i][0] == '#':
            ISOdata.append([])
            j += 1
        else:
            ISOdata[j].append(CMDdata[i])

    return ISOdata


#%%

# file for isochrones; low time resolution for good visibility
# PARSEC_CMD_file = ...
PARSEC_CMD_file_ISO = 'PARSEC_CMD_isochrone_data/test_logt_1Myr_to_5Gyr_variable_step.txt'
ISOdata = readOutCMDfile(PARSEC_CMD_file_ISO)
#print(len(ISOdata[0][0]))

# file for evolutionary tracks; high time resolution
PARSEC_CMD_file_EVO = 'PARSEC_CMD_isochrone_data/test_logt_4_to_10,5_0,0165_step.txt'
EVOdata = readOutCMDfile(PARSEC_CMD_file_EVO)
#print(len(EVOdata[0][0]))

#print(EVOdata[0][0])
#print(EVOdata[0][0][28], EVOdata[0][0][29], EVOdata[0][0][30])


#%%

# now that the isochrone data is read,
# we now need to use it to create isochrones and maybe even evolutionary tracks
ISO_log_age = []
ISO_G = []
ISO_color = [] # GBP - GRP

# look at the stored data per subarray / timestep
for i in range(len(ISOdata)):
    ISO_log_age.append(float(ISOdata[i][0][2]))
    ISO_G.append([])
    ISO_color.append([])
    
    # during each timestep, get Gmag and color for each mass element
    for j in range(len(ISOdata[i])):
        ISO_G[i].append(float(ISOdata[i][j][28]))
        ISO_color[i].append(float(ISOdata[i][j][29]) - float(ISOdata[i][j][30]))


# make sure the data is saved to plot correctly
ISO_G_plot = ISO_G.copy()
ISO_log_age_plot = ISO_log_age.copy()
ISO_color_plot = ISO_color.copy()
ISO_G_plot = ISO_G.copy()


# plot the isochrones, and do some minor adjustments to the data
for i in range(len(ISO_G_plot)):
    # all isochrones above 10^8 yr have a weird datapoint at the end,
    # so just remove it
    #if ISO_log_age[i] > 8:
    #    ISO_color[i].pop(-1)
    #    ISO_G[i].pop(-1)
    plt.plot(ISO_color_plot[i], ISO_G_plot[i], label=f'isochrone {int(round((10**ISO_log_age_plot[i])/1000000,0))} Myr')
    #plt.text(ISO_color[i][0], ISO_G[i][0], f'{ISO_log_age[i]}', fontsize=7)
plt.xlim(-0.75,5.4)
plt.ylim(16.5,-8.6)
#plt.title('stellar isochrones')
plt.xlabel(r'G$_{BP}$-G$_{RP}$')
plt.ylabel(r'G$_{abs}$')
plt.legend(fontsize=7)
plt.savefig('Figures/candidateFinder/PARSEC_CMD_stellar_isochrones.pdf', dpi=200)
plt.show()


#%%

# now from the isochrone data, also get per timestep the Gmag and color values per stellar mass
# with masses from a list of masses


# for evo lines, use magnitude determination from lum
# Mbol = M_bol,sol - 2.5log10(L/Lsol)
# M_bol,sol = 4.74
# and then use the papers to determine this correction factor, and off which value this is based, maybe color
# M_G = M_bol - BC_G
# ... link
# if that matches with the isochrone determined ages, good, if not just use those instead, with more
# masses shown


# for stellar tracks, as i have both a detailed teff/l and crude gaia bands fot main sequence
# objects, use these to get a manner of bolometric correction to apply to the detailed tracks
# so for a specific G absolute magnitude apply a bolometric correction
# or use a paper in which these are specified for gaia dr3 photometry

#starTrackMasses = np.array([0.45, 0.8, 1.05, 1.4, 2.1, 16])
starTrackMasses = np.array([1.4, 2.1, 3.4, 5, 8, 20, 40])
massShifts = np.array([0.005, 0.005, 0.005, 0.005, 0.01, 0.1, 0.4])
massShift = 0.005
EVO_G = []
EVO_color = [] # GBP - GRP

# create anough subarrays to store for all masses
for i in range(len(starTrackMasses)):
    EVO_G.append([])
    EVO_color.append([])

# look at the stored data per subarray / timestep
for i in range(len(EVOdata)):
    
    massesInSubarray = []
    # during each timestep, get Gmag and color for each mass element
    for j in range(len(EVOdata[i])):
        # get a list of all masses in a specific subarray
        massesInSubarray.append(float(EVOdata[i][j][5]))


        # check for each mass if that mass is in the current timestep / subarray
        # if it is, get the index of that mass in the subarray,
        # and get the Gmag / color values from that index
        for k in range(len(starTrackMasses)):
            # check if the current subarray contains the mass we want, within a certain range
            massAbove = (massesInSubarray >= starTrackMasses[k] - massShift)
            massBelow = (massesInSubarray <= starTrackMasses[k] + massShift)
            checkingMassMatch = np.logical_and(massAbove, massBelow)
            subContainsMass = any(checkingMassMatch)
            # if the mass exists in the current subarray, use the first instance it appears
            # and store the Gmag and color of that index
            if subContainsMass == True:
                firstInstance = np.where(checkingMassMatch == True)[0][0]
                #print(ISOdata[i][firstInstance][5])
                EVO_G[k].append(float(EVOdata[i][firstInstance][28]))
                EVO_color[k].append(float(EVOdata[i][firstInstance][29]) - float(EVOdata[i][firstInstance][30]))

# check length of tracks
#for i in range(len(starTrackMasses)):
#    print(starTrackMasses[i], len(EVO_G[i]))

# plot the evo tracks and make small edits
for i in range(len(starTrackMasses)):
    plt.scatter(EVO_color[i], EVO_G[i], label=f'mass = {starTrackMasses[i]} Msol', s=2)
    plt.text(EVO_color[i][0], EVO_G[i][0], f'{starTrackMasses[i]} Msol', fontsize=7, zorder=200)
plt.xlim(-0.75,2.5)
plt.ylim(8,-8.6)
#plt.title('stellar evolutionary tracks')
plt.xlabel(r'G$_{BP}$-G$_{RP}$')
plt.ylabel(r'M$_{G}$')
plt.legend(fontsize=7)
plt.grid()
plt.savefig('Figures/candidateFinder/PARSEC_CMD_stellar_tracks.pdf', dpi=200)
plt.show()



#%%

# get evolutionary tracks

# masses for which we want the track shown by L and Teff
#PARSECmassList = np.array([0.1, 0.5, 0.75, 1, 2, 5, 10, 20, 30])
#PARSECmassList = np.array([0.45, 0.8, 1.05, 1.4, 2.1, 16])
PARSECmassList = np.array([1.4, 2.1, 3.4, 5, 8, 20, 40])
massText = r'$M_{\odot}$'
track_Ls = []
track_Ts = []
phases = []

# and use added columns from YBC
track_G_abs = []
track_BP_RP = []


for i in PARSECmassList:
    currentMassIndices = np.where(fullPARSECdatasetMasses == i)[0][0]

    # now use this index in the full dataset to get specific mass data,
    # and get all L and Teff
    specificMassL = np.array(fullPARSECdataset[currentMassIndices])[:,3]
    specificMassT = np.array(fullPARSECdataset[currentMassIndices])[:,4]
    phasething = np.array(fullPARSECdataset[currentMassIndices])[:,23]
    
    specificMassG_abs = np.array(fullPARSECdataset[currentMassIndices])[:,25]
    specificMassG_BP = np.array(fullPARSECdataset[currentMassIndices])[:,26]
    specificMassG_RP = np.array(fullPARSECdataset[currentMassIndices])[:,27]
    specificMassG_BP_RP = specificMassG_BP - specificMassG_RP
    
    # add to main array for plotting later
    track_Ls.append(specificMassL)
    track_Ts.append(specificMassT)
    phases.append(phasething)
    
    track_G_abs.append(specificMassG_abs)
    track_BP_RP.append(specificMassG_BP_RP)
    
    plt.scatter(specificMassG_BP_RP, specificMassG_abs)
    plt.show()
#print(max(specificMassG_abs))

#%%


# make evo tacks from the BASTI pipeline
# header: log(t(yr)), (M/Mo), log(L/Lo), logTe, G, G_BP, G_RP, G_RVS

BASTI_path = 'BASTI_tracks'
BASTI_masses = [1,2,5,8,15]
# read out folder
BASTI_fileArray = os.listdir(f'{BASTI_path}')
# filter so that it only returns the masses
BASTI_massArray = [int(element[:4])/100 for element in BASTI_fileArray]

BASTI_tracks_G = []
BASTI_tracks_color = []

# loop over all files, only adding data from the correct masses
for i in range(len(BASTI_fileArray)):
    # if the mass is in the selected mass range, read file and add data
    if BASTI_massArray[i] in BASTI_masses:
        G_arr = []
        color_arr = []
        with open(f'{BASTI_path}/{BASTI_fileArray[i]}', 'r') as file:
            for line in file:
                # convert one long line of strings into an array of space seperated elements
                dataLine = line.split(' ')
                # remove \n
                dataLine[-1] = dataLine[-1][:-1]
                # remove '' elements
                dataLine = list(filter(None, dataLine))
        
                # skip all lines that start with #, is header
                # the rest is data, so store G and color to plot in HRD
                if dataLine[0][0] != '#':
                    G_arr.append(float(dataLine[4]))
                    color_arr.append(float(dataLine[5]) - float(dataLine[6]))
    # now that magnitudes for a single mass track have been saved, add this entire thing to the main
    # array, to keep the same array hierarchy as other tracks, easier to deal with later
    BASTI_tracks_G.append(G_arr)
    BASTI_tracks_color.append(color_arr)


# now test
for i in range(len(BASTI_fileArray)):
    plt.plot(BASTI_tracks_color[i], BASTI_tracks_G[i])
    plt.text(BASTI_tracks_color[i][0], BASTI_tracks_G[i][0], f'{BASTI_massArray[i]}')
plt.show()



#%%

# now do the same for MIST tracks, which ive finally found in GAIA bands
MIST_path = 'MIST_tracks'
#MIST_masses = [1,2,5,8,15]
MIST_masses = [1,2,5,8,20,40]

MIST_fileArray = os.listdir(f'{MIST_path}')
# filter so that it only returns the masses
MIST_massArray = [int(element[:4])/10 for element in MIST_fileArray]

MIST_tracks_G = []
MIST_tracks_color = []

# loop over all files, only adding data from the correct masses
for i in range(len(MIST_fileArray)):
    # if the mass is in the selected mass range, read file and add data
    if MIST_massArray[i] in MIST_masses:
        print(MIST_massArray[i])
        G_arr = []
        color_arr = []
        with open(f'{MIST_path}/{MIST_fileArray[i]}', 'r') as file:
            for line in file:
                # convert one long line of strings into an array of space seperated elements
                dataLine = line.split(' ')
                # remove \n
                dataLine[-1] = dataLine[-1][:-1]
                # remove '' elements
                dataLine = list(filter(None, dataLine))
        
                # skip all lines that start with #, is header
                # the rest is data, so store G and color to plot in HRD
                if dataLine[0][0] != '#':
                    G_arr.append(float(dataLine[26]))
                    color_arr.append(float(dataLine[27]) - float(dataLine[28]))
    # now that magnitudes for a single mass track have been saved, add this entire thing to the main
    # array, to keep the same array hierarchy as other tracks, easier to deal with later
    MIST_tracks_G.append(G_arr)
    MIST_tracks_color.append(color_arr)


# now test
for i in range(len(MIST_fileArray)):
    plt.plot(MIST_tracks_color[i], MIST_tracks_G[i])
    plt.text(MIST_tracks_color[i][0], MIST_tracks_G[i][0], f'{MIST_massArray[i]}')
plt.show()

#%%

# now plot BASTI and MIST toghether
# BASTI
for i in range(len(BASTI_fileArray)):
    plt.plot(BASTI_tracks_color[i], BASTI_tracks_G[i], color='k', linewidth=1)
    plt.text(BASTI_tracks_color[i][0], BASTI_tracks_G[i][0], f'{BASTI_massArray[i]}')

# MIST
for i in range(len(MIST_fileArray)):
    plt.plot(MIST_tracks_color[i], MIST_tracks_G[i], color='darkturquoise', linewidth=1)
    plt.text(MIST_tracks_color[i][0], MIST_tracks_G[i][0], f'{MIST_massArray[i]}')
plt.show()



#%%


# now plot all evolution lines from the specified masses list
for i in range(len(PARSECmassList)):
    plt.scatter(track_Ts[i], track_Ls[i], s=0.1, c=phases[i], cmap='Set1', vmin=1, vmax=10, edgecolor='none')
    #plt.plot(track_Ts[i], track_Ls[i], linewidth=0.5, color='k')
    plt.text(track_Ts[i][0], track_Ls[i][0], f' {PARSECmassList[i]}{massText}', size=4, zorder=200)
plt.xlim(4.8,3.45)
plt.ylim(-1,7)
#plt.title('stellar evolutionary tracks')
plt.xlabel('log T')
plt.ylabel('log L')
plt.grid()
plt.colorbar(location='bottom', aspect=50, label='stellar phase')
plt.savefig('Figures/candidateFinder/PARSEC_V1,2_stellar_evo_phases.pdf', dpi=200)
plt.show()


# now plot all evolution lines from the specified masses list
for i in range(len(PARSECmassList)):
    plt.scatter(track_BP_RP[i], track_G_abs[i], s=0.1, c=phases[i], cmap='Set1', vmin=1, vmax=10, edgecolor='none')
    #plt.plot(track_Ts[i], track_Ls[i], linewidth=0.5, color='k')
    plt.text(track_BP_RP[i][0], track_G_abs[i][0], f' {PARSECmassList[i]}{massText}', size=4, zorder=200)
plt.xlim(-1,4)
plt.ylim(4,-15)
#plt.title('stellar evolutionary tracks')
plt.xlabel('GBP - GRP')
plt.ylabel('M_G')
plt.grid()
plt.colorbar(location='bottom', aspect=50, label='stellar phase')
plt.savefig('Figures/candidateFinder/PARSEC_V1,2_stellar_evo_phases_GAIA.pdf', dpi=200)
plt.show()



#%%

"""
# get isochrones

# timestamps for which we want L and Teff
#PARSECtimeList = [10, 10**3, 10**4, 10**5, 10**6, 1.2*10**7, 10**8, 10**9, 10**10]
PARSECtimeList = [10, 10**5, 10**6, 1.2*10**7, 10**8, 10**9, 10**10]
# create framework for isochrone line storage
isoLinesL = []
isoLinesT = []
for _ in PARSECtimeList:
    isoLinesL.append([])
    isoLinesT.append([])

# for isochrones, mass does not matter, so just iterate through each dataset,
# and save the values for L and T when the age exceeds a specified value
# also take 15 off of the iteration, as the 77 files which are lower mass are at the end,
# which screws with plotting
for i in range(len(fullPARSECdataset)-15):
    timeCounter = 0
    for j in range(len(fullPARSECdataset[i])):
        # when a specified time is passed, add L and T to arrays,
        # and add 1 to a counter to move to the next time target
        age = fullPARSECdataset[i][j][2]
        if age > PARSECtimeList[timeCounter] and timeCounter < len(PARSECtimeList)-1:
            # add to arrays and proliferate
            isoLinesL[timeCounter].append(fullPARSECdataset[i][j][3])
            isoLinesT[timeCounter].append(fullPARSECdataset[i][j][4])
            timeCounter += 1


# now plot all lines
for i in range(len(PARSECtimeList)):
    if len(isoLinesT[i]) > 0:
        #plt.scatter(isoLinesT[i], isoLinesL[i], s=1, edgecolor='none')
        plt.plot(isoLinesT[i], isoLinesL[i], linewidth=0.5)
        plt.text(isoLinesT[i][0], isoLinesL[i][0], f' {PARSECtimeList[i]} yr', size=6)
plt.xlim(4.8,3.3)
plt.ylim(-3,6)
#plt.title('stellar isochrones')
plt.xlabel('log T')
plt.ylabel('log L')
#plt.colorbar(location='bottom', aspect=50, label='time')
plt.savefig('Figures/candidateFinder/PARSEC_V1,2_stellar_isochrones.png', dpi=200)
plt.show()

"""

#%%

# before plotting, convert evolutionary and isochronicx log L and log T into L and T,
# and then into uasble M_G and GBP-GRP values

track_MGs = []
track_colors = []

# print the initial i.e. TAMS values of the T/L tracks
#for i in range(len(track_Ls)):
#    print(track_Ls[i][0], track_Ts[i][0])

for i in range(len(track_Ls)):
    track_MGs.append(LtoM(np.power(10,track_Ls[i])))
    track_colors.append(TeffToBPmRP(np.power(10,track_Ts[i])))

#%%



# now compare the iso evo tracks and good detailed parsec evo tracks
# using the datapoints around ZAMS-TAMS from both to find a correction function
# which links the absolute magnitude of the isochrone tracks to the luminosity from detailed tracks
# making it possible to get the correct magnitude for whatever temperature is given (x axis)


# i.e. use the isochrone data from zams-tams to correct the detailed tracks so it starts at the right
# x and y values, the track itself seems fine

for i in range(len(starTrackMasses)):
    #plt.plot(track_colors[i], track_MGs[i], linewidth=0.42, color='cyan')
    #plt.text(track_colors[i][0], track_MGs[i][0], f' {PARSECmassList[i]}{massText}', size=3)
    # TO DO: change it so that either these tracks also begin at TAMS (roughly)
    #        OR that they end near TAMS, so I can use them to get a bolometric correction function per value
    plt.plot(EVO_color[i], EVO_G[i], linewidth=0.42+((i%2)*0.3), color='b')
    plt.text(EVO_color[i][0], EVO_G[i][0], f' {starTrackMasses[i]}{massText}', size=3, zorder=200)
    plt.scatter(EVO_color[i][0], EVO_G[i][0], c='g',s=20)
    plt.scatter(EVO_color[i][-1], EVO_G[i][-1], c='lime',s=20)
for i in range(len(track_Ls)):
    plt.plot(track_colors[i], track_MGs[i], linewidth=0.42, color='cyan')
    plt.text(track_colors[i][0], track_MGs[i][0], f' {PARSECmassList[i]}{massText}', size=2.5, horizontalalignment='right', zorder=200)
    plt.scatter(track_colors[i][0], track_MGs[i][0], c='r', s=20)
    plt.scatter(track_colors[i][-1], track_MGs[i][-1], c='maroon',s=20)
for i in range(len(track_G_abs)):
    plt.plot(track_BP_RP[i], track_G_abs[i], linewidth=0.5, color='orange')
    plt.text(track_BP_RP[i][0], track_G_abs[i][0], f' {PARSECmassList[i]}{massText}', size=2.5, horizontalalignment='right', zorder=200)
    plt.scatter(track_BP_RP[i][0], track_G_abs[i][0], c='r', s=20)
    plt.scatter(track_BP_RP[i][-1], track_G_abs[i][-1], c='maroon',s=20)
for i in range(len(BASTI_fileArray)):
    plt.plot(BASTI_tracks_color[i], BASTI_tracks_G[i], color='g')
    
plt.scatter(Gcolor, updatedGmag_ABS, c='y', s=0.15, edgecolor='none')
# add lines to read off the magnitude values
plt.vlines(np.linspace(-1,3,(3+1)*10+1), ymin=-15, ymax=8, color='k', linewidth=0.1)
plt.hlines(np.linspace(-15,8,(8+15)*2+1), xmin=-1, xmax=3, color='k', linewidth=0.1)
plt.xlim(-1,3)
plt.ylim(8,-15)
plt.grid()
plt.savefig('Figures/candidateFinder/evoTracks_afterCorrection.pdf', dpi=200)
plt.show()









#%%

"""
isoLinesMG = []
isoLinesColor = []

for i in range(len(isoLinesL)):
    isoLinesMG.append(LtoM(np.power(10,isoLinesL[i])))
    isoLinesColor.append(TeffToBPmRP(np.power(10,isoLinesT[i])))


"""


#%%

# make own extinction tracks based on AV and gaia photometry, not the same as in the ALS III paper
def getReverseGaiaReddeningLines(G_0, BP_0, RP_0, reddenMag):
    # G = G_0 - AV * 0.773
    # color = BP - RP = (BP_0 - AV * 0.958) - (RP_0 - AV * 0.566)
    # so with 1 AV, G becomes less, so birghter, and color sees BP go negative faster than RP, so becomes bluer
    # and use negative AVs to go backwards, useful for making extinction tracks
    # factors are from Yu et al (2026), with initial points of 20kK and 10kK from the ALS II/I paper
    reddenMag = np.array(reddenMag)
    G = G_0 - reddenMag * 0.773
    color = (BP_0 - reddenMag * 0.958) - (RP_0 - reddenMag * 0.566)
    return G, color

G_red_20kK, color_red_20kK = getReverseGaiaReddeningLines(-1.27, -0.360, 0, [0,-2,-4,-6,-8])
G_red_10kK, color_red_10kK = getReverseGaiaReddeningLines(1.324, -0.056, 0, [0,-2,-4,-6,-8])
#print(G_red_20kK, color_red_20kK)
#print(G_red_10kK, color_red_10kK)

# create Hetzsprung-Russel Diaggram (HRD) out of ALS III and Gaia stars

fig, ax = plt.subplots()
#plt.subplots_adjust(top=0.2)
# make gaia HRD, and plot found OB stars on top
#plt.title('HRD with GAIA and ALS III data')
# make custom dots for legend use only
#plt.scatter(-3,0, c='w', label='GAIA DR3 data', edgecolor='black', s=5)
plt.scatter(-3,0, c='m', label='ALS III stars', s=5)
plt.scatter(-3,0, c='yellow', edgecolor='k', linewidth=0.1, label='XGLOs', s=5)
#plt.plot([-3,-3], [0,0], c='cyan', label='Stellar tracks', linewidth=1)
plt.plot([-3,-3], [0,0], c='k', label='Isochrones', linewidth=1, linestyle='--')

# plot everything
#plt.scatter(HRD_x, HRD_y, c=HRD_c, cmap='gray', norm=colors.LogNorm(vmin=0.075, vmax=max(z)), s=0.1, edgecolor='none', alpha=0.2,zorder=3)
#plt.tricontourf(HRD_x, HRD_y, HRD_c, levels=40, vmin=0.025, vmax=420, norm='log', cmap='Greys', antialiased=True)
plt.xlabel(r'$G_{BP} - G_{RP}$')
plt.ylabel(r'$G_{abs}$')

# print all star names and their parameters, i.e. G, G_BP-RP, L/Lsol and Teff
"""
for i in range(38,len(gaiaText)):
    print(f'Star {gaiaNames[i]}')
    print(f'G:      {topG[i]} p/m {topG_err[i]}')
    print(f'BP-RP:  {topGcolor[i]} p/m {topGcolor_err[i]}')
    print(f'L/Lsol: {MtoL(topG[i])} +{MtoL(topG[i])-MtoL(topG[i]+topG_err[i])} {MtoL(topG[i])-MtoL(topG[i]-topG_err[i])}')
    print(f'        {np.log10(MtoL(topG[i]))} +{np.log10(MtoL(topG[i]))-np.log10(MtoL(topG[i]+topG_err[i]))} {np.log10(MtoL(topG[i]))-np.log10(MtoL(topG[i]-topG_err[i]))}')    
    print(f'Teff:   {CtoT(topGcolor[i])} +{CtoT(topGcolor[i])-CtoT(topGcolor[i]+topGcolor_err[i])} {CtoT(topGcolor[i])-CtoT(topGcolor[i]-topGcolor_err[i])}')
    print()
"""

plt.scatter(Gcolor, updatedGmag_ABS, c='m', s=0.5, edgecolor='none', zorder=5)
plt.errorbar(topGcolor, topG, xerr=topGcolor_err, yerr=topG_err, c='yellow', fmt='o', markersize=2, mec='k',mew=0.4, capsize=0.25, capthick=0.25, elinewidth=0.25, zorder=70)
plt.scatter(topGcolor, topG, c='yellow', s=0.42, linewidth=0.001, zorder=7)
plt.xlim(-1.5,5.4)
plt.ylim(14,-9.1)

# bounds from maiz apellaniz: y; 14,-9.1 // x; -0.9,5.4
#for i in range(len(gaiaNames)):
#    plt.text(topGcolor[i], topG[i], f'   {distLabel} = {round(z_names[i]/1000, 3)}kpc, {errLabel} = {round(gaiaErr[i])}', c='w', fontsize=4)




# control stars with known masses
#plt.scatter(expl_COLOR, expl_G_abs, c='darkturquoise', s=5, edgecolor='k', zorder=200)
#for i in range(len(expl_COLOR)):
#    plt.text(expl_COLOR[i], expl_G_abs[i], f' {expl_NAME[i]}, {expl_type[i]}', size=2, color='white', horizontalalignment='right', zorder=200)


# add lines where the Sun should be


# add isochrones and evolution tracks

# evo:
"""
for i in range(len(BASTI_fileArray)):
    plt.plot(BASTI_tracks_color[i], BASTI_tracks_G[i], linewidth=0.42, color='cyan', zorder=100)
    plt.text(BASTI_tracks_color[i][0], BASTI_tracks_G[i][0], f' {BASTI_massArray[i]}{massText}', size=3, horizontalalignment='right', zorder=200)
for i in range(len(MIST_fileArray)):
    plt.plot(MIST_tracks_color[i], MIST_tracks_G[i], linewidth=0.42, color='cyan', zorder=100)
    plt.text(MIST_tracks_color[i][0], MIST_tracks_G[i][0], f'{MIST_massArray[i]}', size=3, horizontalalignment='right', zorder=200)

for i in range(len(track_G_abs)):
    plt.plot(track_BP_RP[i], track_G_abs[i], linewidth=0.42, color='cyan', zorder=100)
    plt.text(track_BP_RP[i][0], track_G_abs[i][0], f' {PARSECmassList[i]}{massText}', size=3, horizontalalignment='right', zorder=200)

for i in range(len(starTrackMasses)):
    #plt.plot(track_colors[i], track_MGs[i], linewidth=0.42, color='cyan')
    #plt.text(track_colors[i][0], track_MGs[i][0], f' {PARSECmassList[i]}{massText}', size=3)
    plt.plot(EVO_color[i], EVO_G[i], linewidth=0.42, color='cyan')
    plt.text(EVO_color[i][0], EVO_G[i][0], f' {PARSECmassList[i]}{massText}', size=3)
#"""
# isochrones:
"""

# use lime as color, because I used cyan for tracks
for i in range(len(PARSECtimeList)):
    if len(isoLinesColor[i]) > 0:
        colorValue = f'{int(np.round(9 * (i/len(PARSECtimeList))))}'
        ageColor = colorValue + colorValue
        #plt.scatter(isoLinesT[i], isoLinesL[i], s=1, edgecolor='none')
        plt.plot(isoLinesColor[i], isoLinesMG[i], linewidth=0.42, c=f'#{ageColor}FF{ageColor}', linestyle='--')
        if PARSECtimeList[i] <= 0:
            timeText = 0
        else:
            timeText = np.log10(PARSECtimeList[i])
        plt.text(isoLinesColor[i][0], isoLinesMG[i][0], f' 10^{np.round(timeText,1)} yr', size=3)

"""

for i in range(len(ISO_G_plot)):
    # all isochrones above 10^8 yr have a weird datapoint at the end,
    # so just remove it
    #if ISO_log_age[i] > 8:
    #    ISO_color[i].pop(-1)
    #    ISO_G[i].pop(-1)
    colorValue = f'{int(np.round(9 * (i/len(ISO_G_plot))))}'
    ageColor = colorValue + colorValue
    ax.plot(ISO_color[i], ISO_G[i], linewidth=0.33, c=f'k', linestyle='--', zorder=10)
    #ax.text(ISO_color[i][0], ISO_G[i][0], f'{int((10**ISO_log_age[i]/1000000))} Myr', fontsize=3)
# and the corresponding text
ax.text(-0.95,-7.76, '1 Myr', fontsize=6)
ax.text(1.9,-7.6, '10 Myr', fontsize=6)
ax.text(2.05,-5.4, '40 Myr', fontsize=6)
ax.text(2.31,-4.55, '100 Myr', fontsize=6)
ax.text(2.5,-3.4, '500 Myr', fontsize=6)
ax.text(2.85,-2.05, '1 Gyr', fontsize=6)
ax.text(3.3,-1.25, '5 Gyr', fontsize=6)


    
# add extinction tracks, 20kK and 10kK
# from ALS III paper, https://arxiv.org/pdf/2508.14875
# 20 kK
#ax.plot([-0.62, 1.18, 2.4, 3.4, 4.45],[-1.3, 1.5, 3.65, 5.5, 7.4], linestyle='dashed', color='b', linewidth=0.5)
#ax.plot([-0.360,1.186,2.406,3.465,4.476],[-1.27,1.470,3.690,5.588,7.326], linestyle='dashed', color='b',marker='o',ms=2, mfc='white',mew=0.7, mec='k', linewidth=1, zorder=70)
ax.plot(color_red_20kK,G_red_20kK, linestyle='dashed', color='b',marker='o',ms=2, mfc='white',mew=0.7, mec='k', linewidth=1, zorder=72)
ax.text(2.1,2.95,'20 kK Extinction track', fontsize=6, rotation=-28, horizontalalignment='center', verticalalignment='center')
# 10 kK
#ax.plot([-0.05, 1.4, 2.58, 3.61, 4.65],[1.4, 4, 6.1, 8, 9.8], linestyle='dashed', color='darkturquoise', linewidth=0.5)
#ax.plot([-0.056,1.403,2.591,3.650,4.669],[1.324,3.957,6.123,8.008,9.706], linestyle='dashed', color='darkturquoise',marker='o',ms=2, mfc='white',mew=0.7, mec='k', linewidth=1, zorder=70)
ax.plot(color_red_10kK,G_red_10kK, linestyle='dashed', color='darkturquoise',marker='o',ms=2, mfc='white',mew=0.7, mec='k', linewidth=1, zorder=70)
ax.text(2.4,5.55,'10 kK Extinction track', fontsize=6, rotation=-28, horizontalalignment='center', verticalalignment='center')

ax.plot([-0.560,-0.560,-0.429,-0.273,-0.153,0.000,0.400,0.621,0.832,1.047,1.287,1.422,1.585,1.774,1.843,2.018,2.349],[-5.842,-3.703,-1.939,-0.414,0.709,1.618,2.807,3.610,4.666,5.588,6.484,7.059,7.888,9.037,9.572,10.521,11.698], color='k', linewidth=0.7, zorder=50)
ax.text(1.98,11.1,'ZAMS', fontsize=6, rotation=-45)


# add secondary axes;
# Y: M_G, L_L_sol
# X: G_BP-G_RP, T_eff, (stellar type (optional))
#secax_x = ax.secondary_xaxis('top', functions=(CtoT, TtoC))
#secax_x.set_xlabel(r'T$_{eff}$ $[K]$')
#secax_x.set_xticks([3000, 4000, 30000], [3000, 4000, 30000], size=7)


#secax_y = ax.secondary_yaxis('right', functions=(MtoL, LtoM))
#secax_y.set_ylabel(r'$L/L_{\odot}$')
#secax_y.set_yticks([0.0001, 0.01, 1, 100, 10000], [r'10$^{-4}$', r'10$^{-2}$', r'10$^{0}$', r'10$^{2}$', r'10$^{4}$'], size=7)

# make background darker to get a better contrast
#ax.set_facecolor("gray")
ax.set_aspect(1/3.66666666)

# add vertical lines for Teffs / GAIA colors for spectral class seperation
# and letters of the spectral classes
transitionColors = [-0.45, 0.0, 0.3, 0.65, 0.95, 1.55]
specClassColors = [-0.6,-0.225, 0.15, 0.475, 0.8, 1.25, 1.9]
specClasses = ['O', 'B', 'A', 'F', 'G', 'K', 'M']

#ax.vlines(transitionColors, ymin=-8.6, ymax=16.5, color='k', linestyle='--', linewidth=0.2)
#for i in range(len(specClasses)):
#    ax.text(specClassColors[i],14, f'{specClasses[i]}', fontsize=4, ha="center", va="center")


plt.xticks([-1,0,1,2,3,4,5],[-1,0,1,2,3,4,5], size=7)
plt.yticks([-7.5,-5,-2.5,0,2.5,5,7.5,10,12.5,15], [-7.5,-5,-2.5,0,2.5,5,7.5,10,12.5,15], size=7)
plt.grid(which='major', color='grey', linestyle=':', linewidth=0.2)
plt.grid(which='minor', color='lightgrey', linestyle=':', linewidth=0.2)
plt.minorticks_on()
#plt.legend(loc='upper right', fontsize=7)
plt.tight_layout()
plt.savefig('Figures/candidateFinder/HRD_ALS3_and_XGLOs.pdf', bbox_inches='tight', dpi=400)
plt.show()



#%%


# now for all stars, retrieve their spectral types from the simbad database

# now that we have a star selection, we can use the IDs of these stars to get their details
#"""
# get the SIMBAD (popular) IDs of the stars
starsToRetrieve = updatedNames[gaiaText]

def getSIMBADdata(starsToRetrieve):
    """
    Returns a dataset of stars and properties,
    and the index of each star in the original name list, as the sorting is different
    """

    starNameList = ['GAIA DR3 ' + ID for ID in starsToRetrieve]
    
    SIMBAD_IDs = []
    for i in range(len(starNameList)):
        starsies = list(Simbad.query_object(f"{starNameList[i]}")['MAIN_ID'])[0]
        SIMBAD_IDs.append(starsies)
    
    #print(SIMBAD_IDs)
    
    # now convert this array into something that can be read by the SIMBAD ADQL query
    # (gaia ids dont work, so this conversion for finding SIMBAD ids is needed)
    queryString = '('
    for i in range(len(SIMBAD_IDs)):
        queryString += f"'{SIMBAD_IDs[i]}'"
        if i != len(SIMBAD_IDs) - 1:
            queryString += ', '
    queryString += ')'
    
    
    # first to clear out anything left, clear the cache
    Simbad.clear_cache()
    
    # now that we have the main ids SIMBAD uses for each of these stars,
    # we can use those to do a query to retrieve star details
    
    # make a string for columns requested, to make adding or removing a column overseeable
    #https://simbad.cds.unistra.fr/simbad/sim-tap/tables
    queryColumns = 'main_id, ra, dec, plx_value, plx_err, pmra, pmdec, pm_err_maj, pm_err_min, pm_err_angle, rvz_radvel, rvz_err, sptype'
    queryTable = 'basic JOIN mesSpT ON basic.oid = mesSpT.oidref'
    columnNames = queryColumns.split(', ')
    #print(columnNames)
    
    # do the data query
    
    # must be ordere the same as the GAIA DR3 name array, which is ordered in
    # used in astroquery 0.4.7, should work in 0.4.11 too, standard query command
    SIMBAD_data = Simbad.query_tap(f"SELECT {queryColumns} FROM {queryTable} WHERE main_id IN {queryString}")
    
    #SIMBAD_data = []
    #SIMBAD_data.append(Simbad.query_tap(f"SELECT {queryColumns} FROM basic WHERE main_id IN ('{SIMBAD_IDs[0]}')"))
    #SIMBAD_data.append(Simbad.query_tap(f"SELECT {queryColumns} FROM basic WHERE main_id IN ('{SIMBAD_IDs[1]}')"))
    #SIMBAD_data = Simbad.query_tap(f"SELECT {queryColumns} FROM basic WHERE main_id IN {queryString}")
    
    #print(SIMBAD_data[0])
    #print(np.array(SIMBAD_data['main_id']))
    
    #print(len(SIMBAD_data.columns), SIMBAD_data.columns)
    # also for some datapoints, if they are not known, replace them with nan
    for i in range(len(SIMBAD_data.columns)):
        SIMBAD_data[f'{columnNames[i]}'] = np.where(SIMBAD_data[f'{columnNames[i]}'] == '--', None, SIMBAD_data[f'{columnNames[i]}'])
    
    
    
    
    # after this is done and all data from SIMBAD is saved,
    # add the galactic longitudes and latitudes (l and b)
    starData = SIMBAD_data.copy()
    
    # BEFORE DOING THIS, keep in mind that the SIMBAD
    #starData['l'] = updatedLONGs[gaiaText]
    #starData['b'] = updatedLATs[gaiaText]
    #starData['dist'] = 1000/starData['plx_value']
    #starData['elev'] = starData['dist'] * np.cos(np.radians(np.multiply(np.add(starData['b'], -90), -1)))
    
    # show the data to test
    #print(starData)
    
    # clear cache just to be neat about things
    Simbad.clear_cache()
    
    # now trace back which stars are at which original index
    starIndices = np.ones(len(starData))
    for i in range(len(SIMBAD_IDs)):
        starIndex = np.where(starData['main_id'] == SIMBAD_IDs[i])[0]
        #print(SIMBAD_IDs[i], starIndex)
        starIndices[starIndex] = i
    
    starIndices = starIndices.astype(np.int64)
    #print(starIndices, len(np.unique(starIndices)))
    
    return starData, starIndices, SIMBAD_IDs

starData, starIndices, SIMBAD_IDs = getSIMBADdata(starsToRetrieve)

# now that the data has been gathered of the star selection,
# we can analyse that and do some maths

#print(starData)

#testquery = starData.copy()

# remove all rows with/without nan values for a certain column (probably rv, pm is never nan)
#isNan = pd.notnull(testquery['rvz_radvel'])
#print(isNan)
#filtered_data = testquery[isNan]

#print(starData['main_id','plx_value'])

#"""






"""

# TO-DO: make this the same as gaia, where i have a local thing instead,
#        unless i need an update or new values
SIMBADfileName = 'SIMBAD_candiData'
SIMBADneedsToUpdate = True

def getSIMBADdata(starsToRetrieve, SIMBADneedsToUpdate=False, SIMBADfileName='SIMBAD_candiData'):
    if os.path.isfile(f"{SIMBADfileName}.csv") == True and needsToUpdate == False:
        # file exists and update not required, so do not query
        print(f'Reading local file {SIMBADfileName}.csv...')
        headerArray, columnArray = readCSV(f'{SIMBADfileName}')
        
        # if this is the case, convert column arrays into arrays i can use
        starData = columnArray[0]
        starIndices = columnArray[1]
        SIMBAD_IDs = columnArray[2]
        
    else:
        # file does not exist (or needs update),
        # so query and create / write to that file
        print(f'Querying SIMBAD Archive for data, storing in {SIMBADfileName}...')
        
        starData, starIndices, SIMBAD_IDs = querySIMBAD(starsToRetrieve)
        
        print(len(starData), len(starIndices), len(SIMBAD_IDs))
        
        # write into csv in case the SIMBAD archive server is down again
        headerArray = ['starData', 'starIndices', 'SIMBAD_IDs']
        columnArray = [starData, starIndices, SIMBAD_IDs]
        
        # create the file
        writeCSV(f'{SIMBADfileName}', starsToRetrieve, headerArray, columnArray)

        return starData, starIndices, SIMBAD_IDs

print(starData, starIndices, SIMBAD_IDs)

starData, starIndices, SIMBAD_IDs = getSIMBADdata(starsToRetrieve, False, 'SIMBAD_candiData')


print(starData, starIndices, SIMBAD_IDs)

#"""













#%%




# now with the spectral types found out, we can add them to our dataset

###  REQUIRES ACCESS TO SIMBAD WEBSERVER  ###

candidateSIMBADnames = [None] * (len(starsToRetrieve))
# make this nested subarrays as some stars have multiple types associated
candidateSpecTypes = [[] for _ in range(len(starsToRetrieve))]

for i in range(len(starIndices)):
    # create array in which all SIMBAD names and respective spectral classes
    # are at the same index as the candidate list used everywhere
    candidateSIMBADnames[starIndices[i]] = np.array(starData['main_id'])[i]
    candidateSpecTypes[starIndices[i]].append(np.array(starData['sptype'])[i].replace(' ',''))

# now just to clean up, if a subarray is empty, replace it with None, and if its just 1 value,
# replace the subarray with that value
for i in range(len(candidateSpecTypes)):
    if len(candidateSpecTypes[i]) < 2:
        if len(candidateSpecTypes[i]) == 1:
            candidateSpecTypes[i] = candidateSpecTypes[i][0]
        # must be [] then
        else:
            candidateSpecTypes[i] = None

# check if it works, and it does
#print(starsToRetrieve)
#print(candidateSIMBADnames)
#print(candidateSpecTypes)

# and now replace them in the overarching array of all stars
# (optional)
# it works, but the result is list(...) elements, which is annoying to look at in the terminal
updatedSpecTypes[gaiaText] = candidateSpecTypes
#print(updatedSpecTypes[gaiaText])

#%%

print(updatedSpecTypes[gaiaText])



#%%


# histogram with declination on the 
# convert dec to usable values
#result = [s[:N] for s in strings]

DECdegs = np.array([int(i[0:3]) for i in updatedDECs])
DECmins = np.array([int(i[4:6]) for i in updatedDECs]) / 60
DECsecs = np.array([float(i[7:]) for i in updatedDECs]) / 3600
nonTextDECs = DECdegs + DECmins + DECsecs

# and create filtered list
# greater than magnitude X => objects dimmer than magnitude X
magFilter = 10
DECsFilteredUp = nonTextDECs[updatedGmag > magFilter]
DECsFilteredDown = nonTextDECs[updatedGmag < magFilter]


# plot
plt.hist(nonTextDECs, bins=50, range=[-90,90], label='non-filtered data')
filterLabel = r'm$_{G}$'
plt.hist(DECsFilteredUp, bins=50, range=[-90,90], label=f'filtered data, {filterLabel} > {magFilter}')
plt.hist(DECsFilteredDown, bins=50, range=[-90,90], label=f'filtered data, {filterLabel} < {magFilter}', alpha=0.75)
plt.legend()
#plt.title('ALS III OB stars, sorted by declination')
plt.xlabel(r'Declination [${\degree}$]')
plt.ylabel('star count')
plt.savefig('Figures/candidateFinder/ALS3_O_star_DEC_distr.pdf', dpi=200)
plt.show()





#%%


# positional analysis of data, looking at locating spiral arms, extinction, etc.

# look at top down view of ALS3 data, and at GAIA DR3 data,
# see if arm are visible in density mappings

# maybe make points of where arms should be,
# like I did with constellations if the aitoff plots


# get gaia data for large distances
gaia_map_fileName = 'OB_selection'
gaia_DR3_nearby_data = readGAIACSV(f'{gaia_map_fileName}')

# and the galactic center distance
R_kpc_sol = 8

# save GAIA positional data
gaiaPRLXs = gaia_DR3_nearby_data[7]
gaiaDISTs = np.divide(1, gaiaPRLXs) # returns in kpc, do 1000/___ for pc
gaiaLONGs = gaia_DR3_nearby_data[23]
gaiaLATs = gaia_DR3_nearby_data[24]
gaiaPM_r = gaia_DR3_nearby_data[11] * u.mas/u.yr
gaiaPM_d = gaia_DR3_nearby_data[13] * u.mas/u.yr
gaiaRVs = gaia_DR3_nearby_data[21] * u.km/u.s


gaiaX, gaiaY, gaiaZ = cartesianConversion(gaiaDISTs, gaiaLONGs, gaiaLATs)
#gaiaX = gaiaDISTs * np.cos(np.radians(gaiaLONGs)) * np.sin(np.radians(np.multiply(np.add(gaiaLATs, -90), -1)))
#gaiaY = gaiaDISTs * np.sin(np.radians(gaiaLONGs)) * np.sin(np.radians(np.multiply(np.add(gaiaLATs, -90), -1)))
#gaiaZ = gaiaDISTs * np.cos(np.radians(np.multiply(np.add(gaiaLATs, -90), -1)))


plt.scatter(gaiaX,gaiaY, s=0.01)
#plt.title(f'{gaia_map_fileName}')
plt.xlim(-10,10)
plt.ylim(-10,10)
plt.show()


#%%

ALS3_x, ALS3_y, ALS3_z = cartesianConversion(updatedDISTs, updatedLONGs, updatedLATs)
#ALS3_x = updatedDISTs * np.cos(np.radians(updatedLONGs)) * np.sin(np.radians(np.multiply(np.add(updatedLATs, -90), -1)))
#ALS3_y = updatedDISTs * np.sin(np.radians(updatedLONGs)) * np.sin(np.radians(np.multiply(np.add(updatedLATs, -90), -1)))
#ALS3_z = updatedDISTs * np.cos(np.radians(np.multiply(np.add(updatedLATs, -90), -1)))


# from this, make overdensity calculations
# as is done in Ge et al. 2024, do this in a 6x6kpc box, centered around the sun
pixel_size = 0.1 # kpc
box_side_size = 20 # kpc
box_pixels = int(box_side_size / pixel_size)
pixel_borders = np.linspace(-box_side_size/2,box_side_size/2, box_pixels)

rho_surf, xedges, yedges = np.histogram2d(gaiaX, gaiaY, bins=(pixel_borders, pixel_borders))
rho_surf = rho_surf.T
rho_surf_avg = np.average(rho_surf)#rho_surf[int(box_pixels/2)][int(box_pixels/2)]

overdensity = (rho_surf - rho_surf_avg) / rho_surf_avg

fig, ax = plt.subplots()
#ax = fig.add_subplot(title='OB star overdensity')
#plt.title('OB star overdensity')
im = plt.imshow(overdensity, interpolation='nearest', origin='lower', extent=[xedges[0], xedges[-1], yedges[0], yedges[-1]], cmap='seismic', norm=colors.LogNorm(vmin=0.1, vmax=1000), zorder=0)
#plt.scatter(gaiaX, gaiaY, s=0.1, c='b', edgecolor='none', alpha=0.05)

# sun position
plt.text(0, 0.1*(box_side_size/2), 'Sun', ha="center", va="center")

# add a point for the galactic center
if box_side_size/2 > 8.5:
    plt.scatter([R_kpc_sol],[0], s=1, c='k', zorder=10)
    plt.text(R_kpc_sol, 0.1*(box_side_size/2), 'Sgr A*', ha="center", va="center")

# add predicted spiral arm locations
# model used is shown in use_model,
# remember to cite SpiralMap people
spirals = sp.main_(Rsun=R_kpc_sol,print_=False)
use_model = 'Taylor_Cordes_1992'
use_arm = 'all'
plotattrs = {'plot':True,'coordsys':'HC','markersize':1,'markSunGC':True,'polarproj':False,'linewidth':5}
spirals.readout(plotattrs,model=use_model,arm=use_arm)

# ALS3 data
plt.scatter(ALS3_x/1000, ALS3_y/1000, s=0.1, c='r', edgecolor='none', zorder=10)

# general settings
plt.ylim(-box_side_size/2,box_side_size/2)
plt.xlim(-box_side_size/2,box_side_size/2)
#plt.xticks(np.linspace(-20,20,80))
#plt.yticks(np.linspace(-20,20,80))
plt.ylabel('y [kpc]')
plt.xlabel('x [kpc]')
plt.colorbar(im, ax=ax, label='overdensity')
plt.grid(linewidth=0.2)
plt.tight_layout()
plt.savefig("Figures/candidateFinder/overdensity.png", dpi=500)
plt.show()





#%%

# TIME FOR PROPER MOTION ANALYSIS

# plot all proper motions of all ALS3 stars as a function of galactic longitude
updatedPMs = (updatedPM_long**2 + updatedPM_lat**2)**0.5
updatedPMs_err = (updatedPM_long_err**2 + updatedPM_lat_err**2)**0.5

# and convert the mas/yr dataset into km/s
# delta ~ d/D, so d ~ delta * D
PMsInKMperS = (updatedPMs / 1000) * (np.pi/(180 * 3600)) * updatedDISTs * 30856775814913.673 * (1/31556952)
#             mas/yr to arcsec/yr     as/yr to rad/yr    rad/yr to pc/yr    pc/yr to km/yr   km/yr to km/s

# and also do error propogation
PMsInKMperS_err_min = (((updatedPMs_err / 1000) / (updatedPMs / 1000))**2 + (updatede_DISTs_min/updatedDISTs)**2)**0.5 * PMsInKMperS
PMsInKMperS_err_plus = (((updatedPMs_err / 1000) / (updatedPMs / 1000))**2 + (updatede_DISTs_plus/updatedDISTs)**2)**0.5 * PMsInKMperS

"""
# full dataset
plt.errorbar(updatedLONGs, updatedPMs, yerr=updatedPMs_err, color='b', fmt='o', markersize=0.5, capsize=0.25, capthick=0.25, elinewidth=0.25, label='ALS III dataset', zorder=0)
# scale height subsample
plt.errorbar(updatedLONGs[gaiaText], updatedPMs[gaiaText], yerr=updatedPMs_err[gaiaText], color='r', fmt='o', markersize=0.5, capsize=0.25, capthick=0.25, elinewidth=0.25, label='runaway candidates', zorder=5)
#plt.ylim(0,50)
#plt.yscale('log')
#plt.title('Angular proper motion distributions, uncorrected for galactic rotation')
plt.xlabel(r'$l$ [$\degree$]')
plt.ylabel(r'$\mu$ [mas/yr]')
plt.xticks([0,60,120,180,240,300,360], [0,60,120,180,240,300,360])
plt.legend()
plt.show()
"""


plt.errorbar(updatedLONGs, PMsInKMperS, yerr=(PMsInKMperS_err_min, PMsInKMperS_err_plus), color='b', fmt='o', markersize=0.5, capsize=0.25, capthick=0.25, elinewidth=0.25, label='ALS III stars', zorder=0)
plt.errorbar(updatedLONGs[gaiaText], PMsInKMperS[gaiaText], yerr=(PMsInKMperS_err_min[gaiaText], PMsInKMperS_err_plus[gaiaText]), color='r', fmt='o', markersize=0.5, capsize=0.25, capthick=0.25, elinewidth=0.25, label='runaway candidates', zorder=5)
# and a line where the runaway threshold is, roughtly 30 km/s
plt.hlines([30], xmin=0, xmax=360, color='k', linestyle='--', label='runaway threshold; ~30 km/s', zorder=10)
#plt.title('Transverse velocity distributions, uncorrected for galactic rotation')
plt.xlabel(r'$l$ [$\degree$]')
plt.ylabel(r'$v_{T}$ [km/s]')
plt.legend(fontsize=8)
plt.xticks([0,60,120,180,240,300,360], [0,60,120,180,240,300,360])
plt.ylim(-7,550)
plt.xlim(-5,365)
plt.grid()
plt.savefig('Figures/candidateFinder/transverseVelocities.pdf', dpi=200)
plt.show()



plt.errorbar(updatedLONGs, updatedPM_long, yerr=updatedPM_long_err, color='b', fmt='o', markersize=0.5, capsize=0.25, capthick=0.25, elinewidth=0.25, label='longitudinal PM', zorder=0)
plt.errorbar(updatedLONGs, updatedPM_lat, yerr=updatedPM_lat_err, color='r', fmt='o', markersize=0.5, capsize=0.25, capthick=0.25, elinewidth=0.25, label='latitudinal PM', zorder=5)
#plt.scatter(updatedLONGs, updatedPM_long, color='b', edgecolor='none', s=0.5, label='longitudinal')
#plt.scatter(updatedLONGs, updatedPM_lat, color='r', edgecolor='none', s=0.5, label='latitudinal')
# and a line where the runaway threshold is, roughtly 30 km/s
#plt.title('Proper motion distributions, uncorrected for galactic rotation')
plt.xlabel(r'$l$ [$\degree$]')
plt.ylabel(r'$\mu$ [mas/yr]')
plt.legend(fontsize=8)
plt.xticks([0,60,120,180,240,300,360], [0,60,120,180,240,300,360])
plt.ylim(-20,20)
plt.xlim(-5,365)
plt.grid()
plt.savefig('Figures/candidateFinder/properMotions.pdf', dpi=200)
plt.show()

#%%

# and a crude first conversion for one plot below
pm_to_kms_l = (updatedPM_long / 1000) * (np.pi/(180 * 3600)) * updatedDISTs * 30856775814913.673 * (1/31556952)
pm_to_kms_b = (updatedPM_lat / 1000) * (np.pi/(180 * 3600)) * updatedDISTs * 30856775814913.673 * (1/31556952)

# also make a figure (for the poster mostly) that shows all XGLOs in l,b space,
# with vectors showing uncorrected proper motion in km/s along these axes
plt.scatter(aitoff_LONGs[gaiaText], updatedLATs[gaiaText], s=15,edgecolor='none', marker='*', zorder=15)
plt.scatter(0,0,s=20,c='k')
#plt.scatter(updatedLONGs, PlaneElevation_nonABS, c='r', s=0.3, edgecolor='none')
plt.quiver(aitoff_LONGs[gaiaText], updatedLATs[gaiaText], pm_to_kms_l[gaiaText], pm_to_kms_b[gaiaText], width=2/1000, zorder=20)
plt.quiver(130, 60, [0], [100], width=2/1000)
plt.quiver(130, 60, [100], [0], width=2/1000)
plt.text(130, 60, '100 km/s ', fontsize=7, horizontalalignment='right')
plt.ylim(-90,90)
plt.yticks(np.linspace(-90,90,13), np.linspace(-90,90,13))
plt.xticks(np.linspace(-180,180,13), np.linspace(-180,180,13))
plt.grid(linewidth=0.25)
plt.savefig('Figures/candidateFinder/properMotions_KMS_map_uncorrected_b.pdf', dpi=200)
plt.show()

# also make a figure (for the poster mostly) that shows all XGLOs in l,b space,
# with vectors showing uncorrected proper motion in km/s along these axes
plt.scatter(aitoff_LONGs[gaiaText], PlaneElevation_nonABS[gaiaText], s=15,edgecolor='none', marker='*',zorder=15)
plt.scatter(0,0,s=20,c='k')
#plt.scatter(updatedLONGs, PlaneElevation_nonABS, c='r', s=0.3, edgecolor='none')
plt.quiver(aitoff_LONGs[gaiaText], PlaneElevation_nonABS[gaiaText], pm_to_kms_l[gaiaText], pm_to_kms_b[gaiaText], width=2/1000, zorder=20)
plt.quiver(130, 1500, [0], [100], width=2/1000)
plt.quiver(130, 1500, [100], [0], width=2/1000)
plt.text(130, 1500, '100 km/s ', fontsize=7, horizontalalignment='right')
plt.yticks(np.linspace(-2000,2000,11), np.linspace(-2000,2000,11))
plt.xticks(np.linspace(-180,180,13), np.linspace(-180,180,13))
plt.grid(linewidth=0.25)
plt.savefig('Figures/candidateFinder/properMotions_KMS_map_uncorrected_Z.pdf', dpi=200)

#print(f'median in b: {round(np.median(updatedPM_lat),3)} mas/yr\nmedian in l: {round(np.median(updatedPM_long),3)} mas/yr')


#%%


def MW_PotentialAccel(r, Pot, r0, v0):
    """
    A function to use a potential model from galpy, calculate the sperical part,
    and from that calculate the 3D force vector on a particle at position r = [x,y,z]
    """
    # for galpy, values for r must be in kpc, not meters
    m_to_kpc = 1 / (3.08567758128 * 10**19)
    r = r * m_to_kpc
    
    # get cylindrical and sphreical Rs
    dist = (r[0]**2 + r[1]**2)**0.5
    z = r[2]
    r_tot = (r[0]**2 + r[1]**2 + r[2]**2)**0.5
    # test if the potential given is a single defined potential, or a combination of multiple
    if isinstance(Pot, list) == True:
        # get cylindrical forces
        Pot_Force_R = 0
        Pot_Force_z = 0
        for PotIndex in range(len(Pot)):
            Pot_Force_R += Pot[PotIndex].Rforce(dist/r0,z/r0)
            Pot_Force_z += Pot[PotIndex].zforce(dist/r0,z/r0)
            #print(Pot_Force_R)
    else:
        Pot_Force_R = Pot.Rforce(dist/r0,z/r0)
        Pot_Force_z = Pot.zforce(dist/r0,z/r0)

    #print(Pot_Force_R)
    
    # convert to physical units (first from galpy to physical, then from that to m/s^2)
    Pot_Force_R_phys = Pot_Force_R * conversion.force_in_kmsMyr(v0, r0) * 3.169*10**(-11)
    Pot_Force_z_phys = Pot_Force_z * conversion.force_in_kmsMyr(v0, r0) * 3.169*10**(-11)

    #print(Pot_Force_R, Pot_Force_R_phys)

    # get altitude and azimuth w.r.t. galactic core
    # altitude can be -90 to +90 degrees
    # azimuth can be 0 to 360 degrees
    #altitude = np.arctan(r[2] / r_tot) # not needed, as we have the z component as parameter
    azimuth = np.arctan2(r[1], r[0])
    
    #print(azimuth)
    
    # with those angles, split spherical force up into cartesian parts
    a_x = Pot_Force_R_phys * np.cos(azimuth)
    a_y = Pot_Force_R_phys * np.sin(azimuth)
    a_z = Pot_Force_z_phys
    
    # combine into vector
    a = np.array([a_x, a_y, a_z])
    #print(a)
    return a




# make a graph with elevation dependent rotation curves based on acceleration based orbital velocities
# and compare the z=0 one to the original vcirc method, maybe finding a way to do elevation dependent
# rotation curves if it matches
R_examples = np.linspace(0.01,40,1001) # [kpc]
z_examples = [0,1,2,3,4,5,10,20] # [kpc]
v_orb = []

# make model accurate rotation curve
v_model = []
for i in range(len(R_examples)):
    v_model.append(vcirc(MWPotential2014, R_examples[i]/8) * 220 / vcirc(MWPotential2014, 8/8))

# get orbital/circular velocities for different elevations above the plane
for i in range(len(z_examples)):
    v_orb.append([])
    for j in range(len(R_examples)):
        # calculate the acceleration on a particle at the galactic plane
        a_plane = MW_PotentialAccel(np.array([R_examples[j]*(3.08567758128 * 10**19),0,z_examples[i]*(3.08567758128 * 10**19)]), MWPotential2014, 8, 220)
        a_tot = (a_plane[0]**2 + a_plane[1]**2 + a_plane[2]**2)**0.5
        v_orb[i].append((np.abs(np.array(a_tot)*np.array(R_examples[j]*(3.08567758128 * 10**19))))**0.5/1000)



# now plot all
plt.plot(R_examples, v_model, linestyle='dashed', color='k', zorder=20, label='galpy vcirc()')
for i in range(len(v_orb)):
    plt.plot(R_examples, v_orb[i], label=f'z = {z_examples[i]} kpc', zorder=0+i)
plt.ylim(0,300)
plt.xlim(0,40)
plt.ylabel('v$_{c}$ [km/s]')
plt.xlabel('R [kpc]')
plt.grid()
plt.legend(fontsize=8)
plt.savefig('Figures/candidateFinder/rotationCurves_elevation.pdf', dpi=200)
plt.show()



#%%


def getModelVelocities(longs,lats,dists,dists_err_plus,dists_err_min,pm_ls,pm_bs,rvs=np.zeros(len(updatedPM_long))):
    """
    This function determines modelled values for transverse and radial velocities
    for given coordinates, using the model for the galactic potential from galpy,
    adapted from the work of Bovy (2014), and the determined velocity at our
    radius from the center of 8.34 pm 0.16 kpc which is 240 pm 8 km/s
    from Reid et al. (2014)
    """
    # Galactic coordinates
    l = longs * u.deg
    b = lats * u.deg
    d = dists/1000 * u.kpc
    # errors on distances
    d_err_plus = dists_err_plus/1000 * u.kpc
    d_err_min = dists_err_min/1000 * u.kpc
    
    # Proper motions
    pm_l = pm_ls * u.mas/u.yr
    pm_b = pm_bs * u.mas/u.yr
    
    # Radial velocity (if known)
    rv = rvs * u.km/u.s
    
    # create a skycoord item to use to make everything galactocentric
    c = SkyCoord(l=l, b=b, distance=d,
                 pm_l_cosb=pm_l, pm_b=pm_b,
                 radial_velocity=rv,
                 frame='galactic')
    
    # make frame galactocentric
    gc = c.transform_to(Galactocentric)
    
    # IMPORTANT: NOW THAT THE POSITIONS ARE REDETERMINED IN CARTESIAN COORDINATES, AND I ONLY
    # USE X AND Y, NOT Z, THE RADIAL AND TRANSVERSE VELOCITY COMPONENTS ARE IN THE PLANAR FIELD
    # ONLY, SO THIS CORRECTLY MODELS THE RADIAL VELOCITY FROM GALACTIC ROTATION ONLY, LEAVING
    # THE PECULIAR VELOCITY RADIAL OR TRANSVERSE UNTOUTCHED
    
    # "
    # The Cartesian frame associated with Galactic coordinates has coordinates and velocities
    # traditionally given as . The coordinates are simply computed as where is the distance.
    # Because corresponds to the Galactic center, is positive going towards the Galactic
    # center and negative going away from it. The Galactic coordinate frame is a right-handed
    # coordinate system: is positive in the direction of Galactic rotation (which is
    # perpendicular to the Sun–Galactic center line) and is positive towards the
    # North Galactic Pole (NGP) of the spherical Galactic coordinate system.
    # "
    
    # SO, X Y AND Z COORDINATES IN THIS GALACTOCENTRIC SYSTEM ARE THE SAME AS THE X Y AND Z I
    # I USE IN ALL OF MY CODE, WITH X BEING TOWARD SGR A*, Y BEING PARALLEL TO OUR ROTATION AND
    # PERPENDICULAR TO X, POSITIVE TODARD THE DIRECTION OF ROTATION, AND Z JUST UP AND DOWN 
    # FROM THE PLANE
    
    # get cartesian components of velocity
    U = gc.v_x.to(u.km/u.s)   # toward Galactic center
    V = gc.v_y.to(u.km/u.s)   # in direction of Galactic rotation
    W = gc.v_z.to(u.km/u.s)   # toward North Galactic Pole
    
    # counter for solar movements
    #V = V - (217 * u.km/u.s)
    
    # values from paper, first from Reid et al. (2014), combined with the galpy MWPotntial2014
    # now use the model and values from McMillan (2017), which is more accurate too
    article_v_sol = 220
    R_kpc_sol = 8
    
    article_v_error = 0
    R_kpc_sol_err = 0
    
    # get velocities using the potential, i.e. what we needed either gala or galpy for
    # values for arbitrary v to actual v and core distance are the same as in galpy documentation
    R = (gc.x**2 + gc.y**2)**0.5
    R_kpc = R.to(u.kpc).value
    
    # find rotational velocities
    v_c_arbitrary = vcirc(MWPotential2014, R_kpc/R_kpc_sol)
    
    #v_c_mcmillan = []
    #for i in tqdm(range(len(R_kpc))):
    #    v_c_mcmillan.append(vcirc(McMillan17, R_kpc[i]/R_kpc_sol))
    #v_c_mcmillan = np.array(v_c_mcmillan)
    
    
    # turns out, the vcirc calculation was wrong, and gave an arbitrary value,
    # not yet converted to km/s, and seemingly also not corrected for dark matter
    # v_circ conversion value is 220 in the documentation,
    # but looking at what speed the sun rotates around in Reid et al. (2014) of 240 km/s,
    # we find that that 240 / 0.7666431110443056 (vcirc for the sun)
    # is what we need to multiply everything that comes out of vcirc() by
    
    # arb to actual conversion only needed for MWPotential2014,
    # McMillan17 is already in km/s
    arbitrary_to_actual = article_v_sol / vcirc(MWPotential2014, R_kpc_sol/R_kpc_sol)
    v_c = v_c_arbitrary * arbitrary_to_actual * u.km/u.s
    
    # new method; ALTITUDE DEPENDENT rotation curve
    ALS3z = gc.z.to(u.kpc).value
    v_c_zDependent = []
    for i in range(len(R_kpc)):
        a_plane = MW_PotentialAccel(np.array([R_kpc[i]*(3.08567758128 * 10**19),0,ALS3z[i]*(3.08567758128 * 10**19)]), MWPotential2014, 8, 220)
        a_tot = (a_plane[0]**2 + a_plane[1]**2 + a_plane[2]**2)**0.5
        v_c_zDependent.append((np.abs(np.array(a_tot)*np.array(R_kpc[i]*(3.08567758128 * 10**19))))**0.5/1000)
    
    
    v_sol = vcirc(MWPotential2014, R_kpc_sol/R_kpc_sol) * arbitrary_to_actual
    
    # now reset all values to confrom with McMillan, with R at 8.2, and v_rot already being denifed
    #v_c = v_c_mcmillan
    #R_kpc_sol = 8.2
    #v_sol = vcirc(McMillan17, 1)
    
    # use one or the other models to get rotational velocities
    v_star = v_c.value
    #v_star = v_c_zDependent

    # error propogation
    # IMPORTANT -------------------------------------------------------------
    # redo now that I have a proper model and errors, no rescaling or anything
    arbitrary_to_actual_err = article_v_error / 0.7666431110443056
    v_c_err = v_c_arbitrary * arbitrary_to_actual_err * u.km/u.s
    v_sol_err = article_v_error
    v_star_err = v_c_err.value
    
    
    # correct for solar motion with respect to LSR
    # optional, maybe here, maybe after this function in seperate function
    # see end of file, done there
    
    
    # angular velocities
    # v = Omega * r => Omega = v / r
    sun_loc = [-R_kpc_sol,0.0]
    gal_long = np.degrees(np.arctan2(gc.y.value-sun_loc[1], gc.x.value-sun_loc[0]))
    
    ohm_sol = v_sol / R_kpc_sol
    ohm_stars = v_star / R_kpc
    
    # some more error propogation
    ohm_sol_err = v_sol_err / R_kpc_sol
    ohm_stars_err = v_star_err / R_kpc
    
    # vr and vt using oorts constants things
    #v_rad = ((8.2 * v_c.value/ R_kpc) -  vcirc(MWPotential2014, 8.2)) * np.sin(np.radians(gal_long))
    #v_transv = ((8.2 * v_c.value/ R_kpc) -  vcirc(MWPotential2014, 8.2) * np.cos(np.radians(gal_long))) * np.cos(np.radians(gal_long))
    
    v_rad = (ohm_stars - ohm_sol) * R_kpc_sol * np.sin(np.radians(gal_long))
    v_transv = (ohm_stars - ohm_sol) * R_kpc_sol * np.cos(np.radians(gal_long)) - (ohm_stars * d.value)
    
    
    # and now corrected for b being non-zero, so an extra component needs to be added
    v_r = (ohm_stars - ohm_sol) * R_kpc_sol * np.sin(np.radians(gal_long)) * np.cos(np.radians(lats))
    v_t_l = (ohm_stars - ohm_sol) * R_kpc_sol * np.cos(np.radians(gal_long)) - (ohm_stars * d.value * np.cos(np.radians(lats)))
    v_t_b = -(ohm_stars - ohm_sol) * R_kpc_sol * np.sin(np.radians(gal_long)) * np.sin(np.radians(lats))
    #np.cos(np.radians(updatedLATs))
    
    # make a seperate thing for a component of transverse velocity, to use in error propogation
    v_t_component = (ohm_stars - ohm_sol) * R_kpc_sol * np.cos(np.radians(gal_long))

    
    # even more error propogation
    ohm_err_component = (ohm_stars_err**2 + ohm_sol_err**2)**0.5
    
    v_rad_err = ((ohm_err_component/(ohm_stars - ohm_sol))**2 + (R_kpc_sol_err/R_kpc_sol)**2)**0.5 * np.abs(v_rad)
    # added the absolute thing here to remove negative values,
    # otherwise it results in errors in the code
    # it has no statistical reasoning behind it, just practicallity
    
    v_transv_err_min = ((((ohm_err_component/(ohm_stars - ohm_sol))**2 + (R_kpc_sol_err/R_kpc_sol)**2)**0.5 * v_t_component)**2 + (ohm_stars_err * d_err_min.value)**2)**0.5
    v_transv_err_plus = ((((ohm_err_component/(ohm_stars - ohm_sol))**2 + (R_kpc_sol_err/R_kpc_sol)**2)**0.5 * v_t_component)**2 + (ohm_stars_err * d_err_plus.value)**2)**0.5

    # now the corrected errors
    v_r_err = ((ohm_err_component/(ohm_stars - ohm_sol))**2 + (R_kpc_sol_err/R_kpc_sol)**2)**0.5 * np.abs(v_rad) * np.cos(np.radians(lats))
    v_t_l_err_min = ((((ohm_err_component/(ohm_stars - ohm_sol))**2 + (R_kpc_sol_err/R_kpc_sol)**2)**0.5 * v_t_component)**2 + (ohm_stars_err * d_err_min.value * np.cos(np.radians(lats)))**2)**0.5
    v_t_l_err_plus = ((((ohm_err_component/(ohm_stars - ohm_sol))**2 + (R_kpc_sol_err/R_kpc_sol)**2)**0.5 * v_t_component)**2 + (ohm_stars_err * d_err_plus.value * np.cos(np.radians(lats)))**2)**0.5
    v_t_b_err = ((ohm_err_component/(ohm_stars - ohm_sol))**2 + (R_kpc_sol_err/R_kpc_sol)**2)**0.5 * np.abs(v_rad) * np.abs(np.sin(np.radians(lats)))

    # just as a test, make distance scatter plots, showing errors on points
    #plt.title('v_rad')
    plt.errorbar(d.value, v_rad, yerr=v_rad_err, color='b', fmt='o', markersize=0.5, capsize=0.25, capthick=0.25, elinewidth=0.25)
    plt.show()
    #plt.title('v_transv')
    plt.errorbar(d.value, v_transv, yerr=(v_transv_err_min,v_transv_err_plus), color='b', fmt='o', markersize=0.5, capsize=0.25, capthick=0.25, elinewidth=0.25)
    plt.show()

    #return v_rad, v_transv, v_rad_err, v_transv_err_min, v_transv_err_plus
    return v_r, v_t_l, v_t_b, v_r_err, v_t_l_err_min, v_t_l_err_plus, v_t_b_err



def getModelVelocities_McMillan17(longs,lats,dists,dists_err_plus,dists_err_min,pm_ls,pm_bs,rvs=np.zeros(len(updatedPM_long))):
    """
    This function determines modelled values for transverse and radial velocities
    for given coordinates, using the model for the galactic potential from galpy,
    adapted from the work of Bovy (2014), and the determined velocity at our
    radius from the center of 8.34 pm 0.16 kpc which is 240 pm 8 km/s
    from Reid et al. (2014)
    THIS VERSION IS FOR McMillan17 potential only
    """
    # Galactic coordinates
    l = longs * u.deg
    b = lats * u.deg
    d = dists/1000 * u.kpc
    # errors on distances
    d_err_plus = dists_err_plus/1000 * u.kpc
    d_err_min = dists_err_min/1000 * u.kpc
    
    # Proper motions
    pm_l = pm_ls * u.mas/u.yr
    pm_b = pm_bs * u.mas/u.yr
    
    # Radial velocity (if known)
    rv = rvs * u.km/u.s
    
    # create a skycoord item to use to make everything galactocentric
    c = SkyCoord(l=l, b=b, distance=d,
                 pm_l_cosb=pm_l, pm_b=pm_b,
                 radial_velocity=rv,
                 frame='galactic')
    
    # make frame galactocentric
    gc = c.transform_to(Galactocentric)
    
    # IMPORTANT: NOW THAT THE POSITIONS ARE REDETERMINED IN CARTESIAN COORDINATES, AND I ONLY
    # USE X AND Y, NOT Z, THE RADIAL AND TRANSVERSE VELOCITY COMPONENTS ARE IN THE PLANAR FIELD
    # ONLY, SO THIS CORRECTLY MODELS THE RADIAL VELOCITY FROM GALACTIC ROTATION ONLY, LEAVING
    # THE PECULIAR VELOCITY RADIAL OR TRANSVERSE UNTOUTCHED
    
    # "
    # The Cartesian frame associated with Galactic coordinates has coordinates and velocities
    # traditionally given as . The coordinates are simply computed as where is the distance.
    # Because corresponds to the Galactic center, is positive going towards the Galactic
    # center and negative going away from it. The Galactic coordinate frame is a right-handed
    # coordinate system: is positive in the direction of Galactic rotation (which is
    # perpendicular to the Sun–Galactic center line) and is positive towards the
    # North Galactic Pole (NGP) of the spherical Galactic coordinate system.
    # "
    
    # SO, X Y AND Z COORDINATES IN THIS GALACTOCENTRIC SYSTEM ARE THE SAME AS THE X Y AND Z I
    # I USE IN ALL OF MY CODE, WITH X BEING TOWARD SGR A*, Y BEING PARALLEL TO OUR ROTATION AND
    # PERPENDICULAR TO X, POSITIVE TODARD THE DIRECTION OF ROTATION, AND Z JUST UP AND DOWN 
    # FROM THE PLANE
    
    # get cartesian components of velocity
    U = gc.v_x.to(u.km/u.s)   # toward Galactic center
    V = gc.v_y.to(u.km/u.s)   # in direction of Galactic rotation
    W = gc.v_z.to(u.km/u.s)   # toward North Galactic Pole
    
    # counter for solar movements
    #V = V - (217 * u.km/u.s)
    
    # values from paper, first from Reid et al. (2014), combined with the galpy MWPotntial2014
    # now use the model and values from McMillan (2017), which is more accurate too
    article_v_sol = 220
    R_kpc_sol = 8
    
    article_v_error = 0
    R_kpc_sol_err = 0
    
    # get velocities using the potential, i.e. what we needed either gala or galpy for
    # values for arbitrary v to actual v and core distance are the same as in galpy documentation
    R = (gc.x**2 + gc.y**2)**0.5
    R_kpc = R.to(u.kpc).value
    
    # find rotational velocities
    # not used in McMillan17 code
    v_c_arbitrary = vcirc(MWPotential2014, R_kpc/R_kpc_sol)
    
    v_c_mcmillan = []
    for i in tqdm(range(len(R_kpc))):
        v_c_mcmillan.append(vcirc(McMillan17, R_kpc[i]/R_kpc_sol))
    v_c_mcmillan = np.array(v_c_mcmillan)
    
    
    # turns out, the vcirc calculation was wrong, and gave an arbitrary value,
    # not yet converted to km/s, and seemingly also not corrected for dark matter
    # v_circ conversion value is 220 in the documentation,
    # but looking at what speed the sun rotates around in Reid et al. (2014) of 240 km/s,
    # we find that that 240 / 0.7666431110443056 (vcirc for the sun)
    # is what we need to multiply everything that comes out of vcirc() by
    
    # arb to actual conversion only needed for MWPotential2014,
    # McMillan17 is already in km/s
    arbitrary_to_actual = article_v_sol / vcirc(MWPotential2014, R_kpc_sol/R_kpc_sol)
    v_c = v_c_arbitrary * arbitrary_to_actual * u.km/u.s
    
    # new method; ALTITUDE DEPENDENT rotation curve
    ALS3z = gc.z.to(u.kpc).value
    v_c_zDependent = []
    for i in range(len(R_kpc)):
        a_plane = MW_PotentialAccel(np.array([R_kpc[i]*(3.08567758128 * 10**19),0,ALS3z[i]*(3.08567758128 * 10**19)]), MWPotential2014, 8, 220)
        a_tot = (a_plane[0]**2 + a_plane[1]**2 + a_plane[2]**2)**0.5
        v_c_zDependent.append((np.abs(np.array(a_tot)*np.array(R_kpc[i]*(3.08567758128 * 10**19))))**0.5/1000)
    
    
    v_sol = vcirc(MWPotential2014, R_kpc_sol/R_kpc_sol) * arbitrary_to_actual
    
    # now reset all values to confrom with McMillan, with R at 8.2, and v_rot already being denifed
    v_c = v_c_mcmillan
    R_kpc_sol = 8.2
    v_sol = vcirc(McMillan17, 1)
    
    # use one or the other models to get rotational velocities
    v_star = v_c
    #v_star = v_c_zDependent

    # error propogation
    # IMPORTANT -------------------------------------------------------------
    # redo now that I have a proper model and errors, no rescaling or anything
    arbitrary_to_actual_err = article_v_error / 0.7666431110443056
    v_c_err = v_c_arbitrary * arbitrary_to_actual_err * u.km/u.s
    v_sol_err = article_v_error
    v_star_err = v_c_err.value
    
    
    # correct for solar motion with respect to LSR
    # optional, maybe here, maybe after this function in seperate function
    # see end of file, done there
    
    
    # angular velocities
    # v = Omega * r => Omega = v / r
    sun_loc = [-R_kpc_sol,0.0]
    gal_long = np.degrees(np.arctan2(gc.y.value-sun_loc[1], gc.x.value-sun_loc[0]))
    
    ohm_sol = v_sol / R_kpc_sol
    ohm_stars = v_star / R_kpc
    
    # some more error propogation
    ohm_sol_err = v_sol_err / R_kpc_sol
    ohm_stars_err = v_star_err / R_kpc
    
    # vr and vt using oorts constants things
    #v_rad = ((8.2 * v_c.value/ R_kpc) -  vcirc(MWPotential2014, 8.2)) * np.sin(np.radians(gal_long))
    #v_transv = ((8.2 * v_c.value/ R_kpc) -  vcirc(MWPotential2014, 8.2) * np.cos(np.radians(gal_long))) * np.cos(np.radians(gal_long))
    
    v_rad = (ohm_stars - ohm_sol) * R_kpc_sol * np.sin(np.radians(gal_long))
    v_transv = (ohm_stars - ohm_sol) * R_kpc_sol * np.cos(np.radians(gal_long)) - (ohm_stars * d.value)
    
    # make a seperate thing for a component of transverse velocity, to use in error propogation
    v_t_component = (ohm_stars - ohm_sol) * R_kpc_sol * np.cos(np.radians(gal_long))

    
    # even more error propogation
    ohm_err_component = (ohm_stars_err**2 + ohm_sol_err**2)**0.5
    
    v_rad_err = ((ohm_err_component/(ohm_stars - ohm_sol))**2 + (R_kpc_sol_err/R_kpc_sol)**2)**0.5 * np.abs(v_rad)
    # added the absolute thing here to remove negative values,
    # otherwise it results in errors in the code
    # it has no statistical reasoning behind it, just practicallity
    
    v_transv_err_min = ((((ohm_err_component/(ohm_stars - ohm_sol))**2 + (R_kpc_sol_err/R_kpc_sol)**2)**0.5 * v_t_component)**2 + (ohm_stars_err * d_err_min.value)**2)**0.5
    v_transv_err_plus = ((((ohm_err_component/(ohm_stars - ohm_sol))**2 + (R_kpc_sol_err/R_kpc_sol)**2)**0.5 * v_t_component)**2 + (ohm_stars_err * d_err_plus.value)**2)**0.5


    # just as a test, make distance scatter plots, showing errors on points
    #plt.title('v_rad')
    plt.errorbar(d.value, v_rad, yerr=v_rad_err, color='b', fmt='o', markersize=0.5, capsize=0.25, capthick=0.25, elinewidth=0.25)
    plt.show()
    #plt.title('v_transv')
    plt.errorbar(d.value, v_transv, yerr=(v_transv_err_min,v_transv_err_plus), color='b', fmt='o', markersize=0.5, capsize=0.25, capthick=0.25, elinewidth=0.25)
    plt.show()

    return v_rad, v_transv, v_rad_err, v_transv_err_min, v_transv_err_plus

"""
# test the model, and plot against actual data
distRange = 1000
totalDist = max(updatedDISTs)
steps = int(totalDist/distRange) + 1
mu_l = r'$\mu_{l}$'
for i in tqdm(range(steps)):
    # distance range in pc
    
    lower = i * distRange
    l = np.random.random(len(updatedPM_long)) * 360
    b = ((np.random.random(len(updatedPM_long)) * 180) - 90)
    d = (np.random.random(len(updatedPM_long)) * distRange) + lower

    pm_l = np.zeros(len(updatedPM_long))
    pm_b = np.zeros(len(updatedPM_long))
    
    v_rad, v_transv = getModelVelocities(l,b,d,pm_l,pm_b)

    pm_model_l = 1000 * v_transv / (30856775814913.673 * (1/31556952) * (np.pi/(180 * 3600)) * d)
    
    #plt.title(f'{mu_l} at {lower} < d < {lower+distRange} pc')
    plt.scatter(l, pm_model_l, s=1, edgecolor='none', label='model', zorder=10)

    # add actual measurements
    distIndex_lower = np.where(updatedDISTs >= lower)[0]
    distIndex_upper = np.where(updatedDISTs < (lower+distRange))[0]
    distIndex_selection = list(set(distIndex_lower) & set(distIndex_upper))
    plt.scatter(updatedLONGs[distIndex_selection], updatedPM_long[distIndex_selection], s=5, edgecolor='none', label='measured')
    
    plt.xlabel(r'$l$ [$\degree$]')
    plt.ylabel(r'$v_{T}$ [mas/yr]')
    plt.xticks([0,60,120,180,240,300,360], [0,60,120,180,240,300,360])
    plt.ylim(-10,10)
    plt.xlim(-5,365)
    plt.legend(fontsize=8, loc='upper left')
    plt.grid()
    #plt.savefig(f'Figures/candidateFinder/mu_l_model/{i:03d}.png', dpi=100)
    #plt.close()
    plt.show()
#"""


#%%



# v_rad = RV
# v_transv = v_T,l
# v_T,b = 0 (not defined with this model)
#v_rad, v_transv, v_rad_err, v_transv_err_min, v_transv_err_plus = getModelVelocities(updatedLONGs,updatedLATs,updatedDISTs,updatede_DISTs_plus,updatede_DISTs_min,updatedPM_long,updatedPM_lat)
v_rad, v_t_l, v_t_b, v_rad_err, v_t_l_err_min, v_t_l_err_plus, v_t_b_err = getModelVelocities(updatedLONGs,updatedLATs,updatedDISTs,updatede_DISTs_plus,updatede_DISTs_min,updatedPM_long,updatedPM_lat)
#v_rad_McM, v_transv_McM, v_rad_err_McM, v_transv_err_min_McM, v_transv_err_plus_McM = getModelVelocities_McMillan17(updatedLONGs,updatedLATs,updatedDISTs,updatede_DISTs_plus,updatede_DISTs_min,updatedPM_long,updatedPM_lat)

# now for the tangential/transversal part, as this is only an longitudinal component,
# convert this to mas/yr proper motion,
# and compare with proper motions found in l for measured data
# delta ~ d/D, so d ~ delta * D
# extra /1000 factor as pc to meter conversion is to m not km
#   PMsInKMperS = (updatedPMs / 1000) * (np.pi/(180 * 3600)) * updatedDISTs * 30856775814913.673 * (1/31556952)
#   updatedPMs = 1000 * PMsInKMperS / (30856775814913.673 * (1/31556952) * (np.pi/(180 * 3600)) * updatedDISTs)
# this works as we assume an infinitly thin disk, so nothing in b is happening, purely in l
pm_model_l = 1000 * v_t_l / (30856775814913.673 * (1/31556952) * (np.pi/(180 * 3600)) * updatedDISTs)
pm_model_l_err_min = ((v_t_l_err_min/v_t_l)**2 + (updatede_DISTs_min/updatedDISTs)**2)**0.5 * pm_model_l
pm_model_l_err_plus = ((v_t_l_err_plus/v_t_l)**2 + (updatede_DISTs_plus/updatedDISTs)**2)**0.5 * pm_model_l

pm_model_b = 1000 * v_t_b / (30856775814913.673 * (1/31556952) * (np.pi/(180 * 3600)) * updatedDISTs)
pm_model_b_err = ((v_t_b_err/v_t_b)**2 + (updatede_DISTs_min/updatedDISTs)**2)**0.5 * pm_model_b

#pm_model_l_McM = 1000 * v_transv_McM / (30856775814913.673 * (1/31556952) * (np.pi/(180 * 3600)) * updatedDISTs)
#pm_model_l_err_min_McM = ((v_transv_err_min_McM/v_transv_McM)**2 + (updatede_DISTs_min/updatedDISTs)**2)**0.5 * pm_model_l_McM
#pm_model_l_err_plus_McM = ((v_transv_err_plus_McM/v_transv_McM)**2 + (updatede_DISTs_plus/updatedDISTs)**2)**0.5 * pm_model_l_McM


# correct the longitudinal proper motion with the model
# this is now the peculiar velocity in l
correctedPM_long = updatedPM_long - pm_model_l
correctedPM_long_err_min = (updatedPM_long_err**2 + pm_model_l_err_min**2)**0.5
correctedPM_long_err_plus = (updatedPM_long_err**2 + pm_model_l_err_plus**2)**0.5

correctedPM_lat = updatedPM_lat - pm_model_b
correctedPM_lat_err = (updatedPM_lat_err**2 + pm_model_b_err**2)**0.5


#correctedPM_long_McM = updatedPM_long - pm_model_l_McM
#correctedPM_long_err_min_McM = (updatedPM_long_err**2 + pm_model_l_err_min_McM**2)**0.5
#correctedPM_long_err_plus_McM = (updatedPM_long_err**2 + pm_model_l_err_plus_McM**2)**0.5

# now only convert longitudinal proper motions into velocities
v_t_l_measured = (updatedPM_long / 1000) * (np.pi/(180 * 3600)) * updatedDISTs * 30856775814913.673 * (1/31556952)
v_t_l_corr = (correctedPM_long / 1000) * (np.pi/(180 * 3600)) * updatedDISTs * 30856775814913.673 * (1/31556952)

v_t_l_measured_min = ((updatedPM_long_err/updatedPM_long)**2 + (updatede_DISTs_min/updatedDISTs)**2)**0.5 * v_t_l_measured
v_t_l_measured_plus = ((updatedPM_long_err/updatedPM_long)**2 + (updatede_DISTs_plus/updatedDISTs)**2)**0.5 * v_t_l_measured

v_t_l_corr_min = ((correctedPM_long_err_min/correctedPM_long)**2 + (updatede_DISTs_min/updatedDISTs)**2)**0.5 * v_t_l_corr
v_t_l_corr_plus = ((correctedPM_long_err_plus/correctedPM_long)**2 + (updatede_DISTs_plus/updatedDISTs)**2)**0.5 * v_t_l_corr


v_t_b_measured = (updatedPM_lat / 1000) * (np.pi/(180 * 3600)) * updatedDISTs * 30856775814913.673 * (1/31556952)
v_t_b_corr = (correctedPM_lat / 1000) * (np.pi/(180 * 3600)) * updatedDISTs * 30856775814913.673 * (1/31556952)

v_t_b_measured_min = ((updatedPM_lat_err/updatedPM_lat)**2 + (updatede_DISTs_min/updatedDISTs)**2)**0.5 * v_t_b_measured
v_t_b_measured_plus = ((updatedPM_lat_err/updatedPM_lat)**2 + (updatede_DISTs_plus/updatedDISTs)**2)**0.5 * v_t_b_measured

v_t_b_corr_min = ((correctedPM_lat_err/correctedPM_lat)**2 + (updatede_DISTs_min/updatedDISTs)**2)**0.5 * v_t_b_corr
v_t_b_corr_plus = ((correctedPM_lat_err/correctedPM_lat)**2 + (updatede_DISTs_plus/updatedDISTs)**2)**0.5 * v_t_b_corr


#v_transv_corr_McM = (correctedPM_long_McM / 1000) * (np.pi/(180 * 3600)) * updatedDISTs * 30856775814913.673 * (1/31556952)

#v_transv_corr_min_McM = ((correctedPM_long_err_min_McM/correctedPM_long_McM)**2 + (updatede_DISTs_min/updatedDISTs)**2)**0.5 * v_transv_corr_McM
#v_transv_corr_plus_McM = ((correctedPM_long_err_plus_McM/correctedPM_long_McM)**2 + (updatede_DISTs_plus/updatedDISTs)**2)**0.5 * v_transv_corr_McM


#%%


#plt.title('Transverse velocity; model vs measurements')
# model
plt.scatter(updatedLONGs, v_t_l, s=1, edgecolor='none', label='model')
# corrected
plt.scatter(updatedLONGs, v_t_l_measured, s=1, edgecolor='none', label='measured ALS III stars')
plt.xlabel(r'$l$ [$\degree$]')
plt.ylabel(r'$v_{T}$ [km/s]')
plt.legend(fontsize=8, markerscale=4)
plt.xticks([0,60,120,180,240,300,360], [0,60,120,180,240,300,360])
plt.ylim(-200,200)
plt.xlim(-5,365)
plt.grid()
plt.savefig('Figures/candidateFinder/transverseVel_measuredVSmodel.pdf', dpi=200)
plt.show()

# v_transv is different, might be due to added latitude component, which is not in the predictive model
# account for this, only llook at long parts, not lat
# also look at ul cos(b)
# look at if corrected gaia data pm l already has the cos(b) component in it or if it still needs to be added

#plt.title('proper motion in l, measured and modelled')
plt.scatter(updatedLONGs, pm_model_l, s=1, edgecolor='none', label='model')
plt.scatter(updatedLONGs, updatedPM_long, s=1, edgecolor='none', label='measured ALS III stars')
#plt.scatter(updatedLONGs, updatedPM_long - pm_model_l, s=1, edgecolor='none', label='measured - model')
plt.xlabel(r'$l$ [$\degree$]')
plt.ylabel(r'$\mu_{l}$ [mas/yr]')
plt.legend(fontsize=8, markerscale=4)
plt.xticks([0,60,120,180,240,300,360], [0,60,120,180,240,300,360])
plt.ylim(-20,20)
plt.xlim(-5,365)
plt.grid()
plt.savefig('Figures/candidateFinder/properMotionCorrection_1.pdf', dpi=200)
plt.show()

"""
plt.scatter(updatedLONGs, pm_model_l_McM, s=1, edgecolor='none', label='model')
plt.scatter(updatedLONGs, updatedPM_long, s=1, edgecolor='none', label='measured ALS III stars')
#plt.scatter(updatedLONGs, updatedPM_long - pm_model_l, s=1, edgecolor='none', label='measured - model')
plt.xlabel(r'$l$ [$\degree$]')
plt.ylabel(r'$\mu_{l}$ [mas/yr]')
plt.legend(fontsize=8, markerscale=4)
plt.xticks([0,60,120,180,240,300,360], [0,60,120,180,240,300,360])
plt.ylim(-20,20)
plt.xlim(-5,365)
plt.grid()
plt.savefig('Figures/candidateFinder/properMotionCorrection_1_McMillan17.pdf', dpi=200)
plt.show()
#"""

#plt.title(r'corrected proper motion $\mu_{l}$')
plt.scatter(updatedLONGs, correctedPM_long, s=np.divide(PlaneElevation, 1000)*10, edgecolor='none', label='all ALS III stars')
plt.scatter(updatedLONGs[gaiaText], correctedPM_long[gaiaText], s=np.divide(PlaneElevation[gaiaText], 1000)*10, edgecolor='none', label=f'ALS III sample above {round(topXelevation,1)} pc')
plt.xlabel(r'$l$ [$\degree$]')
plt.ylabel(r'$\mu_{l}$ [mas/yr]')
plt.legend(fontsize=8)
plt.xticks([0,60,120,180,240,300,360], [0,60,120,180,240,300,360])
plt.ylim(-20,20)
plt.xlim(-5,365)
plt.grid()
plt.savefig('Figures/candidateFinder/properMotionCorrection_2.pdf', dpi=200)
plt.show()

"""
plt.scatter(updatedLONGs, correctedPM_long_McM, s=np.divide(PlaneElevation, 1000)*10, edgecolor='none', label='all ALS III stars')
plt.scatter(updatedLONGs[gaiaText], correctedPM_long_McM[gaiaText], s=np.divide(PlaneElevation[gaiaText], 1000)*10, edgecolor='none', label=f'ALS III sample above {round(topXelevation,1)} pc')
plt.xlabel(r'$l$ [$\degree$]')
plt.ylabel(r'$\mu_{l}$ [mas/yr]')
plt.legend(fontsize=8)
plt.xticks([0,60,120,180,240,300,360], [0,60,120,180,240,300,360])
plt.ylim(-20,20)
plt.xlim(-5,365)
plt.grid()
plt.savefig('Figures/candidateFinder/properMotionCorrection_2_McMillan17.pdf', dpi=200)
plt.show()
#"""



# now convert these corrected proper motions into transverse velocities
correctedPM = (correctedPM_long**2 + correctedPM_lat**2)**0.5
correctedPM_err_min = (correctedPM_long_err_min**2 + correctedPM_lat_err**2)**0.5
correctedPM_err_plus = (correctedPM_long_err_plus**2 + correctedPM_lat_err**2)**0.5

vT_corrected = (correctedPM / 1000) * (np.pi/(180 * 3600)) * updatedDISTs * 30856775814913.673 * (1/31556952)
vT_corrected_err_min = (((correctedPM_err_min / 1000) / (correctedPM / 1000))**2 + (updatede_DISTs_min/updatedDISTs)**2)**0.5 * vT_corrected
vT_corrected_err_plus = (((correctedPM_err_plus / 1000) / (correctedPM / 1000))**2 + (updatede_DISTs_plus/updatedDISTs)**2)**0.5 * vT_corrected


# longitude
vT_corr_l = (correctedPM_long / 1000) * (np.pi/(180 * 3600)) * updatedDISTs * 30856775814913.673 * (1/31556952)
vT_corr_l_err_min = np.abs((((correctedPM_long_err_min / 1000) / (correctedPM_long / 1000))**2 + (updatede_DISTs_min/updatedDISTs)**2)**0.5 * vT_corr_l)
vT_corr_l_err_plus = np.abs((((correctedPM_long_err_plus / 1000) / (correctedPM_long / 1000))**2 + (updatede_DISTs_plus/updatedDISTs)**2)**0.5 * vT_corr_l)

#plt.title('Transverse velocity distributions, logitudinal direction')
#plt.errorbar(updatedLONGs, PMsInKMperS, yerr=(PMsInKMperS_err_min, PMsInKMperS_err_plus), color='b', fmt='o', markersize=0.5, capsize=0.25, capthick=0.25, elinewidth=0.25, label='ALS3 dataset', zorder=0)
#plt.errorbar(updatedLONGs[gaiaText], PMsInKMperS[gaiaText], yerr=(PMsInKMperS_err_min[gaiaText], PMsInKMperS_err_plus[gaiaText]), color='r', fmt='o', markersize=0.5, capsize=0.25, capthick=0.25, elinewidth=0.25, label='runaway candidates', zorder=5)

#plt.scatter(updatedLONGs, vT_corr_l, c='b', s=np.divide(PlaneElevation, 1000)*10, edgecolor='none', label='all ALS3 stars')
#plt.scatter(updatedLONGs[gaiaText], vT_corr_l[gaiaText], c='r', s=np.divide(PlaneElevation[gaiaText], 1000)*10, edgecolor='none', label=f'ALS3 sample above {round(topXelevation,1)} pc')

plt.errorbar(updatedLONGs, vT_corr_l, yerr=(vT_corr_l_err_min, vT_corr_l_err_plus), color='b', fmt='o', markersize=0.5, capsize=0.25, capthick=0.25, elinewidth=0.25, label='ALS III stars', zorder=0)
plt.errorbar(updatedLONGs[gaiaText], vT_corr_l[gaiaText], yerr=(vT_corr_l_err_min[gaiaText], vT_corr_l_err_plus[gaiaText]), color='r', fmt='o', markersize=0.5, capsize=0.25, capthick=0.25, elinewidth=0.25, label=f'ALS III sample above {round(topXelevation,1)} pc', zorder=5)

plt.xlabel(r'$l$ [$\degree$]')
plt.ylabel(r'$v_{T,l}$ [km/s]')
plt.legend(fontsize=8, markerscale=4)
plt.xticks([0,60,120,180,240,300,360], [0,60,120,180,240,300,360])
plt.ylim(-500,500)
plt.xlim(-5,365)
plt.grid()
plt.savefig('Figures/candidateFinder/transverseVelocityCorrected_l.pdf', dpi=200)
plt.show()


# latitude
vT_corr_b = (correctedPM_lat / 1000) * (np.pi/(180 * 3600)) * updatedDISTs * 30856775814913.673 * (1/31556952)
vT_corr_b_err_min = np.abs((((correctedPM_lat_err / 1000) / (correctedPM_lat / 1000))**2 + (updatede_DISTs_min/updatedDISTs)**2)**0.5 * vT_corr_b)
vT_corr_b_err_plus = np.abs((((correctedPM_lat_err / 1000) / (correctedPM_lat / 1000))**2 + (updatede_DISTs_plus/updatedDISTs)**2)**0.5 * vT_corr_b)

#plt.title('Transverse velocity distributions, latitudinal direction')
#plt.errorbar(updatedLONGs, PMsInKMperS, yerr=(PMsInKMperS_err_min, PMsInKMperS_err_plus), color='b', fmt='o', markersize=0.5, capsize=0.25, capthick=0.25, elinewidth=0.25, label='ALS3 dataset', zorder=0)
#plt.errorbar(updatedLONGs[gaiaText], PMsInKMperS[gaiaText], yerr=(PMsInKMperS_err_min[gaiaText], PMsInKMperS_err_plus[gaiaText]), color='r', fmt='o', markersize=0.5, capsize=0.25, capthick=0.25, elinewidth=0.25, label='runaway candidates', zorder=5)

#plt.scatter(updatedLONGs, vT_corr_b, c='b', s=np.divide(PlaneElevation, 1000)*10, edgecolor='none', label='all ALS3 stars')
#plt.scatter(updatedLONGs[gaiaText], vT_corr_b[gaiaText], c='r', s=np.divide(PlaneElevation[gaiaText], 1000)*10, edgecolor='none', label=f'ALS3 sample above {round(topXelevation,1)} pc')

plt.errorbar(updatedLONGs, vT_corr_b, yerr=(vT_corr_b_err_min, vT_corr_b_err_plus), color='b', fmt='o', markersize=0.5, capsize=0.25, capthick=0.25, elinewidth=0.25, label='ALS III stars', zorder=0)
plt.errorbar(updatedLONGs[gaiaText], vT_corr_b[gaiaText], yerr=(vT_corr_b_err_min[gaiaText], vT_corr_b_err_plus[gaiaText]), color='r', fmt='o', markersize=0.5, capsize=0.25, capthick=0.25, elinewidth=0.25, label=f'ALS III sample above {round(topXelevation,1)} pc', zorder=5)


plt.xlabel(r'$l$ [$\degree$]')
plt.ylabel(r'$v_{T,b}$ [km/s]')
plt.legend(fontsize=8, markerscale=4)
plt.xticks([0,60,120,180,240,300,360], [0,60,120,180,240,300,360])
plt.ylim(-500,500)
plt.xlim(-5,365)
plt.grid()
plt.savefig('Figures/candidateFinder/transverseVelocityCorrected_b.pdf', dpi=200)
plt.show()


# combined
#plt.title('Transverse velocity distributions, corrected for galactic rotation')
#plt.errorbar(updatedLONGs, PMsInKMperS, yerr=(PMsInKMperS_err_min, PMsInKMperS_err_plus), color='b', fmt='o', markersize=0.5, capsize=0.25, capthick=0.25, elinewidth=0.25, label='ALS3 dataset', zorder=0)
#plt.errorbar(updatedLONGs[gaiaText], PMsInKMperS[gaiaText], yerr=(PMsInKMperS_err_min[gaiaText], PMsInKMperS_err_plus[gaiaText]), color='r', fmt='o', markersize=0.5, capsize=0.25, capthick=0.25, elinewidth=0.25, label='runaway candidates', zorder=5)

#plt.scatter(updatedLONGs, vT_corrected, c='b', s=np.divide(PlaneElevation, 1000)*10, edgecolor='none', label='all ALS3 stars')
#plt.scatter(updatedLONGs[gaiaText], vT_corrected[gaiaText], c='r', s=np.divide(PlaneElevation[gaiaText], 1000)*10, edgecolor='none', label=f'ALS3 sample above {round(topXelevation,1)} pc')

plt.errorbar(updatedLONGs, vT_corrected, yerr=(vT_corrected_err_min, vT_corrected_err_plus), color='b', fmt='o', markersize=0.5, capsize=0.25, capthick=0.25, elinewidth=0.25, label='ALS III stars', zorder=0)
plt.errorbar(updatedLONGs[gaiaText], vT_corrected[gaiaText], yerr=(vT_corrected_err_min[gaiaText], vT_corrected_err_plus[gaiaText]), color='r', fmt='o', markersize=0.5, capsize=0.25, capthick=0.25, elinewidth=0.25, label=f'ALS III sample above {round(topXelevation,1)} pc', zorder=5)

plt.xlabel(r'$l$ [$\degree$]')
plt.ylabel(r'$v_{T}$ [km/s]')
plt.legend(fontsize=8, markerscale=4)
plt.xticks([0,60,120,180,240,300,360], [0,60,120,180,240,300,360])
plt.ylim(-7,550)
plt.xlim(-5,365)
plt.grid()
plt.savefig('Figures/candidateFinder/transverseVelocityCorrected.pdf', dpi=200)
plt.show()


#plt.title('Transverse velocity distributions')
plt.scatter(updatedLONGs, PMsInKMperS, c='b', s=5, edgecolor='none', label='uncorrected')
plt.scatter(updatedLONGs, vT_corrected, c='r', s=5, edgecolor='none', label='corrected')
plt.xlabel(r'$l$ [$\degree$]')
plt.ylabel(r'$v_{T}$ [km/s]')
plt.hlines(30, xmin=-10, xmax=370, linewidth=1, linestyle='--', color='k')
plt.text(185, 6,'30 km/s', fontsize=8)
plt.legend(fontsize=8)
plt.xticks([0,60,120,180,240,300,360], [0,60,120,180,240,300,360])
plt.ylim(-7,550)
plt.xlim(-5,365)
plt.grid()
plt.savefig('Figures/candidateFinder/transverselVelocity_beforeAfter.pdf', dpi=200)
plt.show()

print(f'{len(np.where(vT_corrected > 30)[0])} of all {len(vT_corrected)} ALS III stars have velocities greater than 30 km/s ({np.round(100*len(np.where(vT_corrected > 30)[0]) / len(vT_corrected),2)}%).')

#plt.title('Transverse velocity over distance')
# axis lines
plt.hlines(y=0, xmin=-2000, xmax=2000, color='k', linestyle='--', zorder=0)
plt.vlines(x=0, ymin=-500, ymax=500, color='k', linestyle='--', zorder=0)
# vT lines
plt.hlines(y=[-500,-400,-300,-200,-100,100,200,300,400,500], xmin=-2000, xmax=2000, color='k', linewidth=0.42, linestyle='--', alpha=0.3, zorder=0)
plt.vlines(x=[-1500,-1000,-500,500,1000,1500], ymin=-500, ymax=500, color='k', linewidth=0.42, linestyle='--', alpha=0.3, zorder=0)
plt.scatter(PlaneElevation_nonABS, vT_corr_b, c='b', s=1, edgecolor='none', label='all ALS III stars', zorder=5)
plt.scatter(PlaneElevation_nonABS[gaiaText], vT_corr_b[gaiaText], c='r', s=1.5, edgecolor='none', label=f'ALS III sample above {round(topXelevation,1)} pc', zorder=10)
plt.xlabel(r'$Z_{GP}$ [pc]')
plt.ylabel(r'$v_{T,b}$ [km/s]')
plt.legend(fontsize=8, markerscale=4)
plt.xlim(-2000,2000)
plt.ylim(-500,500)
plt.savefig('Figures/candidateFinder/transVel_over_Evelation.pdf', dpi=200)
plt.show()



"""
# plot proper motion distributions in distance cuts,
# so 0-100pc, 100-200, etc
maxDIST = max(updatedDISTs)
amountOfFigures = 7
amountOfColumns = 2
distBorders = np.linspace(0.0, maxDIST, amountOfFigures)


Rows = amountOfFigures // amountOfColumns 

if amountOfFigures % amountOfColumns != 0:
    Rows += 1


Position = range(1,amountOfFigures + 1)

fig = plt.figure(1)
# add different subplots
for k in range(amountOfFigures-1):
    
    # select a distance range
    dist_upper = distBorders[k+1]
    dist_lower = distBorders[k]
    
    # get a selection of stars in that range
    long_selection = np.where(updatedDISTs >= dist_lower) and np.where(updatedDISTs < dist_upper)
    index_lower = np.where(updatedDISTs >= dist_lower)[0]
    index_upper = np.where(updatedDISTs < dist_upper)[0]
    index_selection = list(set(index_lower) & set(index_upper))
    
    # make x and y distributions
    x = updatedLONGs[index_selection]
    b = updatedLATs[index_selection]
    y_l = updatedPM_long[index_selection]
    y_b = updatedPM_lat[index_selection]
    
    ax = fig.add_subplot(Rows,amountOfColumns,Position[k])
    ax.set_title(f'{round(dist_lower)} - {round(dist_upper)}')
    #ax.scatter(x,y_l,s=np.divide(b, max(b))*10,edgecolor='none')
    #ax.scatter(x,y_b,s=np.divide(b, max(b))*10,edgecolor='none')
    ax.scatter(x,y_l,s=0.1,edgecolor='none')
    ax.scatter(x,y_b,s=0.1,edgecolor='none')
    ax.set_ylim(-10,10)
    ax.set_xticks([0,60,120,180,240,300,360], [0,60,120,180,240,300,360])
    ax.set_yticks([-10,-5,0,5,10], [-10,-5,0,5,10])
    ax.set_xlim(0,360)
    ax.grid()

plt.tight_layout()
plt.savefig("Figures/candidateFinder/properMotions_l_b_distance_distributions.png", dpi=200)
plt.show()
"""


# make a plot of stars with d_GP over l, with vectors for vT,b for each candidate (km/s)
plt.scatter([-42], [0], c='r', s=20, edgecolor='none', label='ALS III stars')
plt.scatter([-42], [0], c='maroon', s=20, edgecolor='none', label='XGLOs')
plt.errorbar(updatedLONGs, PlaneElevation_nonABS, color='r', yerr=[PlaneElevatione_min, PlaneElevatione_plus], fmt='o', markeredgecolor='none', markersize=0.1, capsize=0.1, capthick=0.1, elinewidth=0.1)
plt.errorbar(updatedLONGs[gaiaText], PlaneElevation_nonABS[gaiaText], color='maroon', yerr=[PlaneElevatione_min[gaiaText], PlaneElevatione_plus[gaiaText]], fmt='o', markeredgecolor='none', markersize=1, capsize=0.25, capthick=0.25, elinewidth=0.25)

#plt.scatter(updatedLONGs, PlaneElevation_nonABS, c='r', s=0.3, edgecolor='none')
plt.quiver(updatedLONGs[gaiaText], PlaneElevation_nonABS[gaiaText], np.zeros(len(gaiaText)), vT_corr_b[gaiaText], width=2/1000)

#for height in gaiaText:
#    plt.text(updatedLONGs[height], PlaneElevation_nonABS[height], f'{int(100*round(vT_corr_b[height],2))/100} km/s', fontsize=2)

plt.hlines([-topXelevation, topXelevation], xmin=0, xmax=360, color='k', linestyle='--', label=f'{round(topXelevation/scaleHeight_ALS3s,1)} scale heights')
#plt.title('Speeds of ALS III candiates, 1kpc=60km/s')
plt.xlabel(r'$l$')
plt.ylabel(r'Z$_{GP}$')
plt.xticks([0,60,120,180,240,300,360], [0,60,120,180,240,300,360])
plt.ylim(-4000,4000)
plt.xlim(0,360)
plt.grid()
plt.tight_layout()
plt.legend()
plt.savefig('Figures/candidateFinder/ALS3_heights_and_speeds.pdf', dpi=200)
plt.show()



#%%

"""
# also make graphs with MWPotential14 and McMillan17 rotation curves
# to see the effect of using a different potential

correctedPM_McM = (correctedPM_long_McM**2 + updatedPM_lat**2)**0.5
# error is the same, as the model error is zero
correctedPM_lat_err_McM = updatedPM_lat_err
correctedPM_err_min_McM = (correctedPM_long_err_min_McM**2 + correctedPM_lat_err_McM**2)**0.5
correctedPM_err_plus_McM = (correctedPM_long_err_plus_McM**2 + correctedPM_lat_err_McM**2)**0.5

vT_corrected_McM = (correctedPM_McM / 1000) * (np.pi/(180 * 3600)) * updatedDISTs * 30856775814913.673 * (1/31556952)
vT_corrected_err_min_McM = (((correctedPM_err_min_McM / 1000) / (correctedPM_McM / 1000))**2 + (updatede_DISTs_min/updatedDISTs)**2)**0.5 * vT_corrected_McM
vT_corrected_err_plus_McM = (((correctedPM_err_plus_McM / 1000) / (correctedPM_McM / 1000))**2 + (updatede_DISTs_plus/updatedDISTs)**2)**0.5 * vT_corrected_McM

vT_corr_l_McM = (correctedPM_long_McM / 1000) * (np.pi/(180 * 3600)) * updatedDISTs * 30856775814913.673 * (1/31556952)
vT_corr_l_err_min_McM = np.abs((((correctedPM_long_err_min_McM / 1000) / (correctedPM_long_McM / 1000))**2 + (updatede_DISTs_min/updatedDISTs)**2)**0.5 * vT_corr_l_McM)
vT_corr_l_err_plus_McM = np.abs((((correctedPM_long_err_plus_McM / 1000) / (correctedPM_long_McM / 1000))**2 + (updatede_DISTs_plus/updatedDISTs)**2)**0.5 * vT_corr_l_McM)


#plt.title('Transverse velocity; model vs measurements')
plt.scatter(updatedLONGs, v_transv_measured, s=1, edgecolor='none', label='measured ALS III stars')
# model

plt.scatter(updatedLONGs, v_transv_McM, s=1, edgecolor='none', label='McMillan17')
plt.scatter(updatedLONGs, v_transv, s=1, edgecolor='none', label='MWPotential14')
# corrected

plt.xlabel(r'$l$ [$\degree$]')
plt.ylabel(r'$v_{T}$ [km/s]')
plt.legend(fontsize=8, markerscale=4)
plt.xticks([0,60,120,180,240,300,360], [0,60,120,180,240,300,360])
plt.ylim(-200,200)
plt.xlim(-5,365)
plt.grid()
plt.savefig('Figures/candidateFinder/transverseVel_measuredVSmodel_comparison.pdf', dpi=200)
plt.show()

#plt.title('proper motion in l, measured and modelled')
plt.scatter(updatedLONGs, updatedPM_long, s=1, edgecolor='none', label='measured ALS III stars')
plt.scatter(updatedLONGs, pm_model_l_McM, s=1, edgecolor='none', label='McMillan17')
plt.scatter(updatedLONGs, pm_model_l, s=1, edgecolor='none', label='MWPotential14')


#plt.scatter(updatedLONGs, updatedPM_long - pm_model_l, s=1, edgecolor='none', label='measured - model')
plt.xlabel(r'$l$ [$\degree$]')
plt.ylabel(r'$\mu_{l}$ [mas/yr]')
plt.legend(fontsize=8, markerscale=4)
plt.xticks([0,60,120,180,240,300,360], [0,60,120,180,240,300,360])
plt.ylim(-20,20)
plt.xlim(-5,365)
plt.grid()
plt.savefig('Figures/candidateFinder/properMotionCorrection_1_comparison.pdf', dpi=200)
plt.show()


plt.errorbar(updatedLONGs, vT_corr_l_McM, yerr=(vT_corr_l_err_min_McM, vT_corr_l_err_plus_McM), color='tab:orange', fmt='o', markersize=0.5, capsize=0.25, capthick=0.25, elinewidth=0.25, label='McMillan17', zorder=0)
plt.errorbar(updatedLONGs, vT_corr_l, yerr=(vT_corr_l_err_min, vT_corr_l_err_plus), color='tab:green', fmt='o', markersize=0.3, capsize=0.25, capthick=0.25, elinewidth=0.25, label='MWPotential14', zorder=0)

plt.xlabel(r'$l$ [$\degree$]')
plt.ylabel(r'$v_{T,l}$ [km/s]')
plt.legend(fontsize=8, markerscale=4)
plt.xticks([0,60,120,180,240,300,360], [0,60,120,180,240,300,360])
plt.ylim(-500,500)
plt.xlim(-5,365)
plt.grid()
plt.savefig('Figures/candidateFinder/transverseVelocityCorrected_l_comparison.pdf', dpi=200)
plt.show()

#plt.title('Transverse velocity distributions')
plt.scatter(updatedLONGs, PMsInKMperS, s=1, edgecolor='none', label='uncorrected')
plt.scatter(updatedLONGs, vT_corrected_McM, s=1, edgecolor='none', label='corrected, McMilllan17')
plt.scatter(updatedLONGs, vT_corrected, s=1, edgecolor='none', label='corrected, MWPotential14')

plt.xlabel(r'$l$ [$\degree$]')
plt.ylabel(r'$v_{T}$ [km/s]')
plt.legend(fontsize=8, markerscale=4)
plt.xticks([0,60,120,180,240,300,360], [0,60,120,180,240,300,360])
plt.ylim(-7,550)
plt.xlim(-5,365)
plt.grid()
plt.savefig('Figures/candidateFinder/transverselVelocity_beforeAfter_comparison.pdf', dpi=200)
plt.show()

#"""

#%%




# calculate the time it took to get at the current position,
# using galactic latitude, distance, and proper motions
# can either use mas/yr over b to get it, or use the found vT,b and plane elevation
timeTraveled = (updatedLATs * 1000*3600) / correctedPM_lat
#                  deg to mas,                            gives time in year
timeTraveled_2 = ((PlaneElevation_nonABS * 3.086*10**13) / vT_corr_b) / 31557600
#                        pc to km                             km/s to km/yr,      gives time in yr

# these two give the same result, so just use the simple one for now


positiveTimesIndices = np.where(timeTraveled > 0)[0]
positiveTimesCandidateIndices = np.where(timeTraveled[gaiaText] > 0)[0]

posLONGs = updatedLONGs[positiveTimesIndices]
posTimes = timeTraveled[positiveTimesIndices]
posLONGs_c = updatedLONGs[gaiaText]
posTimes_c = timeTraveled[gaiaText]
posLONGs_c = updatedLONGs[positiveTimesCandidateIndices]
posTimes_c = timeTraveled[positiveTimesCandidateIndices]

print(f'Stars with positive times, meaning moving away from the plane: {len(positiveTimesIndices)}, candidates: {len(positiveTimesCandidateIndices)}')
print(f'Stars with negative values, meaning moving toward the plane: {len(timeTraveled) - len(positiveTimesIndices)}, candidates: {len(timeTraveled[gaiaText]) - len(positiveTimesCandidateIndices)}')



plt.scatter(updatedLONGs, timeTraveled, s=1, c='b')
plt.scatter(updatedLONGs[gaiaText], timeTraveled[gaiaText], s=3, c='r')
plt.xticks([0,60,120,180,240,300,360], [0,60,120,180,240,300,360])
plt.hlines([10**7], xmin=-10, xmax=370, color='k', linestyle='--')
plt.hlines([10**8], xmin=-10, xmax=370, color='k', linestyle='--')
plt.yscale('log')
plt.xlim(-5,365)
plt.ylim(10**2, 10**12)
plt.yticks([1,10**2, 10**4, 10**6, 10**8, 10**10,10**12], [0,2,4,6,8,10,12])
plt.grid()
#plt.title('maximum travel time from the galactic plane, pos')
plt.ylabel('travel time [log$_{10}$(yr)]')
plt.xlabel(r'$l$ [$\degree$]')
plt.show()

plt.scatter(updatedLONGs, -1*timeTraveled, s=1, c='b')
plt.scatter(updatedLONGs[gaiaText], -1*timeTraveled[gaiaText], s=3, c='r')
plt.xticks([0,60,120,180,240,300,360], [0,60,120,180,240,300,360])
plt.hlines([10**7], xmin=-10, xmax=370, color='k', linestyle='--')
plt.hlines([10**8], xmin=-10, xmax=370, color='k', linestyle='--')
plt.yscale('log')
plt.xlim(-5,365)
plt.ylim(10**2, 10**12)
plt.yticks([1,10**2, 10**4, 10**6, 10**8, 10**10, 10**12], [0,2,4,6,8,10,12])
plt.grid()
#plt.title('maximum travel time from the galactic plane, neg')
plt.ylabel('-travel time [log$_{10}$(yr)]')
plt.xlabel(r'$l$ [$\degree$]')
plt.gca().invert_yaxis()
plt.show()


plt.scatter(updatedLONGs, timeTraveled, s=1, c='b')
plt.scatter(updatedLONGs[gaiaText], timeTraveled[gaiaText], s=3, c='r')
plt.xticks([0,60,120,180,240,300,360], [0,60,120,180,240,300,360])
plt.hlines([-10**7,10**7], xmin=-10, xmax=370, color='k', linestyle='--')
plt.hlines([-10**8,10**8], xmin=-10, xmax=370, color='k', linestyle='--')
plt.ylim(-3*10**8, 3*10**8)
plt.xlim(-5,365)
plt.grid()
#plt.title('maximum travel time from the galactic plane')
plt.ylabel('travel time [yr]')
plt.xlabel(r'$l$ [$\degree$]')
plt.show()


plt.scatter(updatedLONGs, timeTraveled, s=1, c='b')
plt.scatter(updatedLONGs[gaiaText], timeTraveled[gaiaText], s=3, c='r')
plt.xticks([0,60,120,180,240,300,360], [0,60,120,180,240,300,360])
plt.hlines([-10**7,10**7], xmin=-10, xmax=370, color='k', linestyle='--')
plt.hlines([-10**8,10**8], xmin=-10, xmax=370, color='k', linestyle='--')
plt.yscale('symlog')
plt.xlim(-5,365)
plt.grid()
#plt.title('maximum travel time from the galactic plane')
plt.ylabel('travel time [yr]')
plt.xlabel(r'$l$ [$\degree$]')
plt.show()








#%%


# once we have the peculiar velocities, plot these
runawaySizeMask = 0.05 + (3 * np.divide(PlaneElevation, 2000))# * np.divide(1,np.divide(pecVel, 30)))**2

# the same as the first image, but now with proper motion vectors in l and b

# extra step to get vectors the same color as the dots in the plot, with cmap and ranges n all
colors = PlaneElevation[gaiaText]/1000
norm = Normalize(vmin=0,vmax=2, clip=False)
norm(colors)
colormap = cm.gnuplot



fig = plt.figure()
ax = fig.add_subplot(projection="aitoff")
plt.grid(True, linewidth=0.2)
#plt.title("Proper motions of ALS III OB-type candidates", y=1.1)
ax.invert_xaxis()
distLabel = r'Z$_{GP}$'
#plt.scatter(np.radians(aitoff_LONGs), np.radians(updatedLATs), c=PlaneElevation/1000, cmap='bwr', vmin=0,vmax=2, s=runawaySizeMask, edgecolors='none')
plt.scatter(np.radians(aitoff_LONGs), np.radians(updatedLATs), c=PlaneElevation/1000, cmap='gnuplot', vmin=0,vmax=2, s=sizeMask, edgecolors='none')
plt.colorbar(location='bottom', aspect=50, label=r'Z$_{GP}$ [$kpc$]')
plt.quiver(np.radians(aitoff_LONGs[gaiaText]), np.radians(updatedLATs[gaiaText]), vT_corr_l[gaiaText], vT_corr_b[gaiaText], color=colormap(norm(colors)), width=1/1000, scale=2000)
plt.quiver(np.radians(12), np.radians(65), 0, 100, color='k', width=1/1000, scale=2000)
plt.text(np.radians(13), np.radians(72), r' $v \, = \, 100$ km/s', fontsize=5)
plt.text(np.radians(16), np.radians(69), '(size independent of position on map)', fontsize=1.8)


for i in range(len(constNames)):
    plt.text(np.radians(plottableConstLONGs[i]), np.radians(contsLATs[i]), f' {constNames[i]}', size=6)
    plt.scatter(np.radians(plottableConstLONGs[i]), np.radians(contsLATs[i]), c='green', s=10, marker='x', linewidth=0.42)

# display values and errors of proper motions
#for j in gaiaText:
#    plt.text(np.radians(aitoff_LONGs[j]), np.radians(updatedLATs[j]), f'    ({int(100*round(vT_corr_l[j],2))/100}, {int(100*round(vT_corr_b[j],2))/100}) km/s\n    ±({int(100*round(vT_corr_l_err_plus[j],2))/100}, {int(100*round(vT_corr_b_err_plus[j],2))/100}) km/s', size=1.25)

plt.xticks(np.radians([-150, -120, -90, -60, -30, 0, 30, 60, 90, 120, 150]), ([150, 120, 90, 60, 30, 0, 330, 300, 270, 240, 210]), size=6)
plt.yticks(size=6)
#plt.legend()
plt.savefig('Figures/candidateFinder/runawayCandidates_rotCorr_2D.pdf', dpi=500)
plt.show()





#%%

# now to create a csv file for the outliers, storing everything useful for us
# such as gaia dr3 id, simbad id, coordinates, magnitudes, peculiar and normal velocities, etc.
#print(updatedNames[gaiaText])
#print(candidateSIMBADnames)
#print(candidateSpecTypes)
#print(updatedSpecTypes[-100:-1])



def writeCSV(fileName, candidate_IDs, headerArray, columnArrays):
    header = headerArray
    csv_data = []
    row_amount = len(candidate_IDs)
    
    # create rows from 'column' arrays
    for index in range(row_amount):
        new_row = []
        # iterate through each column to make up a row
        for i in range(len(columnArrays)):
            new_row.append(columnArrays[i][index])
            #print(i,index)
        # save row into all rows
        csv_data.append(new_row)
    
    # now write the file
    with open(f'{fileName}.csv', 'w', encoding='UTF8', newline='') as write:
        writer = csv.writer(write)
        writer.writerow(header)
        writer.writerows(csv_data)
    
    return

def readCSV(fileName):
    headerArray = []
    columnArray = []

    # read file
    with open(f'{fileName}.csv', mode ='r') as read:
        reader = csv.reader(read)
        # keep row number
        i = 0
        for row in reader:
            if i == 0:
                # first line, headers, so read and save as such
                headerArray = row
                # once the header size is known, fill the column array with empty subarrays to add data to
                for _ in range(len(headerArray)):
                    columnArray.append([])
            else:
                # data, so save each element in the array as a seperate column
                for i in range(len(row)):
                    columnArray[i].append(row[i])
            i += 1

    return np.array(headerArray), np.array(columnArray)


def printCSV(fileName, showInTerminal = True, writeInTextfile = False):
    """
    Reads the given csv file, and gives the options to show in terminal
    and write in a text file, which will be easier to read than a csv
    It is IMPERATIVE that the first two columns have the GAIA and SIMBAD IDs
    """
    headerArray = []
    columnArray = []

    # read file
    with open(f'{fileName}.csv', mode ='r') as read:
        reader = csv.reader(read)
        # keep row number
        i = 0
        for row in reader:
            if i == 0:
                # first line, headers, so read and save as such
                headerArray = row
                # once the header size is known, fill the column array with empty subarrays to add data to
                for _ in range(len(headerArray)):
                    columnArray.append([])
            else:
                # data, so save each element in the array as a seperate column
                for i in range(len(row)):
                    columnArray[i].append(row[i])
            i += 1
    
    # now, with the data prepared, write in terminal and/or text file
    # begin with the names, as these are the first two indices
    starString = f"Data from {fileName}.csv, in a more readable format:\n\n"
    for i in range(len(columnArray[0])):
        # for SIMBAD IDs, perfrom a few corrections to show the name a bit better
        SIMBAD_string = columnArray[1][i]
        # remove tabs and double spaces, replace with a single space
        SIMBAD_string = SIMBAD_string.replace("    ", " ").replace("   ", " ").replace("  ", " ")
        
        # add initial part
        starString += f'Star GAIA DR3 {columnArray[0][i]}, otherwise known as {SIMBAD_string}, has the following properties:\n'
        # after this, go through all columns, and list all details mentioned in the csv
        for j in range(2,len(headerArray)):
            # if the value has a unit, denoted in the header string, split it away
            hasUnit = headerArray[j].split('[')
            if len(hasUnit) > 1:
                unitType = f' {hasUnit[-1][:-1]}'
            else:
                unitType = ''
            
            headerValue = f'{hasUnit[0].strip()}'
            # if the current value is non-existant, add UNKNOWN
            if len(columnArray[j][i]) == 0:
                columnValue = 'UNKNOWN'
            else:
                columnValue = columnArray[j][i]
            
            # if it is a float, round it to 3 decimals
            canBeFloat = True
            try:
                float(columnValue)
            except ValueError:
                canBeFloat = False
                
            if canBeFloat == True:
                columnValue = round(float(columnValue),3)
            
            # if the unit is mag, the header is probably a photometric band,
            # so leave capitalisation the same
            if 'mag' not in unitType.lower():
                headerValue = headerValue.lower()

            starString += f'Its {headerValue} is {columnValue}{unitType},\n'
            
        
        # and add a newline for seperation, clearly showing what details belong to what entry
        starString += '\n'
        
    if showInTerminal == True:
        print(starString)
        
    # if the write to file option is confirmed, write the data to a txt file, ready to read
    if writeInTextfile == True:
        with open(f"{fileName}.txt", "w") as textFileWriter:
            textFileWriter.write(starString)

    return


#headerArray = ['GAIA DR3 ID', 'SIMBAD ID', 'Spectral Type']
#collumnArrays = [updatedNames[gaiaText], candidateSIMBADnames, candidateSpecTypes]


# and test read it
#headerArray, columnArray = readCSV('candiData_Test')
#print(headerArray, columnArray)
# reading the csv returns the same arrays within the columnArray as what is given when reading
# i.e. IT WORKS




#%%




# if the file already exists, default to reading the file instead of querying GAIA archive, saves time
# only query the archive if new parameters are needed, or for an update of values
gaiaFileName = 'gaiaData_RV'
needsToUpdate = False

if os.path.isfile(f"{gaiaFileName}.csv") == True and needsToUpdate == False:
    # file exists and update not required, so do not query
    print(f'Reading local file {gaiaFileName}.csv...')
    headerArray, columnArray = readCSV(f'{gaiaFileName}')
    
else:
    # file does not exist, so query and create that / write to that file
    print(f'Querying GAIA Archive for data, storing in {gaiaFileName}...')
    starIDList = updatedNames
    
    queryString = '('
    for i in range(len(starIDList)):
        queryString += f"'{starIDList[i]}'"
        if i != len(starIDList) - 1:
            queryString += ', '
    queryString += ')'
    
    # string to convey which parameters to retrieve from GAIA
    jobParameters = f'source_id, radial_velocity, radial_velocity_error'
    
    # login to get authenticated perks, such as a larger row amount for longer queries
    #Gaia.login(user='', password='')
    
    # do a query without saving to file, could lead to way too many files saved
    # launch_job keeps max row amount at 2000, even though its shorter than 30s,
    # but launch_job_async fixes the issue by being able to do a max of 3 mil,
    # not worrying about the time-out time of 90 miutes
    
    # used in astroquery 0.4.7, should work in 0.4.11 too, standard query command
    #job = Gaia.launch_job(f"SELECT * FROM gaiadr3.gaia_source WHERE source_id IN {queryString}")
    job = Gaia.launch_job_async(f"SELECT {jobParameters} FROM gaiadr3.gaia_source WHERE source_id IN {queryString}")
    r = job.get_results()
    
    # and logout of GAIA
    #Gaia.logout()
    
    # sort based on IDs, check that it sorts correctly
    # (it does)
    idx = np.array(r['SOURCE_ID']).argsort()
    # trace back if all stars have been queried and resolved
    #print(len(starIDList), len(np.array(r['SOURCE_ID'])))
    
    # write into csv in case the GAIA archive server is down again
    headerArray = ['GAIA DR3 ID', 'RV [km/s]', 'e_RV [km/s]']
    columnArray = [np.array(r['SOURCE_ID'])[idx], np.array(r['radial_velocity'])[idx], np.array(r['radial_velocity_error'])[idx]]
    
    # create the file
    writeCSV(f'{gaiaFileName}', starIDList, headerArray, columnArray)




#%%

# if the file already exists, default to reading the file instead of querying GAIA archive, saves time
# only query the archive if new parameters are needed, or for an update of values
# now taken data from gaiadr3.astrophysical_parameters
gaiaFileName = 'gaiaData_ageDetermination'
needsToUpdate = False

if os.path.isfile(f"{gaiaFileName}.csv") == True and needsToUpdate == False:
    # file exists and update not required, so do not query
    print(f'Reading local file {gaiaFileName}.csv...')
    headerArray_AGE, columnArray_AGE = readCSV(f'{gaiaFileName}')
    
else:
    # file does not exist, so query and create that / write to that file
    print(f'Querying GAIA Archive for data, storing in {gaiaFileName}...')
    starIDList = updatedNames
    
    queryString = '('
    for i in range(len(starIDList)):
        queryString += f"'{starIDList[i]}'"
        if i != len(starIDList) - 1:
            queryString += ', '
    queryString += ')'
    
    # string to convey which parameters to retrieve from GAIA
    # evostage_flame is not a parameter apparently, crashed the whole thing, so nevermind that one
    jobParameters = f'source_id, teff_gspphot, teff_gspphot_lower, teff_gspphot_upper, logg_gspphot, logg_gspphot_lower, logg_gspphot_upper, lum_flame, lum_flame_lower, lum_flame_upper, mass_flame, mass_flame_lower, mass_flame_upper, age_flame, age_flame_lower, age_flame_upper'
    
    # login to get authenticated perks, such as a larger row amount for longer queries
    #Gaia.login(user='rruppert', password='St4rrEtj4S!69')
    
    # do a query without saving to file, could lead to way too many files saved
    # launch_job keeps max row amount at 2000, even though its shorter than 30s,
    # but launch_job_async fixes the issue by being able to do a max of 3 mil,
    # not worrying about the time-out time of 90 miutes
    #job = Gaia.launch_job(f"SELECT * FROM gaiadr3.gaia_source WHERE source_id IN {queryString}")
    job = Gaia.launch_job_async(f"SELECT {jobParameters} FROM gaiadr3.astrophysical_parameters WHERE source_id IN {queryString}")
    r = job.get_results()
    
    # and logout of GAIA
    #Gaia.logout()
    
    # sort based on IDs, check that it sorts correctly
    # (it does)
    idx = np.array(r['SOURCE_ID']).argsort()
    # trace back if all stars have been queried and resolved
    #print(len(starIDList), len(np.array(r['SOURCE_ID'])))
    
    # write into csv in case the GAIA archive server is down again
    headerArray_AGE = ['GAIA DR3 ID', 'Teff [K]', 'Teff LCL [K]', 'Teff UCL [K]', 'g [log cgs]', 'g LCL [log cgs]', 'g UCL [log cgs]', 'Luminosity [Lsol]', 'Luminosity LCL [Lsol]', 'Luminosity UCL [Lsol]', 'Mass [Msol]', 'Mass LCL [Msol', 'Mass UCL [Msol]', 'Age [Gyr]', 'Age LCL [Gyr]', 'Age UCL [Gyr]']
    columnArray_AGE = [np.array(r['SOURCE_ID'])[idx], np.array(r['teff_gspphot'])[idx], np.array(r['teff_gspphot_lower'])[idx], np.array(r['teff_gspphot_upper'])[idx], np.array(r['logg_gspphot'])[idx], np.array(r['logg_gspphot_lower'])[idx], np.array(r['logg_gspphot_upper'])[idx], np.array(r['lum_flame'])[idx], np.array(r['lum_flame_lower'])[idx], np.array(r['lum_flame_upper'])[idx], np.array(r['mass_flame'])[idx], np.array(r['mass_flame_lower'])[idx], np.array(r['mass_flame_upper'])[idx], np.array(r['age_flame'])[idx], np.array(r['age_flame_lower'])[idx], np.array(r['age_flame_upper'])[idx]]
    
    
    # FOR SOME REASON, this table does not contain all stars from the ALS III catalogue,
    # so for the missing ones, we will create an empty row to make sure the format is still the same
    # just without any values, like other starsin the list
    
    # first, determine which GAIA DR3 ids are missing
    #print(columnArray_AGE[0][-1], starIDList[-1])
    notInIt = []
    notInIt_index = []
    for i in range(len(starIDList)):
        if int(starIDList[i]) not in columnArray_AGE[0]:
            notInIt.append(starIDList[i])
            notInIt_index.append(i)
    print(len(notInIt), notInIt, notInIt_index)
    print(starIDList[notInIt_index])
    # now that we know which ones are missing and at which index they are in the original,
    # in the new columnArray, as the value is missing, insert a row/value at index-1, so that when
    # called, it returns this id and attributing values
    # create list of nans to add to columns
    nanArray = np.empty(len(notInIt_index))
    nanArray[:] = np.nan
    for i in range(len(columnArray_AGE)):
        for j in range(len(notInIt)):
            if i == 0:
                columnArray_AGE[i] = np.insert(columnArray_AGE[i], notInIt_index[j], notInIt[j])
            else:
                columnArray_AGE[i] = np.insert(columnArray_AGE[i], notInIt_index[j], nanArray[j])
    
    # now that the values are added, check if both arrays now show the same ids
    #print(starIDList[notInIt_index])
    #print(columnArray_AGE[0][notInIt_index])
    #print(columnArray[0][np.subtract(notInIt_index,1)])
    
    #print(columnArray_AGE[0][1620:1630])
    
    # IT WORKS NOW< ALL STARS ACCOUNTED FOR
    
    # create the file
    writeCSV(f'{gaiaFileName}', starIDList, headerArray_AGE, columnArray_AGE)


#%%

# now to make this useful, for using, instead of manually creating a csv with details,
# use where available the data from this query
# only needs to be done once, after that, manually input into BONNSAI and paste age in the file

#headerArray_BONNSAI = ['GAIA DR3 ID', 'Teff [K]', 'Teff lower error [K]', 'Teff upper error [K]', 'g [log cgs]', 'g lower limit [log cgs]', 'g upper limit [log cgs]', 'Luminosity [log L/Lsol]', 'Luminosity lower error [log L/Lsol]', 'Luminosity upper error [log L/Lsol]', 'Mass [Msol]', 'Mass lower limit [Msol]', 'Mass upper limit [Msol]', 'Age [Myr]', 'Age lower error [Myr]', 'Age upper error [Myr]']
#columnArray_BONNSAI = [updatedNames[gaiaText], np.array(columnArray_AGE[1][gaiaText], dtype=float), np.array(columnArray_AGE[1][gaiaText], dtype=float)-np.array(columnArray_AGE[2][gaiaText], dtype=float), np.array(columnArray_AGE[3][gaiaText], dtype=float)-np.array(columnArray_AGE[1][gaiaText], dtype=float), np.array(columnArray_AGE[4][gaiaText], dtype=float), np.array(columnArray_AGE[4][gaiaText], dtype=float)-np.array(columnArray_AGE[5][gaiaText], dtype=float), np.array(columnArray_AGE[6][gaiaText], dtype=float)-np.array(columnArray_AGE[4][gaiaText], dtype=float), np.log10(np.array(columnArray_AGE[7][gaiaText], dtype=float)), np.log10(np.array(columnArray_AGE[7][gaiaText], dtype=float)) - np.log10(np.array(columnArray_AGE[8][gaiaText], dtype=float)), np.log10(np.array(columnArray_AGE[9][gaiaText], dtype=float)) - np.log10(np.array(columnArray_AGE[7][gaiaText], dtype=float)), np.array(columnArray_AGE[10][gaiaText], dtype=float), np.array(columnArray_AGE[10][gaiaText], dtype=float)-np.array(columnArray_AGE[11][gaiaText], dtype=float), np.array(columnArray_AGE[12][gaiaText], dtype=float)-np.array(columnArray_AGE[10][gaiaText], dtype=float), np.zeros(len(gaiaText)), np.zeros(len(gaiaText)), np.zeros(len(gaiaText))]

#print(np.array(columnArray_AGE[7][gaiaText], dtype=float))
#print(np.array(columnArray_AGE[7][gaiaText], dtype=float)-np.array(columnArray_AGE[8][gaiaText], dtype=float))
#print(np.array(columnArray_AGE[9][gaiaText], dtype=float)-np.array(columnArray_AGE[7][gaiaText], dtype=float))

#writeCSV(f'BONNSAI_results', updatedNames[gaiaText], headerArray_BONNSAI, columnArray_BONNSAI)

headerArray_BONNSAI, columnArray_BONNSAI = readCSV('BONNSAI_results')


# KEEP IN MIND, BONNSAI does not have ages for all 90 XGLOs, as some just dont have any input parameters for BONNSAI

# transform the columnarray from bonnsai data into usable arrays
#print(np.array(columnArray_BONNSAI[13], dtype=float))
hasBONNSAIresult = np.where(np.isnan(np.array(columnArray_BONNSAI[13], dtype=float)) == False)
BONNSAI_ages = np.array(columnArray_BONNSAI[13], dtype=float)
BONNSAI_ages_err_min = np.array(columnArray_BONNSAI[14], dtype=float)
BONNSAI_ages_err_plus = np.array(columnArray_BONNSAI[15], dtype=float)
BONNSAI_ages_err = []
for i in range(len(BONNSAI_ages)):
    BONNSAI_ages_err.append([BONNSAI_ages_err_min[i],BONNSAI_ages_err_plus[i]])


#%%


# for stars with available Teff and L, plot them in a normal HRD with regular evo paths,
# check if it is correctly plotted then as massive stars, or if the mass estimate is still way too low
headerArray_HRD, columnArray_HRD = readCSV('gaiaData_ageDetermination')

#print(columnArray_BONNSAI)

plt.scatter(columnArray_HRD[1].astype(float), columnArray_HRD[7].astype(float), s=2)
plt.show()

plt.scatter(np.log10(columnArray_HRD[1].astype(float)), np.log10(columnArray_HRD[7].astype(float)), s=2)
plt.show()


plt.scatter(np.log10(columnArray_HRD[1].astype(float)), updatedGmag_ABS)
plt.show()

plt.scatter(Gcolor, np.log10(columnArray_HRD[7].astype(float)))
plt.show()


plt.scatter(np.log10(columnArray_BONNSAI[1].astype(float)), columnArray_BONNSAI[7].astype(float), s=10, c='darkturquoise', edgecolor='none')
plt.scatter(np.log10(columnArray_HRD[1].astype(float)), np.log10(columnArray_HRD[7].astype(float)), s=1, c='k', edgecolor='none')
for i in range(len(PARSECmassList)):
    plt.plot(track_Ts[i], track_Ls[i], color='k', linewidth=0.2)
    #plt.plot(track_Ts[i], track_Ls[i], linewidth=0.5, color='k')
    plt.text(track_Ts[i][0], track_Ls[i][0], f' {PARSECmassList[i]}{massText}', size=4, zorder=200)
plt.xlim(4.8,3.45)
plt.ylim(-1,7)
#plt.title('stellar evolutionary tracks')
plt.xlabel('log T')
plt.ylabel('log L')
plt.grid()
plt.colorbar(location='bottom', aspect=50, label='stellar phase')
plt.savefig(f'Figures/candidateFinder/normal_HRD.pdf', dpi=400)
plt.show()


#%%

#print(f'{len(updatedNames[updatedNames == ""])} stars have no GAIA DR3 ID, located at indices {np.where(updatedNames == "")[0]}')
# make array floats, to use in correction
RV_GAIA = columnArray[1].astype(float)
RV_GAIA_err = columnArray[2].astype(float)

# manually made array of Simbad found radial velocities,
# which can be from different sources specified in the thesis
"""
RV sources:
LS V +41 2: none
BD+32 270: none
HD 232534: General Catalogue of Radial Velocities // 1953GCRV..C......0W
no error, so gave it an error of the lowest decimal given, so from '- 105' given, its p/m 1
IRAS 01005+7910: none
BD+80 32: OWN DATA FROM LA PALMA // -27.714 $\pm$ 2.993 km/s
HD 127617: Pulkovo compilation of radial velocities for 35495 stars in a common system // 2006AstL...32..759G
BD+23 2769: APOGEE data and spectral analysis from SDSS Data Release 16 // 2020AJ....160..120J 
PG 1511+367: Ejection velocities of high Galactic latitude runaway stars // 2011MNRAS.411.2596S
PG 1533+467: Ejection velocities of high Galactic latitude runaway stars // 2011MNRAS.411.2596S
HD 121800: Pulkovo compilation of radial velocities for 35495 stars in a common system // 2006AstL...32..759G
V* FQ Aqr: Gaia DR2 // 2018yCat.1345....0G
PG 2120+062: SDSS-IV MaStar: a large and comprehensive empirical stellar spectral library-first release // 2019ApJ...883..175Y
TYC 1101-344-1: none
V* KL Aql: Gaia Data Release 3 (Gaia DR3). Part 1. Main source // 2022yCat.1355....0G
HD 346564: none
BD+34 4152: none
LS III +40 29: none
HD 238846: none
HD 197406: Astrophysical supplements to the ASCC-2.5: Ia. Radial velocities of 55000 stars and mean radial velocities of 516 Galactic open clusters and associations // 2007AN....328..889K
HD 181653: APOGEE data and spectral analysis from SDSS Data Release 16: seven years of observations including first results from APOGEE-South // 2020AJ....160..120J 
HD 220787: Pulkovo compilation of radial velocities for 35495 stars in a common system // 2006AstL...32..759G
PHL 159: Ejection velocities of high Galactic latitude runaway stars // 2011MNRAS.411.2596S
HD 108230: Third bibliographic catalogue of stellar radial velocities (Text in French) // 1994A&AS..108..603B
also an old book like file, with no decimals given, so error on RV will be the smallest decimal, so -26 p/m 1
HD 120086: Pulkovo compilation of radial velocities for 35495 stars in a common system // 2006AstL...32..759G
BD-17 4623: Gaia DR2 // 2018yCat.1345....0G 
V* V340 Ser: none
LS IV -13 92: none
HD 179407: Astrophysical supplements to the ASCC-2.5: Ia. Radial velocities of 55000 stars and mean radial velocities of 516 Galactic open clusters and associations // 2007AN....328..889K
HD 357657: OWN DATA FROM LA PALMA // 45.948 $\pm$ 3.304 km/s
LS IV +00 20: none
Gaia DR3 does have an RV for this specific case, but the simbad database only shows up to EDR3, so for super new results it might not have them all yet
HD 149363: Pulkovo compilation of radial velocities for 35495 stars in a common system // 2006AstL...32..759G 
LS IV -05 2: none
BD-02 4310: none
V* V453 Oph: Gaia DR2 // 2018yCat.1345....0G 
BD-01 3355: none
LS IV -01 2: none
BD-00 3227: Gaia DR2 // 2018yCat.1345....0G 
LS IV +07 3: none
HD 337639: General Catalogue of Stellar Radial Velocities // 1953GCRV..C......0W
HD 336540: none
TYC 1003-2591-1: none
HD 161695: General Catalogue of Stellar Radial Velocities // 1953GCRV..C......0W
TYC 2608-1520-1: Gaia Data Release 3 (Gaia DR3). Part 1. Main source // 2022yCat.1355....0G
HD 29138: New Generation Stellar Spectral Libraries in the Optical and Near-infrared. I. The Recalibrated UVES-POP Library for Stellar Population Synthesis // 2023ApJS..266...11B
CD-68 82: none
HD 22586: The revision of the general catalogue of radial velocities // 1979IAUS...30...57E
CPD-61 455: none
HD 3175: Pulkovo compilation of radial velocities for 35495 stars in a common system // 2006AstL...32..759G
HD 1999: Gaia Data Release 3 (Gaia DR3). Part 1. Main source // 2022yCat.1355....0G
HD 14850: The revision of the general catalogue of radial velocities // 1979IAUS...30...57E
HD 57697: Pulkovo compilation of radial velocities for 35495 stars in a common system // 2006AstL...32..759G
CD-71 730: The GALAH+ survey: Third data release // 2021MNRAS.506..150B
CPD-62 1290: none
CD-63 411: none
LS 1235: none
HD 93971: Gaia DR2 // 2018yCat.1345....0G
HD 57443: none
V* BZ Oct: Gaia DR2 // 2018yCat.1345....0G
CD-75 822: Pulkovo compilation of radial velocities for 35495 stars in a common system // 2006AstL...32..759G
TYC 9425-1014-1: none
HD 116852: Astrophysical supplements to the ASCC-2.5: Ia. Radial velocities of 55000 stars and mean radial velocities of 516 Galactic open clusters and associations // 2007AN....328..889K
HD 114444: Astrophysical supplements to the ASCC-2.5: Ia. Radial velocities of 55000 stars and mean radial velocities of 516 Galactic open clusters and associations // 2007AN....328..889K
CPD-70 1831: none
CD-62 1103: none
HD 141969: Third bibliographic catalogue of stellar radial velocities (Text in French) // 1994A&AS..108..603B
HIP 60203: none
HD 145537: Astrophysical supplements to the ASCC-2.5: Ia. Radial velocities of 55000 stars and mean radial velocities of 516 Galactic open clusters and associations // 2007AN....328..889K
UCAC4 299-097455: none
CD-27 10876: none
HD 123077: none
LSE 190: The GALAH+ survey: Third data release // 2021MNRAS.506..150B
CD-37 9248: Gaia DR2 // 2018yCat.1345....0G
CD-35 9167: Gaia DR2 // 2018yCat.1345....0G
CD-40 7540: none
CD-35 8720: Gaia DR2 // 2018yCat.1345....0G
V* IT Lib: Ejection velocities of high Galactic latitude runaway stars // 2011MNRAS.411.2596S
BD-21 4122: none
CD-76 983: Astrophysical supplements to the ASCC-2.5: Ia. Radial velocities of 55000 stars and mean radial velocities of 516 Galactic open clusters and associations // 2007AN....328..889K
V* EQ Pav: The sixth Data Release of the Radial Velocity Experiment (RAVE). II. Stellar atmospheric parameters, chemical abundances, and distances // 2020AJ....160...83S
LSE 240: none
HD 211157: none
CD-51 12208: Gaia Data Release 3 (Gaia DR3). Part 1. Main source // 2022yCat.1355....0G
V* PV Tel: Pulkovo compilation of radial velocities for 35495 stars in a common system // 2006AstL...32..759G
LSE 265: none
CD-38 13815: Ejection velocities of high Galactic latitude runaway stars // 2011MNRAS.411.2596S
HD 179926: none
HD 187536: Astrophysical supplements to the ASCC-2.5: Ia. Radial velocities of 55000 stars and mean radial velocities of 516 Galactic open clusters and associations // 2007AN....328..889K
HD 183899: Pulkovo compilation of radial velocities for 35495 stars in a common system // 2006AstL...32..759G
HD 188618: Pulkovo compilation of radial velocities for 35495 stars in a common system // 2006AstL...32..759G
LS IV -12 112: none
"""

# check ALL STARS from the General Catalogue of Stellar Radial Velocities, as the classification
# is a bit weird, with star ids and stuff


# OWN DATA:
# BD +80 32
# HD 357657, but was saved as HD 357_9_57 when observing, small mistake
# renormalize and calculate redshifts
# thenstore in here


# in [km/s]
RV_SIMBAD = [np.nan, np.nan, -105, np.nan, -27.714, 
             23.3, -21.598, 102, 33, -12, 
             23.72, -40.174, np.nan, -2.93, np.nan, 
             np.nan, np.nan, np.nan, -134, 2.735060, 
             25.4, 88, -26, 1, 84.73, 
             np.nan, np.nan, -99, 45.948, np.nan, 
             141.4, np.nan, np.nan, -114.32, np.nan, 
             np.nan, -26.21, np.nan, 0, np.nan, 
             np.nan, 2.4, -367.81, -15.11, np.nan, 
             97, np.nan, -16, -18.7, 34.6, 
             74, 6.955509, np.nan, np.nan, np.nan, 
             254.04, np.nan, -31.44, -19, np.nan, 
             -47, -77, np.nan, np.nan, -70, 
             np.nan, 61, np.nan, np.nan, np.nan, 
             -27.908078, 259.68, 158.21, np.nan, 5.13, 
             -51, np.nan, 0, 37.99, np.nan, 
             np.nan, -189.35, -169.6, np.nan, -102, 
             np.nan, 16, -45, -15, np.nan]

RV_SIMBAD_err = [np.nan, np.nan, 1, np.nan, 2.993, 
                 2.2, 0.091211, 11, 6, 4.6, 
                 1.41, 7.394, np.nan, 3.19, np.nan, 
                 np.nan, np.nan, np.nan, 7.4, 0.964547, 
                 1.3, 3, 1, 4.6, 6.44, 
                 np.nan, np.nan, 6.8, 3.304, np.nan, 
                 2, np.nan, np.nan, 5.26, np.nan, 
                 np.nan, 0.39, np.nan, 1, np.nan, 
                 np.nan, 2, 0.17, 0.480, np.nan, 
                 2, np.nan, 2.9, 0.80, 2, 
                 4.5, 1.390968, np.nan, np.nan, np.nan, 
                 4.31, np.nan, 2.94, 4.2, np.nan, 
                 7.4, 7.4, np.nan, np.nan, 1, 
                 np.nan, 5.8, np.nan, np.nan, np.nan, 
                 2.401629, 1.19, 1.65, np.nan, 0.78, 
                 7, np.nan, 7.6, 0.52, np.nan, 
                 np.nan, 0.28, 0.9, np.nan, 10, 
                 np.nan, 7.4, 4.7, 4.6, np.nan]

# spectral types
#updatedSpecTypes[gaiaText] = candidateSpecTypes
"""
Spectral type sources:
LS V +41 2: Chemical composition B-type stars from LAMOST DR5 // 2022ApJ...937..110L
BD+32 270: ~
HD 232534: ~
IRAS 01005+7910: Discovery of spectral variation in the optical counterpart of IRAS 01005+7910 // 2002A&A...392..143K
BD+80 32: ~
HD 127617: VizieR Online Data Catalog: Henry Draper Catalogue and Extension, published in Ann. Harvard Obs. 91-100 (1918-1925)  // 1993yCat.3135....0C
BD+23 2769: Optical observations of ultraviolet objects. II. Classification and photometry // 1982MNRAS.201..901D 
PG 1511+367: Revised and updated catalogue of the First Byurakan Survey blue stellar objects // 2008AJ....136..946M 
PG 1533+467: The Palomar-Green catalog of ultraviolet-excess stellar objects // 1986ApJS...61..305G 
HD 121800: Radial velocities. IX. Measurements of 2800 B2-F5 stars for Hipparcos // 1999A&AS..137..451G
V* FQ Aqr: ~
PG 2120+062: An MK-like system of spectral classification for hot subdwarfs // 2013A&A...551A..31D
TYC 1101-344-1: An extension of the Case-Hamburg OB-star surveys // 1995PASP..107..846D 
V* KL Aql: Kinematics of field type II Cepheid variables // 1984AJ.....89..379H 
HD 346564: ~
BD+34 4152: ~
LS III +40 29: Luminous Stars in the Northern Milky Way // 1964LS....C03....0H 
HD 238846: VizieR Online Data Catalog: Henry Draper Catalogue and Extension, published in Ann. Harvard Obs. 91-100 (1918-1925)  // 1993yCat.3135....0C
HD 197406: The Galactic WN stars. Spectral analyses with line-blanketed model atmospheres versus stellar evolution models with and without rotation // 2006A&A...457.1015H
HD 181653: ~
HD 220787: Michigan catalogue of two-dimensional spectral types for the HD Stars, Vol. 5 // 1999MSS...C05....0H
PHL 159: none
HD 108230: Catalogue of two-dimensional spectral types for the HD stars, Vol. 3 // 1982MSS...C03....0H
HD 120086: Michigan catalogue of two-dimensional spectral types for the HD Stars, Vol. 5 // 1999MSS...C05....0H
BD-17 4623: ~
V* V340 Ser: Michigan catalogue of two-dimensional spectral types for the HD Stars, Vol. 5  // 1999MSS...C05....0H
LS IV -13 92: Luminous Stars in the Northern Milky Way // 1963LS....C04....0N 
HD 179407: Catalogue of two-dimensional spectral types for the HD stars, Vol.4 // 1988MSS...C04....0H
HD 357657: ~
LS IV +00 20: Luminous Stars in the Northern Milky Way // 1963LS....C04....0N
HD 149363: Michigan catalogue of two-dimensional spectral types for the HD Stars, Vol. 5 // 1999MSS...C05....0H
LS IV -05 2: ~
BD-02 4310: ~
V* V453 Oph: ~
BD-01 3355: Chemical Composition of B-type Stars from LAMOST DR5 // 2022ApJ...937..110L
LS IV -01 2: Luminous Stars in the Northern Milky Way // 1965LS....C05....0H 
BD-00 3227: ~
LS IV +07 3: ~
HD 337639: The Henry Draper Extension Charts: A catalogue of accurate positions, proper motions, magnitudes and spectral types of 86933 stars // 1995A&AS..110..367N
HD 336540: The Henry Draper Extension Charts: A catalogue of accurate positions, proper motions, magnitudes and spectral types of 86933 stars // 1995A&AS..110..367N
TYC 1003-2591-1: An extension of the Case-Hamburg OB-star surveys // 1995PASP..107..846D 
HD 161695: Search for Galactic runaway stars using Gaia Data Release 1 and HIPPARCOS proper motions // 2018A&A...616A.149M
TYC 2608-1520-1: none
HD 29138: Spectral classification from the ultraviolet line features of S2/68 spectra // 1980A&AS...40..207C
CD-68 82: The Edinburgh-Cape Blue Object Survey - IV. Zone 3: Galactic latitudes -40° > b > -50° // 2015MNRAS.453.1879K
HD 22586: Catalogue of two dimentional spectral types for the HD stars, Vol. 2 // 1978MSS...C02....0H
CPD-61 455: The Spacelab-1 very wide field survey of UV-excess objects. II. Analysis of 7 stars of various nature // 1991A&A...242..175V
HD 3175: Catalogue of two dimentional spectral types for the HD stars, Vol. 1 // 1975MSS...C01....0H
HD 1999: Catalogue of two-dimensional spectral types for the HD stars, Vol. 3 // 1982MSS...C03....0H
HD 14850: Stellar parameters of Be stars observed with X-shooter // 2018A&A...609A.108S
HD 57697: Catalogue of two dimentional spectral types for the HD stars, Vol. 1 // 1975MSS...C01....0H
CD-71 730: MK spectral types for OB+ stars in the southern Milky Way // 1993ApJS...89..293V
CPD-62 1290: Low-resolution spectroscopy of hot post-AGB candidates II. LS, LSS, LSE stars and additional IRAS sources // 2012PASJ...64...57P
CD-63 411: A southern objective prism survey // 1972POAN....2...59S
LS 1235: Luminous stars in the Southern Milky Way // 1971PW&SO...1a...1S
HD 93971: Catalogue of two-dimensional spectral types for the HD stars, Vol. 3 // 1982MSS...C03....0H
HD 57443: Catalogue of two-dimensional spectral types for the HD stars, Vol. 3 // 1982MSS...C03....0H
V* BZ Oct: Observations of southern emission-line stars // 1976ApJS...30..491H
CD-75 822: UBV photometry of southern early-type stars at intermediate galactic latitudes // 1974MNRAS.168..451H
TYC 9425-1014-1: An extension of the Case-Hamburg OB-star surveys // 1995PASP..107..846D
HD 116852: The Galactic O-Star Spectroscopic Survey (GOSSS). II. Bright southern stars // 2014ApJS..211...10S
HD 114444: Catalogue of two dimentional spectral types for the HD stars, Vol. 1 // 1975MSS...C01....0H
CPD-70 1831: An extension of the Case-Hamburg OB-star surveys // 1995PASP..107..846D
CD-62 1103: A southern objective prism survey // 1972POAN....2...59S
HD 141969: Observations of three central stars of planetary nebulae // 1979ApJ...232..496M
HIP 60203: Luminous stars in the Southern Milky Way // 1971PW&SO...1a...1S
HD 145537: Catalogue of two-dimensional spectral types for the HD stars, Vol. 3 // 1982MSS...C03....0H
UCAC4 299-097455: Luminous stars in the Southern Milky Way // 1971PW&SO...1a...1S
CD-27 10876: An extension of the Case-Hamburg OB-star surveys // 1995PASP..107..846D
HD 123077: Catalogue of two dimentional spectral types for the HD stars, Vol. 2 // 1978MSS...C02....0H
LSE 190: An extension of the Case-Hamburg OB-star surveys // 1995PASP..107..846D
CD-37 9248: Cape Photographic Catalogue for 1950.0, zone -35 to -40 // 1955AnCap..18....0J
CD-35 9167: A southern objective prism survey // 1972POAN....2...59S
CD-40 7540: An extension of the Case-Hamburg OB-star surveys // 1995PASP..107..846D
CD-35 8720: A southern objective prism survey // 1972POAN....2...59S
V* IT Lib: Catalogue of two-dimensional spectral types for the HD stars, Vol.4 // 1988MSS...C04....0H
BD-21 4122: An extension of the Case-Hamburg OB-star surveys // 1995PASP..107..846D
CD-76 983: The Edinburgh-Cape Blue Object Survey - III. Zone 2: galactic latitudes -30° > b > -40° // 2013MNRAS.431..240O
V* EQ Pav: An extension of the Case-Hamburg OB-star surveys // 1995PASP..107..846D
LSE 240: An extension of the Case-Hamburg OB-star surveys // 1995PASP..107..846D
HD 211157: Catalogue of two-dimensional spectral types for the HD stars, Vol.4 // 1988MSS...C04....0H
CD-51 12208: none
V* PV Tel: The He star HD 168476 // 1954MNRAS.114...93T
LSE 265: An extension of the Case-Hamburg OB-star surveys // 1995PASP..107..846D
CD-38 13815: The Edinburgh-Cape Blue Object Survey - III. Zone 2: galactic latitudes -30° > b > -40° // 2013MNRAS.431..240O
HD 179926: Catalogue of two-dimensional spectral types for the HD stars, Vol. 3 // 1982MSS...C03....0H
HD 187536: Catalogue of two-dimensional spectral types for the HD stars, Vol. 3 // 1982MSS...C03....0H
HD 183899: Catalogue of two-dimensional spectral types for the HD stars, Vol. 3 // 1982MSS...C03....0H
HD 188618: Catalogue of two-dimensional spectral types for the HD stars, Vol.4 // 1988MSS...C04....0H
LS IV -12 112: Analysis of high-latitude blue stars - V. Some low-dispersion results // 1990MNRAS.244..133K
"""
specTypeManual = ['B5I D', 'B2V D', 'B2 D', 'B1.7Ibeq C', 'B5 D', 
                  'A3 E', 'B2Vs C', 'B2 E', 'sd E', 'B5V C', 
                  'F D', 'sdO9VHe17 B', 'OB- E', 'hF4mF7/8 C', 'B8II D', 
                  'A0Ib D', 'OB- E', 'A5 E', 'WN8h+B3IV/BH C', 'B1II-III C', 
                  'B3III C', '', 'B2III/IV D', 'B2IV C', 'B D', 
                  'F2/3II D', 'OB- E', 'B0(II) D', 'B D', 'OB+ E', 
                  'B1/2Ib D', 'B D', 'G0 D', 'A5 D', 'B2Ib D', 
                  'OB+ E', 'B D', 'G0 D', 'B2 E', 'B5 E', 
                  'OB- E', 'A0Ib C', '', 'B1.5III C', 'B3 D', 
                  'B1/2III D', 'B0.5-1IV-V+K0: C', 'B4V C', 'B8II C', 'B8IIIe C', 
                  'B2II/III D', 'B1Ia C', 'B2Ve C', 'A3Ib E', 'OB: E', 
                  'B9.5II C', 'B3/7(II) E', 'Ce D', 'B1Vn C', 'OB E', 
                  'O8.5II-III((f)) C', 'B1II/III D', 'OB- E', 'A7Iab D', 'BC0Ibe C', 
                  'OBnn E', 'B2Ib/II C', 'B7II D', 'OB- E', 'B2/3II D', 
                  'DA? E', 'G8 D', 'Gwl E', 'OB- E', 'Gwl E', 
                  'B2/3(IV)(n) E', 'OB- E', 'B3 D', 'G0e? D', 'OB E', 
                  'B9IV C', '', 'B5?I?pec E', 'DA? E', 'B2 D', 
                  'B2/3II/III E', 'B3II C', 'B1/2II D', 'B2II C', 'B E']

# also manually make an array of peculiarities that simbad describes
simbad_peculs = ['', '', 'Emission-line Star', 'Post-AGB Star', '', 
                 'Emission-line Star', '', 'Horizontal Branch Star', '', '', 
                 'Pulsating Variable', 'Hot Subdwarf', '', 'Classical Cepheid Variable', '', 
                 '', '', '', 'Wolf-Rayet Star', '', 
                 '', 'Hot Subdwarf Candidate', '', 'Variable Star', '', 
                 'RV Tauri Variable', '', '', '', '', 
                 '', 'Emission-line Star', '', 'RV Tauri Variable', 'Blue Supergiant', 
                 'Pulsating Variable', '', 'Emission-line Star', 'Emission-line Star', '', 
                 '', 'Blue Supergiant', 'Chemically Peculiar Star', '', 'Hot Subdwarf Candidate', 
                 '', 'Post-AGB Star', '', '', 'Be Star', 
                 '', 'Blue Supergiant', 'Emission-line Star', '', '', 
                 'Spectroscopic Binary', 'Pulsating Variable', 'Carbon Star', '', '', 
                 '', 'beta Cephei Variable', '', '', 'Planetary Nebula', 
                 '', 'beta Cephei Variable', '', '', 'beta Cephei Variable', 
                 'White Dwarf Candidate', 'Long-Period Variable', '', '', '', 
                 'Eclipsing Binary', '', 'beta Cepei Variable Candidate', 'RV Tauri Variable', '', 
                 '', 'Chemically Peculiar Star', 'Blue Supergiant Candidate', 'White Dwarf Candidate', 'Double or Multiple Star', 
                 '', 'beta Cephei Variable', '', '', '']


# now combine, giving Gaia data priority if there are values from both
# the Gaia RVs are for all ALS III stars, not just XGLOs, so loop through the indices of XGLOs
# and if there is a non nan value known in the new array for a nan value in the Gaia set,
# replace the nan with the actual value and error
#RV_GAIA = columnArray[1].astype(float)
#RV_GAIA_err = columnArray[2].astype(float)

# loop over all XGLO entries
#"""
amountChanged = 0
# array for indices that store the index for changed values
# from non-Gaia sources in the XGLO list length (so index 5 is the 6th XGLO in the gaiaText list)
changeIndices = []
XGLOsUpdated = []
for i in range(len(gaiaText)):
    # check if the Gaia dataset has a nan value for the specific XGLO
    if np.isnan(RV_GAIA[gaiaText[i]]) == True:
        # replace nan value by whatever is in the new array,
        # which is either another nan or an actual value
        RV_GAIA[gaiaText[i]] = RV_SIMBAD[i]
        RV_GAIA_err[gaiaText[i]] = RV_SIMBAD_err[i]
        # keep tally of how many RVs were actually updated, not just from nan to nan
        if np.isnan(RV_GAIA[gaiaText[i]]) == False:
            amountChanged += 1
            changeIndices.append(i)
            XGLOsUpdated.append(f'{SIMBAD_IDs[i]}')
changeIndices = np.array(changeIndices)

print(f'Amount for updated (non-Gaia DR3) XGLO RVs: {amountChanged}:\n{XGLOsUpdated}')
#"""




#%%


####
##-----------------------------------------------------------------
####

# now begin doing things with extinction and correcting for it, possibly both in NIR and dustmap methods


# estimate extinction through sfdmap2 dustmaps
# sfdmap2 documentation: https://pypi.org/project/sfdmap2/
# 4 maps downloaded from github: https://github.com/kbarbary/sfddata

# initialise maps
m = sfdmap.SFDMap('sfdmap2_maps')


# test;
# Get E(B-V) value at RA, Dec = 0., 0. (ICRS frame)
# IMPORTANT: these values gotten are E(B-V), and must still be converted to AV or AG or something else
# with scaling added, its the same as in documentation, but we want the 2011 recalibration
#print(m.ebv(0., 0.))

print(m.ebv(0, 0, frame='galactic', unit='degree'))

# for testing, create a dust/extinctionmap of the sky, in long and lat
sfdLONG = np.linspace(-180,180,51)
sfdLAT = np.linspace(-90,90,51)
sfdGridLong = []
sfdGridLat = []
sfdGridColor = []

#"""
for i in tqdm(range(len(sfdLONG))):
    for j in range(len(sfdLAT)):
        currentExt = m.ebv(sfdLONG[i], sfdLAT[j], frame='galactic', unit='degree')
        sfdGridLong.append(sfdLONG[i])
        sfdGridLat.append(sfdLAT[j])
        sfdGridColor.append(currentExt)

# now to get the core in the center, do the thing with longitudes
#centerSfdLong = np.array(sfdGridLong) * -1
#centerSfdLong[centerSfdLong < -180] += 360
#"""
centerSfdLong = sfdGridLong

#%%

# with imported extinction package, get extinction in AV band
test_ext = m.ebv(0., 0.)
AV_filter = np.array([5400]) # AV is at average 540nm
A0_filter = np.array([5477])
AG_filter = np.array([6730])
AGBP_filter = np.array([5320])
AGRP_filter = np.array([7970])
# Gaia monochromatic A0 is at average 547.7nm, AG at 673nm, BP at 532 and RP at 797


# and specifiy which model to use, and get AV values
AV_test = extinction.fitzpatrick99(AV_filter, 3.1 * test_ext)

#"""
AV_color = []
A0_color = []
AG_color = []
for i in range(len(sfdGridColor)):
    AV_color.append(extinction.fitzpatrick99(AV_filter, 3.1 * sfdGridColor[i]))
    A0_color.append(extinction.fitzpatrick99(A0_filter, 3.1 * sfdGridColor[i]))
    AG_color.append(extinction.fitzpatrick99(AG_filter, 3.1 * sfdGridColor[i]))
#"""

# now plot the map
# E(B-V)
plt.scatter(centerSfdLong, sfdGridLat, c=sfdGridColor, cmap='hot', norm='log', s=0.0025)
plt.colorbar(label='E(B-V) [mag]')
plt.xlim(-180,180)
plt.ylim(-90,90)
plt.xlabel('l [degrees]')
plt.ylabel('b [degrees]')
#plt.savefig('Figures/candidateFinder/sfdmap2_allSkyTest_E(B-V).png', dpi=400)
plt.show()

# paper approved AV
plt.scatter(centerSfdLong, sfdGridLat, c=AV_color, cmap='hot', norm='log', s=0.0025)
plt.colorbar(label='A$_{V}$ [mag]')
plt.xlim(-180,180)
plt.ylim(-90,90)
plt.xlabel('l [degrees]')
plt.ylabel('b [degrees]')
#plt.savefig('Figures/candidateFinder/sfdmap2_allSkyTest_AV.png', dpi=400)
plt.show()

# paper approved A0
plt.scatter(centerSfdLong, sfdGridLat, c=A0_color, cmap='hot', norm='log', s=0.0025)
plt.colorbar(label='A$_{0}$ [mag]')
plt.xlim(-180,180)
plt.ylim(-90,90)
plt.xlabel('l [degrees]')
plt.ylabel('b [degrees]')
#plt.savefig('Figures/candidateFinder/sfdmap2_allSkyTest_A0.png', dpi=400)
plt.show()

# paper approved AG
plt.scatter(centerSfdLong, sfdGridLat, c=AG_color, cmap='hot', norm='log', s=0.0012)
plt.colorbar(label='A$_{G}$ [mag]')
plt.xlim(-180,180)
plt.ylim(-90,90)
plt.xlabel('l [degrees]')
plt.ylabel('b [degrees]')
#plt.savefig('Figures/candidateFinder/sfdmap2_allSkyTest_AG.png', dpi=400)
plt.show()
#"""



#%%

# in the future, maybe move to 3D dustmaps like mwdust (Bovy 2015) as these also need a distance,
# and can offer more precise extinctions



mwdust_sfd = mwdust.Combined15(filter='E(B-V)')


print(mwdust_sfd(0,0,np.array([0.1,1,2,3,10,100])))

"""
for k in [0.001,0.1,0.5,1,5,10,100]:
    mwdust_color = []
    for i in tqdm(range(len(sfdLONG))):
        for j in range(len(sfdLAT)):
            mwdust_ext = mwdust_sfd(sfdLONG[i], sfdLAT[j], k)[0]
            mwdust_color.append(mwdust_ext)
            #print(sfdLONG[i], sfdLAT[j], mwdust_ext)
    
    #plt.scatter(centerSfdLong, sfdGridLat, c='k', alpha=0.1, s=30)
    #plt.title(f'SFD, {k} kpc')
    plt.scatter(centerSfdLong, sfdGridLat, c=mwdust_color, cmap='hot', vmin=0.0001, vmax=100, norm='log', s=30)
    plt.colorbar(label='E(B-V)')
    plt.xlim(-180,180)
    plt.ylim(-90,90)
    plt.xlabel('l [degrees]')
    plt.ylabel('b [degrees]')
    plt.savefig(f'Figures/candidateFinder/mwdust_combined19_allSkyTest_{k}.png', dpi=400)
    plt.show()


# as the 3D map seems off when plotting maps at fixed distances,
# try to call the 3D and sfdmap2 to see differences when using actual data of XGLOs
stellarExt_sfdmap2 = []
stellarExt_mwdust = []
for i in tqdm(range(len(updatedLONGs))):
    stellarExt_sfdmap2.append(m.ebv(updatedLONGs[i], updatedLATs[i], frame='galactic', unit='degree'))
    stellarExt_mwdust.append(mwdust_sfd(updatedLONGs[i], updatedLATs[i], updatedDISTs[i])[0])
    #print(stellarExt_sfdmap2, stellarExt_mwdust)


# and plot the extinction comparison data

plt.scatter(stellarExt_sfdmap2, stellarExt_mwdust, c=updatedDISTs, vmin=0, vmax=4000, s=1, edgecolor='none')
plt.scatter(np.array(stellarExt_sfdmap2)[gaiaText], np.array(stellarExt_mwdust)[gaiaText], c=updatedDISTs[gaiaText], edgecolor='k', linewidth=0.2, zorder=10)
plt.xlabel('sfdmap2 (2D) [E(B-V)]')
plt.ylabel('mwdust combined19 (3D) [E(B-V)]')
plt.plot([0,20],[0,20], linestyle='dashed')
plt.xlim(0,50)
plt.ylim(0,10)
plt.savefig('Figures/candidateFinder/sfdmap2_mwdust_combined19_E(B-V)_all.png', dpi=200)
plt.show()

#"""

#%%

# get extinction values for all XGLOs and the corresponding errors on these values

#"""

def writeMCdetails_AV(fileName, XGLO_id, XGLO_l, XGLO_b, XGLO_dist, XGLO_AV, MC_dist, MC_AV, needsOverhaul=False, writeData=True):
    """
    Writes the outcomes of the Monte Carlo simulations, i.e. the extinction estimate, into a file.
    If a file does not exist, create it
    The file has a specific header;
    ['XGLO_id', 'XGLO_l', 'XGLO_b', 'XGLO_dist', 'XGLO_AV', 'MC_dist', 'MC_AV']
    IMPORTANT: each value has a seperate row, as this is the easiest way to reorder into an array
    If a row for an XGLO does not yet exist, create it, and add all data
    Otherwise, append data to these as extra data, not overwriting the whole row    
    If the file needs to be redone, needsOverhaul must be set to True, this will remove all rows
    """
    
    # check if the file exists and read/create file
    # or if the file needs to be reset
    if not os.path.exists(f'{fileName}.csv') or needsOverhaul == True:
        # create empty file if non existant
        with open(f'{fileName}.csv', "w", newline='') as file:
            # add header
            fileHeader = ['XGLO_id', 'XGLO_l [deg]', 'XGLO_b [deg]', 'XGLO_dist [pc]', 'XGLO_AV [mag]', 'MC_dist [pc]', 'MC_AV [mag]']
            fileWriter = csv.writer(file)
            fileWriter.writerow(fileHeader)

    if writeData == True:
        # write all MC data into the file, adding onnto older data
        number_of_entries = len(MC_AVs)
        with open(f'{fileName}.csv', 'a', newline='') as file:
            fileWriter = csv.writer(file)
            for i in range(len(MC_AV)):
                XGLO_new_row = ([XGLO_id, XGLO_l, XGLO_b, XGLO_dist, XGLO_AV, MC_dist[i], MC_AV[i]])
                #print(XGLO_new_row)
                fileWriter.writerow(XGLO_new_row)


def readMCdata_AV(fileName, XGLO_id):
    """
    #Reads the data from one XGLO from this file, providing means to recreate an extinction estimate
    """
    # [XGLO_id, XGLO_l, XGLO_b, XGLO_dist, XGLO_AV, MC_dist, MC_AV]
    # make arrays for storing stuff
    XGLO_l = []
    XGLO_b = []
    XGLO_dist = []
    XGLO_AV = []
    MC_dist = []
    MC_AV = []
    
    # read file
    with open(f'{fileName}.csv', mode = 'r') as file:
        fileReader = csv.reader(file)
        # go through each line
        i = 0
        for line in fileReader:
            # skip header
            if i > 0:
                #print(line)
                # check if it is the correct XGLO
                if line[0] == XGLO_id:
                    # correct XGLO; get data from row(s)
                    #print(line, 'y')
                    # as these values are the same in all runs, just save from the first encounter
                    if len(XGLO_dist) == 0:
                        XGLO_l.append(float(line[1]))
                        XGLO_b.append(float(line[2]))
                        XGLO_dist.append(float(line[3]))
                        XGLO_AV.append(float(line[4]))
                    # these values differ per simulation, so save each occurrence for the XGLO
                    MC_dist.append(float(line[5]))
                    MC_AV.append(float(line[6]))
                    
                else:
                    # incorrect XGLO; skip
                    pass
                    #print(line, 'n')
            i += 1
                
        MC_output = [XGLO_l, XGLO_b, XGLO_dist, XGLO_AV, MC_dist, MC_AV]
        
    # check what rows are for the correct XGLO
    # if its not in thee, just print a text saying that
    if len(XGLO_dist) == 0:
        print(f'The file did not contain any MC data on XGLO {XGLO_id}, try again after running simulations.')
        MC_output = None
        
    return MC_output





MC_fileName_AV = 'MC_ExtinctionSamples'

# create empty file / reset all values / empty out file
# [XGLO_id, XGLO_l, XGLO_b, XGLO_dist, XGLO_AV, MC_dist, MC_AV]
#writeMCdetails_AV(MC_fileName_AV, '', 0.0, 0.0, 0.0, 0.0, [], [], True, False)

#MC_output = readMCdata(MC_fileName, '')

# add synth data and test writing and reading
#writeMCdetails(MC_fileName, 'V* EQ Pav', [4.1,1.9], 24.358, 500000, [[4,2],[3,2],[5,3],[3,3]], [24,25,23,23.5], [510000,520000,470000,487000], False)
MC_output = readMCdata_AV(MC_fileName_AV, 'V* EQ Pav')
#print(MC_output)


#%%

# do MC sampling to get extinctions

"""

samples = np.array([150]) * len(gaiaText)
time_s = np.array([1620])
samples_p_sec = np.median(samples) / np.median(time_s)
time_to_run_hr = 8
# add an extra factor to compensate and fine tune duration
MC_AV_samples = int(time_to_run_hr*3600 * samples_p_sec/len(gaiaText) * (1/1.15))#2500
print('Calculating AV through MC samples...')
print(f'Running {time_to_run_hr} hours, performing {MC_AV_samples} MC isochrone samples per XGLO...')
# go through each XGLO and do MC runs for random magnitudes within error margins
start_time = time.time()
for k in range(len(gaiaText)):
    print(f'XGLO {SIMBAD_IDs[k]}...')
    
    true_AV = extinction.fitzpatrick99(AV_filter, 3.1 * mwdust_sfd(updatedLONGs[gaiaText][k], updatedLATs[gaiaText][k], updatedDISTs[gaiaText][k])[0])[0]
    MC_dists = []
    MC_AVs = []
    # per XGLO, make x amount of samples, and make it a comically large amount
    single_time_start = time.time()
    for j in range(MC_AV_samples):
        # make a random choice nside the 1-sigma error of abs G and GBP-GRP bands
        rand_1 = stats.norm.ppf(np.random.random())
        
        # get randomised values
        #G_ABS_MC = np.array(updatedGmag_ABS[gaiaText][k]) + updatedGmag_ABS_err[gaiaText][k] * rand_1
        #G_color_MC = np.array(Gcolor[gaiaText][k]) + Gcolor_err[gaiaText][k] * rand_2
        
        # get randomised values
        MC_dist = np.array(updatedDISTs[gaiaText][k]) +(updatede_DISTs_min[gaiaText][k]**2 + updatede_DISTs_plus[gaiaText][k]**2)**0.5 * rand_1
        
        # now run a Monte-Carlo sample through the pipeline
        # with the MC distance used
        MC_AV = extinction.fitzpatrick99(AV_filter, 3.1 * mwdust_sfd(updatedLONGs[gaiaText][k], updatedLATs[gaiaText][k], MC_dist)[0])[0]
        
        # store the data, only if there is an extinctions value, i.e. > 0.0
        if MC_AV > 0.0:
            MC_dists.append(MC_dist)
            MC_AVs.append(MC_AV)
    
    # first initial histogram, check if anythings weird in case of a crash
    plt.hist(MC_AVs, bins=42)
    plt.show()
    
    # if all MC samples end up at the same value (which it can for at least one), set error to 0
    # for all others, use fitting
    # do the same if there are no samples saved, i.e. all MC samples returned 0.0
    if np.std(MC_AVs) < 10**(-12):
        probAV = MC_AVs[0]
        MC_AV_err = np.array([np.std(MC_AVs), np.std(MC_AVs)])
    else:
        # now that all samples of the regarding XGLO have been run, do analysis on the distribution
        ae, loce, scalee = stats.skewnorm.fit(MC_AVs)
        oneSigmaFraction = 0.6826894921
        twoSigmaFraction = 0.9544997361
        threeSigmaFraction = 0.9973002039
        sigmas = np.array([oneSigmaFraction, twoSigmaFraction, threeSigmaFraction])
        lowerErr = 0.5-(sigmas[0]/2)
        upperErr = 0.5+(sigmas[0]/2)
        AV_skewNormErrors = stats.skewnorm.ppf([lowerErr, upperErr], ae, loce, scalee)
        
        AV_range = (max(MC_AVs) - min(MC_AVs))
        skewedNorm_x = np.linspace(min(MC_AVs) - 0.1*AV_range, max(MC_AVs) + 0.1*AV_range, 100)
        skewedNorm_y = stats.skewnorm.pdf(skewedNorm_x, ae, loce, scalee)
        
        # now determine age and uncertainty based on this fit
        probAV = skewedNorm_x[np.argmax(skewedNorm_y)]
        MC_AV_err = np.abs(np.array(AV_skewNormErrors) - probAV)
        
        # also, as the pdf has a total area of 1,
        # find a factor to normalise this to plot over the histogram,
        # which is either dividing the histogram to get a total area of 1, or
        # multiplying the pdf to get the same area as the histogram, which I'll pick
        normFactor = np.sum((np.histogram(MC_AVs, bins=42)[1][1:] - np.histogram(MC_AVs, bins=42)[1][:-1]) * np.histogram(MC_AVs, bins=42)[0])
        plt.plot(skewedNorm_x, skewedNorm_y * normFactor, c='r', linewidth=1, zorder=3)
        plt.fill_between(skewedNorm_x, skewedNorm_y * normFactor, color='r', alpha=0.2, zorder=3)
        
        plt.axvline(AV_skewNormErrors[0], color='k', linestyle='dotted', linewidth=1, zorder=5)
        plt.axvline(AV_skewNormErrors[1], color='k', linestyle='dotted', linewidth=1, zorder=5)
        plt.axvline(probAV, color='b', linestyle='dashed', linewidth=1, zorder=5)
        plt.axvline(true_AV, color='k', linestyle='dashed', linewidth=1, zorder=5)
    
        #plt.title(f'{SIMBAD_IDs[k]} extinction estimate, {len(MC_AVs)} MC samples')
        plt.hist(MC_AVs, bins=42)
        plt.xlabel('A$_{V}$ [mag]')
        plt.show()
    
    # and store all ages and data in the dedicated MC file
    writeMCdetails_AV(MC_fileName_AV, f'{SIMBAD_IDs[k]}', updatedLONGs[gaiaText][k], updatedLATs[gaiaText][k], updatedDISTs[gaiaText][k], true_AV, MC_dists, MC_AVs, False)
    
    single_time_end = time.time()
    print(f'{round(single_time_end - single_time_start)} seconds for XGLO {k+1} out of {len(gaiaText)}, {len(MC_AVs)} samples...')

end_time = time.time()

print(f'Took {round(end_time - start_time)} seconds in total, {round((end_time - start_time)/3600,2)}hours...')

#"""

#%%

# now print and plot all gathered data
# and retrieve extinctions and errors from MC data

XGLO_AVs = []
XGLO_AVs_err = []

print('Plotting all data, calculating AV and errors...')
for k in range(len(gaiaText)):
    MC_output = readMCdata_AV(MC_fileName_AV, f'{SIMBAD_IDs[k]}')

    # check if theres any data to begin with
    if len(MC_output[0]) > 0:
        trueAV = MC_output[3][0]
        MC_dists = MC_output[4]
        MC_AVs = MC_output[5]


        # only fit if the data meets conditions like before, otherwise error = 0.0
        if np.std(MC_AVs) < 10**(-12):
            probAV = MC_AVs[0]
            MC_AV_err = np.array([np.std(MC_AVs), np.std(MC_AVs)])
            
            XGLO_AVs.append(trueAV)
            XGLO_AVs_err.append((MC_AV_err[0]**2 + MC_AV_err[1]**2)**0.5)
        
        else:
            # now that all samples of the regarding XGLO have been run, do analysis on the distribution
            # and figure out if its best o use 1 sigma, or just 3 sigma 100% certainty interval
            ae, loce, scalee = stats.skewnorm.fit(MC_AVs)
            oneSigmaFraction = 0.6826894921
            twoSigmaFraction = 0.9544997361
            threeSigmaFraction = 0.9973002039
            sigmas = np.array([oneSigmaFraction, twoSigmaFraction, threeSigmaFraction])
            lowerErr = 0.5-(sigmas[0]/2)
            upperErr = 0.5+(sigmas[0]/2)
            AV_skewNormErrors = stats.skewnorm.ppf([lowerErr, upperErr], ae, loce, scalee)
            
            AV_range = (max(MC_AVs) - min(MC_AVs))
            skewedNorm_x = np.linspace(min(MC_AVs) - 0.1*AV_range, max(MC_AVs) + 0.1*AV_range, 100)
            skewedNorm_y = stats.skewnorm.pdf(skewedNorm_x, ae, loce, scalee)
            
            # now determine age and uncertainty based on this fit
            probAV = stats.skewnorm.median(ae, loce, scalee)
            MC_AV_err = np.abs(np.array(AV_skewNormErrors) - probAV)
            
            # save data, which is done using all available data now, not from just 1 run
            XGLO_AVs.append(trueAV)
            #XGLO_AVs.append(probAV)
            XGLO_AVs_err.append((MC_AV_err[0]**2 + MC_AV_err[1]**2)**0.5)
            
            # also, as the pdf has a total area of 1,
            # find a factor to normalise this to plot over the histogram,
            # which is either dividing the histogram to get a total area of 1, or
            # multiplying the pdf to get the same area as the histogram, which I'll pick
            normFactor = np.sum((np.histogram(MC_AVs, bins=42)[1][1:] - np.histogram(MC_AVs, bins=42)[1][:-1]) * np.histogram(MC_AVs, bins=42)[0])
            plt.plot(skewedNorm_x, skewedNorm_y * normFactor, c='r', linewidth=1, zorder=3)
            plt.fill_between(skewedNorm_x, skewedNorm_y * normFactor, color='r', alpha=0.2, zorder=3)
            
            plt.axvline(AV_skewNormErrors[0], color='k', linestyle='dotted', linewidth=1, zorder=5)
            plt.axvline(AV_skewNormErrors[1], color='k', linestyle='dotted', linewidth=1, zorder=5)
            plt.axvline(probAV, color='b', linestyle='dashed', linewidth=1, zorder=5)
        
            #plt.title(f'{SIMBAD_IDs[k]} extinction estiamte, {len(MC_AVs)} MC samples')
            plt.hist(MC_AVs, bins=42)
            plt.xlabel('A$_{V}$ [mag]')
            XGLO_write_id = SIMBAD_IDs[k].replace('*','')
            plt.savefig(f'Figures/candidateFinder/AV_Estimations/{XGLO_write_id}.png')
            plt.show()
        
        print(f'XGLO {SIMBAD_IDs[k]}; {np.round(trueAV,6)} +{np.round(MC_AV_err[1],6)} -{np.round(MC_AV_err[0],6)} mag ')
    else:
        print(f'XGLO {SIMBAD_IDs[k]} does not yet have any MC AV estimation data saved...')
#"""




#%%

# now for all stars, get their E(B-V) and AV values

sfd_AV = []
print(f'Calculating extinction values without errors for all {len(updatedDISTs)} ALS III stars...')
for i in tqdm(range(len(updatedDISTs))):
    # get color excess
    stellarExcess = mwdust_sfd(updatedLONGs[i], updatedLATs[i], updatedDISTs[i])[0]
    # convert excess to AV extinction
    stellar_AV = extinction.fitzpatrick99(AV_filter, 3.1 * stellarExcess)[0]
    sfd_AV.append(stellar_AV)
# and convert to numpy array for use
sfd_AV = np.array(sfd_AV)

#%%

# determine AV extinction through the 2MASS color-color diagram

# table of J-H and H-K magnitudes for O-B stars (main sequence)
# from O6V to M6V
# from Tokunaga 2000, in Allen's Astrophysical Quantities, 4th ed., Springer Verlag (Ney York), p. 143
# table found at https://about.ifa.hawaii.edu/ukirt/calibration-and-standards/astronomical-utilities/temperatures-and-colors-of-stars/
# main sequence, lum class V
specTypes = ["O6-O8V","O9V","O9.5V","B0V","B1V","B2V","B3V","B4V","B5V","B6V","B7V","B8V","B9V","A0V","A2V","A5V","A7V","F0V","F2V","F5V","F7V","G0V","G2V","G4V","G6V","K0V","K2V","K4V","K5V","K7V","M0V","M1V","M2V","M3V","M4V","M5V","M6V"]
JmH_0 = [-0.16,-0.14,-0.13,-0.12,-0.10,-0.09,-0.08,-0.07,-0.06,-0.05,-0.03,-0.03,-0.01,0.00,0.01,0.06,0.09,0.13,0.17,0.23,0.29,0.31,0.32,0.33,0.37,0.45,0.50,0.58,0.61,0.66,0.67,0.66,0.66,0.64,0.62,0.62,0.66]
HmK_0 = [-0.04,-0.04,-0.04,-0.04,-0.03,-0.03,-0.02,-0.02,-0.01,-0.01,-0.01,0.00,0.00,0.00,0.01,0.02,0.03,0.03,0.04,0.04,0.05,0.05,0.05,0.06,0.06,0.08,0.09,0.11,0.11,0.15,0.17,0.18,0.20,0.23,0.27,0.33,0.38]

# lum class I
specTypes_I = ["O9I","B0I","B1I","B2I","B3I","B4I","B5I","B6I","B7I","B8I","B9I","A0I","A1I","A2I","A5I","F0I","F2I","F5I","F8I","G0I","G3I","G8I","K0I","K1I","K2I"]
JmH_0_I = [-0.05,-0.04,-0.03,-0.04,-0.03,-0.01,0.01,0.04,0.06,0.07,0.08,0.09,0.11,0.12,0.1,0.15,0.18,0.22,0.28,0.33,0.38,0.43,0.46,0.49,0.52]
HmK_0_I = [-0.13,-0.1,-0.06,0.0,0.03,0.01,0.0,-0.02,-0.02,-0.02,-0.02,-0.02,-0.01,-0.01,0.03,0.04,0.05,0.06,0.07,0.08,0.09,0.11,0.12,0.13,0.13]



# or even better, use Wegner, W. 2014, Acta Astronomica, 64, 261
# has tables from O to M stars in types I+II, III and IV+V
# stored as B-V, V-J, V-H, V-K columns, so only use the last 3 and subtract to get J-H and H-K
specType_I_II = ["O7","O8","O9","O9.5","B0","B0.5","B1","B1.5","B2","B2.5","B3","B4","B5","B6","B7","B8","B9","B9.5","A0","A1","A2","A3","A4","A5","A6","A7","A8","A9","F0","F1","F2","F3","F4","F5","F6","F7","F8","F9","G0","G1","G2","G3","G5","G6","G8","K0","K1","K2","K3","K4","K5","M0","M1","M2","M3","M5"]
VmJ_I_II = [-0.67,-0.61,-0.54,-0.5,-0.46,-0.42,-0.38,-0.34,-0.31,-0.27,-0.24,-0.18,-0.13,-0.09,-0.05,-0.01,0.04,0.07,0.08,0.11,0.15,0.19,0.23,0.27,0.31,0.35,0.39,0.44,0.48,0.53,0.58,0.62,0.67,0.72,0.77,0.83,1.14,1.2,1.3,1.35,1.43,1.46,1.62,1.69,1.83,1.98,2.07,2.17,2.28,2.4,2.53,3.4,3.62,3.87,4.14,4.74]
VmH_I_II = [-0.82,-0.75,-0.67,-0.63,-0.58,-0.53,-0.49,-0.44,-0.4,-0.36,-0.32,-0.26,-0.2,-0.15,-0.11,-0.06,-0.01,0.03,0.14,0.16,0.19,0.22,0.25,0.29,0.34,0.38,0.45,0.5,0.57,0.64,0.72,0.8,0.89,0.98,1.08,1.18,1.29,1.39,1.52,1.57,1.64,1.72,1.89,1.99,2.21,2.47,2.61,2.76,2.92,3.08,3.26,4.26,4.48,4.71,4.96,5.47]
VmK_I_II = [-0.86,-0.78,-0.7,-0.65,-0.6,-0.55,-0.51,-0.46,-0.42,-0.37,-0.33,-0.26,-0.2,-0.15,-0.11,-0.06,-0.01,0.02,0.19,0.21,0.23,0.26,0.3,0.34,0.38,0.44,0.5,0.58,0.64,0.72,0.8,0.89,0.99,1.09,1.2,1.32,1.44,1.61,1.79,1.83,1.88,1.95,2.1,2.19,2.4,2.65,2.79,2.94,3.1,3.27,3.45,4.5,4.74,4.99,5.25,5.8]
JmH_I_II = np.subtract(VmH_I_II, VmJ_I_II)
HmK_I_II = np.subtract(VmK_I_II, VmH_I_II)

specType_III = ["O9","O9.5","B0","B0.5","B1","B1.5","B2","B2.5","B3","B4","B5","B6","B7","B8","B9","B9.5","A0","A1","A2","A3","A4","A5","A6","A7","A8","A9","F0","F1","F2","F3","F4","F5","F7","F8","G0","G2","G3","G4","G5","G6","G7","G8","G9","K0","K1","K2","K3","K5","K7","M0","M1","M2","M3","M4","M5","M6","M7"]
VmJ_III = [-0.61,-0.56,-0.51,-0.47,-0.44,-0.41,-0.38,-0.36,-0.35,-0.32,-0.3,-0.28,-0.24,-0.17,-0.07,-0.02,-0.01,0.04,0.09,0.14,0.19,0.24,0.29,0.35,0.41,0.46,0.52,0.58,0.64,0.7,0.76,0.83,0.93,1.03,1.22,1.43,1.47,1.54,1.57,1.6,1.62,1.65,1.7,1.76,1.86,1.99,2.16,2.66,3.41,2.9,3.08,3.39,3.8,4.34,4.99,5.76,6.64]
VmH_III = [-0.71,-0.65,-0.6,-0.56,-0.52,-0.49,-0.46,-0.44,-0.42,-0.38,-0.35,-0.31,-0.27,-0.2,-0.11,-0.07,-0.04,0,0.07,0.14,0.21,0.28,0.35,0.42,0.49,0.56,0.63,0.66,0.76,0.83,0.89,0.97,1.21,1.33,1.63,1.84,1.83,1.96,2,2.03,2.08,2.13,2.2,2.3,2.43,2.6,2.82,3.43,4.32,3.73,3.96,4.29,4.74,5.29,5.95,6.73,7.61]
VmK_III = [-0.77,-0.74,-0.7,-0.67,-0.63,-0.59,-0.55,-0.52,-0.48,-0.43,-0.38,-0.34,-0.3,-0.23,-0.12,-0.04,-0.04,0.04,0.11,0.18,0.17,0.33,0.4,0.48,0.55,0.63,0.7,0.72,0.85,0.92,0.94,1.07,1.31,1.44,1.59,2.01,1.95,2.16,2.19,2.22,2.24,2.29,2.36,2.48,2.63,2.83,3.08,3.71,4.5,3.96,4.19,4.53,4.99,5.56,6.25,7.06,7.98]
JmH_III = np.subtract(VmH_III, VmJ_III)
HmK_III = np.subtract(VmK_III, VmH_III)

specType_IV_V = ["O7","O8","O9","O9.5","B0","B0.5","B1","B1.5","B2","B2.5","B3","B4","B5","B6","B7","B8","B9","B9.5","A0","A1","A2","A3","A4","A5","A6","A7","A8","A9","F0","F1","F2","F3","F4","F5","F6","F7","F8","F9","G0","G1","G2","G3","G4","G5","G6","G7","G8","G9","K0","K1","K2","K3","K4","K5","K7","M0","M1","M2","M3"]
VmJ_IV_V = [-0.7,-0.67,-0.63,-0.6,-0.58,-0.55,-0.52,-0.49,-0.46,-0.43,-0.4,-0.36,-0.33,-0.3,-0.28,-0.24,-0.16,-0.09,0.04,0.1,0.15,0.21,0.26,0.32,0.38,0.43,0.49,0.54,0.6,0.65,0.71,0.76,0.82,0.88,0.93,0.99,1.04,1.1,1.1,1.12,1.15,1.17,1.2,1.25,1.29,1.34,1.4,1.46,1.54,1.62,1.71,1.82,1.93,2.06,2.35,2.9,3.11,3.34,3.59]
VmH_IV_V = [-0.78,-0.79,-0.74,-0.71,-0.67,-0.63,-0.59,-0.55,-0.52,-0.48,-0.46,-0.41,-0.37,-0.35,-0.32,-0.26,-0.16,-0.09,0.02,0.09,0.16,0.23,0.3,0.37,0.44,0.51,0.58,0.65,0.72,0.79,0.86,0.93,0.99,1.06,1.13,1.2,1.27,1.34,1.36,1.38,1.41,1.45,1.49,1.54,1.59,1.65,1.73,1.81,1.9,2.01,2.12,2.25,2.39,2.55,2.9,3.55,3.8,4.07,4.36]
VmK_IV_V = [-0.84,-0.86,-0.82,-0.78,-0.74,-0.7,-0.66,-0.62,-0.58,-0.54,-0.51,-0.46,-0.42,-0.39,-0.35,-0.29,-0.19,-0.11,0.05,0.13,0.2,0.27,0.34,0.42,0.49,0.56,0.63,0.71,0.78,0.85,0.92,0.99,1.07,1.14,1.21,1.28,1.36,1.43,1.43,1.51,1.57,1.62,1.64,1.69,1.73,1.79,1.85,1.94,2.05,2.17,2.32,2.48,2.65,2.84,3.23,3.72,3.82,3.87,3.96]
JmH_IV_V = np.subtract(VmH_IV_V, VmJ_IV_V)
HmK_IV_V = np.subtract(VmK_IV_V, VmH_IV_V)

# and an initial guess for carbon stars from Eriksson et al 2018 from table A.1
specType_Carbon = ['C']
JmH_C = [0.53]
HmK_C = [0.92]


# and plot to see differences in shape
plt.plot(HmK_IV_V, JmH_IV_V, label='IV-V')
plt.plot(HmK_III, JmH_III, label='III')
plt.plot(HmK_I_II, JmH_I_II, label='I-II')
plt.legend()
plt.show()


# generate linear slopes
# [x,y]
slope_extreme_giant_loci = np.array([[-0.05,-0.1], [1.85,3.1]])
slope_extreme_dwarf_loci = np.array([[-0.05,-0.1], [0.2,0.8], [2.1,4.1]])
slope_t_tauri_locus = np.array([[-0.05,-0.1], [0.2,0.8], [1,1.05], [2.3,3.3]])

# for the ALS3 data, make a j-k / h-k graph to show reddening of OBA stars
#plt.title('2MASS color-color graph')
plt.scatter(-5, -5, c='k', label='All ALS III objects')
plt.scatter(-5, -5, c='r', label='ALS III candidates')
#plt.plot(slope_extreme_giant_loci[:,0], slope_extreme_giant_loci[:,1], label = 'giant loci')
#plt.plot(slope_extreme_dwarf_loci[:,0], slope_extreme_dwarf_loci[:,1], label = 'dwarf loci')
#plt.plot(slope_t_tauri_locus[:,0], slope_t_tauri_locus[:,1], label = 'T Tauri locus')
plt.plot(HmK_0, JmH_0, color='y', linewidth=1, label='MS intrinsic magnitudes, O6V-M6V', zorder=10)

plt.errorbar(updatedHmag-updatedKmag, updatedJmag-updatedHmag, yerr=(updatedJmag_err**2 + updatedHmag_err**2)**0.5, xerr=(updatedHmag_err**2 + updatedKmag_err**2)**0.5, color='grey', fmt='o', markersize=0.25, capsize=0, capthick=0, elinewidth=0.05, zorder=0)
plt.scatter(updatedHmag-updatedKmag, updatedJmag-updatedHmag, s=1, c='k',zorder=5)
plt.errorbar(updatedHmag[gaiaText]-updatedKmag[gaiaText], updatedJmag[gaiaText]-updatedHmag[gaiaText], yerr=(updatedJmag_err[gaiaText]**2 + updatedHmag_err[gaiaText]**2)**0.5, xerr=(updatedHmag_err[gaiaText]**2 + updatedKmag_err[gaiaText]**2)**0.5, color='r', fmt='o', markersize=0.4, capsize=0.2, capthick=0.2, elinewidth=0.2, zorder=6)
plt.scatter(updatedHmag[gaiaText]-updatedKmag[gaiaText], updatedJmag[gaiaText]-updatedHmag[gaiaText], s=1, c='r', zorder=10)

plt.xlabel(r'$\left( \; H-K_{S} \; \right)$ [mag]')
plt.ylabel(r'$\left( \; J-H \; \right)$ [mag]')
plt.legend(fontsize=8)
plt.grid()
plt.xlim(-1, 4)
plt.ylim(-1, 4)

plt.savefig('Figures/candidateFinder/ALS3_2MASS_color_graph.pdf', dpi=200)
plt.show()

#%%

# and get extinction magnitudes for all stars using NIR 2MASS JHK photometry
# based on Indebetouw et al. (2005)

def find2MASSExtinction(J_mag, H_mag, K_mag, J_mag_err, H_mag_err, K_mag_err):
    # assume all stars are B, so intrinsic magnitudes:
    #J_min_H_0 = 0.0
    #H_min_K_0 = 0.0
    
    # from Mitchels paper (in prep.)
    # from Pecaut & Mamajek 2013 tabless
    specTypes_PM = np.array(["O9V", "O9.5V", "B0V", "B0.5V", "B1V", "B1.5V", "B2V", "B2.5V", "B3V", "B4V", "B5V", "B6V", "B7V", "B8V", "B9V", "B9.5V", "A0V", "A1V", "A2V", "A3V", "A4V", "A5V", "A6V", "A7V", "A8V", "A9V", "F0V", "F1V", "F2V", "F3V", "F4V", "F5V", "F6V", "F7V", "F8V", "F9V", "G0V", "G1V", "G2V", "G3V", "G4V", "G5V", "G6V", "G7V", "G8V", "G9V", "K0V", "K1V", "K2V", "K3V", "K4V", "K5V", "K6V", "K7V", "K8V", "K9V", "M0V", "M1V", "M2V", "M3V", "M4V", "M5V", "M6V", "M7V", "M8V", "M9V", "C "])
    specTypes_PM = [(s[0:-1]) for s in specTypes_PM]
    #print(specTypes_PM)
    # 0.5 mag difference, so 0.053 j-h bluer/earlier than B5V
    # B2 V seems right to fit
    VmJ = np.array([-0.765, -0.747, -0.732, -0.697, -0.667, -0.573, -0.457, -0.413, -0.373, -0.339, -0.315, -0.270, -0.244, -0.190, -0.087, -0.025, 0.045,  0.094,  0.164,  0.196,  0.294,  0.334,  0.354,  0.433, 0.509,  0.517,  0.589,  0.662,  0.735,  0.763,  0.806,  0.852, 0.929,  0.971,  1.004,  1.040,  1.097,  1.123,  1.197,  1.217, 1.239,  1.249,  1.288,  1.303,  1.344,  1.409,  1.475,  1.535, 1.624,  1.810,  2.064,  2.145,  2.434,  2.616,  2.743,  2.907, 2.965,  3.265,  3.406,  3.769,  4.411,  5.051,  6.343,  7.054, 7.593,  7.617, 3.0])
    VmH = np.array([-0.929, -0.908, -0.891, -0.850, -0.815, -0.705, -0.570, -0.518, -0.471, -0.431, -0.404, -0.351, -0.321, -0.257, -0.137, -0.069, 0.013,  0.070,  0.154,  0.194,  0.316,  0.365,  0.390,  0.488, 0.584,  0.595,  0.687,  0.781,  0.875,  0.910,  0.965,  1.025, 1.128,  1.184,  1.229,  1.277,  1.355,  1.390,  1.491,  1.516, 1.546,  1.559,  1.612,  1.632,  1.686,  1.774,  1.862,  1.940, 2.056,  2.300,  2.608,  2.705,  3.039,  3.239,  3.373,  3.531, 3.587,  3.873,  4.006,  4.348,  4.968,  5.631,  6.948,  7.667, 8.268,  8.366, 4.0])
    VmK = np.array([-1.000, -0.977, -0.958, -0.913, -0.874, -0.752, -0.602, -0.544, -0.492, -0.447, -0.417, -0.358, -0.325, -0.254, -0.121, -0.048, 0.041,  0.101,  0.188,  0.228,  0.353,  0.403,  0.428,  0.528, 0.626,  0.638,  0.732,  0.828,  0.925,  0.961,  1.017,  1.079, 1.185,  1.244,  1.290,  1.340,  1.421,  1.458,  1.564,  1.590, 1.621,  1.635,  1.691,  1.712,  1.768,  1.861,  1.953,  2.034, 2.155,  2.410,  2.733,  2.835,  3.190,  3.407,  3.554,  3.728, 3.790,  4.100,  4.240,  4.600,  5.250,  5.942,  7.300,  8.050, 8.700,  8.850, 5.0])

    # using that for O9 V gets a lot right, but maybe overdoing it,
    # also as most stars in my sample are OB or B2-8, and no longer V but more to III-I, so use B5 V as test
    J_min_H_0 = -0.113#-0.148#-0.089#-0.16
    H_min_K_0 = -0.032#-0.059#-0.013#-0.07
    
    # for better results, use spectral type to determine intrinsic magnitude,
    # then do the same calculations further
    # might not be possible, as I do not have a spectral type for each star
    #...
    
    # now get observed magnitudes
    J_min_H_obs = J_mag - H_mag
    H_min_K_obs = H_mag - K_mag
    
    # get excesses, which essentialy are extinctions
    E_JmH = J_min_H_obs - J_min_H_0
    sE_JmH = (J_mag_err**2 + H_mag_err**2)**0.5
    E_HmK = H_min_K_obs - H_min_K_0
    sE_HmK = (H_mag_err**2 + K_mag_err**2)**0.5
    
    # do stuff with excess, if stars are reddened, it gives issues
    
    
    # now get A_V by using the extinction law giving AJ,H,K in table 3 from Rieke & Lebofsky 1985 (ads scanned pdf)
    # this is for an estimated R = 3.09 p/m 0.03, also from Rieke
    A_J = 0.282
    A_H = 0.175
    A_K = 0.112
    
    # determine A_V from both excesses
    # based on Indebetouw et al 2005 in combination with Rieke & Lebofsky 1985
    # Indebetouw part: get A_K_S from 2MASS photometry
    # defione Indebetouw things
    AJ_AK = 2.5
    AH_AK = 1.55
    sAJ_AK = 0.2
    sAH_AK = 0.1
    A_JmH = AJ_AK - AH_AK
    sA_JmH = (sAJ_AK**2 + sAH_AK**2)**0.5
    
    # get A_K_S and correct uncertainty propagation
    A_Ks = E_JmH / A_JmH
    sA_Ks = ((sE_JmH/E_JmH)**2 + (sA_JmH/A_JmH)**2)**0.5 * np.abs(A_Ks)
    #sA_Ks = (sE_JmH**2 + (sAJ_AK/AJ_AK)**2 + (sAH_AK/AH_AK)**2)**0.5 * A_Ks
    
    # Rieke & Lebofsky part: get A_V from A_K_S
    A_V = A_Ks / A_K
    sA_V = sA_Ks / A_K
    

    # old, Rieke-only method:
    A_V_JmH = E_JmH / (A_J - A_H)
    sA_V_JmH = sE_JmH / (A_J - A_H)
    A_V_HmK = E_HmK / (A_H - A_K)
    sA_V_HmK = sE_HmK / (A_H - A_K)
    
    """
    # combine to mitigate scattering effects
    #A_V = (A_V_JmH + A_V_HmK) / 2
    A_V = A_V_JmH
    #A_V = A_V_HmK
    sA_V = sA_V_JmK#(((J_mag_err**2 + H_mag_err**2)**0.5 / (A_J - A_H))**2) + ((H_mag_err**2 + K_mag_err**2)**0.5 / (A_H - A_K))**2)**0.5 / 2
    #"""
    
    
    # main part done, now experiment to get IR excesses
    
    
    # now also calculate the amount of (N)IR excess the stars have,
    # which essentially is just K band excess, so save K band excesses
    # create a synthetic 'ideal' slope, which is what it should be with zero excess, when A = A
    ideal_E_HmK = (A_V_JmH) * (A_H - A_K)
    ideal_E_JmH = (A_V_HmK) * (A_J - A_H)
    
    # now use this ideal to subtract from the measured excess to get relative excesses
    A_V_K = E_HmK - ideal_E_HmK
    A_V_K_err = (J_mag_err**2 + H_mag_err**2)**0.5 + ((J_mag_err**2 + H_mag_err**2)**0.5 / (A_J - A_H) * (A_H - A_K)) 
    A_V_H = E_JmH - ideal_E_JmH
    A_V_H_err = (H_mag_err**2 + K_mag_err**2)**0.5 + ((H_mag_err**2 + K_mag_err**2)**0.5 / (A_H - A_K) * (A_J - A_H)) 
    
    A_V_tot = A_V_K - A_V_H
    A_V_tot_err = (A_V_K_err**2 + A_V_H_err**2)**0.5
    
    #plt.title(r'2MASS A$_{V}$ depending on single colors\n(dereddened to 0.0)')
    plt.scatter(A_V_K - A_V_H, A_V, s=1, zorder=2)
    plt.errorbar(A_V_K - A_V_H, A_V, yerr=sA_V, xerr=A_V_tot_err, color='grey', fmt='o', markersize=0.25, capsize=0, capthick=0, elinewidth=0.1, zorder=0)
    plt.scatter(A_V_K[gaiaText] - A_V_H[gaiaText], A_V[gaiaText], s=3, zorder=10)
    plt.errorbar(A_V_K[gaiaText] - A_V_H[gaiaText], A_V[gaiaText], yerr=sA_V[gaiaText], xerr=A_V_tot_err[gaiaText], color='k', fmt='o', markersize=0.5, capsize=0, capthick=0, elinewidth=0.25, zorder=4)
    plt.xlim(-2, 2)
    plt.ylim(-2, 15)
    #plt.vlines(0, ymin=-2, ymax=15, linestyle = '--', color='k')
    plt.grid()
    plt.xlabel(r'$\Delta$ A$_{H-K}$ and A$_{J-H}$ [mag]')
    plt.ylabel(r'A$_{V}$ [mag]')
    plt.savefig('Figures/candidateFinder/ALS3_2MASS_A_V_differences.pdf', dpi=200)
    plt.show()

    return A_V, sA_V


def findSpecTypeSpecific2MASSExtinction(J_mag, H_mag, K_mag, J_mag_err, H_mag_err, K_mag_err, SpecType, additionalTyping):
    # the same function as above, but now with the added feature of determining intrinsic color dynamically
    # based on spectral type, O-M, V-I, from Pecaut & Mamajek 2013 tabless
    # carbon star J-H ~ 1 from Ducati et al (2001), for C4-C9 type
    specTypes_PM = np.array(["O9V", "O9.5V", "B0V", "B0.5V", "B1V", "B1.5V", "B2V", "B2.5V", "B3V", "B4V", "B5V", "B6V", "B7V", "B8V", "B9V", "B9.5V", "A0V", "A1V", "A2V", "A3V", "A4V", "A5V", "A6V", "A7V", "A8V", "A9V", "F0V", "F1V", "F2V", "F3V", "F4V", "F5V", "F6V", "F7V", "F8V", "F9V", "G0V", "G1V", "G2V", "G3V", "G4V", "G5V", "G6V", "G7V", "G8V", "G9V", "K0V", "K1V", "K2V", "K3V", "K4V", "K5V", "K6V", "K7V", "K8V", "K9V", "M0V", "M1V", "M2V", "M3V", "M4V", "M5V", "M6V", "M7V", "M8V", "M9V", "C "])
    specTypes_PM = [(s[0:-1]) for s in specTypes_PM]
    #print(specTypes_PM)
    VmJ = np.array([-0.765, -0.747, -0.732, -0.697, -0.667, -0.573, -0.457, -0.413, -0.373, -0.339, -0.315, -0.270, -0.244, -0.190, -0.087, -0.025, 0.045,  0.094,  0.164,  0.196,  0.294,  0.334,  0.354,  0.433, 0.509,  0.517,  0.589,  0.662,  0.735,  0.763,  0.806,  0.852, 0.929,  0.971,  1.004,  1.040,  1.097,  1.123,  1.197,  1.217, 1.239,  1.249,  1.288,  1.303,  1.344,  1.409,  1.475,  1.535, 1.624,  1.810,  2.064,  2.145,  2.434,  2.616,  2.743,  2.907, 2.965,  3.265,  3.406,  3.769,  4.411,  5.051,  6.343,  7.054, 7.593,  7.617, 3.0])
    VmH = np.array([-0.929, -0.908, -0.891, -0.850, -0.815, -0.705, -0.570, -0.518, -0.471, -0.431, -0.404, -0.351, -0.321, -0.257, -0.137, -0.069, 0.013,  0.070,  0.154,  0.194,  0.316,  0.365,  0.390,  0.488, 0.584,  0.595,  0.687,  0.781,  0.875,  0.910,  0.965,  1.025, 1.128,  1.184,  1.229,  1.277,  1.355,  1.390,  1.491,  1.516, 1.546,  1.559,  1.612,  1.632,  1.686,  1.774,  1.862,  1.940, 2.056,  2.300,  2.608,  2.705,  3.039,  3.239,  3.373,  3.531, 3.587,  3.873,  4.006,  4.348,  4.968,  5.631,  6.948,  7.667, 8.268,  8.366, 4.0])
    VmK = np.array([-1.000, -0.977, -0.958, -0.913, -0.874, -0.752, -0.602, -0.544, -0.492, -0.447, -0.417, -0.358, -0.325, -0.254, -0.121, -0.048, 0.041,  0.101,  0.188,  0.228,  0.353,  0.403,  0.428,  0.528, 0.626,  0.638,  0.732,  0.828,  0.925,  0.961,  1.017,  1.079, 1.185,  1.244,  1.290,  1.340,  1.421,  1.458,  1.564,  1.590, 1.621,  1.635,  1.691,  1.712,  1.768,  1.861,  1.953,  2.034, 2.155,  2.410,  2.733,  2.835,  3.190,  3.407,  3.554,  3.728, 3.790,  4.100,  4.240,  4.600,  5.250,  5.942,  7.300,  8.050, 8.700,  8.850, 5.0])

    # and now get the J-H and H-K arrays from this
    JmH = VmH - VmJ
    HmK = VmK - VmH

    # also, make it possible to find the index of the corresponding spectral type in the array
    # for this, make arrays dividing the specType array into the letter and the number, giving them an int value
    # a list for what to make OBAFGKM in integers
    #print(specTypes_PM)

    currentSpec = SpecType
    
    # get the right spectral type part of the string
    currentSpec = currentSpec[0:2].replace(" ", "")
    
    #print(f'..{currentSpec}..')
    
    # if there is no type, just assume J-H = 0
    if len(currentSpec) == 0:
        currentSpec = 'A3'

    
    # check if there is only a letter known, i.e. length is 1, like 'B', or 'F'
    if len(currentSpec) < 2:
        currentSpec = f'{currentSpec[0]}3'
    
    
    
    #print(currentSpec)
    
    # check if the spectral type is in the list
    if currentSpec in specTypes_PM:
        usedType = currentSpec
        
    # if not, its a special type, like OB, WR, C, sd, etc.
    # for each case, manually select the best one
    # OB type, so inbetween O and B
    elif currentSpec not in specTypes_PM:
        if currentSpec[0] == 'O':
            if currentSpec[1] == 'B':
                usedType = 'B3'
            # otherwise, the spectral type is O3 to O8, so just make highest typing possible from table
            else:
                usedType = 'O9'
        # WR,so for now do the same as with OB, but slightly hotter
        # WR/WN from Crowther et al. (2006)
        # seem to lie around an adopted value for WN7-9 of 0.02
        # for WR40, which is a WN8h, like ours, J-H is around 0.09
        elif currentSpec[0] == 'W':
            usedType = 'A1'
        # C, so around M7 are similar stars, use those
        # around J-H = 1
        # from Ducati et al (2001)
        elif currentSpec[0] == 'C':
            usedType = 'C'
        # sd, so look at the letter after and use that, which is like -.2 ish for O type subdwarfs
        # otherwise, J-H is roughly 0.01
        # based on Stark & Wade (2003)
        elif currentSpec[0] == 's':
            useableType = SpecType[2:4]
            print(useableType)
            # set to a color of J-H = 0.2, H-K = 0.01
            # which is around A1 V
            usedType = 'A1'
        # and for h stars, what that may mean
        elif currentSpec[0] == 'h':
            useableType = SpecType[1:3]
            print(useableType)
            if useableType in specTypes_PM:
                usedType = useableType
            # otherwise, assume J-H_0 = 0.0
            else:
                usedType = 'A3'
        # for all other types, like DA, etc. just leave it around J-H = 0
        else:
            usedType = 'A3'

    # for agb stars, J-H seems to lie around 1.15 to 0.87, so around 0.95 would be a good guess ish
    # from VJHK values from Groenewegen (2005), with the higher J-H being C rich agb stars, and 0.87 O rich
    
    # RGB J-H is around 0.5 to 0.87 ish, i think, 0.6 seems a decent average mean color
    # from J-H at different magnitude table from Valenti, Ferraro & Origlia (2004)


    #print(usedType)
    
    specIndex = specTypes_PM.index(usedType)
    # and if its anything later than A, make it so J-H is zero, so A3
    if specIndex > 25:
        specIndex = 19
    
    print(SpecType, currentSpec, specTypes_PM[specIndex])
    
    # now, use all this to find the correct intrinsic colors
    J_min_H_0 = JmH[specIndex]
    H_min_K_0 = HmK[specIndex]
    
    # now, using extra details, it it says its a agb giant or something, use that info to further constrain J-H_0
    print(additionalTyping)
    if "agb" in additionalTyping.lower():
        # based on Groenewegen (2005), with the higher J-H being C rich agb stars, and 0.87 O rich
        print('AGB type')
        J_min_H_0 = 9.16 - 8.25
        H_min_K_0 = 8.25 - 7.91
    elif "horizontal branch" in additionalTyping.lower():
        print('HB type')
    elif "giant" in additionalTyping.lower():
        # based on Valenti, Ferraro & Origlia (2004)
        print('giant type')
        #J_min_H_0 = 0.6
        #H_min_K_0 = 2.8 - 2.6
    
    
    
    #print(actualJmH, actualHmK)
    
    # now get observed magnitudes
    J_min_H_obs = J_mag - H_mag
    H_min_K_obs = H_mag - K_mag
    
    # get excesses, which essentialy are extinctions
    E_JmH = J_min_H_obs - J_min_H_0
    sE_JmH = (J_mag_err**2 + H_mag_err**2)**0.5
    E_HmK = H_min_K_obs - H_min_K_0
    sE_HmK = (H_mag_err**2 + K_mag_err**2)**0.5
    
    # do stuff with excess, if stars are reddened, it gives issues
    
    
    # now get A_V by using the extinction law giving AJ,H,K in table 3 from Rieke & Lebofsky 1985 (ads scanned pdf)
    # this is for an estimated R = 3.09 p/m 0.03, also from Rieke
    A_J = 0.282
    A_H = 0.175
    A_K = 0.112
    
    # determine A_V from both excesses
    # based on Indebetouw et al 2005 in combination with Rieke & Lebofsky 1985
    # Indebetouw part: get A_K_S from 2MASS photometry
    # defione Indebetouw things
    AJ_AK = 2.5
    AH_AK = 1.55
    sAJ_AK = 0.2
    sAH_AK = 0.1
    A_JmH = AJ_AK - AH_AK
    sA_JmH = (sAJ_AK**2 + sAH_AK**2)**0.5
    
    # get A_K_S and correct uncertainty propagation
    A_Ks = E_JmH / A_JmH
    sA_Ks = ((sE_JmH/E_JmH)**2 + (sA_JmH/A_JmH)**2)**0.5 * np.abs(A_Ks)
    #sA_Ks = (sE_JmH**2 + (sAJ_AK/AJ_AK)**2 + (sAH_AK/AH_AK)**2)**0.5 * A_Ks
    
    # Rieke & Lebofsky part: get A_V from A_K_S
    A_V = A_Ks / A_K
    sA_V = sA_Ks / A_K
    

    # old, Rieke-only method:
    A_V_JmH = E_JmH / (A_J - A_H)
    sA_V_JmH = sE_JmH / (A_J - A_H)
    A_V_HmK = E_HmK / (A_H - A_K)
    sA_V_HmK = sE_HmK / (A_H - A_K)
    
    """
    # combine to mitigate scattering effects
    #A_V = (A_V_JmH + A_V_HmK) / 2
    A_V = A_V_JmH
    #A_V = A_V_HmK
    sA_V = sA_V_JmK#(((J_mag_err**2 + H_mag_err**2)**0.5 / (A_J - A_H))**2) + ((H_mag_err**2 + K_mag_err**2)**0.5 / (A_H - A_K))**2)**0.5 / 2
    #"""
    
    return A_V, sA_V


def get2MASSvectors(initialValue_HmK, initialValue_JmH, AV_amount):
    A_J = 0.282
    A_H = 0.175
    A_K = 0.112
    
    AJ_AK = 2.5
    AH_AK = 1.55
    AK_AK = 1
    A_JmH = AJ_AK - AH_AK
    A_HmK = AH_AK - AK_AK
    
    # use A_V = (JmH_obs - JmH_intr) / (A_J - A_H) as a starting point
    # which is based off of Rieke & Lebofsky 1985 only
    #eventualValue_JmH = (AV_amount * (A_J - A_H)) + initialValue_JmH
    #eventualValue_HmK = (AV_amount * (A_H - A_K)) + initialValue_HmK
    
    # or rather, A_V = A_K_S / A_K = ((JmH_obs - JmH_intr) / A_JmH) / A_K
    # which is combining Rieke with Indebetouw et al. 2005
    eventualValue_JmH = (AV_amount * A_K * A_JmH) + initialValue_JmH
    eventualValue_HmK = (AV_amount * A_K * A_HmK) + initialValue_HmK
    
    
    
    # return in (x,y) axis formet
    return eventualValue_HmK, eventualValue_JmH

AVs, sAVs = find2MASSExtinction(updatedJmag, updatedHmag, updatedKmag, updatedJmag_err, updatedHmag_err, updatedKmag_err)
# eventualValue_HmK, eventualValue_JmH = get2MASSvectors(initialValue_HmK, initialValue_JmH, AV_amount)


# and test the newer one, specific for known spectral types, i.e. XGLOs
spec_AVs = []
spec_sAVs = []
for i in range(len(gaiaText)):
    spec_AV, spec_sAV = findSpecTypeSpecific2MASSExtinction(updatedJmag[gaiaText][i], updatedHmag[gaiaText][i], updatedKmag[gaiaText][i], updatedJmag_err[gaiaText][i], updatedHmag_err[gaiaText][i], updatedKmag_err[gaiaText][i], specTypeManual[i], simbad_peculs[i])
    print(spec_AV, spec_sAV, '|', AVs[gaiaText][i], sAVs[gaiaText][i], '|| Difference:', spec_AV - AVs[gaiaText][i])
    print('----')
    spec_AVs.append(spec_AV)
    spec_sAVs.append(spec_sAV)

# make numpy arrays for ease of use
spec_AVs = np.array(spec_AVs)
spec_sAVs = np.array(spec_sAVs)

plt.scatter(AVs[gaiaText], spec_AVs)
plt.plot([-5,20],[-5,20], linewidth=1, color='k', linestyle='dashed')
plt.xlim(-2,13)
plt.ylim(-3,7)
plt.xlabel(r'AV$_{NIR}$, (J-H)$_{0}$ = -0.089 [mag]')
plt.ylabel(r'AV$_{NIR}$, (J-H)$_{0}$ = SpT [mag]')
plt.show()


plt.hist(spec_AVs, bins=42)
plt.xlabel(r'AV$_{NIR}$, (J-H)$_{0}$ = SpT [mag]')
plt.show()

plt.hist(AVs[gaiaText], bins=42)
plt.xlabel(r'AV$_{NIR}$, (J-H)$_{0}$ = -0.089 [mag]')
plt.show()

plt.hist(spec_AV - AVs[gaiaText], bins=42)
plt.xlabel(r'$\Delta$ AV [mag]')
plt.show()


#%%

# first, get all new AVs to not have negative values
spec_AVs[np.where(spec_AVs <= 0.0)[0]] = 10**(-10)

# make a copy of the original AV array for plotting later
AVs_original = AVs.copy()

# now, replace all XGLO AVs with the new method
#for i in range(len(gaiaText)):
#print(AVs[gaiaText], spec_AVs)
AVs[gaiaText] = spec_AVs
sAVs[gaiaText] = spec_sAVs
#print(AVs[gaiaText])


plt.scatter(AVs_original[gaiaText], spec_AVs)
plt.plot([-5,20],[-5,20], linewidth=1, color='k', linestyle='dashed')
plt.xlim(-2,13)
plt.ylim(-3,7)
plt.xlabel(r'AV$_{NIR}$, (J-H)$_{0}$ = -0.089 [mag]')
plt.ylabel(r'AV$_{NIR}$, (J-H)$_{0}$ = SpT [mag]')
plt.show()

#%%

plt.hist(AVs[gaiaText], bins=42)
plt.xlabel(r'AV$_{NIR}$, (J-H)$_{0}$ = -0.089 [mag]')
plt.show()

#%%

plt.scatter(updatedJmag, updatedJmag_err, s=1, label='J')
plt.scatter(updatedHmag, updatedHmag_err, s=1, label='H')
plt.scatter(updatedKmag, updatedKmag_err, s=1, label='K')
plt.legend()
plt.show()

plt.scatter(AVs, sAVs, s=1)
plt.scatter(AVs[gaiaText], sAVs[gaiaText], s=1)
plt.xscale('log')
plt.yscale('log')
plt.xlim(0.1,100)
plt.show()

#%%

# same plot as beore, but color coded extinction
#plt.title('2MASS color-color graph, extinction included')
plt.scatter(-5, -5, c='crimson', edgecolor='slateblue', linewidth=1, label='ALS III')
plt.scatter(-5, -5, c='k', label='XGLOs')
#plt.plot(slope_extreme_giant_loci[:,0], slope_extreme_giant_loci[:,1], label = 'giant loci')
#plt.plot(slope_extreme_dwarf_loci[:,0], slope_extreme_dwarf_loci[:,1], label = 'dwarf loci')
#plt.plot(slope_t_tauri_locus[:,0], slope_t_tauri_locus[:,1], label = 'T Tauri locus')

# add MS intrinsic color track
plt.plot(HmK_0, JmH_0, color='b', linewidth=2, label='MS intrinsic magnitudes, O6V-M6V', zorder=20)

# plot intrinsic color line and < O9 V and M0 V extinction track
AV_dx, AV_dy = get2MASSvectors(0,0,15)
#print(AV_dx, AV_dy)
# < O9 V track
plt.plot([-0.07,-0.07+AV_dx],[-0.16,-0.16+AV_dy], color='k', linestyle='dashed', linewidth=1, zorder=10)
plt.text(0.5,0.72, 'O9 V reddening line', fontsize = 8, rotation=40, zorder=10)
# M0 V track
plt.plot([0.17,0.17+AV_dx],[0.67,0.67+AV_dy], color='k', linestyle='dashed', linewidth=1, zorder=10)
plt.text(0.74,1.54, 'M0 V reddening line', fontsize = 8, rotation=40, zorder=10)

# also add interpretations of types of (non-)reddening
#ArrowAV_dx, ArrowAV_dy = get2MASSvectors(0,0,20)
#plt.arrow(-0.07,-0.16,ArrowAV_dx,ArrowAV_dy, color='k', width=0.01, head_width=0.1, zorder=20)
#plt.text(1.05,2.25, 'Extinction vectors\n'+r'R$_{V}$ = 3.09 $\pm$ 0.03')
#plt.text(1.5,0.2, 'IR (K-band) excess\nGiants or Post-AGB')
#plt.text(-0.9,1.45, 'J-band absorption\nCool giants\nPeculiar objects')

# and add an arrow signifying a change of 1 A_V magnitude (extinction decreases intensity by 1)
# A_V = 2 = (A_J - A_H) / 0.107 -> (A_J - A_H) = 0.214
# A_V = 2 = (A_H - A_K) / 0.063 -> (A_H - A_K) = 0.126
# with R = 3.09 for Milky way dust, find paper that gives all these data
arrowAV_dx, arrowAV_dy = get2MASSvectors(0,0,2)
plt.arrow(1.15,-0.1,arrowAV_dx,arrowAV_dy, color='k', width=0.005, head_width=0.05, zorder=20)
plt.text(1.2,-0.2, r'$A_{V} = 2$', fontsize = 8)

# all error data
plt.errorbar(updatedHmag-updatedKmag, updatedJmag-updatedHmag, yerr=(updatedJmag_err**2 + updatedHmag_err**2)**0.5, xerr=(updatedHmag_err**2 + updatedKmag_err**2)**0.5, color='grey', fmt='o', markersize=0.25, capsize=0, capthick=0, elinewidth=0.05, zorder=0)
# add colored data
plt.scatter(updatedHmag-updatedKmag, updatedJmag-updatedHmag, s=1, c=AVs, cmap='Spectral', vmin=0, vmax=20, zorder=5)

plt.colorbar(label=r'Extinction $A_{V}$ [mag]', pad=0)
# candidates
plt.errorbar(updatedHmag[gaiaText]-updatedKmag[gaiaText], updatedJmag[gaiaText]-updatedHmag[gaiaText], yerr=(updatedJmag_err[gaiaText]**2 + updatedHmag_err[gaiaText]**2)**0.5, xerr=(updatedHmag_err[gaiaText]**2 + updatedKmag_err[gaiaText]**2)**0.5, color='k', fmt='o', markersize=0.4, capsize=0.2, capthick=0.2, elinewidth=0.2, zorder=6)
plt.scatter(updatedHmag[gaiaText]-updatedKmag[gaiaText], updatedJmag[gaiaText]-updatedHmag[gaiaText], s=3, c='k', zorder=5)
plt.xlabel(r'$\left( \; H-K_{S} \; \right)$ [mag]')
plt.ylabel(r'$\left( \; J-H \; \right)$ [mag]')
#plt.legend(fontsize=8)
plt.grid()
plt.xlim(-0.2, 1.5)
#plt.xticks([0,1,2], [0,1,2])
plt.ylim(-0.4, 2.5)

plt.savefig('Figures/candidateFinder/ALS3_2MASS_extinction.pdf', dpi=200)
plt.show()



plt.errorbar(updatedKmag, updatedJmag-updatedHmag, yerr=(updatedJmag_err**2 + updatedHmag_err**2)**0.5, xerr=(updatedKmag_err**2)**0.5, color='grey', fmt='o', markersize=0.25, capsize=0, capthick=0, elinewidth=0.05, zorder=0)
# add colored data
plt.scatter(updatedKmag, updatedJmag-updatedHmag, s=1, c=AVs, cmap='Spectral', vmin=0, vmax=20, zorder=5)
plt.colorbar(label=r'Extinction $A_{V}$ [mag]')

plt.errorbar(updatedKmag[gaiaText], updatedJmag[gaiaText]-updatedHmag[gaiaText], yerr=(updatedJmag_err[gaiaText]**2 + updatedHmag_err[gaiaText]**2)**0.5, xerr=(updatedKmag_err[gaiaText]**2)**0.5, color='k', fmt='o', markersize=0.4, capsize=0.2, capthick=0.2, elinewidth=0.2, zorder=6)
plt.scatter(updatedKmag[gaiaText], updatedJmag[gaiaText]-updatedHmag[gaiaText], s=3, c='k', zorder=5)
plt.xlabel(r'K$_{S}$ [mag]')
plt.ylabel(r'$\left( \; J-H \; \right)$ [mag]')
plt.hlines(-0.16, xmin=0,xmax=15, color='k', linewidth=0.5, linestyle='dashed')
#plt.legend(fontsize=8)
plt.grid()
# reverse limits, as lower mag is brighter
plt.xlim(15,0)
plt.ylim(-0.4, 2.5)

plt.savefig('Figures/candidateFinder/ALS3_2MASS_JmH_Ks.pdf', dpi=200)
plt.show()



# also a histogram of the distribution of Av
plt.hist(AVs, bins=range(-27,46,1), label='ALS III')
plt.hist(AVs[gaiaText], bins=range(-27,46,1), histtype='step', color='k', label='XGLOs')
plt.yscale('log')
plt.grid()
plt.legend()
plt.savefig('Figures/candidateFinder/AV_distribution.pdf', dpi=200)
plt.show()



#%%

# set out extinction against altitude
# sort
AV_idx = AVs.argsort()
AV_PlaneElevation_nonABS = np.array(PlaneElevation_nonABS)[AV_idx]
AV_updatedLONGs = np.array(updatedLONGs)[AV_idx]
AV_AVs = AVs[AV_idx]

# plot
#plt.title(r'$A_{V}$ extinction over longitude')
plt.scatter(AV_updatedLONGs, AV_PlaneElevation_nonABS, c=AV_AVs, cmap='plasma', vmin=0, vmax=6, s=1, edgecolor='none', zorder=3)
plt.xlabel(r'l [$\degree$]')
#plt.ylabel(r'$A_{V}$ extinction [mag]')
plt.ylabel(r'$Z_{GP}$ [pc]')
plt.colorbar(label=r'Extinction $A_{V}$ [mag]')
plt.ylim(-2000,2000)
plt.grid()
plt.savefig('Figures/candidateFinder/ALS3_2MASS_extinction_over_long_and_alt.pdf', dpi=200)
plt.show()

# and with vlines to split up the regions to show in histograms
#plt.title(r'$A_{V}$ extinction over longitude')
plt.vlines([45,135,225,315], ymin=-2000,ymax=2000, color='k', linestyle='--', linewidth=1)
plt.hlines([-outsideScaleHeight * scaleHeight_ALS3s, -3 * scaleHeight_ALS3s, 3 * scaleHeight_ALS3s, outsideScaleHeight * scaleHeight_ALS3s], xmin=0, xmax=360, color='k', linestyle='--', linewidth=1)
plt.scatter(AV_updatedLONGs, AV_PlaneElevation_nonABS, c=AV_AVs, cmap='plasma', vmin=0, vmax=6, s=1, edgecolor='none', zorder=3)
plt.xlabel(r'l [$\degree$]')
#plt.ylabel(r'$A_{V}$ extinction [mag]')
plt.ylabel(r'$Z_{GP}$ [pc]')
plt.colorbar(label=r'Extinction $A_{V}$ [mag]')
plt.ylim(-2000,2000)
plt.grid()
plt.savefig('Figures/candidateFinder/ALS3_2MASS_extinction_over_long_and_alt_withLines.pdf', dpi=200)
plt.show()


# and also a spatial top down map
fig, ax = plt.subplots(figsize=(10,10))
#plt.title(r'ALS III spatial distribution, color range 0 < $A_{V}$ < 6')

spirals = sp.main_(Rsun=8.34,print_=False)
#use_model = 'GaiaPVP_cont_2022' # denisty plot, use on top of star distribution, not spiral arms
use_model = 'Reid_2019'
use_arm = 'all'
plotattrs = {'plot':True,'coordsys':'HC','markersize':1,'markSunGC':True,'polarproj':False,'linewidth':5}
spirals.readout(plotattrs,model=use_model,arm=use_arm)

# set max extinction color to 6, as this is a relative cutoff point for all stars,
# if its that high at all
ax.scatter(np.array(x_map)[AV_idx]/1000, np.array(y_map)[AV_idx]/1000, c=AV_AVs, cmap='plasma', vmin=0.0, vmax=6, s=4, edgecolor='none', zorder=2)
ax.scatter(x_map[gaiaText]/1000, y_map[gaiaText]/1000, c=AVs[gaiaText], cmap='plasma', vmin=0.0, vmax=6, s=20, edgecolor='k', linewidth=1, zorder=5)
# errors
x_XGLO = x_map[gaiaText]
y_XGLO = y_map[gaiaText]
x_XGLO_e = [x_map_e[0][gaiaText],x_map_e[1][gaiaText]]
y_XGLO_e = [y_map_e[0][gaiaText],y_map_e[1][gaiaText]]
for i in range(len(x_map[gaiaText])):
    line_x = np.array([x_XGLO[i] - x_XGLO_e[0][i], x_XGLO[i] + x_XGLO_e[1][i]])
    line_y = np.array([y_XGLO[i] - y_XGLO_e[0][i], y_XGLO[i] + y_XGLO_e[1][i]])
    ax.plot(line_x/1000, line_y/1000, color='k', linewidth=1, zorder=4)
#plt.scatter(x_sample, y_sample, s=0.5)
#plt.gca().set_aspect('equal')
ax.set_xlim(-10,10)
ax.set_ylim(-10,10)
ax.set_ylabel(r'Y$_{GP}$ [kpc]')
ax.set_xlabel(r'X$_{GP}$ [kpc]')

# draw a longitudinal direction grid on top, so visualise what l is where
# dot indicating the Sun
ax.scatter([0],[0], c='k', s=2, edgecolor='none', zorder=12)
# draw lines (full inside the circle, dashed outside)
ax.plot([0,0],[-4,4], color='k', linewidth=1, zorder=7)
ax.plot([-4,4],[0,0], color='k', linewidth=1, zorder=7)
ax.plot([-4*(2)**0.5/2,4*(2)**0.5/2],[-4*(2)**0.5/2,4*(2)**0.5/2], color='k', linewidth=1, zorder=7)
ax.plot([4*(2)**0.5/2,-4*(2)**0.5/2],[-4*(2)**0.5/2,4*(2)**0.5/2], color='k', linewidth=1, zorder=7)
ax.plot([0,0],[-10,10], color='k', linewidth=1, linestyle='--', zorder=7)
ax.plot([-10,10],[0,0], color='k', linewidth=1, linestyle='--', zorder=7)
ax.plot([-10,10],[-10,10], color='k', linewidth=1, linestyle='--', zorder=7)
ax.plot([10,-10],[-10,10], color='k', linewidth=1, linestyle='--', zorder=7)
# draw circle where lines end
ax.plot(4*np.cos(np.linspace(0,2*np.pi,100)),4*np.sin(np.linspace(0,2*np.pi,100)), color='k', linewidth=1, zorder=20)

# draw text displaying l
ls = [0,45,90,135,180,225,270,315]
xs = 4*np.cos(np.linspace(0,2*np.pi,9))[:-1] * 1.25
ys = 4*np.sin(np.linspace(0,2*np.pi,9))[:-1] * 1.25
degSymbol = r'$\degree$'
for i in range(len(ls)):
    ax.text(xs[i],ys[i],f'{ls[i]}{degSymbol}', rotation=0,horizontalalignment='center',verticalalignment='center', fontsize=10, zorder=20)

# plot Sgr A*
ax.scatter([8.34],[0.0], s=20, c='k', edgecolor='none')
ax.text(8.34,0, ' Sgr A*', fontsize=10)


plt.savefig('Figures/candidateFinder/SpatialDistr_MAP_extinction.pdf', dpi=500)
plt.show()

#%%

# sort based on sfdmap2 extinction values
# and also a spatial top down map
sfd_AV_idx = sfd_AV.argsort()
sfd_LONGs = aitoff_LONGs[sfd_AV_idx]
sfd_LATs = updatedLATs[sfd_AV_idx]
sfd_AV_AVs = sfd_AV[sfd_AV_idx]


# and plot in 2MASS color-color diagram
# same plot as beore, but color coded extinction
#plt.title('2MASS color-color graph, extinction included')
plt.scatter(-5, -5, c='crimson', edgecolor='slateblue', linewidth=1, label='ALS III')
plt.scatter(-5, -5, c='k', label='XGLOs')
#plt.plot(slope_extreme_giant_loci[:,0], slope_extreme_giant_loci[:,1], label = 'giant loci')
#plt.plot(slope_extreme_dwarf_loci[:,0], slope_extreme_dwarf_loci[:,1], label = 'dwarf loci')
#plt.plot(slope_t_tauri_locus[:,0], slope_t_tauri_locus[:,1], label = 'T Tauri locus')

# add MS intrinsic color track
plt.plot(HmK_0, JmH_0, color='b', linewidth=2, label='MS intrinsic magnitudes, O6V-M6V', zorder=20)

# plot intrinsic color line and < O9 V and M0 V extinction track
AV_dx, AV_dy = get2MASSvectors(0,0,15)
#print(AV_dx, AV_dy)
# < O9 V track
plt.plot([-0.07,-0.07+AV_dx],[-0.16,-0.16+AV_dy], color='k', linestyle='dashed', linewidth=1, zorder=10)
plt.text(0.5,0.72, 'O9 V reddening line', fontsize = 8, rotation=40, zorder=10)
# M0 V track
plt.plot([0.17,0.17+AV_dx],[0.67,0.67+AV_dy], color='k', linestyle='dashed', linewidth=1, zorder=10)
plt.text(0.74,1.54, 'M0 V reddening line', fontsize = 8, rotation=40, zorder=10)

# also add interpretations of types of (non-)reddening
#ArrowAV_dx, ArrowAV_dy = get2MASSvectors(0,0,20)
#plt.arrow(-0.07,-0.16,ArrowAV_dx,ArrowAV_dy, color='k', width=0.01, head_width=0.1, zorder=20)
#plt.text(1.05,2.25, 'Extinction vectors\n'+r'R$_{V}$ = 3.09 $\pm$ 0.03')
#plt.text(1.5,0.2, 'IR (K-band) excess\nGiants or Post-AGB')
#plt.text(-0.9,1.45, 'J-band absorption\nCool giants\nPeculiar objects')

# and add an arrow signifying a change of 1 A_V magnitude (extinction decreases intensity by 1)
# A_V = 2 = (A_J - A_H) / 0.107 -> (A_J - A_H) = 0.214
# A_V = 2 = (A_H - A_K) / 0.063 -> (A_H - A_K) = 0.126
# with R = 3.09 for Milky way dust, find paper that gives all these data
arrowAV_dx, arrowAV_dy = get2MASSvectors(0,0,2)
plt.arrow(1.15,-0.1,arrowAV_dx,arrowAV_dy, color='k', width=0.005, head_width=0.05, zorder=20)
plt.text(1.2,-0.2, r'$A_{V} = 2$', fontsize = 8)

# all error data
plt.errorbar(updatedHmag-updatedKmag, updatedJmag-updatedHmag, yerr=(updatedJmag_err**2 + updatedHmag_err**2)**0.5, xerr=(updatedHmag_err**2 + updatedKmag_err**2)**0.5, color='grey', fmt='o', markersize=0.25, capsize=0, capthick=0, elinewidth=0.05, zorder=0)
# add colored data
plt.scatter(updatedHmag-updatedKmag, updatedJmag-updatedHmag, s=1, c=sfd_AV, cmap='Spectral', vmin=0, vmax=20, zorder=5)

plt.colorbar(label=r'Extinction $A_{V}$ [mag]')
# candidates
plt.errorbar(updatedHmag[gaiaText]-updatedKmag[gaiaText], updatedJmag[gaiaText]-updatedHmag[gaiaText], yerr=(updatedJmag_err[gaiaText]**2 + updatedHmag_err[gaiaText]**2)**0.5, xerr=(updatedHmag_err[gaiaText]**2 + updatedKmag_err[gaiaText]**2)**0.5, color='k', fmt='o', markersize=0.4, capsize=0.2, capthick=0.2, elinewidth=0.2, zorder=6)
plt.scatter(updatedHmag[gaiaText]-updatedKmag[gaiaText], updatedJmag[gaiaText]-updatedHmag[gaiaText], s=3, c='k', zorder=5)
plt.xlabel(r'$\left( \; H-K_{S} \; \right)$ [mag]')
plt.ylabel(r'$\left( \; J-H \; \right)$ [mag]')
#plt.legend(fontsize=8)
plt.grid()
plt.xlim(-0.2, 1.5)
#plt.xticks([0,1,2], [0,1,2])
plt.ylim(-0.4, 2.5)

plt.savefig('Figures/candidateFinder/ALS3_2MASS_sfdmap2_extinction.pdf', dpi=200)
plt.show()

# with backround color/map
sfdLONG = np.linspace(0,360,91)
sfdLAT = np.linspace(-90,90,56)
sfdGridLong = []
sfdGridLat = []
sfdGridColor = []

for i in tqdm(range(len(sfdLONG))):
    for j in range(len(sfdLAT)):
        currentExt = m.ebv(sfdLONG[i], sfdLAT[j], frame='galactic', unit='degree')
        sfdGridLong.append(sfdLONG[i])
        sfdGridLat.append(sfdLAT[j])
        sfdGridColor.append(extinction.fitzpatrick99(AV_filter, 3.1 * currentExt)[0])

# now to get the core in the center, do the thing with longitudes
centerSfdLong = np.array(sfdGridLong) * -1
centerSfdLong[centerSfdLong < -180] += 360


plt.scatter(0,0,zorder=-10, c='k', s=1000000)
plt.tricontourf(centerSfdLong, sfdGridLat, sfdGridColor, levels=1000, vmin=0.025, vmax=420, norm='log', cmap='hot', alpha=0.5, antialiased=True)
plt.scatter(sfd_LONGs, sfd_LATs, c=sfd_AV_AVs, cmap='hot', vmin=0.025, vmax=420, norm='log', s=1, edgecolors='k', linewidth=0.05)
plt.colorbar(label='A$_{V}$ [mag]')
plt.scatter(aitoff_LONGs[gaiaText], updatedLATs[gaiaText], c=sfd_AV[gaiaText], cmap='hot', vmin=0.025, vmax=420, norm='log', s=10, edgecolors='white', linewidth=0.2)
plt.xlabel('l [degrees]')
plt.ylabel('b [degrees]')
plt.xlim(-180,180)
plt.ylim(-90,90)
plt.savefig('Figures/candidateFinder/ALS3_sfdmap2_extinction_over_long_and_lat.pdf', dpi=200)
plt.show()

plt.scatter(0,0,zorder=-10, c='k', s=1000000)
plt.tricontourf(centerSfdLong, sfdGridLat, sfdGridColor, levels=1000, vmin=0.025, vmax=420, norm='log', cmap='hot', alpha=0.5, antialiased=True)
plt.scatter(sfd_LONGs, sfd_LATs, c=AVs[sfd_AV_idx], cmap='hot', vmin=0.025, vmax=420, norm='log', s=1, edgecolors='k', linewidth=0.05)
plt.colorbar(label='A$_{V}$ [mag]')
plt.scatter(aitoff_LONGs[gaiaText], updatedLATs[gaiaText], c=AVs[gaiaText], cmap='hot', vmin=0.025, vmax=420, norm='log', s=10, edgecolors='white', linewidth=0.2)
plt.xlabel('l [degrees]')
plt.ylabel('b [degrees]')
plt.xlim(-180,180)
plt.ylim(-90,90)
plt.savefig('Figures/candidateFinder/ALS3_2MASS_extinction_over_long_and_lat.pdf', dpi=200)
plt.show()

# and make a map
fig, ax = plt.subplots(figsize=(10,10))
#plt.title(r'ALS III spatial distribution, color range 0 < $A_{V}$ < 6')

spirals = sp.main_(Rsun=8.34,print_=False)
#use_model = 'GaiaPVP_cont_2022' # denisty plot, use on top of star distribution, not spiral arms
use_model = 'Reid_2019'
use_arm = 'all'
plotattrs = {'plot':True,'coordsys':'HC','markersize':1,'markSunGC':True,'polarproj':False,'linewidth':5}
spirals.readout(plotattrs,model=use_model,arm=use_arm)

# set max extinction color to 6, as this is a relative cutoff point for all stars,
# if its that high at all
ax.scatter(np.array(x_map)[sfd_AV_idx]/1000, np.array(y_map)[sfd_AV_idx]/1000, c=sfd_AV_AVs, cmap='plasma', vmin=0.0, vmax=6, s=4, edgecolor='none', zorder=2)
ax.scatter(x_map[gaiaText]/1000, y_map[gaiaText]/1000, c=sfd_AV[gaiaText], cmap='plasma', vmin=0.0, vmax=6, s=20, edgecolor='k', linewidth=1, zorder=5)
# errors
x_XGLO = x_map[gaiaText]
y_XGLO = y_map[gaiaText]
x_XGLO_e = [x_map_e[0][gaiaText],x_map_e[1][gaiaText]]
y_XGLO_e = [y_map_e[0][gaiaText],y_map_e[1][gaiaText]]
for i in range(len(x_map[gaiaText])):
    line_x = np.array([x_XGLO[i] - x_XGLO_e[0][i], x_XGLO[i] + x_XGLO_e[1][i]])
    line_y = np.array([y_XGLO[i] - y_XGLO_e[0][i], y_XGLO[i] + y_XGLO_e[1][i]])
    ax.plot(line_x/1000, line_y/1000, color='k', linewidth=1, zorder=4)
#plt.scatter(x_sample, y_sample, s=0.5)
#plt.gca().set_aspect('equal')
ax.set_xlim(-10,10)
ax.set_ylim(-10,10)
ax.set_ylabel(r'Y$_{GP}$ [kpc]')
ax.set_xlabel(r'X$_{GP}$ [kpc]')

# draw a longitudinal direction grid on top, so visualise what l is where
# dot indicating the Sun
ax.scatter([0],[0], c='k', s=2, edgecolor='none', zorder=12)
# draw lines (full inside the circle, dashed outside)
ax.plot([0,0],[-4,4], color='k', linewidth=1, zorder=7)
ax.plot([-4,4],[0,0], color='k', linewidth=1, zorder=7)
ax.plot([-4*(2)**0.5/2,4*(2)**0.5/2],[-4*(2)**0.5/2,4*(2)**0.5/2], color='k', linewidth=1, zorder=7)
ax.plot([4*(2)**0.5/2,-4*(2)**0.5/2],[-4*(2)**0.5/2,4*(2)**0.5/2], color='k', linewidth=1, zorder=7)
ax.plot([0,0],[-10,10], color='k', linewidth=1, linestyle='--', zorder=7)
ax.plot([-10,10],[0,0], color='k', linewidth=1, linestyle='--', zorder=7)
ax.plot([-10,10],[-10,10], color='k', linewidth=1, linestyle='--', zorder=7)
ax.plot([10,-10],[-10,10], color='k', linewidth=1, linestyle='--', zorder=7)
# draw circle where lines end
ax.plot(4*np.cos(np.linspace(0,2*np.pi,100)),4*np.sin(np.linspace(0,2*np.pi,100)), color='k', linewidth=1, zorder=20)

# draw text displaying l
ls = [0,45,90,135,180,225,270,315]
xs = 4*np.cos(np.linspace(0,2*np.pi,9))[:-1] * 1.25
ys = 4*np.sin(np.linspace(0,2*np.pi,9))[:-1] * 1.25
degSymbol = r'$\degree$'
for i in range(len(ls)):
    ax.text(xs[i],ys[i],f'{ls[i]}{degSymbol}', rotation=0,horizontalalignment='center',verticalalignment='center', fontsize=10, zorder=20)

# plot Sgr A*
ax.scatter([8.34],[0.0], s=20, c='k', edgecolor='none')
ax.text(8.34,0, ' Sgr A*', fontsize=10)


plt.savefig('Figures/candidateFinder/SpatialDistr_MAP_extinction_sfdmap2.pdf', dpi=500)
plt.show()


# and also make a plot setting out the two different extinction measurements
plt.scatter(AVs, sfd_AV, s=1, edgecolor='none', c='k')
plt.scatter(AVs[gaiaText], sfd_AV[gaiaText], s=10, edgecolor='none', c='b', zorder=10)
plt.plot(np.linspace(-1000,10000,1000), np.linspace(-1000,10000,1000), linestyle='dashed', color='k')
plt.xlabel('2MASS A$_{V}$ [mag]')
plt.ylabel('sfdmap2 A$_{V}$ [mag]')
plt.xlim(-10,50)
plt.ylim(-10,100)
plt.savefig('Figures/candidateFinder/ALS3_2MASS_different_AVs.pdf', dpi=200)
plt.show()

# and with fixed axes
plt.scatter(AVs, sfd_AV, s=1, edgecolor='none', c='k')
plt.scatter(AVs[gaiaText], sfd_AV[gaiaText], s=10, edgecolor='none', c='b', zorder=10)
plt.plot(np.linspace(0,10000,1000), np.linspace(0,10000,1000), linestyle='dashed', color='k')
plt.xlabel('2MASS A$_{V}$ [mag]')
plt.ylabel('sfdmap2 A$_{V}$ [mag]')
plt.xscale('log')
plt.yscale('log')
plt.xlim(0.01,100)
plt.ylim(0.01,100)
plt.savefig('Figures/candidateFinder/ALS3_2MASS_different_AVs_fixedAxes.pdf', dpi=200)
plt.show()


#%%

print('XGLO simbad ID | spec type | 2MASS Av | sfdmap2 Av')
for i in range(len(gaiaText)):
    if AVs[gaiaText][i] <= 0:
        print(f'{SIMBAD_IDs[i]} | {updatedSpecTypes[gaiaText][i]} | {float(int(1000*np.round(AVs[gaiaText][i],3)))/1000} | {np.round(sfd_AV[gaiaText][i],3)}')
        print(f'2MASS photometry: (J H K) = ({updatedJmag[gaiaText][i]} {updatedHmag[gaiaText][i]} {updatedKmag[gaiaText][i]})')


#%%

###
# -----------------------------------------------------
###

# store the NIR method as a backup
NIR_AV = AVs.copy()
# also, for stars with negative extinction, set this to zero
print(f'Amount of stars with Av < 0: {len(np.where(NIR_AV < 0)[0])} || Amount of XGLOs: {len(np.where(NIR_AV[gaiaText] < 0)[0])}')
NIR_AV[np.where(NIR_AV < 0)[0]] = 10**(-10)
NIR_AV_err = sAVs.copy()

# save the NIR method and dustmap extinction as seperate arrays for writing later
# NIR method, save only XGLO values, with gaiaText, omit all others
AV_NIR = NIR_AV[gaiaText]
sAV_NIR = NIR_AV_err[gaiaText]
# dustmap method, save all calulated extinctions and errors, done only for XGLOs, no errors for all others
AV_dustmap = XGLO_AVs
sAV_dustmap = XGLO_AVs_err

#%%

 # here, decide which AV is best (probably sfdmap2) and apply transformations
# so that any further code knows what to use

chosenExtinctionMethod = '2MASS' #  '2MASS' / 'sfdmap2' / 'other'

def changeExtinctionType(methodString):
    # if I choose the 2MASS method:
    if methodString == '2MASS':
        AVs = NIR_AV
        sAVs = NIR_AV_err
    
    # if I choose the dustmap extinction method:
    else:
        AVs = sfd_AV
        sAVs = np.zeros(len(sfd_AV))
        # and update this list with values from the XGLO MC sampling
        for i in range(len(gaiaText)):
            sAVs[gaiaText][i] = XGLO_AVs_err[i]
    return AVs, sAVs

AVs, sAVs = changeExtinctionType(chosenExtinctionMethod)


#%%

# sort data on distance from us, makes color coded plots look better
DISTs_idx = updatedDISTs.argsort()
DISTs_DISTs = np.array(updatedDISTs)[DISTs_idx]
DISTs_PlaneElevation = np.array(PlaneElevation)[DISTs_idx]
DISTs_PlaneElevatione_min = np.array(PlaneElevatione_min)[DISTs_idx]
DISTs_PlaneElevatione_plus = np.array(PlaneElevatione_plus)[DISTs_idx]
DISTs_updatedLONGs = np.array(updatedLONGs)[DISTs_idx]
DISTs_AVs = AVs[DISTs_idx]
DISTs_sAVs = sAVs[DISTs_idx]


# also plot extinction as a function of elevation
# one for all stars, all l
#plt.title(r'Extinction $A_{V}$ over plane elevation')
#plt.errorbar(AVs, PlaneElevation, yerr=(PlaneElevatione_min, PlaneElevatione_plus), xerr=sAVs, color='grey', fmt='o', markersize=0.25, capsize=0, capthick=0, elinewidth=0.05, zorder=0)
#plt.scatter(AVs, PlaneElevation, s=1, c='k', label='All ALS3 objects', zorder=5)
#plt.errorbar(AVs[gaiaText], PlaneElevation[gaiaText], yerr=(PlaneElevatione_min[gaiaText], PlaneElevatione_plus[gaiaText]), xerr=sAVs[gaiaText], color='r', fmt='o', markersize=0.2, capsize=0.2, capthick=0.2, elinewidth=0.2, zorder=10)
#plt.scatter(AVs[gaiaText], PlaneElevation[gaiaText], s=3, c='r', label='ALS3 candidates', zorder=15)

plt.errorbar(DISTs_AVs, DISTs_PlaneElevation, yerr=(DISTs_PlaneElevatione_min, DISTs_PlaneElevatione_plus), xerr=DISTs_sAVs, color='grey', fmt='o', markersize=0.25, capsize=0, capthick=0, elinewidth=0.05, zorder=0)
plt.scatter(DISTs_AVs, DISTs_PlaneElevation, s=5-2*(np.divide(DISTs_DISTs, max(DISTs_DISTs))), c=DISTs_DISTs/1000, cmap='hot', vmin=0, vmax=12, label='ALS III objects', edgecolor='none', zorder=5)
plt.hlines(topXelevation, xmin=-20, xmax=65, color='k', linestyle='--', linewidth=1, label=f'{round(outsideScaleHeight,1)} scale height cutoff')

#plt.xscale('log')
plt.ylabel(r'$Z_{GP}$ [pc]')
plt.xlabel(r'$A_{V}$ [mag]')
plt.colorbar(label=r'$d_{med}$ [kpc]')
plt.xlim(-10,30)
plt.ylim(-100,2300)
plt.grid()
plt.legend()
plt.savefig('Figures/candidateFinder/ALS3_2MASS_extinction_over_elevation.pdf', dpi=200)
plt.show()




# one per quadrant (like extinction histogram), also color coded distances
# 315 < l 45
l_Index_lower = np.where(DISTs_updatedLONGs >= 315)[0]
l_Index_upper = np.where(DISTs_updatedLONGs < 45)[0]
l_Index_selection = np.concatenate((l_Index_lower, l_Index_upper), axis=0)

# plot
#plt.title(r'-45$\degree$ < $l$ < 45$\degree$')
##plt.title(r'Extinction $A_{V}$ over plane elevation')
plt.errorbar(DISTs_AVs[l_Index_selection], DISTs_PlaneElevation[l_Index_selection], yerr=(DISTs_PlaneElevatione_min[l_Index_selection], DISTs_PlaneElevatione_plus[l_Index_selection]), xerr=DISTs_sAVs[l_Index_selection], color='grey', fmt='o', markersize=0.25, capsize=0, capthick=0, elinewidth=0.05, zorder=0)
plt.scatter(DISTs_AVs[l_Index_selection], DISTs_PlaneElevation[l_Index_selection], s=5-2*(np.divide(DISTs_DISTs[l_Index_selection], max(DISTs_DISTs[l_Index_selection]))), c=DISTs_DISTs[l_Index_selection]/1000, cmap='hot', vmin=0, vmax=12, label='ALS III objects', edgecolor='none', zorder=5)
plt.hlines(topXelevation, xmin=-20, xmax=65, color='k', linestyle='--', linewidth=1, label=f'{round(outsideScaleHeight,1)} scale height cutoff')
plt.ylabel(r'$Z_{GP}$ [pc]')
plt.xlabel(r'$A_{V}$ [mag]')
plt.colorbar(label=r'$d_{med}$ [kpc]')
plt.xlim(-10,30)
plt.ylim(-100,2300)
plt.grid()
plt.legend()
plt.savefig("Figures/candidateFinder/extinction_over_alt_-45_45.png", dpi=200)
plt.show()

# 45 < l < 135
l_Index_lower = np.where(DISTs_updatedLONGs >= 45)[0]
l_Index_upper = np.where(DISTs_updatedLONGs < 135)[0]
l_Index_selection = list(set(l_Index_lower) & set(l_Index_upper))
#plt.title(r'45$\degree$ < $l$ < 135$\degree$')
##plt.title(r'Extinction $A_{V}$ over plane elevation')
plt.errorbar(DISTs_AVs[l_Index_selection], DISTs_PlaneElevation[l_Index_selection], yerr=(DISTs_PlaneElevatione_min[l_Index_selection], DISTs_PlaneElevatione_plus[l_Index_selection]), xerr=DISTs_sAVs[l_Index_selection], color='grey', fmt='o', markersize=0.25, capsize=0, capthick=0, elinewidth=0.05, zorder=0)
plt.scatter(DISTs_AVs[l_Index_selection], DISTs_PlaneElevation[l_Index_selection], s=5-2*(np.divide(DISTs_DISTs[l_Index_selection], max(DISTs_DISTs[l_Index_selection]))), c=DISTs_DISTs[l_Index_selection]/1000, cmap='hot', vmin=0, vmax=12, label='ALS III objects', edgecolor='none', zorder=5)
plt.hlines(topXelevation, xmin=-20, xmax=65, color='k', linestyle='--', linewidth=1, label=f'{round(outsideScaleHeight,1)} scale height cutoff')
plt.ylabel(r'$Z_{GP}$ [pc]')
plt.xlabel(r'$A_{V}$ [mag]')
plt.colorbar(label=r'$d_{med}$ [kpc]')
plt.xlim(-10,30)
plt.ylim(-100,2300)
plt.grid()
plt.legend()
plt.savefig("Figures/candidateFinder/extinction_over_alt_45_135.png", dpi=200)
plt.show()

# 135 < l < 225
l_Index_lower = np.where(DISTs_updatedLONGs >= 135)[0]
l_Index_upper = np.where(DISTs_updatedLONGs < 225)[0]
l_Index_selection = list(set(l_Index_lower) & set(l_Index_upper))
#plt.title(r'135$\degree$ < $l$ < 225$\degree$')
##plt.title(r'Extinction $A_{V}$ over plane elevation')
plt.errorbar(DISTs_AVs[l_Index_selection], DISTs_PlaneElevation[l_Index_selection], yerr=(DISTs_PlaneElevatione_min[l_Index_selection], DISTs_PlaneElevatione_plus[l_Index_selection]), xerr=DISTs_sAVs[l_Index_selection], color='grey', fmt='o', markersize=0.25, capsize=0, capthick=0, elinewidth=0.05, zorder=0)
plt.scatter(DISTs_AVs[l_Index_selection], DISTs_PlaneElevation[l_Index_selection], s=5-2*(np.divide(DISTs_DISTs[l_Index_selection], max(DISTs_DISTs[l_Index_selection]))), c=DISTs_DISTs[l_Index_selection]/1000, cmap='hot', vmin=0, vmax=12, label='ALS III objects', edgecolor='none', zorder=5)
plt.hlines(topXelevation, xmin=-20, xmax=65, color='k', linestyle='--', linewidth=1, label=f'{round(outsideScaleHeight,1)} scale height cutoff')
plt.ylabel(r'$Z_{GP}$ [pc]')
plt.xlabel(r'$A_{V}$ [mag]')
plt.colorbar(label=r'$d_{med}$ [kpc]')
plt.xlim(-10,30)
plt.ylim(-100,2300)
plt.grid()
plt.legend()
plt.savefig("Figures/candidateFinder/extinction_over_alt_135_225.png", dpi=200)
plt.show()

# 225 < l < 315
l_Index_lower = np.where(DISTs_updatedLONGs >= 225)[0]
l_Index_upper = np.where(DISTs_updatedLONGs < 315)[0]
l_Index_selection = list(set(l_Index_lower) & set(l_Index_upper))
#plt.title(r'225$\degree$ < $l$ < 315$\degree$')
##plt.title(r'Extinction $A_{V}$ over plane elevation')
plt.errorbar(DISTs_AVs[l_Index_selection], DISTs_PlaneElevation[l_Index_selection], yerr=(DISTs_PlaneElevatione_min[l_Index_selection], DISTs_PlaneElevatione_plus[l_Index_selection]), xerr=DISTs_sAVs[l_Index_selection], color='grey', fmt='o', markersize=0.25, capsize=0, capthick=0, elinewidth=0.05, zorder=0)
plt.scatter(DISTs_AVs[l_Index_selection], DISTs_PlaneElevation[l_Index_selection], s=5-2*(np.divide(DISTs_DISTs[l_Index_selection], max(DISTs_DISTs[l_Index_selection]))), c=DISTs_DISTs[l_Index_selection]/1000, cmap='hot', vmin=0, vmax=12, label='ALS III objects', edgecolor='none', zorder=5)
plt.hlines(topXelevation, xmin=-20, xmax=65, color='k', linestyle='--', linewidth=1, label=f'{round(outsideScaleHeight,1)} scale height cutoff')
plt.ylabel(r'$Z_{GP}$ [pc]')
plt.xlabel(r'$A_{V}$ [mag]')
plt.colorbar(label=r'$d_{med}$ [kpc]')
plt.xlim(-10,30)
plt.ylim(-100,2300)
plt.grid()
plt.legend()
plt.savefig("Figures/candidateFinder/extinction_over_alt_225_315.png", dpi=200)
plt.show()




# and one with 4 subplots (also like extinction histogram)
fig, ax = plt.subplots(2,2, sharex=True, gridspec_kw={'height_ratios': [1, 1]})
fig.subplots_adjust(hspace=0.3, wspace=0.3)

#fig.suptitle(r'Extinction $A_{V}$ over plane elevation', y=1)
fig.supylabel(r'$Z_{GP}$ [pc]')
fig.supxlabel(r'$A_{V}$ [mag]')

# 315 < l 45
l_Index_lower = np.where(updatedLONGs >= 315)[0]
l_Index_upper = np.where(updatedLONGs < 45)[0]
l_Index_selection = np.concatenate((l_Index_lower, l_Index_upper), axis=0)

ax[0,0].errorbar(DISTs_AVs[l_Index_selection], DISTs_PlaneElevation[l_Index_selection], yerr=(DISTs_PlaneElevatione_min[l_Index_selection], DISTs_PlaneElevatione_plus[l_Index_selection]), xerr=DISTs_sAVs[l_Index_selection], color='grey', fmt='o', markersize=0.25, capsize=0, capthick=0, elinewidth=0.05, zorder=0)
ax[0,0].scatter(DISTs_AVs[l_Index_selection], DISTs_PlaneElevation[l_Index_selection], s=3-1*(np.divide(DISTs_DISTs[l_Index_selection], max(DISTs_DISTs[l_Index_selection]))), c=DISTs_DISTs[l_Index_selection]/1000, cmap='hot', vmin=0, vmax=12, label='ALS III objects', edgecolor='none', zorder=5)
ax[0,0].hlines(topXelevation, xmin=-20, xmax=65, color='k', linestyle='--', linewidth=1, label=f'{round(outsideScaleHeight,1)} scale height cutoff')
ax[0,0].set_xlim(-10,30)
ax[0,0].set_ylim(-100,2300)
ax[0,0].grid()

ax[0,0].set_title(r'-45$\degree$ < $l$ < 45$\degree$ (to center)', fontsize=8)


# 45 < l < 135
l_Index_lower = np.where(updatedLONGs >= 45)[0]
l_Index_upper = np.where(updatedLONGs < 135)[0]
l_Index_selection = list(set(l_Index_lower) & set(l_Index_upper))

ax[0,1].errorbar(DISTs_AVs[l_Index_selection], DISTs_PlaneElevation[l_Index_selection], yerr=(DISTs_PlaneElevatione_min[l_Index_selection], DISTs_PlaneElevatione_plus[l_Index_selection]), xerr=DISTs_sAVs[l_Index_selection], color='grey', fmt='o', markersize=0.25, capsize=0, capthick=0, elinewidth=0.05, zorder=0)
ax[0,1].scatter(DISTs_AVs[l_Index_selection], DISTs_PlaneElevation[l_Index_selection], s=3-1*(np.divide(DISTs_DISTs[l_Index_selection], max(DISTs_DISTs[l_Index_selection]))), c=DISTs_DISTs[l_Index_selection]/1000, cmap='hot', vmin=0, vmax=12, label='ALS III objects', edgecolor='none', zorder=5)
ax[0,1].hlines(topXelevation, xmin=-20, xmax=65, color='k', linestyle='--', linewidth=1, label=f'{round(outsideScaleHeight,1)} scale height cutoff')
ax[0,1].set_xlim(-10,30)
ax[0,1].set_ylim(-100,2300)
ax[0,1].grid()

ax[0,1].set_title(r'45$\degree$ < $l$ < 135$\degree$ (along rotation)', fontsize=8)


# 135 < l < 225
l_Index_lower = np.where(updatedLONGs >= 135)[0]
l_Index_upper = np.where(updatedLONGs < 225)[0]
l_Index_selection = list(set(l_Index_lower) & set(l_Index_upper))

ax[1,1].errorbar(DISTs_AVs[l_Index_selection], DISTs_PlaneElevation[l_Index_selection], yerr=(DISTs_PlaneElevatione_min[l_Index_selection], DISTs_PlaneElevatione_plus[l_Index_selection]), xerr=DISTs_sAVs[l_Index_selection], color='grey', fmt='o', markersize=0.25, capsize=0, capthick=0, elinewidth=0.05, zorder=0)
ax[1,1].scatter(DISTs_AVs[l_Index_selection], DISTs_PlaneElevation[l_Index_selection], s=3-1*(np.divide(DISTs_DISTs[l_Index_selection], max(DISTs_DISTs[l_Index_selection]))), c=DISTs_DISTs[l_Index_selection]/1000, cmap='hot', vmin=0, vmax=12, label='ALS III objects', edgecolor='none', zorder=5)
ax[1,1].hlines(topXelevation, xmin=-20, xmax=65, color='k', linestyle='--', linewidth=1, label=f'{round(outsideScaleHeight,1)} scale height cutoff')
ax[1,1].set_xlim(-10,30)
ax[1,1].set_ylim(-100,2300)
ax[1,1].grid()
ax[1,1].legend(fontsize=5)

ax[1,1].set_title(r'135$\degree$ < $l$ < 225$\degree$ (to anti-center)', fontsize=8)


# 225 < l < 315
l_Index_lower = np.where(updatedLONGs >= 225)[0]
l_Index_upper = np.where(updatedLONGs < 315)[0]
l_Index_selection = list(set(l_Index_lower) & set(l_Index_upper))

ax[1,0].errorbar(DISTs_AVs[l_Index_selection], DISTs_PlaneElevation[l_Index_selection], yerr=(DISTs_PlaneElevatione_min[l_Index_selection], DISTs_PlaneElevatione_plus[l_Index_selection]), xerr=DISTs_sAVs[l_Index_selection], color='grey', fmt='o', markersize=0.25, capsize=0, capthick=0, elinewidth=0.05, zorder=0)
im = ax[1,0].scatter(DISTs_AVs[l_Index_selection], DISTs_PlaneElevation[l_Index_selection], s=3-1*(np.divide(DISTs_DISTs[l_Index_selection], max(DISTs_DISTs[l_Index_selection]))), c=DISTs_DISTs[l_Index_selection]/1000, cmap='hot', vmin=0, vmax=12, label='ALS III objects', edgecolor='none', zorder=5)
ax[1,0].hlines(topXelevation, xmin=-20, xmax=65, color='k', linestyle='--', linewidth=1, label=f'{round(outsideScaleHeight,1)} scale height cutoff')
ax[1,0].set_xlim(-10,30)
ax[1,0].set_ylim(-100,2300)
ax[1,0].grid()

ax[1,0].set_title(r'225$\degree$ < $l$ < 315$\degree$ (against rotation)', fontsize=8)


fig.colorbar(im, ax=ax, label=r'$d_{med}$ [kpc]')

# save
plt.savefig("Figures/candidateFinder/extinction_over_alt_all.png", dpi=400)
plt.show()











#%%


# now, this is an extraordinary finding, and now I want to plot
# make a figure showing stars above and below the scale height cutoff, and their extinctions

# do this for 4 quadrants, toward core, away from, and side to side,
# plot histograms of stars below 3 scale heights, between 3 to scale hieght cutoff, and above
"""
# 315 < l 45
l_Index_lower = np.where(updatedLONGs >= 315)[0]
l_Index_upper = np.where(updatedLONGs < 45)[0]
l_Index_selection = np.concatenate((l_Index_lower, l_Index_upper), axis=0)
# get all stars above or below a certain altitude
cutoffIndex_candidates = np.where(PlaneElevation >= outsideScaleHeight * scaleHeight_ALS3s)[0]
# for stars inbetween
cutoffIndex_Lower = np.where(PlaneElevation < outsideScaleHeight * scaleHeight_ALS3s)[0]
cutoffIndex_Upper = np.where(PlaneElevation >= 3 * scaleHeight_ALS3s)[0]
# candidate cutoff
candidateIndex = list(set(cutoffIndex_candidates) & set(l_Index_selection))
# 3 scale heights
lowerIndex = list(set(cutoffIndex_Lower) & set(l_Index_selection))
upperIndex = list(set(cutoffIndex_Upper) & set(l_Index_selection))
intermediateIndex = list(set(lowerIndex) & set(upperIndex))
# plot
#plt.title(r'-45$\degree$ < $l$ < 45$\degree$')
plt.hist(AVs[l_Index_selection], bins=24, range=(0,12), label='Full dataset')
plt.hist(AVs[intermediateIndex], bins=24, range=(0,12), histtype='step', color='orange', label=f'3 - {round(outsideScaleHeight,1)} scale heights')
plt.hist(AVs[candidateIndex], bins=24, range=(0,12), histtype='step', color='k', label=f'> {round(outsideScaleHeight,1)} scale heights')
plt.ylabel(r'$N_{stars}$')
plt.xlabel(r'$A_{V}$ [mag]')
plt.yscale('log')
plt.ylim(0.7,1500)
plt.legend()
plt.savefig("Figures/candidateFinder/extinctionHistogram_-45_45.png", dpi=200)
plt.show()

# 45 < l < 135
l_Index_lower = np.where(updatedLONGs >= 45)[0]
l_Index_upper = np.where(updatedLONGs < 135)[0]
l_Index_selection = list(set(l_Index_lower) & set(l_Index_upper))
cutoffIndex_candidates = np.where(PlaneElevation >= outsideScaleHeight * scaleHeight_ALS3s)[0]
cutoffIndex_Lower = np.where(PlaneElevation < outsideScaleHeight * scaleHeight_ALS3s)[0]
cutoffIndex_Upper = np.where(PlaneElevation >= 3 * scaleHeight_ALS3s)[0]
candidateIndex = list(set(cutoffIndex_candidates) & set(l_Index_selection))
lowerIndex = list(set(cutoffIndex_Lower) & set(l_Index_selection))
upperIndex = list(set(cutoffIndex_Upper) & set(l_Index_selection))
intermediateIndex = list(set(lowerIndex) & set(upperIndex))
#plt.title(r'45$\degree$ < $l$ < 135$\degree$')
plt.hist(AVs[l_Index_selection], bins=24, range=(0,12), label='Full dataset')
plt.hist(AVs[intermediateIndex], bins=24, range=(0,12), histtype='step', color='orange', label=f'3 - {round(outsideScaleHeight,1)} scale heights')
plt.hist(AVs[candidateIndex], bins=24, range=(0,12), histtype='step', color='k', label=f'> {round(outsideScaleHeight,1)} scale heights')
plt.ylabel(r'$N_{stars}$')
plt.xlabel(r'$A_{V}$ [mag]')
plt.yscale('log')
plt.ylim(0.7,1500)
plt.legend()
plt.savefig("Figures/candidateFinder/extinctionHistogram_45_135.png", dpi=200)
plt.show()

# 135 < l < 225
l_Index_lower = np.where(updatedLONGs >= 135)[0]
l_Index_upper = np.where(updatedLONGs < 225)[0]
l_Index_selection = list(set(l_Index_lower) & set(l_Index_upper))
cutoffIndex_candidates = np.where(PlaneElevation >= outsideScaleHeight * scaleHeight_ALS3s)[0]
cutoffIndex_Lower = np.where(PlaneElevation < outsideScaleHeight * scaleHeight_ALS3s)[0]
cutoffIndex_Upper = np.where(PlaneElevation >= 3 * scaleHeight_ALS3s)[0]
candidateIndex = list(set(cutoffIndex_candidates) & set(l_Index_selection))
lowerIndex = list(set(cutoffIndex_Lower) & set(l_Index_selection))
upperIndex = list(set(cutoffIndex_Upper) & set(l_Index_selection))
intermediateIndex = list(set(lowerIndex) & set(upperIndex))
#plt.title(r'135$\degree$ < $l$ < 225$\degree$')
plt.hist(AVs[l_Index_selection], bins=24, range=(0,12), label='Full dataset')
plt.hist(AVs[intermediateIndex], bins=24, range=(0,12), histtype='step', color='orange', label=f'3 - {round(outsideScaleHeight,1)} scale heights')
plt.hist(AVs[candidateIndex], bins=24, range=(0,12), histtype='step', color='k', label=f'> {round(outsideScaleHeight,1)} scale heights')
plt.ylabel(r'$N_{stars}$')
plt.xlabel(r'$A_{V}$ [mag]')
plt.yscale('log')
plt.ylim(0.7,1500)
plt.legend()
plt.savefig("Figures/candidateFinder/extinctionHistogram_135_225.png", dpi=200)
plt.show()

# 225 < l < 315
l_Index_lower = np.where(updatedLONGs >= 225)[0]
l_Index_upper = np.where(updatedLONGs < 315)[0]
l_Index_selection = list(set(l_Index_lower) & set(l_Index_upper))
cutoffIndex_candidates = np.where(PlaneElevation >= outsideScaleHeight * scaleHeight_ALS3s)[0]
cutoffIndex_Lower = np.where(PlaneElevation < outsideScaleHeight * scaleHeight_ALS3s)[0]
cutoffIndex_Upper = np.where(PlaneElevation >= 3 * scaleHeight_ALS3s)[0]
candidateIndex = list(set(cutoffIndex_candidates) & set(l_Index_selection))
lowerIndex = list(set(cutoffIndex_Lower) & set(l_Index_selection))
upperIndex = list(set(cutoffIndex_Upper) & set(l_Index_selection))
intermediateIndex = list(set(lowerIndex) & set(upperIndex))
#plt.title(r'225$\degree$ < $l$ < 315$\degree$')
plt.hist(AVs[l_Index_selection], bins=24, range=(0,12), label='Full dataset')
plt.hist(AVs[intermediateIndex], bins=24, range=(0,12), histtype='step', color='orange', label=f'3 - {round(outsideScaleHeight,1)} scale heights')
plt.hist(AVs[candidateIndex], bins=24, range=(0,12), histtype='step', color='k', label=f'> {round(outsideScaleHeight,1)} scale heights')
plt.ylabel(r'$N_{stars}$')
plt.xlabel(r'$A_{V}$ [mag]')
plt.yscale('log')
plt.ylim(0.7,1500)
plt.legend()
plt.savefig("Figures/candidateFinder/extinctionHistogram_225_315.png", dpi=200)
plt.show()
#"""


# now make these into one plot, 4 subplots

fig, ax = plt.subplots(2,2, sharex=True, gridspec_kw={'height_ratios': [1, 1]})
fig.subplots_adjust(hspace=0.2, wspace=0.2)

#fig.suptitle(r'$A_V$ for all ALS III objects, $l$ dependent', y=1)
fig.supylabel(r'$N_{stars}$')
fig.supxlabel(r'$A_{V}$ [mag]')

# 315 < l 45
l_Index_lower = np.where(updatedLONGs >= 315)[0]
l_Index_upper = np.where(updatedLONGs < 45)[0]
l_Index_selection = np.concatenate((l_Index_lower, l_Index_upper), axis=0)
cutoffIndex_candidates = np.where(PlaneElevation >= outsideScaleHeight * scaleHeight_ALS3s)[0]
cutoffIndex_Lower = np.where(PlaneElevation < outsideScaleHeight * scaleHeight_ALS3s)[0]
cutoffIndex_Upper = np.where(PlaneElevation >= 3 * scaleHeight_ALS3s)[0]
candidateIndex = list(set(cutoffIndex_candidates) & set(l_Index_selection))
lowerIndex = list(set(cutoffIndex_Lower) & set(l_Index_selection))
upperIndex = list(set(cutoffIndex_Upper) & set(l_Index_selection))
intermediateIndex = list(set(lowerIndex) & set(upperIndex))

ax[0,0].set_title(r'-45$\degree$ < $l$ < 45$\degree$ (to center)', fontsize=10)
ax[0,0].hist(AVs[l_Index_selection], bins=24, range=(0,12), label='Full dataset')
ax[0,0].hist(AVs[intermediateIndex], bins=24, range=(0,12), histtype='step', color='orange', label=f'3 - {round(outsideScaleHeight,1)} scale heights')
ax[0,0].hist(AVs[candidateIndex], bins=24, range=(0,12), histtype='step', color='k', label=f'> {round(outsideScaleHeight,1)} scale heights')
#ax[0,0].set_ylabel(r'$N_{stars}$')
ax[0,0].set_yscale('log')
ax[0,0].set_ylim(0.7,1500)
#ax[0,0].legend(fontsize=5)
ax[0,0].grid()

# 45 < l < 135
l_Index_lower = np.where(updatedLONGs >= 45)[0]
l_Index_upper = np.where(updatedLONGs < 135)[0]
l_Index_selection = list(set(l_Index_lower) & set(l_Index_upper))
cutoffIndex_candidates = np.where(PlaneElevation >= outsideScaleHeight * scaleHeight_ALS3s)[0]
cutoffIndex_Lower = np.where(PlaneElevation < outsideScaleHeight * scaleHeight_ALS3s)[0]
cutoffIndex_Upper = np.where(PlaneElevation >= 3 * scaleHeight_ALS3s)[0]
candidateIndex = list(set(cutoffIndex_candidates) & set(l_Index_selection))
lowerIndex = list(set(cutoffIndex_Lower) & set(l_Index_selection))
upperIndex = list(set(cutoffIndex_Upper) & set(l_Index_selection))
intermediateIndex = list(set(lowerIndex) & set(upperIndex))

ax[0,1].set_title(r'45$\degree$ < $l$ < 135$\degree$ (along rotation)', fontsize=10)
ax[0,1].hist(AVs[l_Index_selection], bins=24, range=(0,12), label='Full dataset')
ax[0,1].hist(AVs[intermediateIndex], bins=24, range=(0,12), histtype='step', color='orange', label=f'3 - {round(outsideScaleHeight,1)} scale heights')
ax[0,1].hist(AVs[candidateIndex], bins=24, range=(0,12), histtype='step', color='k', label=f'> {round(outsideScaleHeight,1)} scale heights')
ax[0,1].set_yscale('log')
ax[0,1].set_ylim(0.7,1500)
#ax[0,1].legend(fontsize=5)
ax[0,1].grid()

# 135 < l < 225
l_Index_lower = np.where(updatedLONGs >= 135)[0]
l_Index_upper = np.where(updatedLONGs < 225)[0]
l_Index_selection = list(set(l_Index_lower) & set(l_Index_upper))
cutoffIndex_candidates = np.where(PlaneElevation >= outsideScaleHeight * scaleHeight_ALS3s)[0]
cutoffIndex_Lower = np.where(PlaneElevation < outsideScaleHeight * scaleHeight_ALS3s)[0]
cutoffIndex_Upper = np.where(PlaneElevation >= 3 * scaleHeight_ALS3s)[0]
candidateIndex = list(set(cutoffIndex_candidates) & set(l_Index_selection))
lowerIndex = list(set(cutoffIndex_Lower) & set(l_Index_selection))
upperIndex = list(set(cutoffIndex_Upper) & set(l_Index_selection))
intermediateIndex = list(set(lowerIndex) & set(upperIndex))

ax[1,1].set_title(r'135$\degree$ < $l$ < 225$\degree$ (to anti-center)', fontsize=10)
ax[1,1].hist(AVs[l_Index_selection], bins=24, range=(0,12), label='Full dataset')
ax[1,1].hist(AVs[intermediateIndex], bins=24, range=(0,12), histtype='step', color='orange', label=f'3 - {round(outsideScaleHeight,1)} scale heights')
ax[1,1].hist(AVs[candidateIndex], bins=24, range=(0,12), histtype='step', color='k', label=f'> {round(outsideScaleHeight,1)} scale heights')
#ax[1,1].set_ylabel(r'$N_{stars}$')
#ax[1,1].set_xlabel(r'$A_{V}$ [mag]')
ax[1,1].set_yscale('log')
ax[1,1].set_ylim(0.7,1500)
ax[1,1].legend(fontsize=5)
ax[1,1].grid()

# 225 < l < 315
l_Index_lower = np.where(updatedLONGs >= 225)[0]
l_Index_upper = np.where(updatedLONGs < 315)[0]
l_Index_selection = list(set(l_Index_lower) & set(l_Index_upper))
cutoffIndex_candidates = np.where(PlaneElevation >= outsideScaleHeight * scaleHeight_ALS3s)[0]
cutoffIndex_Lower = np.where(PlaneElevation < outsideScaleHeight * scaleHeight_ALS3s)[0]
cutoffIndex_Upper = np.where(PlaneElevation >= 3 * scaleHeight_ALS3s)[0]
candidateIndex = list(set(cutoffIndex_candidates) & set(l_Index_selection))
lowerIndex = list(set(cutoffIndex_Lower) & set(l_Index_selection))
upperIndex = list(set(cutoffIndex_Upper) & set(l_Index_selection))
intermediateIndex = list(set(lowerIndex) & set(upperIndex))

ax[1,0].set_title(r'225$\degree$ < $l$ < 315$\degree$ (against rotation)', fontsize=10)
ax[1,0].hist(AVs[l_Index_selection], bins=24, range=(0,12), label='Full dataset')
ax[1,0].hist(AVs[intermediateIndex], bins=24, range=(0,12), histtype='step', color='orange', label=f'3 - {round(outsideScaleHeight,1)} scale heights')
ax[1,0].hist(AVs[candidateIndex], bins=24, range=(0,12), histtype='step', color='k', label=f'> {round(outsideScaleHeight,1)} scale heights')
#ax[1,0].set_xlabel(r'$A_{V}$ [mag]')
ax[1,0].set_yscale('log')
ax[1,0].set_ylim(0.7,1500)
#ax[1,0].legend(fontsize=5)
ax[1,0].grid()

# save
plt.savefig("Figures/candidateFinder/extinctionHistograms.png", dpi=400)
plt.show()


#%%

#"""
# now with spectral types, extinction, and HRD positions known, reconstruct the estimated
# evolutionary age for all XGLOs

# as BONNSAI cannot compute this for all XGLOs, use isochrones to determine masses and ages
# and also compute the likelihood/error on these ages and masses

XGLO_ages = []
XGLO_ages_err = []
XGLO_masses = []
XGLO_masses_err = []


# first, use extinction in A_V to correct XGLO positions in the HRD with GAIA DR3 photometry
# the conversion factors to convert A_V to A_G, A_GBP and A_GRP are from Wang & Chen (2019)
# https://iopscience.iop.org/article/10.3847/1538-4357/ab1c61/pdf
# Table 3

# NOTE: These are Gaia DR2 values, for DR3, they are slightly different,
# according to Table 1 in Jie Yu et al. (2026)
# https://arxiv.org/pdf/2601.10595
# G: 0.773 pm 0.012
# BP: 0.958 pm 0.003
# RP: 0.566 pm 0.002


# find out whcih arror propagation is needed to apply gaia extinction errors
# its either
# Z = A * B
# (dZ/Z)**2 = ((dA/A)**2 + (dB/B)**2)**0.5
# or
# Z = a * A
# dZ = a * dA

print('used DR3 corrections, not DR2')

def getCorrectedMagnitudes(AVs, sAVs):
    # get correction values from paper
    k_G = 0.773
    k_G_err = 0.012
    k_GBP = 0.958
    k_GBP_err = 0.003
    k_GRP = 0.566
    k_GRP_err = 0.002

    # correct the photometric measurements and errors
    A_G = k_G * AVs
    A_G_err = ((k_G_err/k_G)**2 + (sAVs/AVs)**2)**0.5 * A_G
    A_GBP = k_GBP * AVs
    A_GBP_err = ((k_GBP_err/k_G)**2 + (sAVs/AVs)**2)**0.5 * A_G
    A_GRP = k_GRP * AVs
    A_GRP_err = ((k_GRP_err/k_G)**2 + (sAVs/AVs)**2)**0.5 * A_G

    # now with these determined, correct the measured photometric data with these extinctions
    # reddening = observed - intrinsic  ==>  intrinsic = observed - reddening

    # BP and RP is easy, just use the above formula;
    GBP_corr = updatedGmag_BP - A_GBP
    GBP_corr_err = (updatedGmag_BP_err**2 + A_GBP_err**2)**0.5
    GRP_corr = updatedGmag_RP - A_GRP
    GRP_corr_err = (updatedGmag_RP_err**2 + A_GRP_err**2)**0.5


    # for G, as the extinction is in magnitudes, we can just subtract it linearly
    # independant of apparent or absolute magnitude
    G_ABS_corr = updatedGmag_ABS - A_G
    G_ABS_corr_err = (updatedGmag_ABS_err**2 + A_G_err**2)**0.5

    # now also redo color
    Gcolor_corr = GBP_corr - GRP_corr
    Gcolor_corr_err = (GBP_corr_err**2 + GRP_corr_err**2)**0.5
    
    return G_ABS_corr, G_ABS_corr_err, Gcolor_corr, Gcolor_corr_err



AVs, sAVs = changeExtinctionType('2MASS')
G_ABS_corr, G_ABS_corr_err, Gcolor_corr, Gcolor_corr_err = getCorrectedMagnitudes(AVs, sAVs)


# then, use the corrected positions alongside isochrones
# to determine the age and mass for each XGLO
plt.scatter(Gcolor, updatedGmag_ABS, s=1, c='k', label='uncorrected ALS III')
plt.scatter(Gcolor_corr, G_ABS_corr, s=1, c='gray', label='2MASS corrected ALS III')
plt.scatter(Gcolor[gaiaText], updatedGmag_ABS[gaiaText], s=4, c='goldenrod', label='uncorrected XGLOs')
plt.scatter(Gcolor_corr[gaiaText], G_ABS_corr[gaiaText], s=4, c='yellow', label='2MASS corrected XGLOs')
plt.xlim(-0.75,5.4)
plt.ylim(16.5,-8.6)
plt.xticks([0,1,2,3,4,5],[0,1,2,3,4,5])
plt.yticks([-5,0,5,10,15], [-5,0,5,10,15])
plt.grid()
plt.legend()
#plt.title('(un)corrected Gaia band magnitudes')
plt.xlabel('GBP-GRP')
plt.ylabel('absolute G')
plt.savefig('Figures/candidateFinder/un_and_corrected_mags_2MASS.pdf', dpi=200)
plt.show()

AVs, sAVs = changeExtinctionType('sfdmap2')
G_ABS_corr, G_ABS_corr_err, Gcolor_corr, Gcolor_corr_err = getCorrectedMagnitudes(AVs, sAVs)


# then, use the corrected positions alongside isochrones
# to determine the age and mass for each XGLO
plt.scatter(Gcolor, updatedGmag_ABS, s=1, c='k', label='uncorrected ALS III')
plt.scatter(Gcolor_corr, G_ABS_corr, s=1, c='gray', label=f'sfdmap2 corrected ALS III')
plt.scatter(Gcolor[gaiaText], updatedGmag_ABS[gaiaText], s=4, c='goldenrod', label='uncorrected XGLOs')
plt.scatter(Gcolor_corr[gaiaText], G_ABS_corr[gaiaText], s=4, c='yellow', label='sfdmap2 corrected XGLOs')
plt.xlim(-0.75,5.4)
plt.ylim(16.5,-8.6)
plt.xticks([0,1,2,3,4,5],[0,1,2,3,4,5])
plt.yticks([-5,0,5,10,15], [-5,0,5,10,15])
plt.grid()
plt.legend()
#plt.title('(un)corrected Gaia band magnitudes')
plt.xlabel('GBP-GRP')
plt.ylabel('absolute G')
plt.savefig('Figures/candidateFinder/un_and_corrected_mags_sfdmap2.pdf', dpi=200)
plt.show()


AVs, sAVs = changeExtinctionType(chosenExtinctionMethod)
G_ABS_corr, G_ABS_corr_err, Gcolor_corr, Gcolor_corr_err = getCorrectedMagnitudes(AVs, sAVs)

print(len(np.where(np.isnan(G_ABS_corr_err) == True)[0]))


# then, use the corrected positions alongside isochrones
# to determine the age and mass for each XGLO
plt.scatter(Gcolor, updatedGmag_ABS, s=1, c='k', label='uncorrected ALS III')
plt.scatter(Gcolor_corr, G_ABS_corr, s=1, c='gray', label=f'{chosenExtinctionMethod} corrected ALS III')
plt.scatter(Gcolor[gaiaText], updatedGmag_ABS[gaiaText], s=4, c='goldenrod', label='uncorrected XGLOs')
plt.scatter(Gcolor_corr[gaiaText], G_ABS_corr[gaiaText], s=4, c='yellow', label=f'{chosenExtinctionMethod} corrected XGLOs')
plt.xlim(-0.75,5.4)
plt.ylim(16.5,-8.6)
plt.xticks([0,1,2,3,4,5],[0,1,2,3,4,5])
plt.yticks([-5,0,5,10,15], [-5,0,5,10,15])
plt.grid()
plt.legend()
#plt.title('(un)corrected Gaia band magnitudes')
plt.xlabel('GBP-GRP')
plt.ylabel('absolute G')
plt.savefig('Figures/candidateFinder/un_and_corrected_mags.pdf', dpi=200)
plt.show()


# now choose which to use in figures and calculations; corrected or uncorrected
#...



#%%

#for i in range(len(gaiaText)):
#    print(f'{SIMBAD_IDs[i]} has abs G band magnitude of:\n{np.round(float(updatedGmag_ABS[gaiaText][i]),4)} pm {np.round(float(updatedGmag_ABS_err[gaiaText][i]),4)} uncorrected\n{np.round(float(G_ABS_corr[gaiaText][i]),4)} pm {np.round(float(G_ABS_corr_err[gaiaText][i]),4)} corrected')


plt.hist(updatedGmag_ABS[gaiaText])
plt.show()

plt.hist(updatedGmag[gaiaText])
plt.show()

#%%

# now make a revised HRD based on only ALS III data, both uncorrected and corrected


fig, ax = plt.subplots()
#plt.subplots_adjust(top=0.2)
# make gaia HRD, and plot found OB stars on top
#plt.title('HRD with (un)corrected ALS III magnitudes')
# make custom dots for legend use only
#plt.scatter(-3,0, c='r', label='ALS III candidates', s=5)
#plt.scatter(-3,0, c='yellow', label='XGLOs', s=5)
#plt.plot([-3,-3], [0,0], c='cyan', label='Stellar tracks', linewidth=1)
#plt.plot([-3,-3], [0,0], c='#00DD00', linestyle='--', label='Isochrones', linewidth=1)

plt.scatter(-3,0, c='r', label='ALS III stars', s=5)
plt.scatter(-3,0, c='yellow', edgecolor='k', linewidth=0.1, label='XGLOs', s=5)
plt.plot([-3,-3], [0,0], c='k', label='Isochrones', linewidth=1, linestyle='--')

# plot everything
plt.xlabel(r'$G_{BP} - G_{RP}$')
plt.ylabel(r'$G_{abs}$')

# print all star names and their parameters, i.e. G, G_BP-RP, L/Lsol and Teff
"""
for i in range(38,len(gaiaText)):
    print(f'Star {gaiaNames[i]}')
    print(f'G:      {topG[i]} p/m {topG_err[i]}')
    print(f'BP-RP:  {topGcolor[i]} p/m {topGcolor_err[i]}')
    print(f'L/Lsol: {MtoL(topG[i])} +{MtoL(topG[i])-MtoL(topG[i]+topG_err[i])} {MtoL(topG[i])-MtoL(topG[i]-topG_err[i])}')
    print(f'        {np.log10(MtoL(topG[i]))} +{np.log10(MtoL(topG[i]))-np.log10(MtoL(topG[i]+topG_err[i]))} {np.log10(MtoL(topG[i]))-np.log10(MtoL(topG[i]-topG_err[i]))}')    
    print(f'Teff:   {CtoT(topGcolor[i])} +{CtoT(topGcolor[i])-CtoT(topGcolor[i]+topGcolor_err[i])} {CtoT(topGcolor[i])-CtoT(topGcolor[i]-topGcolor_err[i])}')
    print()
"""

# uncorrected photometry
plt.scatter(Gcolor, updatedGmag_ABS, c='maroon', s=0.15, edgecolor='none')
plt.errorbar(topGcolor, topG, xerr=topGcolor_err, yerr=topG_err, c='goldenrod', fmt='o', markersize=2, mec='k',mew=0.4, capsize=0.25, capthick=0.25, elinewidth=0.25, zorder=70)
plt.scatter(topGcolor, topG, c='goldenrod', s=0.42, linewidth=0.001)

# corrected photometry
plt.scatter(Gcolor_corr, G_ABS_corr, c='r', s=0.15, edgecolor='none')
plt.errorbar(Gcolor_corr[gaiaText], G_ABS_corr[gaiaText], xerr=Gcolor_corr_err[gaiaText], yerr=G_ABS_corr_err[gaiaText], c='yellow', fmt='o', markersize=2, mec='k',mew=0.4, capsize=0.25, capthick=0.25, elinewidth=0.25, zorder=70)
plt.scatter(Gcolor_corr[gaiaText], G_ABS_corr[gaiaText], c='yellow', s=0.42, linewidth=0.001)
for i in range(len(Gcolor_corr[gaiaText])):
    plt.text(Gcolor_corr[gaiaText][i], G_ABS_corr[gaiaText][i], f'{SIMBAD_IDs[i]}', fontsize=2, color='white', zorder=100)

plt.xlim(-1.5,5.4)
plt.ylim(14,-9.1)


# isochrones:
for i in range(len(ISO_G_plot)):
    # all isochrones above 10^8 yr have a weird datapoint at the end,
    # so just remove it
    #if ISO_log_age[i] > 8:
    #    ISO_color[i].pop(-1)
    #    ISO_G[i].pop(-1)
    colorValue = f'{int(np.round(9 * (i/len(ISO_G_plot))))}'
    ageColor = colorValue + colorValue
    ax.plot(ISO_color_plot[i], ISO_G_plot[i], linewidth=0.33, c=f'k', linestyle='--', zorder=10)
    #ax.text(ISO_color[i][0], ISO_G[i][0], f'{int((10**ISO_log_age[i]/1000000))} Myr', fontsize=3)
# and the corresponding text
ax.text(-0.95,-7.76, '1 Myr', fontsize=6)
ax.text(1.9,-7.6, '10 Myr', fontsize=6)
ax.text(2.05,-5.4, '40 Myr', fontsize=6)
ax.text(2.31,-4.55, '100 Myr', fontsize=6)
ax.text(2.5,-3.4, '500 Myr', fontsize=6)
ax.text(2.85,-2.05, '1 Gyr', fontsize=6)
ax.text(3.3,-1.25, '5 Gyr', fontsize=6)

    
# add extinction tracks, 20kK and 10kK
# from ALS III paper, https://arxiv.org/pdf/2508.14875
# 20 kK
#ax.plot([-0.62, 1.18, 2.4, 3.4, 4.45],[-1.3, 1.5, 3.65, 5.5, 7.4], linestyle='dashed', color='b', linewidth=0.5)
#ax.plot([-0.360,1.186,2.406,3.465,4.476],[-1.27,1.470,3.690,5.588,7.326], linestyle='dashed', color='b',marker='o',ms=2, mfc='white',mew=0.7, mec='k', linewidth=1, zorder=70)
ax.plot(color_red_20kK,G_red_20kK, linestyle='dashed', color='b',marker='o',ms=2, mfc='white',mew=0.7, mec='k', linewidth=1, zorder=72)
ax.text(2.1,2.95,'20 kK Extinction track', fontsize=6, rotation=-28, horizontalalignment='center', verticalalignment='center')
# 10 kK
#ax.plot([-0.05, 1.4, 2.58, 3.61, 4.65],[1.4, 4, 6.1, 8, 9.8], linestyle='dashed', color='darkturquoise', linewidth=0.5)
#ax.plot([-0.056,1.403,2.591,3.650,4.669],[1.324,3.957,6.123,8.008,9.706], linestyle='dashed', color='darkturquoise',marker='o',ms=2, mfc='white',mew=0.7, mec='k', linewidth=1, zorder=70)
ax.plot(color_red_10kK,G_red_10kK, linestyle='dashed', color='darkturquoise',marker='o',ms=2, mfc='white',mew=0.7, mec='k', linewidth=1, zorder=70)
ax.text(2.4,5.55,'10 kK Extinction track', fontsize=6, rotation=-28, horizontalalignment='center', verticalalignment='center')

ax.plot([-0.560,-0.560,-0.429,-0.273,-0.153,0.000,0.400,0.621,0.832,1.047,1.287,1.422,1.585,1.774,1.843,2.018,2.349],[-5.842,-3.703,-1.939,-0.414,0.709,1.618,2.807,3.610,4.666,5.588,6.484,7.059,7.888,9.037,9.572,10.521,11.698], color='k', linewidth=0.7, zorder=50)
ax.text(1.98,11.1,'ZAMS', fontsize=6, rotation=-45)


# add secondary axes;
# Y: M_G, L_L_sol
# X: G_BP-G_RP, T_eff, (stellar type (optional))
#secax_x = ax.secondary_xaxis('top', functions=(CtoT, TtoC))
#secax_x.set_xlabel(r'T$_{eff}$ $[K]$')
#secax_x.set_xticks([3000, 4000, 30000], [3000, 4000, 30000], size=7)


#secax_y = ax.secondary_yaxis('right', functions=(MtoL, LtoM))
#secax_y.set_ylabel(r'$L/L_{\odot}$')
#secax_y.set_yticks([0.0001, 0.01, 1, 100, 10000], [r'10$^{-4}$', r'10$^{-2}$', r'10$^{0}$', r'10$^{2}$', r'10$^{4}$'], size=7)

# make background darker to get a better contrast
#ax.set_facecolor("gray")
ax.set_aspect(1/3.66666666)

# add vertical lines for Teffs / GAIA colors for spectral class seperation
# and letters of the spectral classes
transitionColors = [-0.45, 0.0, 0.3, 0.65, 0.95, 1.55]
specClassColors = [-0.6,-0.225, 0.15, 0.475, 0.8, 1.25, 1.9]
specClasses = ['O', 'B', 'A', 'F', 'G', 'K', 'M']

#ax.vlines(transitionColors, ymin=-8.6, ymax=16.5, color='k', linestyle='--', linewidth=0.2)
#for i in range(len(specClasses)):
#    ax.text(specClassColors[i],14, f'{specClasses[i]}', fontsize=4, ha="center", va="center")


plt.xticks([-1,0,1,2,3,4,5],[-1,0,1,2,3,4,5], size=7)
plt.yticks([-7.5,-5,-2.5,0,2.5,5,7.5,10,12.5,15], [-7.5,-5,-2.5,0,2.5,5,7.5,10,12.5,15], size=7)
plt.grid(which='major', color='grey', linestyle=':', linewidth=0.2)
plt.grid(which='minor', color='lightgrey', linestyle=':', linewidth=0.2)
plt.minorticks_on()
plt.legend(loc='upper right', fontsize=7)
plt.tight_layout()
plt.savefig('Figures/candidateFinder/ALS3_un_corrected_HRD.pdf', bbox_inches='tight', dpi=400)
plt.show()

#%%


plt.scatter(AVs[gaiaText], G_ABS_corr_err[gaiaText], label='corrected')
plt.scatter(AVs[gaiaText], topG_err, label='uncorrected')
plt.legend()
plt.show()

plt.scatter(AVs[gaiaText], Gcolor_corr_err[gaiaText], label='corrected')
plt.scatter(AVs[gaiaText], topGcolor_err, label='uncorrected')
plt.legend()
plt.show()

plt.scatter(topGcolor_err, Gcolor_corr_err[gaiaText], label='BP-RP')
plt.scatter(topG_err, G_ABS_corr_err[gaiaText], label='G abs')
plt.legend()
plt.show()


#%%

# create a PARSEC isochrone mapping, and use the measured photometry
# to determine a rough age estimat4e for all stars

def createIsochroneMatrix(isochroneData):
    """
    Creates an isochrone matrix from an x and y value for a specific v and w input
    For ALS III data, use PARSEC isochrones, as these are both in G, G_BP and G_RP bands
    """
    # create arrays to store things in
    ISO_log_age = [] # log10 of ages in isochrone
    ISO_mass = []    # masses in isochrone in Msol
    ISO_G = []       # absolute G mag
    ISO_color = []   # GBP - GRP mag

    # CMD file header:
    # Zini, MH, logAge, Mini, int_IMF, Mass, logL, logTe, logg, label,
    # McoreTP, C_O, period0, period1, period2, period3, period4, pmode, Mloss, tau1m,
    # X, Y, Xc, Xn, Xo, Cexcess, Z, mbolmag, Gmag, G_BPmag,
    # G_RPmag
    
    # as the CMD file is written to be sorted per timestep, i.e. all masses for one t,
    # look at the stored data per subarray / timestep
    for i in range(len(isochroneData)):
        ISO_log_age.append(float(isochroneData[i][0][2]))
        ISO_mass.append([])
        ISO_G.append([])
        ISO_color.append([])
        
        # then during each timestep, get Gmag and color for each mass element, as well as mass
        for j in range(len(isochroneData[i])):
            ISO_mass[i].append(float(isochroneData[i][j][5]))
            ISO_G[i].append(float(isochroneData[i][j][28]))
            ISO_color[i].append(float(isochroneData[i][j][29]) - float(isochroneData[i][j][30]))
    
    # now that all masses and magnitudes are known and stored for all timesteps,
    # create a (mass,time) matrix where these are correlated to Gaia magnitudes
    # like an engine mapping, but instead of throttle % and rpm, we use mass and time
    
    # for each unique combination of mass and time, a set of magnitudes is linked to this
    # so i.e. a star with a mass of 5 Msol at an age of log10(...) =6 Myr has the G_abs and GBP-GRP
    # magnitudes connected to those gridpoints

    all_ages = []
    all_masses = []
    all_Gs = []
    all_Colors = []
    
    # create massive arrays where the index is one measurement across all arrays
    # this will cause a duplicate of ages, but thats fine
    for i in range(len(ISO_log_age)):
        for j in range(len(ISO_mass[i])):
            # maybe only use data for stars more massive than A0 type, i.e. 2.3 Msol
            if ISO_mass[i][j] > 0.1 and ISO_mass[i][j] < 50:
                # and omit any weird outliers that can mess up the data
                if ISO_G[i][j] < 25 and ISO_color[i][j] < 4.5:
                    all_ages.append(ISO_log_age[i])
                    all_masses.append(ISO_mass[i][j])
                    all_Gs.append(ISO_G[i][j])
                    all_Colors.append(ISO_color[i][j])
    
    #plt.scatter(all_masses, all_ages, s=5, edgecolor='none', c=all_Gs, cmap='inferno', vmin=16, vmax=-10)
    #plt.colorbar()
    #plt.show()
    
    #plt.scatter(all_masses, all_ages, s=5, edgecolor='none', c=all_Colors, cmap='inferno', vmin=5, vmax=-1)
    #plt.colorbar()
    #plt.show()
    
    plt.scatter(all_Colors, all_Gs, s=2, edgecolor='none', c=all_ages, vmin=0, vmax=12)
    plt.ylim(17,-15)
    plt.xlim(-2,5)
    plt.show()
    
    # now with all these datapoints, use scipy to create an interpolated dataset
    # which can be used to relate photometry to age and mass
    points = np.column_stack((all_Colors, all_Gs))
    
    massInterpolator = LinearNDInterpolator(points, all_masses)
    ageInterpolator  = LinearNDInterpolator(points, all_ages)
    
    # and save as one variable to return
    interpolationMatrix = [massInterpolator, ageInterpolator]
    
    return interpolationMatrix


def gaussian(x, A, x0, sigma):
    return A * np.exp(-(x-x0)**2/(2*sigma**2))


def anotherAgeWay(isochroneData, G_abs, GBP_GRP):
    """
    Calculates the estimate age based off of post-ZAMS isochrones, obtained through the CMD 3.9 output,
    a PARSEC tool
    """
    # make arrays denoting when the main sequence begins for what masses,
    # to use later for isochrone isolation, i.e. no pre-MS
    # based on Figure 2 in the following paper:
    # https://arxiv.org/pdf/0803.2505
    # Astrophys Space Sci 316, 173–178 (2008)
    # https://doi.org/10.1007/s10509-008-9786-7
    main_sequence_mass = [1,2,3,4,5,6,7]
    main_sequence_age_ZAMS = np.array([1.65, 1, 0.55, 0.2, -0.05, -0.25, -0.42]) + 6
    main_sequence_age_TAMS = np.array([3.95, 2.95, 2.45, 2.12, 1.85, 1.7, 1.55]) + 6
    
    ISO_log_age = []
    ISO_G = []
    ISO_color = [] # GBP - GRP
    
    """
    # look at the stored data per subarray / timestep
    for i in range(len(isochroneData)):
        ISO_log_age.append(float(isochroneData[i][0][2]))
        ISO_G.append([])
        ISO_color.append([])
        
        # during each timestep, get Gmag and color for each mass element
        for j in range(len(isochroneData[i])):
            ISO_G[i].append(float(isochroneData[i][j][28]))
            ISO_color[i].append(float(isochroneData[i][j][29]) - float(isochroneData[i][j][30]))
    
    
    # plot the isochrones, and do some minor adjustments to the data
    for i in range(len(ISO_G)):
        # all isochrones above 10^8 yr have a weird datapoint at the end,
        # so just remove it
        if ISO_log_age[i] > 8:
            ISO_color[i].pop(-1)
            ISO_G[i].pop(-1)
    
    #"""
    
    #----------------------------- code from below
    
    for i in range(len(isochroneData)):
        ISO_log_age.append(float(isochroneData[i][0][2]))
        ISO_G.append([])
        ISO_color.append([])
        # during each timestep, get Gmag and color for each mass element
        for j in range(len(isochroneData[i])):
            # depending on timestep, i.e. how far along time is, use a lower limit for mass to store,
            # this way, we can use the full isochrone time range, while only having them starting at the
            # main sequence, eliminating any overlap in isochrone likelihoods, eliminating double peaks
            # only do this if the mass is in the list, if its below never add and if its above, always add
            
            # check current mass
            if float(isochroneData[i][j][5]) > min(main_sequence_mass):
                # anything above minimum mass
                if float(isochroneData[i][j][5]) >= min(main_sequence_mass) and float(isochroneData[i][j][5]) <= max(main_sequence_mass):
                    # current mass in range of data from paper,
                    # get interpolated values from the paper
                    ZAMS_interp_t = np.interp(float(isochroneData[i][j][5]), main_sequence_mass, main_sequence_age_ZAMS)
                    TAMS_interp_t = np.interp(float(isochroneData[i][j][5]), main_sequence_mass, main_sequence_age_TAMS)
                    #print(ZAMS_interp_t, ISO_log_age[i])
                    # only add data that is above the ZAMS time, anything below we want to keep out
                    # to prevent double peaking
                    if ISO_log_age[i] > ZAMS_interp_t:
                        ISO_G[i].append(float(isochroneData[i][j][28]))
                        ISO_color[i].append(float(isochroneData[i][j][29]) - float(isochroneData[i][j][30]))
                elif float(isochroneData[i][j][5]) > max(main_sequence_mass):
                    # mass above data from paper, add all isochrone data, independent of time
                    # no more overlap in isochrones, as stars get to ZAMS before 10^5.5 yr
                    ISO_G[i].append(float(isochroneData[i][j][28]))
                    ISO_color[i].append(float(isochroneData[i][j][29]) - float(isochroneData[i][j][30]))
    
    #------------------------------------
    
    """
    # plot the isochrones, and do some minor adjustments to the data
    for i in range(len(ISO_G)):
        # all isochrones above 10^8 yr have a weird datapoint at the end,
        # so just remove it
        if ISO_log_age[i] > 8:
            ISO_color[i].pop(-1)
            ISO_G[i].pop(-1)
        plt.scatter(ISO_color[i], ISO_G[i], s=2, edgecolor='none', c=np.ones(len(ISO_G[i]))*ISO_log_age[i], vmin=1, vmax=12, label=f'log(age/yr) = {ISO_log_age[i]}')
        #plt.text(ISO_color[i][0], ISO_G[i][0], f'{ISO_log_age[i]}', fontsize=7)
        plt.scatter(GBP_GRP, G_abs, c='k')
    plt.ylim(17,-8)
    plt.xlim(-0.5,6)
    plt.grid()
    plt.show()
    #"""
    
    
    
    # now when determining ages,simply look at
    # what the closest distance to any isochrone is for a specific point in G_abs, GColor space
    # then compare these to get likely age estimates,
    # which should work for if it detects a young and old option
    # this will give an array of shortest path to isochrone line per isochrone timestep
    isoDistances = []
    for i in range(len(ISO_log_age)):
        shortestPath = 100
        # now go through all datapoints in the isochrone, and find the sortest path
        # and store this path length, along with at what magnitudes and mass this was
        for j in range(len(ISO_G[i])):
            dist_G_ABS = (GBP_GRP - ISO_color[i][j])
            dist_G_Color = (G_abs - ISO_G[i][j])
            distISO = (dist_G_ABS**2 + dist_G_Color**2)**0.5
            if distISO < shortestPath:
                shortestPath = distISO
        # now that the shotest path is found for the current isochrone, store
        isoDistances.append(shortestPath)
    
    # now reverse this to get a likelihood distribution,
    # where the isochrones with the shortest distance to the point have the highest likelihood
    # of being the true value
    normalisedLikelihood = np.subtract(isoDistances, min(isoDistances))
    #print(isoDistances)
    #print(normalisedLikelihood)
    
    ageLikelihood = -1*(np.divide(normalisedLikelihood, max(normalisedLikelihood)) - 1)
    maxLikelihood = ISO_log_age[np.argmax(ageLikelihood)]
    
    # now to get the estimate age, look for significant drops in likelihood, 10% should do
    # and store the left and right age where the value drop below 100% - cutoff percentage
    # and fit a Gaussian to everything left between
    cutoffValue_y = 0.1
    cutoffValue_x = 1.5
    
    
    # lower ages cutoff
    maxIndex = np.argmax(ageLikelihood)
    while ageLikelihood[maxIndex] > 1-cutoffValue_y and (maxLikelihood - ISO_log_age[maxIndex]) < cutoffValue_x and maxIndex > 0:
        maxIndex = maxIndex - 1
    leftCutoffIndex = maxIndex
    # upper ages cutoff
    maxIndex = np.argmax(ageLikelihood)
    while ageLikelihood[maxIndex] > 1-cutoffValue_y and (ISO_log_age[maxIndex] - maxLikelihood) < cutoffValue_x and maxIndex < len(ageLikelihood)-1:
        maxIndex = maxIndex + 1
    rightCutoffIndex = maxIndex
    
    # create arrays of selection
    log_age_selection = ISO_log_age[leftCutoffIndex:rightCutoffIndex]
    likelihoodSelection = ageLikelihood[leftCutoffIndex:rightCutoffIndex]
    age_range = max(log_age_selection) - min(log_age_selection)
    
    #plt.scatter(ISO_log_age, ageLikelihood)
    #plt.vlines([ISO_log_age[leftCutoffIndex], ISO_log_age[rightCutoffIndex]], ymin=0, ymax=1)
    #plt.scatter(log_age_selection, likelihoodSelection)
    #plt.show()
    
    # now do the Gaussian fitting
    # and as this sometimes does not find a good fit, then simply use the crude most likely age
    """
    try:
        popt, pcov = curve_fit(gaussian, log_age_selection, likelihoodSelection, p0=[1,maxLikelihood,age_range])
        perr = np.sqrt(np.diag(pcov))
    except RuntimeError:
        #print(f'Runtime error, curve_fit did not find good fit result, using max value...')
        popt = [1,maxLikelihood,1]
        pcov = [np.nan,np.nan,np.nan]
        perr = [np.nan,np.nan,np.nan]


    #print(popt, perr)
    
    # and get age estimate from fit
    estimatedAge = popt[1]
    #"""
    
    estimatedAge = ISO_log_age[np.argmax(ageLikelihood)]
    
    # now for masses, use the isochrone with its age closest to the found estimate,
    # and see which mass is closest to the datapoint
    
    
    for i in range(len(isochroneData)):
        # check when the age estimate is reached or the end of isochrone data
        if float(isochroneData[i][0][2]) >= estimatedAge or i == len(isochroneData)-2:
            # once that is the case, go through that one isochrone and save all masses and photometry
            ISO_mass = []
            ISO_G_mass = []
            ISO_color_mass = []
            # during each timestep, get Gmag and color for each mass element
            for j in range(len(isochroneData[i])):
                # depending on timestep, i.e. how far along time is, use a lower limit for mass to store,
                # this way, we can use the full isochrone time range, while only having them starting at the
                # main sequence, eliminating any overlap in isochrone likelihoods, eliminating double peaks
                # only do this if the mass is in the list, if its below never add and if its above, always add
                
                # check current mass
                if float(isochroneData[i][j][5]) > min(main_sequence_mass):
                    # anything above minimum mass
                    if float(isochroneData[i][j][5]) >= min(main_sequence_mass) and float(isochroneData[i][j][5]) <= max(main_sequence_mass):
                        # current mass in range of data from paper,
                        # get interpolated values from the paper
                        ZAMS_interp_t = np.interp(float(isochroneData[i][j][5]), main_sequence_mass, main_sequence_age_ZAMS)
                        TAMS_interp_t = np.interp(float(isochroneData[i][j][5]), main_sequence_mass, main_sequence_age_TAMS)
                        #print(ZAMS_interp_t, ISO_log_age[i])
                        # only add data that is above the ZAMS time, anything below we want to keep out
                        # to prevent double peaking
                        if float(isochroneData[i][0][2]) > ZAMS_interp_t:
                            ISO_mass.append(float(isochroneData[i][j][5]))
                            ISO_G_mass.append(float(isochroneData[i][j][28]))
                            ISO_color_mass.append(float(isochroneData[i][j][29]) - float(isochroneData[i][j][30]))
                    elif float(isochroneData[i][j][5]) > max(main_sequence_mass):
                        # mass above data from paper, add all isochrone data, independent of time
                        # no more overlap in isochrones, as stars get to ZAMS before 10^5.5 yr
                        ISO_mass.append(float(isochroneData[i][j][5]))
                        ISO_G_mass.append(float(isochroneData[i][j][28]))
                        ISO_color_mass.append(float(isochroneData[i][j][29]) - float(isochroneData[i][j][30]))
            
            # and as we only need one isochrone, break the loop after the age was found and mass stored
            #print(ISO_mass, ISO_G_mass, ISO_color_mass)
            break
    
    #plt.scatter(ISO_log_age, ageLikelihood)
    #plt.vlines([ISO_log_age[leftCutoffIndex], ISO_log_age[rightCutoffIndex]], ymin=0, ymax=1)
    #plt.vlines(ISO_log_age[np.argmax(ageLikelihood)], ymin=0, ymax=1)
    #plt.scatter(log_age_selection, likelihoodSelection)
    #plt.show()
    
    # now do the same gaussian fitting thing done for ages
    isoDistances_mass = []
    for i in range(len(ISO_mass)):
        shortestPath = 100
        # now go through all datapoints in the isochrone, and find the sortest path
        # and store this path length, along with at what magnitudes and mass this was
        dist_G_ABS = (GBP_GRP - ISO_color_mass[i])
        dist_G_Color = (G_abs - ISO_G_mass[i])
        distISO = (dist_G_ABS**2 + dist_G_Color**2)**0.5
        if distISO < shortestPath:
            shortestPath = distISO
        # now that the shotest path is found for the current isochrone, store
        isoDistances_mass.append(shortestPath)
    
    #print(estimatedAge, len(isoDistances_mass), len(ISO_mass))
    
    if len(isoDistances_mass) == 0:
        estimatedMass = None
        plt.scatter(ISO_log_age, ageLikelihood)
        plt.vlines([ISO_log_age[leftCutoffIndex], ISO_log_age[rightCutoffIndex]], ymin=0, ymax=1)
        plt.scatter(log_age_selection, likelihoodSelection)
        plt.show()
        print(log_age_selection, age_range)
    
    else:
        # now reverse this to get a likelihood distribution,
        # where the isochrones with the shortest distance to the point have the highest likelihood
        # of being the true value
        normalisedLikelihood = np.subtract(isoDistances_mass, min(isoDistances_mass))
        #print(isoDistances)
        #print(normalisedLikelihood)
        
        massLikelihood = -1*(np.divide(normalisedLikelihood, max(normalisedLikelihood)) - 1)
        maxLikelihood = ISO_mass[np.argmax(massLikelihood)]
        
        # now to get the estimate age, look for significant drops in likelihood, 10% should do
        # and store the left and right age where the value drop below 100% - cutoff percentage
        # and fit a Gaussian to everything left between
        cutoffValue_y = 0.1
        cutoffValue_x = 1.5
        
        
        # lower ages cutoff
        maxIndex = np.argmax(massLikelihood)
        while massLikelihood[maxIndex] > 1-cutoffValue_y and (maxLikelihood - ISO_mass[maxIndex]) < cutoffValue_x and maxIndex > 0:
            maxIndex = maxIndex - 1
        leftCutoffIndex = maxIndex
        # upper ages cutoff
        maxIndex = np.argmax(massLikelihood)
        while massLikelihood[maxIndex] > 1-cutoffValue_y and (ISO_mass[maxIndex] - maxLikelihood) < cutoffValue_x and maxIndex < len(massLikelihood)-1:
            maxIndex = maxIndex + 1
        rightCutoffIndex = maxIndex
        
        # create arrays of selection
        mass_selection = ISO_mass[leftCutoffIndex:rightCutoffIndex]
        likelihoodSelection = massLikelihood[leftCutoffIndex:rightCutoffIndex]
        mass_range = max(mass_selection) - min(mass_selection)
        
        #plt.scatter(ISO_log_age, ageLikelihood)
        #plt.vlines([ISO_log_age[leftCutoffIndex], ISO_log_age[rightCutoffIndex]], ymin=0, ymax=1)
        #plt.scatter(log_age_selection, likelihoodSelection)
        #plt.show()
        
        # now do the Gaussian fitting
        # and as this sometimes does not find a good fit, then simply use the crude most likely age
        #"""
        
        #print(max(mass_selection), min(mass_selection), len(mass_selection))
        
        # only fit if there are anough datapoints
        if len(mass_selection) > 3:
            
            try:
                popt, pcov = curve_fit(gaussian, mass_selection, likelihoodSelection, p0=[1,maxLikelihood,mass_range])
                perr = np.sqrt(np.diag(pcov))
            except RuntimeError:
                #print(f'Runtime error, curve_fit did not find good fit result, using max value...')
                popt = [1,maxLikelihood,1]
                pcov = [np.nan,np.nan,np.nan]
                perr = [np.nan,np.nan,np.nan]
                
            estimatedMass = popt[1]
        
        # otherwise, just assume max likely value as good value
        else:
            estimatedMass = maxLikelihood
    
    
    
    #plt.scatter(ISO_log_age, ageLikelihood)
    #plt.vlines([ISO_log_age[leftCutoffIndex], ISO_log_age[rightCutoffIndex]], ymin=0, ymax=1)
    #plt.scatter(log_age_selection, likelihoodSelection)
    #plt.plot(np.linspace(min(ISO_log_age), max(ISO_log_age), 100), gaussian(np.linspace(min(ISO_log_age), max(ISO_log_age), 100), *popt))
    #plt.show()
    
    #print(estimatedAge, estimatedMass)
    return estimatedAge, estimatedMass


def determineAgePlusMass(isochroneMatrix, G_abs, GBP_GRP):
    """
    Determines a stellar age and mass, depending on the iput photometry G and G_BP - G_RP
    If a datapoint is inbetween matrix points, interpolate to get a value
    """
    mass = isochroneMatrix[0](GBP_GRP,G_abs)
    age = isochroneMatrix[1](GBP_GRP,G_abs)
    return mass, age


# call file to read data from
#PARSEC_CMD_file_ISO = 'PARSEC_CMD_isochrone_data/test_logt_1,5_to_10_0,5_step.txt'
#PARSEC_CMD_file_ISO = 'PARSEC_CMD_isochrone_data/test_logt_2,5_to_10_0,1_step.txt'
#PARSEC_CMD_file_ISO = 'PARSEC_CMD_isochrone_data/test_logt_3_to_10_0,1_step.txt'
#PARSEC_CMD_file_ISO = 'PARSEC_CMD_isochrone_data/test_logt_4_to_10_0,1_step.txt'
#PARSEC_CMD_file_ISO = 'PARSEC_CMD_isochrone_data/test_logt_5_to_10,46_0,03_step.txt'
#PARSEC_CMD_file_ISO = 'PARSEC_CMD_isochrone_data/test_logt_6_to_10,47483_0,0113_step.txt'
#PARSEC_CMD_file_ISO = 'PARSEC_CMD_isochrone_data/test_logt_7_to_10,48_0,01_step.txt'
#PARSEC_CMD_file_ISO = 'PARSEC_CMD_isochrone_data/test_logt_8_to_10,48_0,01_step.txt'

PARSEC_CMD_file_ISO = 'PARSEC_CMD_isochrone_data/test_logt_5,5_to_10,5_0,015_step.txt'
ISOdata_ageCalc = readOutCMDfile(PARSEC_CMD_file_ISO)
#print(ISOdata_ageCalc)

# go through file to get isochrones and to create a matrix from it
isoMatrix = createIsochroneMatrix(ISOdata_ageCalc)


# now use this matrix to determine ages, including a MC sample to determine errors on this age
# for the MC sample, use a similar method as used in traceBackXGLOs if it takes too long, i.e.
# create a file and per XGLO store the MC result alongside the nominal result


#plt.hist(XGLO_ages, bins=20)
#plt.show()
"""
test_G_abs = np.linspace(-8,17,200)
test_G_color = np.linspace(-2,6,200)

for i in tqdm(range(len(test_G_abs))):
    test_ages = []
    #test_masses = []
    for j in range(len(test_G_color)):
        age = anotherAgeWay(ISOdata_ageCalc, test_G_abs[i], test_G_color[j])
        #age, mass = determineAgePlusMass(isoMatrix, test_G_abs[i], test_G_color[j])
        test_ages.append(age)
        #test_masses.append(mass)
    plt.scatter(test_G_color, np.ones(len(test_G_color))*test_G_abs[i], s=2, edgecolor='none', c=test_ages, cmap='inferno', vmin=0, vmax=12)
# add vertical lines for Teffs / GAIA colors for spectral class seperation
# and letters of the spectral classes
transitionColors = [-0.45, 0.0, 0.3, 0.65, 0.95, 1.55]
specClassColors = [-0.6,-0.225, 0.15, 0.475, 0.8, 1.25, 1.9]
specClasses = ['O', 'B', 'A', 'F', 'G', 'K', 'M']
plt.vlines(transitionColors, ymin=-8.6, ymax=16.5, color='k', linestyle='--', linewidth=0.2)
for i in range(len(specClasses)):
    plt.text(specClassColors[i],16, f'{specClasses[i]}', fontsize=4, ha="center", va="center")

plt.xticks([0,1,2,3,4,5],[0,1,2,3,4,5], size=7)
plt.yticks([-5,0,5,10,15], [-5,0,5,10,15], size=7)
plt.ylim(17,-8)
plt.colorbar(label='log10 age [yr]')
plt.savefig('Figures/candidateFinder/isochroneEstimations_mapAge.png', dpi=200)
plt.show()


for i in range(len(test_G_abs)):
    test_ages = []
    test_masses = []
    for j in range(len(test_G_color)):
        age, mass = determineAgePlusMass(isoMatrix, test_G_abs[i], test_G_color[j])
        test_ages.append(age)
        test_masses.append(mass)
    plt.scatter(test_G_color, np.ones(len(test_G_color))*test_G_abs[i], s=2, edgecolor='none', c=test_masses, vmin=1, vmax=10)
# add vertical lines for Teffs / GAIA colors for spectral class seperation
# and letters of the spectral classes
transitionColors = [-0.45, 0.0, 0.3, 0.65, 0.95, 1.55]
specClassColors = [-0.6,-0.225, 0.15, 0.475, 0.8, 1.25, 1.9]
specClasses = ['O', 'B', 'A', 'F', 'G', 'K', 'M']
plt.vlines(transitionColors, ymin=-8.6, ymax=16.5, color='k', linestyle='--', linewidth=0.2)
for i in range(len(specClasses)):
    plt.text(specClassColors[i],16, f'{specClasses[i]}', fontsize=4, ha="center", va="center")

plt.xticks([0,1,2,3,4,5],[0,1,2,3,4,5], size=7)
plt.yticks([-5,0,5,10,15], [-5,0,5,10,15], size=7)
plt.ylim(17,-8)
plt.colorbar(label='mass [Msol]')
plt.savefig('Figures/candidateFinder/isochroneEstimations_mapMass.png', dpi=200)
plt.show()
#"""



#%%

# now that these work, and as 250000 samples take just a few seconds, run MC-based simulated photometry
# through this pipeline do get a median age and the error on this,
# and save it to store in final file later on

# make arrays denoting when the main sequence begins for what masses,
# to use later for isochrone isolation, i.e. no pre-MS
# based on Figure 2 in the following paper:
# https://arxiv.org/pdf/0803.2505
# Astrophys Space Sci 316, 173–178 (2008)
# https://doi.org/10.1007/s10509-008-9786-7
main_sequence_mass = [1,2,3,4,5,6,7]
main_sequence_age_ZAMS = np.array([1.65, 1, 0.55, 0.2, -0.05, -0.25, -0.42]) + 6
main_sequence_age_TAMS = np.array([3.95, 2.95, 2.45, 2.12, 1.85, 1.7, 1.55]) + 6

# for plotting the HRD, both all and XGLO highlighted ones, get isochrones to plot for B type stars
# as well as evolutionary tracks, and also get solar radii as dotted lines in there
HRD_ISO_file = 'PARSEC_CMD_isochrone_data/test_logt_5_to_10_1_step.txt'
HRD_ISO_colors = ['#6a005f','#0900ff','#02ff00','#ff8a00','#ff0000','#930000']
HRD_iso_data = readOutCMDfile(HRD_ISO_file)
ISO_log_age = []
ISO_G = []
ISO_color = [] # GBP - GRP
# look at the stored data per subarray / timestep
for i in range(len(HRD_iso_data)):
    ISO_log_age.append(float(HRD_iso_data[i][0][2]))
    ISO_G.append([])
    ISO_color.append([])
    # during each timestep, get Gmag and color for each mass element
    for j in range(len(HRD_iso_data[i])):
        # depending on timestep, i.e. how far along time is, use a lower limit for mass to store,
        # this way, we can use the full isochrone time range, while only having them starting at the
        # main sequence, eliminating any overlap in isochrone likelihoods, eliminating double peaks
        # only do this if the mass is in the list, if its below never add and if its above, always add
        if float(HRD_iso_data[i][j][5]) > min(main_sequence_mass):
            # anything above minimum mass
            if float(HRD_iso_data[i][j][5]) >= min(main_sequence_mass) and float(HRD_iso_data[i][j][5]) <= max(main_sequence_mass):
                # in data from paper
                # get interpolated values from the paper
                ZAMS_interp_t = np.interp(float(HRD_iso_data[i][j][5]), main_sequence_mass, main_sequence_age_ZAMS)
                TAMS_interp_t = np.interp(float(HRD_iso_data[i][j][5]), main_sequence_mass, main_sequence_age_TAMS)
                #print(ZAMS_interp_t, ISO_log_age[i])
                # only add data that is above the ZAMS time, anything below we want to keep out
                # to prevent double peaking
                if ISO_log_age[i] > (ZAMS_interp_t + TAMS_interp_t)/2:
                    ISO_G[i].append(float(HRD_iso_data[i][j][28]))
                    ISO_color[i].append(float(HRD_iso_data[i][j][29]) - float(HRD_iso_data[i][j][30]))
            elif float(HRD_iso_data[i][j][5]) > max(main_sequence_mass):
                # mass above data from paper, add all isochrone data, independent of time
                ISO_G[i].append(float(HRD_iso_data[i][j][28]))
                ISO_color[i].append(float(HRD_iso_data[i][j][29]) - float(HRD_iso_data[i][j][30]))
                
        #massLimitLower = 2.1
        #massLimitUpper = 160
        #if float(HRD_iso_data[i][j][5]) > massLimitLower and float(HRD_iso_data[i][j][5]) < massLimitUpper:
        #    ISO_G[i].append(float(HRD_iso_data[i][j][28]))
        #    ISO_color[i].append(float(HRD_iso_data[i][j][29]) - float(HRD_iso_data[i][j][30]))

# plot the isochrones, and do some minor adjustments to the data
# first, remove all isochrones without any data in them
removeIndices = []
for i in range(len(ISO_log_age)):
    if len(ISO_color[i]) == 0:
        removeIndices.append(i)
# now make a new list, and only use filled arrays
HRD_ISO_log_age = []
HRD_ISO_G = []
HRD_ISO_color = [] # GBP - GRP
for i in range(len(HRD_iso_data)):
    if i not in removeIndices:
        HRD_ISO_log_age.append(ISO_log_age[i])
        HRD_ISO_G.append(ISO_G[i])
        HRD_ISO_color.append(ISO_color[i])
"""
for i in range(len(HRD_ISO_G)):
    # all isochrones above 10^8 yr have a weird datapoint at the end,
    # so just remove it
    if HRD_ISO_log_age[i] > 8:
        HRD_ISO_color[i].pop(-1)
        HRD_ISO_G[i].pop(-1)
#"""



#%%


def getXGLO_ages(isochroneMatrix, G_ABS, GBP_GRP, G_ABS_err, GBP_GRP_err):
    age = 0
    age_err = [0,0]
    return age, age_err

# now also make changes to this that it can either use just determined results, or that it can read out
# the XGLO file and get data from there

def writeMCdetails(fileName, XGLO_id, XGLO_G, XGLO_color, MC_G, MC_color, MC_ages, MC_masses, needsOverhaul=False, writeData=True):
    """
    Writes the outcomes of the Monte Carlo simulations, i.e. their ages, into a file.
    If a file does not exist, create it
    The file has a specific header;
    ['XGLO_id', 'XGLO_G', 'XGLO_color', 'MC_G', 'MC_color', 'MC_ages']
    IMPORTANT: each value has a seperate row, as this is the easiest way to reorder into an array
    If a row for an XGLO does not yet exist, create it, and add all data
    Otherwise, append data to these as extra data, not overwriting the whole row    
    If the file needs to be redone, needsOverhaul must be set to True, this will remove all rows
    """
    
    #print(XGLO_id, XGLO_G, XGLO_color, XGLO_age, MC_G, MC_color, MC_ages)
    
    # check if the file exists and read/create file
    # or if the file needs to be reset
    if not os.path.exists(f'{fileName}.csv') or needsOverhaul == True:
        # create empty file if non existant
        with open(f'{fileName}.csv', "w", newline='') as file:
            # add header
            fileHeader = ['XGLO_id', 'XGLO_abs_G [mag]', 'XGLO_color [mag]', 'MC_abs_G [mag]', 'MC_color [mag]', 'MC_age_log10 [dex]', 'MC_mass [Msol]']
            fileWriter = csv.writer(file)
            fileWriter.writerow(fileHeader)

    if writeData == True:
        # write all MC data into the file, adding onnto older data
        number_of_entries = len(MC_ages)
        with open(f'{fileName}.csv', 'a', newline='') as file:
            fileWriter = csv.writer(file)
            for i in range(len(MC_ages)):
                XGLO_new_row = ([XGLO_id, XGLO_G, XGLO_color, MC_G[i], MC_color[i], MC_ages[i], MC_masses[i]])
                #print(XGLO_new_row)
                fileWriter.writerow(XGLO_new_row)


def readMCdata(fileName, XGLO_id):
    """
    Reads the data from one XGLO from this file, providing means to recreate the age estimate
    """
    # [XGLO_id, XGLO_G, XGLO_color, MC_G, MC_color, MC_ages]
    # make arrays for storing stuff
    G_mag = []
    color_mag = []
    MC_G = []
    MC_color = []
    MC_ages = []
    MC_masses = []
    
    # read file
    with open(f'{fileName}.csv', mode = 'r') as file:
        fileReader = csv.reader(file)
        # go through each line
        i = 0
        for line in fileReader:
            # skip header
            if i > 0:
                #print(line)
                # check if it is the correct XGLO
                if line[0] == XGLO_id:
                    # correct XGLO; get data from row(s)
                    #print(line, 'y')
                    # as these values are the same in all runs, just save from the first encounter
                    if len(G_mag) == 0:
                        G_mag.append(float(line[1]))
                        color_mag.append(float(line[2]))
                    # these values differ per simulation, so save each occurrence for the XGLO
                    MC_G.append(float(line[3]))
                    MC_color.append(float(line[4]))
                    MC_ages.append(float(line[5]))
                    MC_masses.append(float(line[6]))
                    
                else:
                    # incorrect XGLO; skip
                    pass
                    #print(line, 'n')
            i += 1
                
        MC_output = [G_mag, color_mag, MC_G, MC_color, MC_ages, MC_masses]
        
    # check what rows are for the correct XGLO
    # if its not in thee, just print a text saying that
    if len(G_mag) == 0:
        print(f'The file did not contain any MC data on XGLO {XGLO_id}, try again after running simulations.')
        MC_output = None
        
    return MC_output


#%%

# alter correction method
#chosenExtinctionMethod = '2MASS'

#AVs, sAVs = changeExtinctionType(chosenExtinctionMethod)
#G_ABS_corr, G_ABS_corr_err, Gcolor_corr, Gcolor_corr_err = getCorrectedMagnitudes(AVs, sAVs)

#MC_fileName = 'MC_AgeSamples'

# using corrected photometry, replace 
# Gcolor[gaiaText][k], updatedGmag_ABS[gaiaText][k]
# with
# Gcolor_corr[gaiaText][k], G_ABS_corr[gaiaText][k]

#MC_fileName = 'MC_AgeSamples'

# choose one of the two extinction methods
def getExtinctionMCfileName(chosenExtinctionMethod):
    MC_fileName = 'MC_AgeSamples'
    if chosenExtinctionMethod == '2MASS':
        MC_fileName = 'MC_AgeSamples_correctedAV_2MASS_customAV'
        #MC_fileName = 'MC_AgeSamples_correctedAV'
    elif chosenExtinctionMethod == 'sfdmap2':
        MC_fileName = 'MC_AgeSamples_correctedAV_sfdmap2'

    # or none, and data is uncorrected
    else:
        MC_fileName == 'MC_AgeSamples'
    return MC_fileName


MC_fileName = getExtinctionMCfileName(chosenExtinctionMethod)


# and depending on corrected or uncorrected magnitudes,
# select which magnitued to use in the plot as well
def getExtinctionMags(MC_fileName, G_ABS_corr, G_ABS_corr_err, Gcolor_corr, Gcolor_corr_err):
    if MC_fileName == 'MC_AgeSamples':
        # uncorrected color-magnitude HRD
        chosen_color = Gcolor
        chosen_G_ABS = updatedGmag_ABS
        chosen_color_err = Gcolor_err
        chosen_G_ABS_err = updatedGmag_ABS_err
    else:
        # corrected color-magnitude HRD
        chosen_color = Gcolor_corr
        chosen_G_ABS = G_ABS_corr
        chosen_color_err = Gcolor_corr_err
        chosen_G_ABS_err = G_ABS_corr_err
    return chosen_color, chosen_G_ABS, chosen_color_err, chosen_G_ABS_err


chosen_color, chosen_G_ABS, chosen_color_err, chosen_G_ABS_err = getExtinctionMags(MC_fileName, G_ABS_corr, G_ABS_corr_err, Gcolor_corr, Gcolor_corr_err)

# create empty file / reset all values / empty out file
# [XGLO_id, XGLO_G, XGLO_color, XGLO_age, MC_G, MC_color, MC_ages]
#writeMCdetails(MC_fileName, '', 0.0, 0.0, [], [], [], [], True, False)

#MC_output = readMCdata(MC_fileName, '')

# add synth data and test writing and reading
#writeMCdetails(MC_fileName, 'V* EQ Pav', [4.1,1.9], 24.358, 500000, [[4,2],[3,2],[5,3],[3,3]], [24,25,23,23.5], [510000,520000,470000,487000], False)
#MC_output = readMCdata(MC_fileName, 'V* EQ Pav')
#print(MC_output)




#%%

# calculate MC samples for age estimation, and store in a file for all XGLOs

# using corrected photometry, replace 
# Gcolor[gaiaText][k], updatedGmag_ABS[gaiaText][k]
# with
# Gcolor_corr[gaiaText][k], G_ABS_corr[gaiaText][k]


"""

# get the right correction method
AVs, sAVs = changeExtinctionType(chosenExtinctionMethod)
G_ABS_corr, G_ABS_corr_err, Gcolor_corr, Gcolor_corr_err = getCorrectedMagnitudes(AVs, sAVs)
MC_fileName = getExtinctionMCfileName(chosenExtinctionMethod)
chosen_color, chosen_G_ABS, chosen_color_err, chosen_G_ABS_err = getExtinctionMags(MC_fileName, G_ABS_corr, G_ABS_corr_err, Gcolor_corr, Gcolor_corr_err)

samples = np.array([398, 220, 438, 366, 171, 355]) * len(gaiaText)
time_s = np.array([42099, 23560, 46282, 38273, 18275, 31739])
samples_p_sec = np.median(samples) / np.median(time_s)
time_to_run_hr = 5
# add an extra factor to compensate and fine tune duration
MC_age_samples = int(time_to_run_hr*3600 * samples_p_sec/len(gaiaText) * (1/1.15))#2500
print('Calculating ages through MC samples...')
print(f'Running {time_to_run_hr} hours, performing {MC_age_samples} MC isochrone samples per XGLO...')
# go through each XGLO and do MC runs for random magnitudes within error margins
start_time = time.time()
for k in range(len(gaiaText)):
    print(f'XGLO {SIMBAD_IDs[k]}...')
    MC_G = []
    MC_color = []
    MC_ages = []
    # per XGLO, make x amount of samples, and make it a comically large amount
    single_time_start = time.time()
    for j in range(MC_age_samples):
        # make a random choice nside the 1-sigma error of abs G and GBP-GRP bands
        rand_1 = stats.norm.ppf(np.random.random())
        rand_2 = stats.norm.ppf(np.random.random())
        
        # get randomised values
        #G_ABS_MC = np.array(updatedGmag_ABS[gaiaText][k]) + updatedGmag_ABS_err[gaiaText][k] * rand_1
        #G_color_MC = np.array(Gcolor[gaiaText][k]) + Gcolor_err[gaiaText][k] * rand_2
        
        # get randomised values
        G_ABS_MC = np.array(G_ABS_corr[gaiaText][k]) + G_ABS_corr_err[gaiaText][k] * rand_1
        G_color_MC = np.array(Gcolor_corr[gaiaText][k]) + Gcolor_corr_err[gaiaText][k] * rand_2
        
        # now run a Monte-Carlo sample through the pipeline
        #age_MC, mass_MC = determineAgePlusMass(isoMatrix, G_ABS_MC, G_color_MC)
        age_MC = anotherAgeWay(ISOdata_ageCalc, G_ABS_MC, G_color_MC)
        
        # store the data and perform final MC sample check for validity
        # ONLY IF its physicaly acceptable, i.e. above 0 and below 10.5
        if age_MC > 0 and age_MC < 10.5:
            MC_ages.append(age_MC)
            MC_G.append(G_ABS_MC)
            MC_color.append(G_color_MC)
    
    # now that all samples of the regarding XGLO have been run, do analysis on the distribution
    ae, loce, scalee = stats.skewnorm.fit(MC_ages)
    oneSigmaFraction = 0.6826894921
    twoSigmaFraction = 0.9544997361
    threeSigmaFraction = 0.9973002039
    sigmas = np.array([oneSigmaFraction, twoSigmaFraction, threeSigmaFraction])
    lowerErr = 0.5-(sigmas[0]/2)
    upperErr = 0.5+(sigmas[0]/2)
    age_skewNormErrors = stats.skewnorm.ppf([lowerErr, upperErr], ae, loce, scalee)
    
    age_range = (max(MC_ages) - min(MC_ages))
    skewedNorm_x = np.linspace(min(MC_ages) - 0.1*age_range, max(MC_ages) + 0.1*age_range, 100)
    skewedNorm_y = stats.skewnorm.pdf(skewedNorm_x, ae, loce, scalee)
    #print(ae, loce, scalee)
    #print(stats.skewnorm.median(ae, loce, scalee), skewedNorm_x[np.argmax(skewedNorm_y)])
    
    # now determine age and uncertainty based on this fit
    probAge = stats.skewnorm.median(ae, loce, scalee)
    MC_ages_err = np.abs(np.array(age_skewNormErrors) - probAge)
    
    # also, as the pdf has a total area of 1,
    # find a factor to normalise this to plot over the histogram,
    # which is either dividing the histogram to get a total area of 1, or
    # multiplying the pdf to get the same area as the histogram, which I'll pick
    normFactor = np.sum((np.histogram(MC_ages, bins=42)[1][1:] - np.histogram(MC_ages, bins=42)[1][:-1]) * np.histogram(MC_ages, bins=42)[0])
    plt.plot(skewedNorm_x, skewedNorm_y * normFactor, c='r', linewidth=1, zorder=3)
    plt.fill_between(skewedNorm_x, skewedNorm_y * normFactor, color='r', alpha=0.2, zorder=3)
    
    plt.axvline(age_skewNormErrors[0], color='k', linestyle='dotted', linewidth=1, zorder=5)
    plt.axvline(age_skewNormErrors[1], color='k', linestyle='dotted', linewidth=1, zorder=5)
    plt.axvline(probAge, color='b', linestyle='dashed', linewidth=1, zorder=5)

    #plt.title(f'{SIMBAD_IDs[k]} isochrone fitted age, {len(MC_ages)} MC samples')
    plt.hist(MC_ages, bins=42)
    plt.xlabel('Isochrone age [log$_{10}$ (t/yr)]')
    plt.show()
    
    # and store all ages and data in the dedicated MC file
    #writeMCdetails(MC_fileName, f'{SIMBAD_IDs[k]}', updatedGmag_ABS[gaiaText][k], Gcolor[gaiaText][k], MC_G, MC_color, MC_ages, False)
    writeMCdetails(MC_fileName, f'{SIMBAD_IDs[k]}', G_ABS_corr[gaiaText][k], Gcolor_corr[gaiaText][k], MC_G, MC_color, MC_ages, False)
    
    single_time_end = time.time()
    print(f'{round(single_time_end - single_time_start)} seconds for XGLO {k+1} out of {len(gaiaText)}, {len(MC_ages)} samples...')

end_time = time.time()

print(f'Took {round(end_time - start_time)} seconds in total, {round((end_time - start_time)/3600,2)}hours...')

#"""

#%%


"""


# now print and plot all gathered data
XGLO_ages = []
XGLO_ages_err = [] # will need upper and lower error, not just std

print('Plotting all data, calculating ages and errors...')
for k in range(len(gaiaText)):
    MC_output = readMCdata(MC_fileName, f'{SIMBAD_IDs[k]}')
    
    # check if theres any data to begin with
    if len(MC_output[0]) > 0:
        MC_G = MC_output[2]
        MC_color = MC_output[3]
        MC_ages = MC_output[4]
        MC_masses = MC_output[5]
        #print(MC_G, MC_color, MC_ages)
        
        # now that all samples of the regarding XGLO have been run, do analysis on the distribution
        # and figure out if its best o use 1 sigma, or just 3 sigma 100% certainty interval
        ae, loce, scalee = stats.skewnorm.fit(MC_ages)
        oneSigmaFraction = 0.6826894921
        twoSigmaFraction = 0.9544997361
        threeSigmaFraction = 0.9973002039
        sigmas = np.array([oneSigmaFraction, twoSigmaFraction, threeSigmaFraction])
        lowerErr = 0.5-(sigmas[0]/2)
        upperErr = 0.5+(sigmas[0]/2)
        age_skewNormErrors = stats.skewnorm.ppf([lowerErr, upperErr], ae, loce, scalee)
        
        age_range = (max(MC_ages) - min(MC_ages))
        skewedNorm_x = np.linspace(min(MC_ages) - 0.1*age_range, max(MC_ages) + 0.1*age_range, 100)
        skewedNorm_y = stats.skewnorm.pdf(skewedNorm_x, ae, loce, scalee)
        
        # now determine age and uncertainty based on this fit
        probAge = stats.skewnorm.median(ae, loce, scalee)
        MC_ages_err = np.abs(np.array(age_skewNormErrors) - probAge)
        
        # save data, which is done using all available data now, not from just 1 run
        XGLO_ages.append(probAge)
        XGLO_ages_err.append(MC_ages_err)
        
        # also, as the pdf has a total area of 1,
        # find a factor to normalise this to plot over the histogram,
        # which is either dividing the histogram to get a total area of 1, or
        # multiplying the pdf to get the same area as the histogram, which I'll pick
        normFactor = np.sum((np.histogram(MC_ages, bins=42)[1][1:] - np.histogram(MC_ages, bins=42)[1][:-1]) * np.histogram(MC_ages, bins=42)[0])
        plt.plot(skewedNorm_x, skewedNorm_y * normFactor, c='r', linewidth=1, zorder=3)
        plt.fill_between(skewedNorm_x, skewedNorm_y * normFactor, color='r', alpha=0.2, zorder=3)
        
        plt.axvline(age_skewNormErrors[0], color='k', linestyle='dotted', linewidth=1, zorder=5)
        plt.axvline(age_skewNormErrors[1], color='k', linestyle='dotted', linewidth=1, zorder=5)
        plt.axvline(probAge, color='b', linestyle='dashed', linewidth=1, zorder=5)
    
        #plt.title(f'{SIMBAD_IDs[k]} isochrone fitted age, {len(MC_ages)} MC samples')
        plt.hist(MC_ages, bins=42)
        plt.xlabel('Isochrone age [log$_{10}$ (t/yr)]')
        XGLO_write_id = SIMBAD_IDs[k].replace('*','')
        if MC_fileName == 'MC_AgeSamples':
            plt.savefig(f'Figures/candidateFinder/ageEstimations/uncorrected/{XGLO_write_id}.png')
        else:
            plt.savefig(f'Figures/candidateFinder/ageEstimations/corrected/{XGLO_write_id}.png')
        plt.show()
        
        
        # also show which XGLO is being calculated by highlighting it in a HRD
        fig, ax = plt.subplots()
        #plt.subplots_adjust(top=0.2)
        # make gaia HRD, and plot found OB stars on top
        #plt.title(f'HRD, {SIMBAD_IDs[k]} highlighted\nType {specTypeManual[k]}, {round(10**probAge/1000000,2)} Myr')
        # make custom dots for legend use only
        plt.scatter(-3,0, c='r', label='ALS III stars', s=5)
        plt.scatter(-3,0, c='yellow', edgecolor='k', linewidth=0.1, label='XGLOs', s=5)
        plt.plot([-3,-3], [0,0], c='cyan', label='Isochrones', linewidth=1)
        plt.xlim(-1.5,5.4)
        plt.ylim(14,-9.1)
        plt.xlabel(r'$G_{BP} - G_{RP}$')
        plt.ylabel(r'$G_{abs}$')
    

        
        # show current XGLO (highlight)
        #plt.scatter(Gcolor[gaiaText][k], updatedGmag_ABS[gaiaText][k], edgecolor='k', linewidth=0.75, s=5, c='yellow', zorder=100)
        #plt.errorbar(topGcolor[k], topG[k], xerr=topGcolor_err[k], yerr=topG_err[k], c='k', fmt='o', markersize=0, capsize=0.5, capthick=0.5, elinewidth=0.5, zorder=70)
        
        #plt.scatter(Gcolor, updatedGmag_ABS, c='r', s=1, edgecolor='none')
        #plt.errorbar(topGcolor, topG, xerr=topGcolor_err, yerr=topG_err, c='yellow', fmt='o', markersize=0, capsize=0.3, capthick=0.3, elinewidth=0.3, zorder=50)
        #plt.scatter(topGcolor, topG, c='yellow', s=2, linewidth=0.001)
        
        # now with corrected AVs
        plt.scatter(chosen_color[gaiaText][k], chosen_G_ABS[gaiaText][k], edgecolor='k', linewidth=0.75, s=5, c='yellow', zorder=100)
        plt.errorbar(chosen_color[gaiaText][k], chosen_G_ABS[gaiaText][k], xerr=chosen_color_err[gaiaText][k], yerr=chosen_G_ABS_err[gaiaText][k], c='k', fmt='o', markersize=0, capsize=0.5, capthick=0.5, elinewidth=0.5, zorder=70)
        
        plt.scatter(chosen_color, chosen_G_ABS, c='r', s=1, edgecolor='none')
        plt.errorbar(chosen_color[gaiaText], chosen_G_ABS[gaiaText], xerr=chosen_color_err[gaiaText], yerr=chosen_G_ABS_err[gaiaText], c='yellow', fmt='o', markersize=0, capsize=0.3, capthick=0.3, elinewidth=0.3, zorder=50)
        plt.scatter(chosen_color[gaiaText], chosen_G_ABS[gaiaText], c='yellow', s=2, linewidth=0.001)
        
        
        #for i in range(len(gaiaNames)):
        #    plt.text(topGcolor[i], topG[i], f'   {distLabel} = {round(z_names[i]/1000, 3)}kpc, {errLabel} = {round(gaiaErr[i])}', c='w', fontsize=4)
    
    
    


        # isochrones:
        for i in range(len(ISO_G_plot)):
            # all isochrones above 10^8 yr have a weird datapoint at the end,
            # so just remove it
            #if ISO_log_age[i] > 8:
            #    ISO_color[i].pop(-1)
            #    ISO_G[i].pop(-1)
            colorValue = f'{int(np.round(9 * (i/len(ISO_G_plot))))}'
            ageColor = colorValue + colorValue
            ax.plot(ISO_color_plot[i], ISO_G_plot[i], linewidth=0.42, c=f'cyan', zorder=10)
            #ax.text(ISO_color[i][0], ISO_G[i][0], f'{int((10**ISO_log_age[i]/1000000))} Myr', fontsize=3)
        # and the corresponding text
        ax.text(-0.95,-7.76, '1 Myr', fontsize=6)
        ax.text(1.9,-7.6, '10 Myr', fontsize=6)
        ax.text(2.05,-5.4, '40 Myr', fontsize=6)
        ax.text(2.31,-4.55, '100 Myr', fontsize=6)
        ax.text(2.5,-3.4, '500 Myr', fontsize=6)
        ax.text(2.85,-2.05, '1 Gyr', fontsize=6)
        ax.text(3.3,-1.25, '5 Gyr', fontsize=6)
        
        
        # for isochrone text, think of something, either text halfway the array so it shows up in the middle
        # or maybe just different colors and seperate in the legend
        
        # add extinction tracks, 20kK and 10kK
        # from ALS III paper, https://arxiv.org/pdf/2508.14875
        # 20 kK
        #ax.plot([-0.62, 1.18, 2.4, 3.4, 4.45],[-1.3, 1.5, 3.65, 5.5, 7.4], linestyle='dashed', color='b', linewidth=0.5)
        #ax.plot([-0.360,1.186,2.406,3.465,4.476],[-1.27,1.470,3.690,5.588,7.326], linestyle='dashed', color='b',marker='o',ms=2, mfc='white',mew=0.7, mec='k', linewidth=1, zorder=70)
        ax.plot(color_red_20kK,G_red_20kK, linestyle='dashed', color='b',marker='o',ms=2, mfc='white',mew=0.7, mec='k', linewidth=1, zorder=72)
        ax.text(2.1,2.95,'20 kK Extinction track', fontsize=6, rotation=-28, horizontalalignment='center', verticalalignment='center')
        # 10 kK
        #ax.plot([-0.05, 1.4, 2.58, 3.61, 4.65],[1.4, 4, 6.1, 8, 9.8], linestyle='dashed', color='darkturquoise', linewidth=0.5)
        #ax.plot([-0.056,1.403,2.591,3.650,4.669],[1.324,3.957,6.123,8.008,9.706], linestyle='dashed', color='darkturquoise',marker='o',ms=2, mfc='white',mew=0.7, mec='k', linewidth=1, zorder=70)
        ax.plot(color_red_10kK,G_red_10kK, linestyle='dashed', color='darkturquoise',marker='o',ms=2, mfc='white',mew=0.7, mec='k', linewidth=1, zorder=70)
        ax.text(2.4,5.55,'10 kK Extinction track', fontsize=6, rotation=-28, horizontalalignment='center', verticalalignment='center')

        ax.plot([-0.560,-0.560,-0.429,-0.273,-0.153,0.000,0.400,0.621,0.832,1.047,1.287,1.422,1.585,1.774,1.843,2.018,2.349],[-5.842,-3.703,-1.939,-0.414,0.709,1.618,2.807,3.610,4.666,5.588,6.484,7.059,7.888,9.037,9.572,10.521,11.698], color='k', linewidth=0.7, zorder=50)
        ax.text(1.98,11.1,'ZAMS', fontsize=6, rotation=-45)


        # add secondary axes;
        # Y: M_G, L_L_sol
        # X: G_BP-G_RP, T_eff, (stellar type (optional))
        #secax_x = ax.secondary_xaxis('top', functions=(CtoT, TtoC))
        #secax_x.set_xlabel(r'T$_{eff}$ $[K]$')
        #secax_x.set_xticks([3000, 4000, 30000], [3000, 4000, 30000], size=7)


        #secax_y = ax.secondary_yaxis('right', functions=(MtoL, LtoM))
        #secax_y.set_ylabel(r'$L/L_{\odot}$')
        #secax_y.set_yticks([0.0001, 0.01, 1, 100, 10000], [r'10$^{-4}$', r'10$^{-2}$', r'10$^{0}$', r'10$^{2}$', r'10$^{4}$'], size=7)

        # make background darker to get a better contrast
        ax.set_facecolor("gray")
        ax.set_aspect(1/3.66666666)

        # add vertical lines for Teffs / GAIA colors for spectral class seperation
        # and letters of the spectral classes
        transitionColors = [-0.45, 0.0, 0.3, 0.65, 0.95, 1.55]
        specClassColors = [-0.6,-0.225, 0.15, 0.475, 0.8, 1.25, 1.9]
        specClasses = ['O', 'B', 'A', 'F', 'G', 'K', 'M']
        ax.vlines(transitionColors, ymin=-8.6, ymax=16.5, color='k', linestyle='--', linewidth=0.2)
        for i in range(len(specClasses)):
            ax.text(specClassColors[i],14, f'{specClasses[i]}', fontsize=4, ha="center", va="center")

        plt.xticks([-1,0,1,2,3,4,5],[-1,0,1,2,3,4,5], size=7)
        plt.yticks([-7.5,-5,-2.5,0,2.5,5,7.5,10,12.5,15], [-7.5,-5,-2.5,0,2.5,5,7.5,10,12.5,15], size=7)
        plt.grid(which='major', color='white', linestyle=':',alpha=0.5, linewidth=0.3)
        plt.grid(which='minor', color='white', linestyle=':', alpha=0.3, linewidth=0.2)
        plt.minorticks_on()
        plt.legend(loc='upper right', fontsize=7)
        plt.tight_layout()
        XGLO_write_id = SIMBAD_IDs[k].replace('*','')
        if MC_fileName == 'MC_AgeSamples':
            plt.savefig(f'Figures/candidateFinder/ageEstimations/uncorrected/{XGLO_write_id}_HRD.png', bbox_inches='tight', dpi=400)
        else:
            plt.savefig(f'Figures/candidateFinder/ageEstimations/corrected/{XGLO_write_id}_HRD.png', bbox_inches='tight', dpi=400)
        plt.show()
        
        # save probable (median) age and upper and lower error estimates
        print(f'XGLO {SIMBAD_IDs[k]} ({specTypeManual[k]}); {round(10**probAge/1000000,2)} +{round((10**(probAge+MC_ages_err[1]) - 10**probAge)/1000000,2)} -{round(np.abs(10**(probAge-MC_ages_err[0]) - 10**probAge)/1000000,2)} Myr | log {round(probAge,2)} +{round(MC_ages_err[1],2)} -{round(MC_ages_err[0],2)} dex')
    else:
        print(f'XGLO {SIMBAD_IDs[k]} does not yet have any MC age estimation data saved...')

#"""


#%%

# define and call function for determining ages
# works for both correction methods
def determineXGLOages(MC_fileName, plotIndividuals):
    XGLO_ages = []
    XGLO_ages_err = [] # will need upper and lower error, not just std
    XGLO_masses = []
    XGLO_masses_err = [] # will need upper and lower error, not just std
    MC_sampleSize = []
    print('Plotting all data, calculating ages and errors...')
    for k in range(len(gaiaText)):
        MC_output = readMCdata(MC_fileName, f'{SIMBAD_IDs[k]}')
        
        # save sample amount to show and compare
        MC_sampleSize.append(len(MC_output[4]))
        
        # check if theres any data to begin with
        if len(MC_output[0]) > 0:
            MC_G = MC_output[2]
            MC_color = MC_output[3]
            MC_ages = MC_output[4]
            MC_masses = MC_output[5]
            #print(MC_G, MC_color, MC_ages)
            
            # now that all samples of the regarding XGLO have been run, do analysis on the distribution
            # and figure out if its best o use 1 sigma, or just 3 sigma 100% certainty interval
            #ae, loce, scalee = stats.skewnorm.fit(MC_ages)
            
            # and as per Jorgensen & Lindegren (2005), use the mode as most likely age, and use that as initial
            # parameter for location to get the best fit
            age_mode, mode_count = stats.mode(MC_ages)
            ae, loce, scalee = stats.skewnorm.fit(MC_ages)#, floc=age_mode, fscale=0.3)
            oneSigmaFraction = 0.6826894921
            twoSigmaFraction = 0.9544997361
            threeSigmaFraction = 0.9973002039
            sigmas = np.array([oneSigmaFraction, twoSigmaFraction, threeSigmaFraction])
            lowerErr = 0.5-(sigmas[0]/2)
            upperErr = 0.5+(sigmas[0]/2)
            age_skewNormErrors = stats.skewnorm.ppf([lowerErr, upperErr], ae, loce, scalee)
            
            age_range = (max(MC_ages) - min(MC_ages))
            skewedNorm_x = np.linspace(min(MC_ages) - 0.1*age_range, max(MC_ages) + 0.1*age_range, 100)
            skewedNorm_y = stats.skewnorm.pdf(skewedNorm_x, ae, loce, scalee)
            
            normFactor = np.sum((np.histogram(MC_ages, bins=42)[1][1:] - np.histogram(MC_ages, bins=42)[1][:-1]) * np.histogram(MC_ages, bins=42)[0])
            #plt.plot(skewedNorm_x, skewedNorm_y * normFactor, c='r', linewidth=1, zorder=3)
            #plt.hist(MC_ages,bins=42)

            # now determine age and uncertainty based on this fit
            probAge = stats.skewnorm.median(ae, loce, scalee)#np.median(MC_ages)
            MC_ages_err = np.abs(np.array(age_skewNormErrors) - probAge)#np.array([-np.std(MC_ages), np.std(MC_ages)])
            
            # and now for mass
            ae, loce, scalee = stats.skewnorm.fit(MC_masses)
            mass_skewNormErrors = stats.skewnorm.ppf([lowerErr, upperErr], ae, loce, scalee)
            
            # now determine age and uncertainty based on statistics
            probMass = np.median(MC_masses)#stats.skewnorm.median(ae, loce, scalee)
            MC_masses_err = np.abs(np.array(mass_skewNormErrors) - probMass)#np.array([-np.std(MC_masses), np.std(MC_masses)])
            
            # save data, which is done using all available data now, not from just 1 run
            XGLO_ages.append(probAge)
            XGLO_ages_err.append(MC_ages_err)
            
            XGLO_masses.append(probMass)
            XGLO_masses_err.append(MC_masses_err)
            
            #plt.axvline(probAge, color='k', linewidth=1, linestyle='dashed')
            #plt.axvline(age_mode, color='r', linewidth=1, linestyle='dashed')
            #plt.axvline(np.median(MC_ages), color='g', linewidth=1, linestyle='dashed')
            #plt.axvline(np.median(MC_ages) - np.std(MC_ages), color='g', linestyle=':', linewidth=1, zorder=5)
            #plt.axvline(np.median(MC_ages) + np.std(MC_ages), color='g', linestyle=':', linewidth=1, zorder=5)
            #plt.axvline(age_skewNormErrors[0], color='k', linestyle=':', linewidth=1, zorder=5)
            #plt.axvline(age_skewNormErrors[1], color='k', linestyle=':', linewidth=1, zorder=5)
            #plt.show()
            
            if plotIndividuals == True:
                plt.hist(np.array(MC_ages),bins=42)
                plt.axvline(probAge, color='k', linewidth=1, linestyle='dashed')
                plt.axvline(age_skewNormErrors[0], color='k', linestyle=':', linewidth=1, zorder=5)
                plt.axvline(age_skewNormErrors[1], color='k', linestyle=':', linewidth=1, zorder=5)
                # if there is a BONNSAI counterpart, show this as well
                # and as ages are saved as Myr, dont forget to first convert to log10, and add 6 to get yr to Myr
                if np.isnan(np.array(BONNSAI_ages[k])) == False:
                    plt.axvline(np.log10(BONNSAI_ages[k])+6, color='r', linewidth=1, linestyle='dashed')
                    plt.axvline(np.log10(BONNSAI_ages[k]-BONNSAI_ages_err[k][0])+6, color='r', linestyle=':', linewidth=1, zorder=5)
                    plt.axvline(np.log10(BONNSAI_ages[k]+BONNSAI_ages_err[k][1])+6, color='r', linestyle=':', linewidth=1, zorder=5)
                plt.title(f'{SIMBAD_IDs[k]} age [dex]')
                plt.show()
                
                plt.hist(10**np.array(MC_ages)/(10**6),bins=42)
                plt.axvline(10**probAge/(10**6), color='k', linewidth=1, linestyle='dashed')
                plt.axvline(10**(age_skewNormErrors[0])/(10**6), color='k', linestyle=':', linewidth=1, zorder=5)
                plt.axvline(10**(age_skewNormErrors[1])/(10**6), color='k', linestyle=':', linewidth=1, zorder=5)
                if np.isnan(np.array(BONNSAI_ages[k])) == False:
                    plt.axvline(BONNSAI_ages[k], color='r', linewidth=1, linestyle='dashed')
                    plt.axvline(BONNSAI_ages[k]-BONNSAI_ages_err[k][0], color='r', linestyle=':', linewidth=1, zorder=5)
                    plt.axvline(BONNSAI_ages[k]+BONNSAI_ages_err[k][1], color='r', linestyle=':', linewidth=1, zorder=5)
                plt.title(f'{SIMBAD_IDs[k]} age [Myr]')
                plt.show()
                
                #plt.hist(MC_masses, bins=42)
                #plt.axvline(probMass, color='k', linewidth=1, linestyle='dashed')
                #plt.axvline(mass_skewNormErrors[0], color='k', linestyle=':', linewidth=1, zorder=5)
                #plt.axvline(mass_skewNormErrors[1], color='k', linestyle=':', linewidth=1, zorder=5)
                #plt.title(f'{SIMBAD_IDs[k]} mass [Msol]')
                #plt.show()
            
            
            # save probable (median) age and upper and lower error estimates
            print(f'XGLO {SIMBAD_IDs[k]} ({specTypeManual[k]}); {round(10**probAge/1000000,2)} +{round((10**(probAge+MC_ages_err[1]) - 10**probAge)/1000000,2)} -{round(np.abs(10**(probAge-MC_ages_err[0]) - 10**probAge)/1000000,2)} Myr | log {round(probAge,2)} +{round(MC_ages_err[1],2)} -{round(MC_ages_err[0],2)} dex')
            print(f'Mass: {probMass} +{round((MC_masses_err[1]),2)} -{round((MC_masses_err[0]),2)} Msol')
        else:
            print(f'XGLO {SIMBAD_IDs[k]} does not yet have any MC age estimation data saved...')
    # and plot a histogram of all determined ages
    plottedAgesMyr = (10**np.array(XGLO_ages)) / 10**6
    
    plt.title(f'{MC_fileName}\nAge sample amount: {np.median(MC_sampleSize)}')
    plt.hist(plottedAgesMyr, bins=42)
    plt.show()
    
    plt.title(f'{MC_fileName}\nMass sample amount: {np.median(MC_sampleSize)}')
    plt.hist(XGLO_masses, bins=42)
    plt.show()
    
    return XGLO_ages, XGLO_ages_err, XGLO_masses, XGLO_masses_err


def getAdditionalXGLOages(chosenExtinctionMethod, time_to_run_hr):
    # get the right correction method
    AVs, sAVs = changeExtinctionType(chosenExtinctionMethod)
    G_ABS_corr, G_ABS_corr_err, Gcolor_corr, Gcolor_corr_err = getCorrectedMagnitudes(AVs, sAVs)
    MC_fileName = getExtinctionMCfileName(chosenExtinctionMethod)
    chosen_color, chosen_G_ABS, chosen_color_err, chosen_G_ABS_err = getExtinctionMags(MC_fileName, G_ABS_corr, G_ABS_corr_err, Gcolor_corr, Gcolor_corr_err)

    #print(chosenExtinctionMethod, AVs[gaiaText][0], MC_fileName, chosen_G_ABS[gaiaText][0])

    samples = np.array([398, 220, 438, 366, 171, 355]) * len(gaiaText)
    time_s = np.array([42099, 23560, 46282, 38273, 18275, 31739])
    samples_p_sec = np.median(samples) / np.median(time_s)
    
    # add an extra factor to compensate and fine tune duration
    MC_age_samples = int(time_to_run_hr*3600 * samples_p_sec/len(gaiaText) * (1/1.15))#2500
    print('Calculating ages through MC samples...')
    print(f'Running {time_to_run_hr} hours, performing {MC_age_samples} MC isochrone samples per XGLO...')
    # go through each XGLO and do MC runs for random magnitudes within error margins
    start_time = time.time()
    for k in range(len(gaiaText)):
    #for k in range(44,len(gaiaText)):
        print(f'XGLO {SIMBAD_IDs[k]}...')
        MC_G = []
        MC_color = []
        MC_ages = []
        MC_masses = []
        # per XGLO, make x amount of samples, and make it a comically large amount
        single_time_start = time.time()
        for j in range(MC_age_samples):
            # make a random choice nside the 1-sigma error of abs G and GBP-GRP bands
            rand_1 = stats.norm.ppf(np.random.random())
            rand_2 = stats.norm.ppf(np.random.random())
            
            # get randomised values
            #G_ABS_MC = np.array(updatedGmag_ABS[gaiaText][k]) + updatedGmag_ABS_err[gaiaText][k] * rand_1
            #G_color_MC = np.array(Gcolor[gaiaText][k]) + Gcolor_err[gaiaText][k] * rand_2
            
            # get randomised values
            G_ABS_MC = np.array(chosen_G_ABS[gaiaText][k]) + chosen_G_ABS_err[gaiaText][k] * rand_1
            G_color_MC = np.array(chosen_color[gaiaText][k]) + chosen_color_err[gaiaText][k] * rand_2
            
            #print(G_ABS_corr[gaiaText][k], G_ABS_corr_err[gaiaText][k], Gcolor_corr[gaiaText][k], Gcolor_corr_err[gaiaText][k])
            #print(rand_1, rand_2)
            
            # now run a Monte-Carlo sample through the pipeline
            #age_MC, mass_MC = determineAgePlusMass(isoMatrix, G_ABS_MC, G_color_MC)
            age_MC, mass_MC = anotherAgeWay(ISOdata_ageCalc, G_ABS_MC, G_color_MC)
            
            # store the data and perform final MC sample check for validity
            # ONLY IF its physicaly acceptable, i.e. above 0 and below 10.0452
            if age_MC > 0 and age_MC < 10.044:
                MC_ages.append(age_MC)
                MC_masses.append(mass_MC)
                MC_G.append(G_ABS_MC)
                MC_color.append(G_color_MC)
        
        # now that all samples of the regarding XGLO have been run, do analysis on the distribution
        ae, loce, scalee = stats.skewnorm.fit(MC_ages)
        oneSigmaFraction = 0.6826894921
        twoSigmaFraction = 0.9544997361
        threeSigmaFraction = 0.9973002039
        sigmas = np.array([oneSigmaFraction, twoSigmaFraction, threeSigmaFraction])
        lowerErr = 0.5-(sigmas[0]/2)
        upperErr = 0.5+(sigmas[0]/2)
        age_skewNormErrors = stats.skewnorm.ppf([lowerErr, upperErr], ae, loce, scalee)
        
        age_range = (max(MC_ages) - min(MC_ages))
        skewedNorm_x = np.linspace(min(MC_ages) - 0.1*age_range, max(MC_ages) + 0.1*age_range, 100)
        skewedNorm_y = stats.skewnorm.pdf(skewedNorm_x, ae, loce, scalee)
        #print(ae, loce, scalee)
        #print(stats.skewnorm.median(ae, loce, scalee), skewedNorm_x[np.argmax(skewedNorm_y)])
        
        # now determine age and uncertainty based on this fit
        probAge = stats.skewnorm.median(ae, loce, scalee)
        MC_ages_err = np.abs(np.array(age_skewNormErrors) - probAge)
        
        # and store all ages and data in the dedicated MC file
        #writeMCdetails(MC_fileName, f'{SIMBAD_IDs[k]}', updatedGmag_ABS[gaiaText][k], Gcolor[gaiaText][k], MC_G, MC_color, MC_ages, False)
        writeMCdetails(MC_fileName, f'{SIMBAD_IDs[k]}', chosen_G_ABS[gaiaText][k], chosen_color[gaiaText][k], MC_G, MC_color, MC_ages, MC_masses, False)
        
        # and plot a simple histogram of all calculated samples this run
        hist_y, hist_x, _ = plt.hist(MC_ages)
        plt.vlines(probAge, ymin=0,ymax=max(hist_y), color='k', linewidth=1, linestyle='dashed')
        plt.show()
        
        #plt.hist((10**np.array(MC_ages))/(10**6))
        #plt.show()
        
        single_time_end = time.time()
        print(f'{round(single_time_end - single_time_start)} seconds for XGLO {k+1} out of {len(gaiaText)}, {len(MC_ages)} samples...')

    end_time = time.time()

    print(f'Took {round(end_time - start_time)} seconds in total, {round((end_time - start_time)/3600,2)}hours...')
    
    return round(end_time - start_time)


# combine everything to make a single function to do all the work

def getXGLOages(chosenExtinctionMethodstr, plotIndividuals=False):
    AVs, sAVs = changeExtinctionType(chosenExtinctionMethodstr)
    G_ABS_corr, G_ABS_corr_err, Gcolor_corr, Gcolor_corr_err = getCorrectedMagnitudes(AVs, sAVs)
    MC_fileName = getExtinctionMCfileName(chosenExtinctionMethodstr)
    chosen_color, chosen_G_ABS, chosen_color_err, chosen_G_ABS_err = getExtinctionMags(MC_fileName, G_ABS_corr, G_ABS_corr_err, Gcolor_corr, Gcolor_corr_err)
    XGLO_ages, XGLO_ages_err, XGLO_masses, XGLO_masses_err = determineXGLOages(MC_fileName, plotIndividuals)
    # also make a plot setting out values with errors of AV and age, seeing if there is a correlation between increase
    
    return XGLO_ages, XGLO_ages_err, XGLO_masses, XGLO_masses_err


#%%

# also make a plot of how the value of age and the error changes over the amount of samples,
# see if theres a decline in error
"""
# pick  a random XGLO to test, maybe just do the first, i.e. XGLO 10
for j in range(len(gaiaText)):
    MC_output_test = readMCdata(getExtinctionMCfileName('2MASS'), f'{SIMBAD_IDs[j]}')
    
    # check if theres any data to begin with
    if len(MC_output_test[4]) > 5:
        MC_ages_test = MC_output_test[4]
        MC_masses_test = MC_output_test[5]
    
    #plt.hist(MC_ages_test, bins=42)
    #plt.show()
    
    # now iterate over and get stats, starting from 5 samples onward
    for i in range(5,len(MC_ages_test)):
        MC_samples_used = MC_ages_test[:i]
        ae_test, loce_test, scalee_test = stats.skewnorm.fit(MC_samples_used)
        oneSigmaFraction = 0.6826894921
        twoSigmaFraction = 0.9544997361
        threeSigmaFraction = 0.9973002039
        sigmas = np.array([oneSigmaFraction, twoSigmaFraction, threeSigmaFraction])
        lowerErr = 0.5-(sigmas[0]/2)
        upperErr = 0.5+(sigmas[0]/2)
        age_test_skewNormErrors = stats.skewnorm.ppf([lowerErr, upperErr], ae_test, loce_test, scalee_test)
        
        # now determine age and uncertainty based on this fit
        probAge_test = stats.skewnorm.median(ae_test, loce_test, scalee_test)
        MC_ages_err = np.abs(np.array(age_test_skewNormErrors) - probAge_test)
        
        # now compare two methods; fitting a skewed normal to the data and just relying on numpy statistics
        plt.scatter(i, probAge_test, s=10, c='k')
        plt.errorbar(i, probAge_test, yerr=(MC_ages_err[0]**2 + MC_ages_err[1]**2)**0.5, c='k', fmt='o', markersize=0, capsize=0.5, capthick=0.5, elinewidth=0.5)
        plt.scatter(i, np.median(MC_samples_used), s=10, c='r')
        plt.errorbar(i, np.median(MC_samples_used), yerr=np.std(MC_samples_used), c='r', fmt='o', markersize=0, capsize=0.2, capthick=0.2, elinewidth=0.2)
    plt.xlabel('MC sample iterations')
    plt.ylabel('age [dex]')
    plt.show()
#"""

#%%

# create/empty csv file
#writeMCdetails(MC_fileName, '', 0.0, 0.0, [], [], [], [], True, False)

# and clear all files
#writeMCdetails(getExtinctionMCfileName('2MASS'), '', 0.0, 0.0, [], [], [], [], True, False)
#writeMCdetails(getExtinctionMCfileName('sfdmap2'), '', 0.0, 0.0, [], [], [], [], True, False)
#writeMCdetails(getExtinctionMCfileName('other'), '', 0.0, 0.0, [], [], [], [], True, False)

#%%
# add extra samples if needed:
simHours = 6
#getAdditionalXGLOages(chosenExtinctionMethod, simHours)

# and again for all files
getAdditionalXGLOages('2MASS', simHours)
getAdditionalXGLOages('sfdmap2', simHours)
#getAdditionalXGLOages('other', simHours)


#%%

# for 2MASS NIR method
XGLO_NIR_ages, XGLO_NIR_ages_err, XGLO_NIR_masses, XGLO_NIR_masses_err = getXGLOages('2MASS')#, plotIndividuals=True)

# sfdmap2 dustmap method
XGLO_dustmap_ages, XGLO_dustmap_ages_err, XGLO_dustmap_masses, XGLO_dustmap_masses_err= getXGLOages('sfdmap2')


# and now also the used one
AVs, sAVs = changeExtinctionType(chosenExtinctionMethod)
G_ABS_corr, G_ABS_corr_err, Gcolor_corr, Gcolor_corr_err = getCorrectedMagnitudes(AVs, sAVs)
MC_fileName = getExtinctionMCfileName(chosenExtinctionMethod)
chosen_color, chosen_G_ABS, chosen_color_err, chosen_G_ABS_err = getExtinctionMags(MC_fileName, G_ABS_corr, G_ABS_corr_err, Gcolor_corr, Gcolor_corr_err)
XGLO_ages, XGLO_ages_err, XGLO_masses, XGLO_masses_err = getXGLOages(chosenExtinctionMethod)


#%%


# now make an HRD of all XGLOs, color coded to their estimated ages

fig, ax = plt.subplots()
#plt.subplots_adjust(top=0.2)
# make gaia HRD, and plot found OB stars on top
#plt.title(f'XGLO HRD with isochrone ages')
# make custom dots for legend use only
plt.scatter(-3,0, c='m', label='ALS III stars', s=5)
plt.scatter(-3,0, c='yellow', edgecolor='k', linewidth=0.1, label='XGLOs', s=5)
plt.plot([-3,-3], [0,0], c='r', label='Isochrones', linewidth=1, linestyle='--')
plt.xlim(-1.5,5.4)
plt.ylim(14,-9.1)
plt.xlabel(r'$G_{BP} - G_{RP}$')
plt.ylabel(r'$G_{abs}$')

# print all star names and their parameters, i.e. G, G_BP-RP, L/Lsol and Teff
"""
for i in range(38,len(gaiaText)):
    print(f'Star {gaiaNames[i]}')
    print(f'G:      {topG[i]} p/m {topG_err[i]}')
    print(f'BP-RP:  {topGcolor[i]} p/m {topGcolor_err[i]}')
    print(f'L/Lsol: {MtoL(topG[i])} +{MtoL(topG[i])-MtoL(topG[i]+topG_err[i])} {MtoL(topG[i])-MtoL(topG[i]-topG_err[i])}')
    print(f'        {np.log10(MtoL(topG[i]))} +{np.log10(MtoL(topG[i]))-np.log10(MtoL(topG[i]+topG_err[i]))} {np.log10(MtoL(topG[i]))-np.log10(MtoL(topG[i]-topG_err[i]))}')    
    print(f'Teff:   {CtoT(topGcolor[i])} +{CtoT(topGcolor[i])-CtoT(topGcolor[i]+topGcolor_err[i])} {CtoT(topGcolor[i])-CtoT(topGcolor[i]-topGcolor_err[i])}')
    print()
"""

# show XGLOs and their age estimates
#plt.scatter(Gcolor[gaiaText], updatedGmag_ABS[gaiaText], edgecolor='k', linewidth=0.5, s=10, c=np.array(XGLO_ages), cmap='hsv', vmin=5, vmax=10, zorder=100)
#plt.colorbar(label='Isochrone age [log$_{10}$ (t/yr)]')

#plt.scatter(Gcolor, updatedGmag_ABS, c='r', s=1, edgecolor='none')
#plt.errorbar(topGcolor, topG, xerr=topGcolor_err, yerr=topG_err, c='k', fmt='o', markersize=0, capsize=0.5, capthick=0.5, elinewidth=0.5, zorder=50)
#plt.scatter(topGcolor, topG, c='yellow', s=0.42, linewidth=0.001)

# now with corrected photometry
plt.scatter(chosen_color[gaiaText], chosen_G_ABS[gaiaText], edgecolor='k', linewidth=0.5, s=10, c=np.array(XGLO_ages), cmap='hsv', vmin=6, vmax=np.log10(5*10**9), zorder=100)
plt.colorbar(label='Isochrone age [log$_{10}$ (t/yr)]', pad=0)

plt.scatter(chosen_color, chosen_G_ABS, c='m', s=1, edgecolor='none')
plt.errorbar(chosen_color[gaiaText], chosen_G_ABS[gaiaText], xerr=chosen_color_err[gaiaText], yerr=chosen_G_ABS_err[gaiaText], c='k', fmt='o', markersize=0, capsize=0.5, capthick=0.5, elinewidth=0.5, zorder=50)

#for i in range(len(gaiaNames)):
#    plt.text(topGcolor[i], topG[i], f'   {distLabel} = {round(z_names[i]/1000, 3)}kpc, {errLabel} = {round(gaiaErr[i])}', c='w', fontsize=4)



# evo:
"""
for i in range(len(starTrackMasses)):
    #plt.plot(track_colors[i], track_MGs[i], linewidth=0.42, color='cyan')
    #plt.text(track_colors[i][0], track_MGs[i][0], f' {PARSECmassList[i]}{massText}', size=3)
    plt.plot(EVO_color[i], EVO_G[i], linewidth=0.42, color='cyan')
    plt.text(EVO_color[i][0], EVO_G[i][0], f' {PARSECmassList[i]}{massText}', size=3)
#"""


# isochrones:
for i in range(len(ISO_G_plot)):
    # all isochrones above 10^8 yr have a weird datapoint at the end,
    # so just remove it
    #if ISO_log_age[i] > 8:
    #    ISO_color[i].pop(-1)
    #    ISO_G[i].pop(-1)
    colorValue = f'{int(np.round(9 * (i/len(ISO_G_plot))))}'
    ageColor = colorValue + colorValue
    ax.plot(ISO_color_plot[i], ISO_G_plot[i], linewidth=0.8, c=f'r', linestyle='--', zorder=10)
    #ax.text(ISO_color[i][0], ISO_G[i][0], f'{int((10**ISO_log_age[i]/1000000))} Myr', fontsize=3)
# and the corresponding text
ax.text(-0.95,-7.76, '1 Myr', fontsize=6)
ax.text(1.9,-7.6, '10 Myr', fontsize=6)
ax.text(2.05,-5.4, '40 Myr', fontsize=6)
ax.text(2.31,-4.55, '100 Myr', fontsize=6)
ax.text(2.5,-3.4, '500 Myr', fontsize=6)
ax.text(2.85,-2.05, '1 Gyr', fontsize=6)
ax.text(3.3,-1.25, '5 Gyr', fontsize=6)

# for isochrone text, think of something, either text halfway the array so it shows up in the middle
# or maybe just different colors and seperate in the legend

"""

# use lime as color, because I used cyan for tracks
for i in range(len(PARSECtimeList)):
    if len(isoLinesColor[i]) > 0:
        colorValue = f'{int(np.round(9 * (i/len(PARSECtimeList))))}'
        ageColor = colorValue + colorValue
        #plt.scatter(isoLinesT[i], isoLinesL[i], s=1, edgecolor='none')
        plt.plot(isoLinesColor[i], isoLinesMG[i], linewidth=0.42, c=f'#{ageColor}FF{ageColor}', linestyle='--')
        if PARSECtimeList[i] <= 0:
            timeText = 0
        else:
            timeText = np.log10(PARSECtimeList[i])
        plt.text(isoLinesColor[i][0], isoLinesMG[i][0], f' 10^{np.round(timeText,1)} yr', size=3)

"""


    
# add extinction tracks, 20kK and 10kK
# from ALS III paper, https://arxiv.org/pdf/2508.14875
# 20 kK
#ax.plot([-0.62, 1.18, 2.4, 3.4, 4.45],[-1.3, 1.5, 3.65, 5.5, 7.4], linestyle='dashed', color='b', linewidth=0.5)
#ax.plot([-0.360,1.186,2.406,3.465,4.476],[-1.27,1.470,3.690,5.588,7.326], linestyle='dashed', color='b',marker='o',ms=2, mfc='white',mew=0.7, mec='k', linewidth=1, zorder=70)
ax.plot(color_red_20kK,G_red_20kK, linestyle='dashed', color='b',marker='o',ms=2, mfc='white',mew=0.7, mec='k', linewidth=1, zorder=72)
ax.text(2.1,2.95,'20 kK Extinction track', fontsize=6, rotation=-28, horizontalalignment='center', verticalalignment='center')
# 10 kK
#ax.plot([-0.05, 1.4, 2.58, 3.61, 4.65],[1.4, 4, 6.1, 8, 9.8], linestyle='dashed', color='darkturquoise', linewidth=0.5)
#ax.plot([-0.056,1.403,2.591,3.650,4.669],[1.324,3.957,6.123,8.008,9.706], linestyle='dashed', color='darkturquoise',marker='o',ms=2, mfc='white',mew=0.7, mec='k', linewidth=1, zorder=70)
ax.plot(color_red_10kK,G_red_10kK, linestyle='dashed', color='darkturquoise',marker='o',ms=2, mfc='white',mew=0.7, mec='k', linewidth=1, zorder=70)
ax.text(2.4,5.55,'10 kK Extinction track', fontsize=6, rotation=-28, horizontalalignment='center', verticalalignment='center')

ax.plot([-0.560,-0.560,-0.429,-0.273,-0.153,0.000,0.400,0.621,0.832,1.047,1.287,1.422,1.585,1.774,1.843,2.018,2.349],[-5.842,-3.703,-1.939,-0.414,0.709,1.618,2.807,3.610,4.666,5.588,6.484,7.059,7.888,9.037,9.572,10.521,11.698], color='k', linewidth=0.7, zorder=50)
ax.text(1.98,11.1,'ZAMS', fontsize=6, rotation=-45)


# add secondary axes;
# Y: M_G, L_L_sol
# X: G_BP-G_RP, T_eff, (stellar type (optional))
#secax_x = ax.secondary_xaxis('top', functions=(CtoT, TtoC))
#secax_x.set_xlabel(r'T$_{eff}$ $[K]$')
#secax_x.set_xticks([3000, 4000, 30000], [3000, 4000, 30000], size=7)


#secax_y = ax.secondary_yaxis('right', functions=(MtoL, LtoM))
#secax_y.set_ylabel(r'$L/L_{\odot}$')
#secax_y.set_yticks([0.0001, 0.01, 1, 100, 10000], [r'10$^{-4}$', r'10$^{-2}$', r'10$^{0}$', r'10$^{2}$', r'10$^{4}$'], size=7)

# make background darker to get a better contrast
#ax.set_facecolor("gray")
ax.set_aspect(1/3.66666666)

# add vertical lines for Teffs / GAIA colors for spectral class seperation
# and letters of the spectral classes
transitionColors = [-0.45, 0.0, 0.3, 0.65, 0.95, 1.55]
specClassColors = [-0.6,-0.225, 0.15, 0.475, 0.8, 1.25, 1.9]
specClasses = ['O', 'B', 'A', 'F', 'G', 'K', 'M']

#ax.vlines(transitionColors, ymin=-8.6, ymax=16.5, color='k', linestyle='--', linewidth=0.2)
#for i in range(len(specClasses)):
#    ax.text(specClassColors[i],14, f'{specClasses[i]}', fontsize=4, ha="center", va="center")


plt.xticks([-1,0,1,2,3,4,5],[-1,0,1,2,3,4,5], size=7)
plt.yticks([-7.5,-5,-2.5,0,2.5,5,7.5,10,12.5,15], [-7.5,-5,-2.5,0,2.5,5,7.5,10,12.5,15], size=7)
plt.grid(which='major', color='grey', linestyle=':', linewidth=0.2)
plt.grid(which='minor', color='lightgrey', linestyle=':', linewidth=0.2)
plt.minorticks_on()
#plt.legend(loc='upper right', fontsize=7)
plt.tight_layout()
if MC_fileName == 'MC_AgeSamples':
    plt.savefig(f'Figures/candidateFinder/HRD_and_Ages_uncorrected.pdf', bbox_inches='tight', dpi=400)
else:
    plt.savefig(f'Figures/candidateFinder/HRD_and_Ages_corrected.pdf', bbox_inches='tight', dpi=400)
plt.show()





fig, ax = plt.subplots()
#plt.subplots_adjust(top=0.2)
# make gaia HRD, and plot found OB stars on top
#plt.title(f'XGLO HRD with isochrone ages')
# make custom dots for legend use only
plt.scatter(-3,0, c='m', label='ALS III stars', s=5)
plt.scatter(-3,0, c='yellow', edgecolor='k', linewidth=0.1, label='XGLOs', s=5)
plt.plot([-3,-3], [0,0], c='r', label='Isochrones', linewidth=1, linestyle='--')
plt.xlim(-1.5,5.4)
plt.ylim(14,-9.1)
plt.xlabel(r'$G_{BP} - G_{RP}$')
plt.ylabel(r'$G_{abs}$')

# print all star names and their parameters, i.e. G, G_BP-RP, L/Lsol and Teff
"""
for i in range(38,len(gaiaText)):
    print(f'Star {gaiaNames[i]}')
    print(f'G:      {topG[i]} p/m {topG_err[i]}')
    print(f'BP-RP:  {topGcolor[i]} p/m {topGcolor_err[i]}')
    print(f'L/Lsol: {MtoL(topG[i])} +{MtoL(topG[i])-MtoL(topG[i]+topG_err[i])} {MtoL(topG[i])-MtoL(topG[i]-topG_err[i])}')
    print(f'        {np.log10(MtoL(topG[i]))} +{np.log10(MtoL(topG[i]))-np.log10(MtoL(topG[i]+topG_err[i]))} {np.log10(MtoL(topG[i]))-np.log10(MtoL(topG[i]-topG_err[i]))}')    
    print(f'Teff:   {CtoT(topGcolor[i])} +{CtoT(topGcolor[i])-CtoT(topGcolor[i]+topGcolor_err[i])} {CtoT(topGcolor[i])-CtoT(topGcolor[i]-topGcolor_err[i])}')
    print()
"""

# show XGLOs and their age estimates
#plt.scatter(Gcolor[gaiaText], updatedGmag_ABS[gaiaText], edgecolor='k', linewidth=0.5, s=10, c=np.array(XGLO_ages), cmap='hsv', vmin=5, vmax=10, zorder=100)
#plt.colorbar(label='Isochrone age [log$_{10}$ (t/yr)]')

#plt.scatter(Gcolor, updatedGmag_ABS, c='r', s=1, edgecolor='none')
#plt.errorbar(topGcolor, topG, xerr=topGcolor_err, yerr=topG_err, c='k', fmt='o', markersize=0, capsize=0.5, capthick=0.5, elinewidth=0.5, zorder=50)
#plt.scatter(topGcolor, topG, c='yellow', s=0.42, linewidth=0.001)


# make a colorbar specifically for masses, colored a bit like the Spectral cmap
# but now with colors #a00343 #fa9756 #fff3ac #9bd7a4 #429ab6 #5c52a3
massCmap = mpl.colors.ListedColormap(['#d00343', '#fa9756', '#fff3ac', '#9bd7a4', '#429ab6', '#5c52a3'])
massCmap.set_extremes(under='#820909', over='#bc36ff')
massNorm = plt.Normalize(2, 20)

# now with corrected photometry
plt.scatter(chosen_color[gaiaText], chosen_G_ABS[gaiaText], edgecolor='k', linewidth=0.5, s=10, c=np.array(XGLO_masses), cmap=massCmap, norm=massNorm, zorder=100)
cb = plt.colorbar(label=r'Isochrone mass [M$_{\odot}$]', extend='both', pad=0)

plt.scatter(chosen_color, chosen_G_ABS, c='m', s=1, edgecolor='none')
plt.errorbar(chosen_color[gaiaText], chosen_G_ABS[gaiaText], xerr=chosen_color_err[gaiaText], yerr=chosen_G_ABS_err[gaiaText], c='k', fmt='o', markersize=0, capsize=0.5, capthick=0.5, elinewidth=0.5, zorder=50)

#for i in range(len(gaiaNames)):
#    plt.text(topGcolor[i], topG[i], f'   {distLabel} = {round(z_names[i]/1000, 3)}kpc, {errLabel} = {round(gaiaErr[i])}', c='w', fontsize=4)



# evo:
"""
for i in range(len(starTrackMasses)):
    #plt.plot(track_colors[i], track_MGs[i], linewidth=0.42, color='cyan')
    #plt.text(track_colors[i][0], track_MGs[i][0], f' {PARSECmassList[i]}{massText}', size=3)
    plt.plot(EVO_color[i], EVO_G[i], linewidth=0.42, color='cyan')
    plt.text(EVO_color[i][0], EVO_G[i][0], f' {PARSECmassList[i]}{massText}', size=3)
#"""


# isochrones:
for i in range(len(ISO_G_plot)):
    # all isochrones above 10^8 yr have a weird datapoint at the end,
    # so just remove it
    #if ISO_log_age[i] > 8:
    #    ISO_color[i].pop(-1)
    #    ISO_G[i].pop(-1)
    colorValue = f'{int(np.round(9 * (i/len(ISO_G_plot))))}'
    ageColor = colorValue + colorValue
    ax.plot(ISO_color_plot[i], ISO_G_plot[i], linewidth=0.8, c=f'r', linestyle='--', zorder=10)
    #ax.text(ISO_color[i][0], ISO_G[i][0], f'{int((10**ISO_log_age[i]/1000000))} Myr', fontsize=3)
# and the corresponding text
ax.text(-0.95,-7.76, '1 Myr', fontsize=6)
ax.text(1.9,-7.6, '10 Myr', fontsize=6)
ax.text(2.05,-5.4, '40 Myr', fontsize=6)
ax.text(2.31,-4.55, '100 Myr', fontsize=6)
ax.text(2.5,-3.4, '500 Myr', fontsize=6)
ax.text(2.85,-2.05, '1 Gyr', fontsize=6)
ax.text(3.3,-1.25, '5 Gyr', fontsize=6)

# for isochrone text, think of something, either text halfway the array so it shows up in the middle
# or maybe just different colors and seperate in the legend

"""

# use lime as color, because I used cyan for tracks
for i in range(len(PARSECtimeList)):
    if len(isoLinesColor[i]) > 0:
        colorValue = f'{int(np.round(9 * (i/len(PARSECtimeList))))}'
        ageColor = colorValue + colorValue
        #plt.scatter(isoLinesT[i], isoLinesL[i], s=1, edgecolor='none')
        plt.plot(isoLinesColor[i], isoLinesMG[i], linewidth=0.42, c=f'#{ageColor}FF{ageColor}', linestyle='--')
        if PARSECtimeList[i] <= 0:
            timeText = 0
        else:
            timeText = np.log10(PARSECtimeList[i])
        plt.text(isoLinesColor[i][0], isoLinesMG[i][0], f' 10^{np.round(timeText,1)} yr', size=3)

"""


    
# add extinction tracks, 20kK and 10kK
# from ALS III paper, https://arxiv.org/pdf/2508.14875
# 20 kK
#ax.plot([-0.62, 1.18, 2.4, 3.4, 4.45],[-1.3, 1.5, 3.65, 5.5, 7.4], linestyle='dashed', color='b', linewidth=0.5)
#ax.plot([-0.360,1.186,2.406,3.465,4.476],[-1.27,1.470,3.690,5.588,7.326], linestyle='dashed', color='b',marker='o',ms=2, mfc='white',mew=0.7, mec='k', linewidth=1, zorder=70)
ax.plot(color_red_20kK,G_red_20kK, linestyle='dashed', color='b',marker='o',ms=2, mfc='white',mew=0.7, mec='k', linewidth=1, zorder=72)
ax.text(2.1,2.95,'20 kK Extinction track', fontsize=6, rotation=-28, horizontalalignment='center', verticalalignment='center')
# 10 kK
#ax.plot([-0.05, 1.4, 2.58, 3.61, 4.65],[1.4, 4, 6.1, 8, 9.8], linestyle='dashed', color='darkturquoise', linewidth=0.5)
#ax.plot([-0.056,1.403,2.591,3.650,4.669],[1.324,3.957,6.123,8.008,9.706], linestyle='dashed', color='darkturquoise',marker='o',ms=2, mfc='white',mew=0.7, mec='k', linewidth=1, zorder=70)
ax.plot(color_red_10kK,G_red_10kK, linestyle='dashed', color='darkturquoise',marker='o',ms=2, mfc='white',mew=0.7, mec='k', linewidth=1, zorder=70)
ax.text(2.4,5.55,'10 kK Extinction track', fontsize=6, rotation=-28, horizontalalignment='center', verticalalignment='center')

ax.plot([-0.560,-0.560,-0.429,-0.273,-0.153,0.000,0.400,0.621,0.832,1.047,1.287,1.422,1.585,1.774,1.843,2.018,2.349],[-5.842,-3.703,-1.939,-0.414,0.709,1.618,2.807,3.610,4.666,5.588,6.484,7.059,7.888,9.037,9.572,10.521,11.698], color='k', linewidth=0.7, zorder=50)
ax.text(1.98,11.1,'ZAMS', fontsize=6, rotation=-45)


# add secondary axes;
# Y: M_G, L_L_sol
# X: G_BP-G_RP, T_eff, (stellar type (optional))
#secax_x = ax.secondary_xaxis('top', functions=(CtoT, TtoC))
#secax_x.set_xlabel(r'T$_{eff}$ $[K]$')
#secax_x.set_xticks([3000, 4000, 30000], [3000, 4000, 30000], size=7)


#secax_y = ax.secondary_yaxis('right', functions=(MtoL, LtoM))
#secax_y.set_ylabel(r'$L/L_{\odot}$')
#secax_y.set_yticks([0.0001, 0.01, 1, 100, 10000], [r'10$^{-4}$', r'10$^{-2}$', r'10$^{0}$', r'10$^{2}$', r'10$^{4}$'], size=7)

# make background darker to get a better contrast
#ax.set_facecolor("gray")
ax.set_aspect(1/3.66666666)

# add vertical lines for Teffs / GAIA colors for spectral class seperation
# and letters of the spectral classes
transitionColors = [-0.45, 0.0, 0.3, 0.65, 0.95, 1.55]
specClassColors = [-0.6,-0.225, 0.15, 0.475, 0.8, 1.25, 1.9]
specClasses = ['O', 'B', 'A', 'F', 'G', 'K', 'M']

#ax.vlines(transitionColors, ymin=-8.6, ymax=16.5, color='k', linestyle='--', linewidth=0.2)
#for i in range(len(specClasses)):
#    ax.text(specClassColors[i],14, f'{specClasses[i]}', fontsize=4, ha="center", va="center")


plt.xticks([-1,0,1,2,3,4,5],[-1,0,1,2,3,4,5], size=7)
plt.yticks([-7.5,-5,-2.5,0,2.5,5,7.5,10,12.5,15], [-7.5,-5,-2.5,0,2.5,5,7.5,10,12.5,15], size=7)
plt.grid(which='major', color='grey', linestyle=':', linewidth=0.2)
plt.grid(which='minor', color='lightgrey', linestyle=':', linewidth=0.2)
plt.minorticks_on()
#plt.legend(loc='upper right', fontsize=7)
plt.tight_layout()
if MC_fileName == 'MC_AgeSamples':
    plt.savefig(f'Figures/candidateFinder/HRD_and_Masses_uncorrected.pdf', bbox_inches='tight', dpi=400)
else:
    plt.savefig(f'Figures/candidateFinder/HRD_and_Masses_corrected.pdf', bbox_inches='tight', dpi=400)
plt.show()




# while Im at it, also make HRDs with different things shown

# one with all stars and XGLOs highlighted, color coded to their extinction
fig, ax = plt.subplots()
#plt.subplots_adjust(top=0.2)
# make gaia HRD, and plot found OB stars on top
#plt.title(f'XGLO HRD with planar elevation')
# make custom dots for legend use only
plt.scatter(-3,0, c='m', label='ALS III stars', s=5)
plt.scatter(-3,0, c='yellow', edgecolor='k', linewidth=0.1, label='XGLOs', s=5)
plt.plot([-3,-3], [0,0], c='r', label='Isochrones', linewidth=1, linestyle='--')
plt.xlim(-1.5,5.4)
plt.ylim(14,-9.1)
plt.xlabel(r'$G_{BP} - G_{RP}$')
plt.ylabel(r'$G_{abs}$')

# print all star names and their parameters, i.e. G, G_BP-RP, L/Lsol and Teff
"""
for i in range(38,len(gaiaText)):
    print(f'Star {gaiaNames[i]}')
    print(f'G:      {topG[i]} p/m {topG_err[i]}')
    print(f'BP-RP:  {topGcolor[i]} p/m {topGcolor_err[i]}')
    print(f'L/Lsol: {MtoL(topG[i])} +{MtoL(topG[i])-MtoL(topG[i]+topG_err[i])} {MtoL(topG[i])-MtoL(topG[i]-topG_err[i])}')
    print(f'        {np.log10(MtoL(topG[i]))} +{np.log10(MtoL(topG[i]))-np.log10(MtoL(topG[i]+topG_err[i]))} {np.log10(MtoL(topG[i]))-np.log10(MtoL(topG[i]-topG_err[i]))}')    
    print(f'Teff:   {CtoT(topGcolor[i])} +{CtoT(topGcolor[i])-CtoT(topGcolor[i]+topGcolor_err[i])} {CtoT(topGcolor[i])-CtoT(topGcolor[i]-topGcolor_err[i])}')
    print()
"""

# show XGLOs and their age estimates
#plt.scatter(Gcolor[gaiaText], updatedGmag_ABS[gaiaText], edgecolor='k', linewidth=0.5, s=10, c=np.array(PlaneElevation_nonABS[gaiaText])/1000, cmap='seismic', vmin=-2, vmax=2, zorder=100)
#plt.colorbar(label='Z$_{GP}$ [kpc]')

#plt.scatter(Gcolor, updatedGmag_ABS, s=1, edgecolor='k', linewidth=0.1, c=np.array(PlaneElevation_nonABS)/1000, cmap='seismic', vmin=-2, vmax=2)
#plt.errorbar(topGcolor, topG, xerr=topGcolor_err, yerr=topG_err, c='k', fmt='o', markersize=0, capsize=0.5, capthick=0.5, elinewidth=0.5, zorder=50)
#plt.scatter(topGcolor, topG, c=np.array(PlaneElevation_nonABS[gaiaText])/1000, vmin=0, vmax=2, s=0.42, linewidth=0.001)

# corrected phot
plt.scatter(chosen_color[gaiaText], chosen_G_ABS[gaiaText], edgecolor='k', linewidth=0.5, s=10, c=np.array(PlaneElevation_nonABS[gaiaText])/1000, cmap='seismic', vmin=-2, vmax=2, zorder=100)
plt.colorbar(label='Z$_{GP}$ [kpc]', pad=0)

plt.scatter(chosen_color, chosen_G_ABS, c='m', s=1, edgecolor='none')
#plt.scatter(chosen_color, chosen_G_ABS, s=1, edgecolor='k', linewidth=0.1, c=np.array(PlaneElevation_nonABS)/1000, cmap='seismic', vmin=-2, vmax=2)
plt.errorbar(chosen_color[gaiaText], chosen_G_ABS[gaiaText], xerr=chosen_color_err[gaiaText], yerr=chosen_G_ABS_err[gaiaText], c='k', fmt='o', markersize=0, capsize=0.5, capthick=0.5, elinewidth=0.5, zorder=50)


#for i in range(len(gaiaNames)):
#    plt.text(topGcolor[i], topG[i], f'   {distLabel} = {round(z_names[i]/1000, 3)}kpc, {errLabel} = {round(gaiaErr[i])}', c='w', fontsize=4)



# evo:
"""
for i in range(len(starTrackMasses)):
    #plt.plot(track_colors[i], track_MGs[i], linewidth=0.42, color='cyan')
    #plt.text(track_colors[i][0], track_MGs[i][0], f' {PARSECmassList[i]}{massText}', size=3)
    plt.plot(EVO_color[i], EVO_G[i], linewidth=0.42, color='cyan')
    plt.text(EVO_color[i][0], EVO_G[i][0], f' {PARSECmassList[i]}{massText}', size=3)
#"""


# isochrones:
for i in range(len(ISO_G_plot)):
    # all isochrones above 10^8 yr have a weird datapoint at the end,
    # so just remove it
    #if ISO_log_age[i] > 8:
    #    ISO_color[i].pop(-1)
    #    ISO_G[i].pop(-1)
    colorValue = f'{int(np.round(9 * (i/len(ISO_G_plot))))}'
    ageColor = colorValue + colorValue
    ax.plot(ISO_color_plot[i], ISO_G_plot[i], linewidth=0.8, c=f'r', linestyle='--', zorder=10)
    #ax.text(ISO_color[i][0], ISO_G[i][0], f'{int((10**ISO_log_age[i]/1000000))} Myr', fontsize=3)
# and the corresponding text
ax.text(-0.95,-7.76, '1 Myr', fontsize=6)
ax.text(1.9,-7.6, '10 Myr', fontsize=6)
ax.text(2.05,-5.4, '40 Myr', fontsize=6)
ax.text(2.31,-4.55, '100 Myr', fontsize=6)
ax.text(2.5,-3.4, '500 Myr', fontsize=6)
ax.text(2.85,-2.05, '1 Gyr', fontsize=6)
ax.text(3.3,-1.25, '5 Gyr', fontsize=6)

# for isochrone text, think of something, either text halfway the array so it shows up in the middle
# or maybe just different colors and seperate in the legend

"""

# use lime as color, because I used cyan for tracks
for i in range(len(PARSECtimeList)):
    if len(isoLinesColor[i]) > 0:
        colorValue = f'{int(np.round(9 * (i/len(PARSECtimeList))))}'
        ageColor = colorValue + colorValue
        #plt.scatter(isoLinesT[i], isoLinesL[i], s=1, edgecolor='none')
        plt.plot(isoLinesColor[i], isoLinesMG[i], linewidth=0.42, c=f'#{ageColor}FF{ageColor}', linestyle='--')
        if PARSECtimeList[i] <= 0:
            timeText = 0
        else:
            timeText = np.log10(PARSECtimeList[i])
        plt.text(isoLinesColor[i][0], isoLinesMG[i][0], f' 10^{np.round(timeText,1)} yr', size=3)

"""

# add extinction tracks, 20kK and 10kK
# from ALS III paper, https://arxiv.org/pdf/2508.14875
# 20 kK
#ax.plot([-0.62, 1.18, 2.4, 3.4, 4.45],[-1.3, 1.5, 3.65, 5.5, 7.4], linestyle='dashed', color='b', linewidth=0.5)
#ax.plot([-0.360,1.186,2.406,3.465,4.476],[-1.27,1.470,3.690,5.588,7.326], linestyle='dashed', color='b',marker='o',ms=2, mfc='white',mew=0.7, mec='k', linewidth=1, zorder=70)
ax.plot(color_red_20kK,G_red_20kK, linestyle='dashed', color='b',marker='o',ms=2, mfc='white',mew=0.7, mec='k', linewidth=1, zorder=72)
ax.text(2.1,2.95,'20 kK Extinction track', fontsize=6, rotation=-28, horizontalalignment='center', verticalalignment='center')
# 10 kK
#ax.plot([-0.05, 1.4, 2.58, 3.61, 4.65],[1.4, 4, 6.1, 8, 9.8], linestyle='dashed', color='darkturquoise', linewidth=0.5)
#ax.plot([-0.056,1.403,2.591,3.650,4.669],[1.324,3.957,6.123,8.008,9.706], linestyle='dashed', color='darkturquoise',marker='o',ms=2, mfc='white',mew=0.7, mec='k', linewidth=1, zorder=70)
ax.plot(color_red_10kK,G_red_10kK, linestyle='dashed', color='darkturquoise',marker='o',ms=2, mfc='white',mew=0.7, mec='k', linewidth=1, zorder=70)
ax.text(2.4,5.55,'10 kK Extinction track', fontsize=6, rotation=-28, horizontalalignment='center', verticalalignment='center')

ax.plot([-0.560,-0.560,-0.429,-0.273,-0.153,0.000,0.400,0.621,0.832,1.047,1.287,1.422,1.585,1.774,1.843,2.018,2.349],[-5.842,-3.703,-1.939,-0.414,0.709,1.618,2.807,3.610,4.666,5.588,6.484,7.059,7.888,9.037,9.572,10.521,11.698], color='k', linewidth=0.7, zorder=50)
ax.text(1.98,11.1,'ZAMS', fontsize=6, rotation=-45)


# add secondary axes;
# Y: M_G, L_L_sol
# X: G_BP-G_RP, T_eff, (stellar type (optional))
#secax_x = ax.secondary_xaxis('top', functions=(CtoT, TtoC))
#secax_x.set_xlabel(r'T$_{eff}$ $[K]$')
#secax_x.set_xticks([3000, 4000, 30000], [3000, 4000, 30000], size=7)


#secax_y = ax.secondary_yaxis('right', functions=(MtoL, LtoM))
#secax_y.set_ylabel(r'$L/L_{\odot}$')
#secax_y.set_yticks([0.0001, 0.01, 1, 100, 10000], [r'10$^{-4}$', r'10$^{-2}$', r'10$^{0}$', r'10$^{2}$', r'10$^{4}$'], size=7)

# make background darker to get a better contrast
#ax.set_facecolor("gray")
ax.set_aspect(1/3.66666666)

# add vertical lines for Teffs / GAIA colors for spectral class seperation
# and letters of the spectral classes
transitionColors = [-0.45, 0.0, 0.3, 0.65, 0.95, 1.55]
specClassColors = [-0.6,-0.225, 0.15, 0.475, 0.8, 1.25, 1.9]
specClasses = ['O', 'B', 'A', 'F', 'G', 'K', 'M']

#ax.vlines(transitionColors, ymin=-8.6, ymax=16.5, color='k', linestyle='--', linewidth=0.2)
#for i in range(len(specClasses)):
#    ax.text(specClassColors[i],14, f'{specClasses[i]}', fontsize=4, ha="center", va="center")


plt.xticks([-1,0,1,2,3,4,5],[-1,0,1,2,3,4,5], size=7)
plt.yticks([-7.5,-5,-2.5,0,2.5,5,7.5,10,12.5,15], [-7.5,-5,-2.5,0,2.5,5,7.5,10,12.5,15], size=7)
plt.grid(which='major', color='grey', linestyle=':', linewidth=0.2)
plt.grid(which='minor', color='lightgrey', linestyle=':', linewidth=0.2)
plt.minorticks_on()
#plt.legend(loc='upper right', fontsize=7)
plt.tight_layout()
if MC_fileName == 'MC_AgeSamples':
    plt.savefig(f'Figures/candidateFinder/HRD_and_Elevation_uncorrected.pdf', bbox_inches='tight', dpi=400)
else:
    plt.savefig(f'Figures/candidateFinder/HRD_and_Elevation_corrected.pdf', bbox_inches='tight', dpi=400)
plt.show()


# one with all stars and XGLOs highlighted, color coded to planar elevation
fig, ax = plt.subplots()
#plt.subplots_adjust(top=0.2)
# make gaia HRD, and plot found OB stars on top
#plt.title(f'XGLO HRD with extinction')
# make custom dots for legend use only
plt.scatter(-3,0, c='m', label='ALS III stars', s=5)
plt.scatter(-3,0, c='yellow', edgecolor='k', linewidth=0.1, label='XGLOs', s=5)
plt.plot([-3,-3], [0,0], c='r', label='Isochrones', linewidth=1, linestyle='--')
plt.xlim(-1.5,5.4)
plt.ylim(14,-9.1)
plt.xlabel(r'$G_{BP} - G_{RP}$')
plt.ylabel(r'$G_{abs}$')

# print all star names and their parameters, i.e. G, G_BP-RP, L/Lsol and Teff
"""
for i in range(38,len(gaiaText)):
    print(f'Star {gaiaNames[i]}')
    print(f'G:      {topG[i]} p/m {topG_err[i]}')
    print(f'BP-RP:  {topGcolor[i]} p/m {topGcolor_err[i]}')
    print(f'L/Lsol: {MtoL(topG[i])} +{MtoL(topG[i])-MtoL(topG[i]+topG_err[i])} {MtoL(topG[i])-MtoL(topG[i]-topG_err[i])}')
    print(f'        {np.log10(MtoL(topG[i]))} +{np.log10(MtoL(topG[i]))-np.log10(MtoL(topG[i]+topG_err[i]))} {np.log10(MtoL(topG[i]))-np.log10(MtoL(topG[i]-topG_err[i]))}')    
    print(f'Teff:   {CtoT(topGcolor[i])} +{CtoT(topGcolor[i])-CtoT(topGcolor[i]+topGcolor_err[i])} {CtoT(topGcolor[i])-CtoT(topGcolor[i]-topGcolor_err[i])}')
    print()
"""

# show XGLOs and their age estimates
#plt.scatter(Gcolor[gaiaText], updatedGmag_ABS[gaiaText], edgecolor='k', linewidth=0.5, s=10, c=np.array(AVs[gaiaText]), cmap='plasma', vmin=0, vmax=6, zorder=100)
#plt.colorbar(label='Extinction [mag]')

#plt.scatter(Gcolor, updatedGmag_ABS, s=1, edgecolor='k', linewidth=0.1, c=np.array(AVs), cmap='plasma', vmin=0, vmax=6)
#plt.errorbar(topGcolor, topG, xerr=topGcolor_err, yerr=topG_err, c='k', fmt='o', markersize=0, capsize=0.5, capthick=0.5, elinewidth=0.5, zorder=50)
#plt.scatter(topGcolor, topG, c=np.array(AVs[gaiaText]), vmin=0, vmax=6, s=0.42, linewidth=0.001)

# corrected phot
plt.scatter(chosen_color[gaiaText], chosen_G_ABS[gaiaText], edgecolor='k', linewidth=0.5, s=10, c=np.array(AVs[gaiaText]), cmap='plasma', vmin=0, vmax=6, zorder=100)
plt.colorbar(label='Extinction [mag]', pad=0)

plt.scatter(chosen_color, chosen_G_ABS, c='m', s=1, edgecolor='none')
#plt.scatter(chosen_color, chosen_G_ABS, s=1, edgecolor='m', linewidth=0.1, c=np.array(AVs), cmap='plasma', vmin=0, vmax=6)
plt.errorbar(chosen_color[gaiaText], chosen_G_ABS[gaiaText], xerr=chosen_color_err[gaiaText], yerr=chosen_G_ABS_err[gaiaText], c='k', fmt='o', markersize=0, capsize=0.5, capthick=0.5, elinewidth=0.5, zorder=50)

#for i in range(len(gaiaNames)):
#    plt.text(topGcolor[i], topG[i], f'   {distLabel} = {round(z_names[i]/1000, 3)}kpc, {errLabel} = {round(gaiaErr[i])}', c='w', fontsize=4)



# evo:
"""
for i in range(len(starTrackMasses)):
    #plt.plot(track_colors[i], track_MGs[i], linewidth=0.42, color='cyan')
    #plt.text(track_colors[i][0], track_MGs[i][0], f' {PARSECmassList[i]}{massText}', size=3)
    plt.plot(EVO_color[i], EVO_G[i], linewidth=0.42, color='cyan')
    plt.text(EVO_color[i][0], EVO_G[i][0], f' {PARSECmassList[i]}{massText}', size=3)
#"""


# isochrones:
for i in range(len(ISO_G_plot)):
    # all isochrones above 10^8 yr have a weird datapoint at the end,
    # so just remove it
    #if ISO_log_age[i] > 8:
    #    ISO_color[i].pop(-1)
    #    ISO_G[i].pop(-1)
    colorValue = f'{int(np.round(9 * (i/len(ISO_G_plot))))}'
    ageColor = colorValue + colorValue
    ax.plot(ISO_color_plot[i], ISO_G_plot[i], linewidth=0.8, c=f'r', linestyle='--', zorder=10)
    #ax.text(ISO_color[i][0], ISO_G[i][0], f'{int((10**ISO_log_age[i]/1000000))} Myr', fontsize=3)
# and the corresponding text
ax.text(-0.95,-7.76, '1 Myr', fontsize=6)
ax.text(1.9,-7.6, '10 Myr', fontsize=6)
ax.text(2.05,-5.4, '40 Myr', fontsize=6)
ax.text(2.31,-4.55, '100 Myr', fontsize=6)
ax.text(2.5,-3.4, '500 Myr', fontsize=6)
ax.text(2.85,-2.05, '1 Gyr', fontsize=6)
ax.text(3.3,-1.25, '5 Gyr', fontsize=6)

# for isochrone text, think of something, either text halfway the array so it shows up in the middle
# or maybe just different colors and seperate in the legend

"""

# use lime as color, because I used cyan for tracks
for i in range(len(PARSECtimeList)):
    if len(isoLinesColor[i]) > 0:
        colorValue = f'{int(np.round(9 * (i/len(PARSECtimeList))))}'
        ageColor = colorValue + colorValue
        #plt.scatter(isoLinesT[i], isoLinesL[i], s=1, edgecolor='none')
        plt.plot(isoLinesColor[i], isoLinesMG[i], linewidth=0.42, c=f'#{ageColor}FF{ageColor}', linestyle='--')
        if PARSECtimeList[i] <= 0:
            timeText = 0
        else:
            timeText = np.log10(PARSECtimeList[i])
        plt.text(isoLinesColor[i][0], isoLinesMG[i][0], f' 10^{np.round(timeText,1)} yr', size=3)

"""

# add extinction tracks, 20kK and 10kK
# from ALS III paper, https://arxiv.org/pdf/2508.14875
# 20 kK
#ax.plot([-0.62, 1.18, 2.4, 3.4, 4.45],[-1.3, 1.5, 3.65, 5.5, 7.4], linestyle='dashed', color='b', linewidth=0.5)
#ax.plot([-0.360,1.186,2.406,3.465,4.476],[-1.27,1.470,3.690,5.588,7.326], linestyle='dashed', color='b',marker='o',ms=2, mfc='white',mew=0.7, mec='k', linewidth=1, zorder=70)
ax.plot(color_red_20kK,G_red_20kK, linestyle='dashed', color='b',marker='o',ms=2, mfc='white',mew=0.7, mec='k', linewidth=1, zorder=72)
ax.text(2.1,2.95,'20 kK Extinction track', fontsize=6, rotation=-28, horizontalalignment='center', verticalalignment='center')
# 10 kK
#ax.plot([-0.05, 1.4, 2.58, 3.61, 4.65],[1.4, 4, 6.1, 8, 9.8], linestyle='dashed', color='darkturquoise', linewidth=0.5)
#ax.plot([-0.056,1.403,2.591,3.650,4.669],[1.324,3.957,6.123,8.008,9.706], linestyle='dashed', color='darkturquoise',marker='o',ms=2, mfc='white',mew=0.7, mec='k', linewidth=1, zorder=70)
ax.plot(color_red_10kK,G_red_10kK, linestyle='dashed', color='darkturquoise',marker='o',ms=2, mfc='white',mew=0.7, mec='k', linewidth=1, zorder=70)
ax.text(2.4,5.55,'10 kK Extinction track', fontsize=6, rotation=-28, horizontalalignment='center', verticalalignment='center')

ax.plot([-0.560,-0.560,-0.429,-0.273,-0.153,0.000,0.400,0.621,0.832,1.047,1.287,1.422,1.585,1.774,1.843,2.018,2.349],[-5.842,-3.703,-1.939,-0.414,0.709,1.618,2.807,3.610,4.666,5.588,6.484,7.059,7.888,9.037,9.572,10.521,11.698], color='k', linewidth=0.7, zorder=50)
ax.text(1.98,11.1,'ZAMS', fontsize=6, rotation=-45)


# add secondary axes;
# Y: M_G, L_L_sol
# X: G_BP-G_RP, T_eff, (stellar type (optional))
#secax_x = ax.secondary_xaxis('top', functions=(CtoT, TtoC))
#secax_x.set_xlabel(r'T$_{eff}$ $[K]$')
#secax_x.set_xticks([3000, 4000, 30000], [3000, 4000, 30000], size=7)


#secax_y = ax.secondary_yaxis('right', functions=(MtoL, LtoM))
#secax_y.set_ylabel(r'$L/L_{\odot}$')
#secax_y.set_yticks([0.0001, 0.01, 1, 100, 10000], [r'10$^{-4}$', r'10$^{-2}$', r'10$^{0}$', r'10$^{2}$', r'10$^{4}$'], size=7)

# make background darker to get a better contrast
#ax.set_facecolor("gray")
ax.set_aspect(1/3.66666666)

# add vertical lines for Teffs / GAIA colors for spectral class seperation
# and letters of the spectral classes
transitionColors = [-0.45, 0.0, 0.3, 0.65, 0.95, 1.55]
specClassColors = [-0.6,-0.225, 0.15, 0.475, 0.8, 1.25, 1.9]
specClasses = ['O', 'B', 'A', 'F', 'G', 'K', 'M']

#ax.vlines(transitionColors, ymin=-8.6, ymax=16.5, color='k', linestyle='--', linewidth=0.2)
#for i in range(len(specClasses)):
#    ax.text(specClassColors[i],14, f'{specClasses[i]}', fontsize=4, ha="center", va="center")


plt.xticks([-1,0,1,2,3,4,5],[-1,0,1,2,3,4,5], size=7)
plt.yticks([-7.5,-5,-2.5,0,2.5,5,7.5,10,12.5,15], [-7.5,-5,-2.5,0,2.5,5,7.5,10,12.5,15], size=7)
plt.grid(which='major', color='grey', linestyle=':', linewidth=0.2)
plt.grid(which='minor', color='lightgrey', linestyle=':', linewidth=0.2)
plt.minorticks_on()
#plt.legend(loc='upper right', fontsize=7)
plt.tight_layout()
if MC_fileName == 'MC_AgeSamples':
    plt.savefig(f'Figures/candidateFinder/HRD_and_Extinction_uncorrected.pdf', bbox_inches='tight', dpi=400)
else:
    plt.savefig(f'Figures/candidateFinder/HRD_and_Extinction_corrected.pdf', bbox_inches='tight', dpi=400)
plt.show()


# one with the XGLOs showing their spectral type, and other stars just their normal color
SpecIDs = ['WR', 'O2-O5', 'O6-O9', 'OB', 'B', 'B0-B2', 'B3-B5', 'B6-B9', 'A', 'F-M', 'Other', 'Unknown']
#SpecIDs = ['W', 'O', 'OB', 'B', 'A', 'F', 'G', 'K', 'M', 'Other', 'Unknown']
SpecValues = []

# now loop through all stars, and look at the first index of the first string
# if it is a W, O or B, look at the second, otherwise, only use the first
# if it is not in the list above, print in terminal and skip
for i in range(len(specTypeManual)):
    specString = specTypeManual[i]
    #print(specString)
    # check if the string is empty, meaning no spectral type is known
    if specString == "":
        specIndex = len(SpecIDs)-1
        XGLO_specType = SpecIDs[specIndex]
    else:
        # remove all apostrophes from potential arrays
        specString = specString.replace("'", "")
        specString = specString.replace('"', "")
        # tabs and newlines
        specString = specString.replace('\n', "")
        specString = specString.replace('\t', "")
        
        # remove brackets
        specString = specString.replace('[', "")
        specString = specString.replace(']', "")
        
        specString = specString.split(',')
        #specString[0] = specString[0][2:]
        #print(f'{specString}')
        
        # get rid of the quality flag at the end
        specString = specString[0].split(' ')
        #print(f'{specString[0]}')
        
        # now that spectral types are stored in actual arrays, grab the first element,
        # i.e. the first or only spectral type, and then get the first character
        # EVENTUALLY loop over all types, and average out if needed
        specType1 = str(specString[0])[0]

        # now check if it is O or B, and if so, check the second character
        # first, double check if there even is a second character
        if len(str(specString[0])) > 1:
            # now that we know there is more than 1 character, save the second character
            # for O B and W spec types
            if specType1 in ['O', 'B']:
                specType2 = str(specString[0])[1]
        else:
            specType2 = ''
        
        # for Be type stars, just remove the e
        
        specType = specType1 + specType2
        
        # reset specType2
        specType2 = ''
        
        #print(specType)
        
        # and make it so that it plots WR correctly
        if specType1 == 'W':
            specType = 'WR'
        
        # now with the first 2 known for O and B types, differentiate between
        # high and low O and B types, and for others assign index from SpecIDs
        # if there is a weird B_ star, just assign it to OB
        # ['W', 'O0-O4', 'O5-O9', 'OB', 'B0-B4', 'B5-B9', 'A', 'F-M', 'Other', 'Unknown']
        if specType in ['O0', 'O1', 'O2', 'O3', 'O4', 'O5']:
            specType = 'O2-O5'
        elif specType in ['O6', 'O7', 'O8', 'O9']:
            specType = 'O6-O9'
        elif specType in ['B0', 'B1', 'B2']:
            specType = 'B0-B2'
        elif specType in ['B3', 'B4', 'B5']:
            specType = 'B3-B5'
        elif specType in ['B6', 'B7', 'B8', 'B9']:
            specType = 'B6-B9'
        elif str(specType)[0] == 'B' and specType not in ['B0', 'B1', 'B2', 'B3', 'B4', 'B5', 'B6', 'B7', 'B8', 'B9']:
            specType = 'B'
        elif specType in ['F', 'G', 'K', 'M']:
            specType = 'F-M'
            
        if specType in SpecIDs:
            # for all normal spectral types
            specIndex = SpecIDs.index(specType)
            #print(specIndex)
        else:
            # for things like CEMP, sd, etc.
            specIndex = len(SpecIDs)-2
            
        XGLO_specType = SpecIDs[specIndex]
        
    #print(specString, XGLO_specType, SpecIDs[specIndex], specIndex)
    SpecValues.append(specIndex)
    #print()

specCmap = mpl.colors.ListedColormap(['#995599', '#313695', '#4575b4', '#74add1', '#abd9e9', '#acf3e8', '#83e1cc', '#7effcd', '#fee090', '#f46d43', '#a50013', '#888888'])


sc = plt.scatter(AVs_original[gaiaText], spec_AVs, edgecolor='k', linewidth=0.5, s=30, c=SpecValues, cmap=specCmap)
cbar = plt.colorbar(sc, ticks=np.linspace(0.5,len(SpecIDs)-1.5,len(SpecIDs)), label='Spectral type', pad=0)
cbar.ax.set_yticklabels(SpecIDs)
plt.plot([-5,20],[-5,20], linewidth=1, color='k', linestyle='dashed')
plt.xlim(-2,13)
plt.ylim(-3,7)
plt.xlabel(r'AV$_{NIR}$, (J-H)$_{0}$ = -0.089 [mag]')
plt.ylabel(r'AV$_{NIR}$, (J-H)$_{0}$ = SpT [mag]')
plt.savefig(f'Figures/candidateFinder/AV_set_vs_specTypeDependant.pdf', bbox_inches='tight', dpi=200)
plt.show()


fig, ax = plt.subplots()
#plt.subplots_adjust(top=0.2)
# make gaia HRD, and plot found OB stars on top
#plt.title(f'XGLO HRD with spectral types')
# make custom dots for legend use only
plt.scatter(-3,0, c='m', label='ALS III stars', s=5)
plt.scatter(-3,0, c='yellow', edgecolor='k', linewidth=0.1, label='XGLOs', s=5)
plt.plot([-3,-3], [0,0], c='r', label='Isochrones', linewidth=1, linestyle='--')
plt.xlim(-1.5,5.4)
plt.ylim(14,-9.1)
plt.xlabel(r'$G_{BP} - G_{RP}$')
plt.ylabel(r'$G_{abs}$')

# print all star names and their parameters, i.e. G, G_BP-RP, L/Lsol and Teff
"""
for i in range(38,len(gaiaText)):
    print(f'Star {gaiaNames[i]}')
    print(f'G:      {topG[i]} p/m {topG_err[i]}')
    print(f'BP-RP:  {topGcolor[i]} p/m {topGcolor_err[i]}')
    print(f'L/Lsol: {MtoL(topG[i])} +{MtoL(topG[i])-MtoL(topG[i]+topG_err[i])} {MtoL(topG[i])-MtoL(topG[i]-topG_err[i])}')
    print(f'        {np.log10(MtoL(topG[i]))} +{np.log10(MtoL(topG[i]))-np.log10(MtoL(topG[i]+topG_err[i]))} {np.log10(MtoL(topG[i]))-np.log10(MtoL(topG[i]-topG_err[i]))}')    
    print(f'Teff:   {CtoT(topGcolor[i])} +{CtoT(topGcolor[i])-CtoT(topGcolor[i]+topGcolor_err[i])} {CtoT(topGcolor[i])-CtoT(topGcolor[i]-topGcolor_err[i])}')
    print()
"""

# show XGLOs and their age estimates
#sc = plt.scatter(Gcolor[gaiaText], updatedGmag_ABS[gaiaText], edgecolor='k', linewidth=0.5, s=10, c=SpecValues, cmap=specCmap, zorder=100)
#cbar = plt.colorbar(sc, ticks=np.linspace(0.5,len(SpecIDs)-1.5,len(SpecIDs)), label='Spectral type')
#cbar.ax.set_yticklabels(SpecIDs)

#plt.scatter(Gcolor, updatedGmag_ABS, c='r', s=1, edgecolor='none')
#plt.errorbar(topGcolor, topG, xerr=topGcolor_err, yerr=topG_err, c='k', fmt='o', markersize=0, capsize=0.5, capthick=0.5, elinewidth=0.5, zorder=50)
#plt.scatter(topGcolor, topG, c=SpecValues, cmap=specCmap, s=0.42, linewidth=0.001)


# corrected phot
sc = plt.scatter(chosen_color[gaiaText], chosen_G_ABS[gaiaText], edgecolor='k', linewidth=0.5, s=10, c=SpecValues, cmap=specCmap, zorder=100)
cbar = plt.colorbar(sc, ticks=np.linspace(0.5,len(SpecIDs)-1.5,len(SpecIDs)), label='Spectral type', pad=0)
cbar.ax.set_yticklabels(SpecIDs)

plt.scatter(chosen_color, chosen_G_ABS, c='m', s=1, edgecolor='none')
plt.errorbar(chosen_color[gaiaText], chosen_G_ABS[gaiaText], xerr=chosen_color_err[gaiaText], yerr=chosen_G_ABS_err[gaiaText], c='k', fmt='o', markersize=0, capsize=0.5, capthick=0.5, elinewidth=0.5, zorder=50)

#for i in range(len(gaiaNames)):
#    plt.text(topGcolor[i], topG[i], f'   {distLabel} = {round(z_names[i]/1000, 3)}kpc, {errLabel} = {round(gaiaErr[i])}', c='w', fontsize=4)



# evo:
"""
for i in range(len(starTrackMasses)):
    #plt.plot(track_colors[i], track_MGs[i], linewidth=0.42, color='cyan')
    #plt.text(track_colors[i][0], track_MGs[i][0], f' {PARSECmassList[i]}{massText}', size=3)
    plt.plot(EVO_color[i], EVO_G[i], linewidth=0.42, color='cyan')
    plt.text(EVO_color[i][0], EVO_G[i][0], f' {PARSECmassList[i]}{massText}', size=3)
#"""

# isochrones:
for i in range(len(ISO_G_plot)):
    # all isochrones above 10^8 yr have a weird datapoint at the end,
    # so just remove it
    #if ISO_log_age[i] > 8:
    #    ISO_color[i].pop(-1)
    #    ISO_G[i].pop(-1)
    colorValue = f'{int(np.round(9 * (i/len(ISO_G_plot))))}'
    ageColor = colorValue + colorValue
    ax.plot(ISO_color_plot[i], ISO_G_plot[i], linewidth=0.8, c=f'r', linestyle='--', zorder=10)
    #ax.text(ISO_color[i][0], ISO_G[i][0], f'{int((10**ISO_log_age[i]/1000000))} Myr', fontsize=3)
# and the corresponding text
ax.text(-0.95,-7.76, '1 Myr', fontsize=6)
ax.text(1.9,-7.6, '10 Myr', fontsize=6)
ax.text(2.05,-5.4, '40 Myr', fontsize=6)
ax.text(2.31,-4.55, '100 Myr', fontsize=6)
ax.text(2.5,-3.4, '500 Myr', fontsize=6)
ax.text(2.85,-2.05, '1 Gyr', fontsize=6)
ax.text(3.3,-1.25, '5 Gyr', fontsize=6)

#for i in range(len(HRD_ISO_G)):
#    # all isochrones above 10^8 yr have a weird datapoint at the end,
#    # so just remove it
#    #if HRD_ISO_log_age[i] > 8:
#    #    HRD_ISO_color[i].pop(-1)
#    #    HRD_ISO_G[i].pop(-1)
#    colorValue = f'{int(np.round(9 * (i/len(HRD_ISO_G))))}'
#    ageColor = colorValue + colorValue
#    ax.plot(HRD_ISO_color[i], HRD_ISO_G[i], linewidth=0.42, c=HRD_ISO_colors[i], linestyle='--', label=f'10^{HRD_ISO_log_age[i]} yr iso')
#    #ax.text(HRD_ISO_color[i][0], HRD_ISO_G[i][0], f'10^{HRD_ISO_log_age[i]} yr', fontsize=2.5)

# for isochrone text, think of something, either text halfway the array so it shows up in the middle
# or maybe just different colors and seperate in the legend

"""

# use lime as color, because I used cyan for tracks
for i in range(len(PARSECtimeList)):
    if len(isoLinesColor[i]) > 0:
        colorValue = f'{int(np.round(9 * (i/len(PARSECtimeList))))}'
        ageColor = colorValue + colorValue
        #plt.scatter(isoLinesT[i], isoLinesL[i], s=1, edgecolor='none')
        plt.plot(isoLinesColor[i], isoLinesMG[i], linewidth=0.42, c=f'#{ageColor}FF{ageColor}', linestyle='--')
        if PARSECtimeList[i] <= 0:
            timeText = 0
        else:
            timeText = np.log10(PARSECtimeList[i])
        plt.text(isoLinesColor[i][0], isoLinesMG[i][0], f' 10^{np.round(timeText,1)} yr', size=3)

"""

# add extinction tracks, 20kK and 10kK
# from ALS III paper, https://arxiv.org/pdf/2508.14875
# 20 kK
#ax.plot([-0.62, 1.18, 2.4, 3.4, 4.45],[-1.3, 1.5, 3.65, 5.5, 7.4], linestyle='dashed', color='b', linewidth=0.5)
#ax.plot([-0.360,1.186,2.406,3.465,4.476],[-1.27,1.470,3.690,5.588,7.326], linestyle='dashed', color='b',marker='o',ms=2, mfc='white',mew=0.7, mec='k', linewidth=1, zorder=70)
ax.plot(color_red_20kK,G_red_20kK, linestyle='dashed', color='b',marker='o',ms=2, mfc='white',mew=0.7, mec='k', linewidth=1, zorder=72)
ax.text(2.1,2.95,'20 kK Extinction track', fontsize=6, rotation=-28, horizontalalignment='center', verticalalignment='center')
# 10 kK
#ax.plot([-0.05, 1.4, 2.58, 3.61, 4.65],[1.4, 4, 6.1, 8, 9.8], linestyle='dashed', color='darkturquoise', linewidth=0.5)
#ax.plot([-0.056,1.403,2.591,3.650,4.669],[1.324,3.957,6.123,8.008,9.706], linestyle='dashed', color='darkturquoise',marker='o',ms=2, mfc='white',mew=0.7, mec='k', linewidth=1, zorder=70)
ax.plot(color_red_10kK,G_red_10kK, linestyle='dashed', color='darkturquoise',marker='o',ms=2, mfc='white',mew=0.7, mec='k', linewidth=1, zorder=70)
ax.text(2.4,5.55,'10 kK Extinction track', fontsize=6, rotation=-28, horizontalalignment='center', verticalalignment='center')

ax.plot([-0.560,-0.560,-0.429,-0.273,-0.153,0.000,0.400,0.621,0.832,1.047,1.287,1.422,1.585,1.774,1.843,2.018,2.349],[-5.842,-3.703,-1.939,-0.414,0.709,1.618,2.807,3.610,4.666,5.588,6.484,7.059,7.888,9.037,9.572,10.521,11.698], color='k', linewidth=0.7, zorder=50)
ax.text(1.98,11.1,'ZAMS', fontsize=6, rotation=-45)


# add secondary axes;
# Y: M_G, L_L_sol
# X: G_BP-G_RP, T_eff, (stellar type (optional))
#secax_x = ax.secondary_xaxis('top', functions=(CtoT, TtoC))
#secax_x.set_xlabel(r'T$_{eff}$ $[K]$')
#secax_x.set_xticks([3000, 4000, 30000], [3000, 4000, 30000], size=7)


#secax_y = ax.secondary_yaxis('right', functions=(MtoL, LtoM))
#secax_y.set_ylabel(r'$L/L_{\odot}$')
#secax_y.set_yticks([0.0001, 0.01, 1, 100, 10000], [r'10$^{-4}$', r'10$^{-2}$', r'10$^{0}$', r'10$^{2}$', r'10$^{4}$'], size=7)

# make background darker to get a better contrast
#ax.set_facecolor("gray")
ax.set_aspect(1/3.66666666)

# add vertical lines for Teffs / GAIA colors for spectral class seperation
# and letters of the spectral classes
transitionColors = [-0.45, 0.0, 0.3, 0.65, 0.95, 1.55]
specClassColors = [-0.6,-0.225, 0.15, 0.475, 0.8, 1.25, 1.9]
specClasses = ['O', 'B', 'A', 'F', 'G', 'K', 'M']

#ax.vlines(transitionColors, ymin=-8.6, ymax=16.5, color='k', linestyle='--', linewidth=0.2)
#for i in range(len(specClasses)):
#    ax.text(specClassColors[i],14, f'{specClasses[i]}', fontsize=4, ha="center", va="center")


plt.xticks([-1,0,1,2,3,4,5],[-1,0,1,2,3,4,5], size=7)
plt.yticks([-7.5,-5,-2.5,0,2.5,5,7.5,10,12.5,15], [-7.5,-5,-2.5,0,2.5,5,7.5,10,12.5,15], size=7)
plt.grid(which='major', color='grey', linestyle=':', linewidth=0.2)
plt.grid(which='minor', color='lightgrey', linestyle=':', linewidth=0.2)
plt.minorticks_on()
#plt.legend(loc='upper right', fontsize=7)
plt.tight_layout()
if MC_fileName == 'MC_AgeSamples':
    plt.savefig(f'Figures/candidateFinder/HRD_and_Types_uncorrected.pdf', bbox_inches='tight', dpi=400)
else:
    plt.savefig(f'Figures/candidateFinder/HRD_and_Types_corrected.pdf', bbox_inches='tight', dpi=400)
plt.show()



#%%

# also make a figure where the different extinction models are set out against eachother,
# with spectral types added

plt.scatter(AVs, sfd_AV, s=1, edgecolor='none', c='k')
sc = plt.scatter(AVs[gaiaText], sfd_AV[gaiaText], edgecolor='k', linewidth=0.5, s=10, c=SpecValues, cmap=specCmap, zorder=10)
cbar = plt.colorbar(sc, ticks=np.linspace(0.5,len(SpecIDs)-1.5,len(SpecIDs)), label='Spectral type', pad=0)
cbar.ax.set_yticklabels(SpecIDs)
plt.plot(np.linspace(-100,10000,1000), np.linspace(-100,10000,1000), linestyle='dashed', color='r', label=r'A$_{V,2MASS}$ = A$_{V,dustmap}$')
plt.xlabel('2MASS A$_{V}$ [mag]')
plt.ylabel('sfdmap2 A$_{V}$ [mag]')
plt.xscale('log')
plt.yscale('log')
plt.xlim(0.01,100)
plt.ylim(0.01,100)
plt.savefig('Figures/candidateFinder/ALS3_2MASS_different_AVs_withSpecTypes_log.pdf', dpi=200)
plt.show()

plt.scatter(AVs, sfd_AV, s=1, edgecolor='none', c='k')
sc = plt.scatter(AVs[gaiaText], sfd_AV[gaiaText], edgecolor='k', linewidth=0.5, s=10, c=SpecValues, cmap=specCmap, zorder=10)
cbar = plt.colorbar(sc, ticks=np.linspace(0.5,len(SpecIDs)-1.5,len(SpecIDs)), label='Spectral type', pad=0)
cbar.ax.set_yticklabels(SpecIDs)
plt.plot(np.linspace(-100,10000,1000), np.linspace(-100,10000,1000), linestyle='dashed', color='r', label=r'A$_{V,2MASS}$ = A$_{V,dustmap}$')
plt.xlabel('2MASS A$_{V}$ [mag]')
plt.ylabel('sfdmap2 A$_{V}$ [mag]')
plt.xlim(-1,10)
plt.ylim(-0.2,6)
plt.legend(fontsize=7)
plt.savefig('Figures/candidateFinder/ALS3_2MASS_different_AVs_withSpecTypes.pdf', dpi=200)
plt.show()


# as well as a new 2MASS color-color diagram, but now with spectral types in it
#plt.title('2MASS color-color graph, extinction included')

# add MS intrinsic color track
plt.plot(HmK_0, JmH_0, color='b', linewidth=2, label='MS intrinsic magnitudes, O6V-M6V', zorder=20)

# plot intrinsic color line and < O9 V and M0 V extinction track
AV_dx, AV_dy = get2MASSvectors(0,0,15)
#print(AV_dx, AV_dy)
# < O9 V track
plt.plot([-0.07,-0.07+AV_dx],[-0.16,-0.16+AV_dy], color='k', linestyle='dashed', linewidth=1, zorder=10)
plt.text(0.5,0.72, 'O9 V reddening line', fontsize = 8, rotation=40, zorder=20)
# M0 V track
plt.plot([0.17,0.17+AV_dx],[0.67,0.67+AV_dy], color='k', linestyle='dashed', linewidth=1, zorder=10)
plt.text(0.74,1.54, 'M0 V reddening line', fontsize = 8, rotation=40, zorder=20)

# also add interpretations of types of (non-)reddening
#ArrowAV_dx, ArrowAV_dy = get2MASSvectors(0,0,20)
#plt.arrow(-0.07,-0.16,ArrowAV_dx,ArrowAV_dy, color='k', width=0.01, head_width=0.1, zorder=20)
#plt.text(1.05,2.25, 'Extinction vectors\n'+r'R$_{V}$ = 3.09 $\pm$ 0.03')
#plt.text(1.5,0.2, 'IR (K-band) excess\nGiants or Post-AGB')
#plt.text(-0.9,1.45, 'J-band absorption\nCool giants\nPeculiar objects')

# and add an arrow signifying a change of 1 A_V magnitude (extinction decreases intensity by 1)
# A_V = 2 = (A_J - A_H) / 0.107 -> (A_J - A_H) = 0.214
# A_V = 2 = (A_H - A_K) / 0.063 -> (A_H - A_K) = 0.126
# with R = 3.09 for Milky way dust, find paper that gives all these data
arrowAV_dx, arrowAV_dy = get2MASSvectors(0,0,2)
plt.arrow(1.15,-0.1,arrowAV_dx,arrowAV_dy, color='k', width=0.005, head_width=0.05, zorder=20)
plt.text(1.2,-0.2, r'$A_{V} = 2$', fontsize = 8, zorder=10)

# all error data
plt.errorbar(updatedHmag-updatedKmag, updatedJmag-updatedHmag, yerr=(updatedJmag_err**2 + updatedHmag_err**2)**0.5, xerr=(updatedHmag_err**2 + updatedKmag_err**2)**0.5, color='grey', fmt='o', markersize=0.25, capsize=0, capthick=0, elinewidth=0.05, zorder=0)
# add colored data
plt.scatter(updatedHmag-updatedKmag, updatedJmag-updatedHmag, s=1, c=AVs, cmap='Spectral', vmin=0, vmax=20, zorder=4)

#plt.colorbar(label=r'Extinction $A_{V}$ [mag]')
# candidates
plt.errorbar(updatedHmag[gaiaText]-updatedKmag[gaiaText], updatedJmag[gaiaText]-updatedHmag[gaiaText], yerr=(updatedJmag_err[gaiaText]**2 + updatedHmag_err[gaiaText]**2)**0.5, xerr=(updatedHmag_err[gaiaText]**2 + updatedKmag_err[gaiaText]**2)**0.5, color='k', fmt='o', markersize=0.4, capsize=0.2, capthick=0.2, elinewidth=0.2, zorder=6)
sc = plt.scatter(updatedHmag[gaiaText]-updatedKmag[gaiaText], updatedJmag[gaiaText]-updatedHmag[gaiaText], edgecolor='k', linewidth=0.5, s=10, c=SpecValues, cmap=specCmap, zorder=10)
cbar = plt.colorbar(sc, ticks=np.linspace(0.5,len(SpecIDs)-1.5,len(SpecIDs)), label='Spectral type', pad=0)
cbar.ax.set_yticklabels(SpecIDs)

plt.xlabel(r'$\left( \; H-K_{S} \; \right)$ [mag]')
plt.ylabel(r'$\left( \; J-H \; \right)$ [mag]')
#plt.legend(fontsize=8)
plt.grid()
plt.xlim(-0.2, 1.5)
#plt.xticks([0,1,2], [0,1,2])
plt.ylim(-0.4, 2.5)

plt.savefig('Figures/candidateFinder/ALS3_2MASS_extinction_specTypes.pdf', dpi=200)
plt.show()


AVdifference = []
for i in range(10,1000):
    AVdifference.append(np.median(AVs[np.where(sfd_AV < i/100)[0]]) - np.median(sfd_AV[np.where(sfd_AV < i/100)[0]]))

plt.scatter(np.arange(10,1000,1)/100, AVdifference)
plt.ylabel('AV_NIR - AV_dust [mag]')
plt.xlabel('AV_dust [mag]')
plt.show()


#%%



# now using the BONNSAI results, for stars which have it that is, make a graph setting out the two ages
# they ideally should be a linear relation

#print(BONNSAI_ages[hasBONNSAIresult], 10**np.array(XGLO_ages)[hasBONNSAIresult]/(10**6))
plt.hist(BONNSAI_ages[hasBONNSAIresult] - 10**np.array(XGLO_ages)[hasBONNSAIresult]/(10**6), bins=range(-100,100,10))
plt.xlabel(r'$\tau_{BONNSAI}$ - $\tau_{iso, own}$ [Myr]')
if MC_fileName == 'MC_AgeSamples':
    plt.savefig(f'Figures/candidateFinder/ageComparison_hist_uncorrected.pdf',bbox_inches='tight',dpi=200)
else:
    plt.savefig(f'Figures/candidateFinder/ageComparison_hist_corrected.pdf',bbox_inches='tight',dpi=200)
plt.show()


plt.hist(BONNSAI_ages[hasBONNSAIresult] - 10**np.array(XGLO_dustmap_ages)[hasBONNSAIresult]/(10**6), bins=range(-100,100,10), label=r'A$_{V, dust}$', alpha=0.6)
plt.hist(BONNSAI_ages[hasBONNSAIresult] - 10**np.array(XGLO_dustmap_ages)[hasBONNSAIresult]/(10**6), bins=range(-100,100,10), alpha=0.6, histtype='step', color='k')
plt.hist(BONNSAI_ages[hasBONNSAIresult] - 10**np.array(XGLO_NIR_ages)[hasBONNSAIresult]/(10**6), bins=range(-100,100,10), label=r'A$_{V, NIR}$', alpha=0.6)
plt.hist(BONNSAI_ages[hasBONNSAIresult] - 10**np.array(XGLO_NIR_ages)[hasBONNSAIresult]/(10**6), bins=range(-100,100,10), alpha=0.6, histtype='step', color='brown')
plt.xlabel(r'$\tau_{BONNSAI}$ - $\tau_{iso, own}$ [Myr]')
plt.legend()
plt.savefig(f'Figures/candidateFinder/ageComparison_hist_bothAVmethods.pdf',bbox_inches='tight',dpi=200)
plt.show()

# now plot
sc = plt.scatter(10**np.array(XGLO_ages)[hasBONNSAIresult]/1000000, np.array(BONNSAI_ages)[hasBONNSAIresult], edgecolor='k', linewidth=0.5, s=10, c=np.array(SpecValues)[hasBONNSAIresult], cmap=specCmap, vmin=0, vmax=len(SpecIDs)-1, zorder=20)
cbar = plt.colorbar(sc, ticks=np.linspace(0.5,len(SpecIDs)-1.5,len(SpecIDs)), label='Spectral type')
cbar.ax.set_yticklabels(SpecIDs)
plt.errorbar(10**np.array(XGLO_ages)[hasBONNSAIresult]/1000000, np.array(BONNSAI_ages)[hasBONNSAIresult], xerr=[np.abs(10**(np.array(XGLO_ages)[hasBONNSAIresult]-np.array(XGLO_ages_err)[hasBONNSAIresult][:,0]) - 10**np.array(XGLO_ages)[hasBONNSAIresult])/1000000, np.abs(10**(np.array(XGLO_ages)[hasBONNSAIresult]+np.array(XGLO_ages_err)[hasBONNSAIresult][:,1]) - 10**np.array(XGLO_ages)[hasBONNSAIresult])/1000000], yerr=[np.array(BONNSAI_ages_err)[hasBONNSAIresult][:,0], np.array(BONNSAI_ages_err)[hasBONNSAIresult][:,1]], color='k', fmt='o', markersize=0, capsize=0.2, capthick=0.2, elinewidth=0.2, zorder=5)
plt.plot([-100,5000],[-100,5000], color='k', linestyle='dashed', linewidth=1, zorder=0)
if MC_fileName != 'MC_AgeSamples':
    # add 2x line and more
    plt.plot([-100,5000],[-200,10000], color='k', linestyle=':', linewidth=0.8, zorder=0)
    plt.plot([-100,5000],[-300,15000], color='k', linestyle=':', linewidth=0.6, zorder=0)
    plt.text(50,94,r'$2\cdot\tau_{iso, own} = \tau_{BONNSAI}$', fontsize=8)
    plt.text(-4,94,r'$3\cdot\tau_{iso, own} = \tau_{BONNSAI}$', fontsize=8)
# add text to clarify over and underestimation of ages when comparing
plt.text(3, 50, r'$\tau_{iso, own} < \tau_{BONNSAI}$', rotation=39)
plt.text(45, 2, r'$\tau_{iso, own} > \tau_{BONNSAI}$', rotation=39)
plt.xlabel(r'$\tau_{iso, own}$ [Myr]')
plt.ylabel(r'$\tau_{BONNSAI}$ [Myr]')
plt.xlim(-10,100)
plt.ylim(-10,100)
plt.grid()
if MC_fileName == 'MC_AgeSamples':
    plt.savefig(f'Figures/candidateFinder/ageComparison_1_uncorrected.pdf',bbox_inches='tight',dpi=200)
else:
    plt.savefig(f'Figures/candidateFinder/ageComparison_1_corrected.pdf',bbox_inches='tight',dpi=200)
plt.show()



plt.scatter(-30,-30, edgecolor='k', linewidth=0.7, s=10, c='white', label=r'A$_{V, dust}$')
plt.scatter(-30,-30, edgecolor='r', linewidth=0.5, s=10, c='white', label=r'A$_{V, NIR}$')
plt.scatter(10**np.array(XGLO_dustmap_ages)[hasBONNSAIresult]/1000000, np.array(BONNSAI_ages)[hasBONNSAIresult], edgecolor='k', linewidth=0.7, s=10, c=np.array(SpecValues)[hasBONNSAIresult], cmap=specCmap, vmin=0, vmax=len(SpecIDs)-1, zorder=15)
sc = plt.scatter(10**np.array(XGLO_NIR_ages)[hasBONNSAIresult]/1000000, np.array(BONNSAI_ages)[hasBONNSAIresult], edgecolor='r', linewidth=0.5, s=10, c=np.array(SpecValues)[hasBONNSAIresult], cmap=specCmap, vmin=0, vmax=len(SpecIDs)-1, zorder=20)
cbar = plt.colorbar(sc, ticks=np.linspace(0.5,len(SpecIDs)-1.5,len(SpecIDs)), label='Spectral type')
cbar.ax.set_yticklabels(SpecIDs)
plt.errorbar(10**np.array(XGLO_dustmap_ages)[hasBONNSAIresult]/1000000, np.array(BONNSAI_ages)[hasBONNSAIresult], xerr=[np.abs(10**(np.array(XGLO_dustmap_ages)[hasBONNSAIresult]-np.array(XGLO_dustmap_ages_err)[hasBONNSAIresult][:,0]) - 10**np.array(XGLO_dustmap_ages)[hasBONNSAIresult])/1000000, np.abs(10**(np.array(XGLO_dustmap_ages)[hasBONNSAIresult]+np.array(XGLO_dustmap_ages_err)[hasBONNSAIresult][:,1]) - 10**np.array(XGLO_dustmap_ages)[hasBONNSAIresult])/1000000], yerr=[np.array(BONNSAI_ages_err)[hasBONNSAIresult][:,0], np.array(BONNSAI_ages_err)[hasBONNSAIresult][:,1]], color='k', fmt='o', markersize=0, capsize=0.2, capthick=0.2, elinewidth=0.4, zorder=5)
plt.errorbar(10**np.array(XGLO_NIR_ages)[hasBONNSAIresult]/1000000, np.array(BONNSAI_ages)[hasBONNSAIresult], xerr=[np.abs(10**(np.array(XGLO_NIR_ages)[hasBONNSAIresult]-np.array(XGLO_NIR_ages_err)[hasBONNSAIresult][:,0]) - 10**np.array(XGLO_NIR_ages)[hasBONNSAIresult])/1000000, np.abs(10**(np.array(XGLO_NIR_ages)[hasBONNSAIresult]+np.array(XGLO_NIR_ages_err)[hasBONNSAIresult][:,1]) - 10**np.array(XGLO_NIR_ages)[hasBONNSAIresult])/1000000], yerr=[np.array(BONNSAI_ages_err)[hasBONNSAIresult][:,0], np.array(BONNSAI_ages_err)[hasBONNSAIresult][:,1]], color='r', fmt='o', markersize=0, capsize=0.2, capthick=0.2, elinewidth=0.2, zorder=5, alpha=0.5)
plt.plot([-100,5000],[-100,5000], color='k', linestyle='dashed', linewidth=1, zorder=0)
if MC_fileName != 'MC_AgeSamples':
    # add 2x line and more
    plt.plot([-100,5000],[-200,10000], color='k', linestyle=':', linewidth=0.8, zorder=0)
    plt.plot([-100,5000],[-300,15000], color='k', linestyle=':', linewidth=0.6, zorder=0)
    plt.text(50,94,r'$2\cdot\tau_{iso, own} = \tau_{BONNSAI}$', fontsize=8)
    plt.text(-4,94,r'$3\cdot\tau_{iso, own} = \tau_{BONNSAI}$', fontsize=8)
# add text to clarify over and underestimation of ages when comparing
plt.text(3, 50, r'$\tau_{iso, own} < \tau_{BONNSAI}$', rotation=39)
plt.text(45, 2, r'$\tau_{iso, own} > \tau_{BONNSAI}$', rotation=39)
plt.xlabel(r'$\tau_{iso, own}$ [Myr]')
plt.ylabel(r'$\tau_{BONNSAI}$ [Myr]')
plt.xlim(-10,100)
plt.ylim(-10,100)
plt.grid()
plt.legend(fontsize=8)
plt.savefig(f'Figures/candidateFinder/ageComparison_1_bothAVmethods.pdf',bbox_inches='tight',dpi=200)
plt.show()


sc = plt.scatter(10**np.array(XGLO_ages)[hasBONNSAIresult]/1000000, np.array(BONNSAI_ages)[hasBONNSAIresult], edgecolor='k', linewidth=0.5, s=10, c=np.array(SpecValues)[hasBONNSAIresult], cmap=specCmap, vmin=0, vmax=len(SpecIDs)-1, zorder=20)
cbar = plt.colorbar(sc, ticks=np.linspace(0.5,len(SpecIDs)-1.5,len(SpecIDs)), label='Spectral type')
cbar.ax.set_yticklabels(SpecIDs)
plt.errorbar(10**np.array(XGLO_ages)[hasBONNSAIresult]/1000000, np.array(BONNSAI_ages)[hasBONNSAIresult], xerr=[np.abs(10**(np.array(XGLO_ages)[hasBONNSAIresult]-np.array(XGLO_ages_err)[hasBONNSAIresult][:,0]) - 10**np.array(XGLO_ages)[hasBONNSAIresult])/1000000, np.abs(10**(np.array(XGLO_ages)[hasBONNSAIresult]+np.array(XGLO_ages_err)[hasBONNSAIresult][:,1]) - 10**np.array(XGLO_ages)[hasBONNSAIresult])/1000000], yerr=[np.array(BONNSAI_ages_err)[hasBONNSAIresult][:,0], np.array(BONNSAI_ages_err)[hasBONNSAIresult][:,1]], color='k', fmt='o', markersize=0, capsize=0.2, capthick=0.2, elinewidth=0.2, zorder=5)
plt.plot([-100,5000],[-100,5000], color='k', linestyle='dashed', linewidth=1, zorder=0)
if MC_fileName != 'MC_AgeSamples':
    # add 2x line and more
    plt.plot([-100,5000],[-200,10000], color='k', linestyle=':', linewidth=0.8, zorder=0)
    plt.plot([-100,5000],[-300,15000], color='k', linestyle=':', linewidth=0.6, zorder=0)
    plt.text(1.2,2,r'$2\cdot\tau_{iso, own} = \tau_{BONNSAI}$', fontsize=8, rotation=39)
    plt.text(35,150,r'$3\cdot\tau_{iso, own} = \tau_{BONNSAI}$', fontsize=8, rotation=39)
# add text to clarify over and underestimation of ages when comparing
plt.text(3, 100, r'$\tau_{iso, own} < \tau_{BONNSAI}$', rotation=39)
plt.text(30, 2, r'$\tau_{iso, own} > \tau_{BONNSAI}$', rotation=39)
plt.xlabel(r'$\tau_{iso, own}$ [Myr]')
plt.ylabel(r'$\tau_{BONNSAI}$ [Myr]')
plt.xscale('log')
plt.yscale('log')
plt.xlim(1,1000)
plt.ylim(1,1000)
plt.grid()
if MC_fileName == 'MC_AgeSamples':
    plt.savefig(f'Figures/candidateFinder/ageComparison_1_log_uncorrected.pdf',bbox_inches='tight',dpi=200)
else:
    plt.savefig(f'Figures/candidateFinder/ageComparison_1_log_corrected.pdf',bbox_inches='tight',dpi=200)
plt.show()

# now plot

plt.scatter(np.linspace(0, len(gaiaText), len(gaiaText)+1)[:-1], BONNSAI_ages, c='g', linewidth=0.5, s=10, edgecolor='k', zorder=20)
plt.errorbar(np.linspace(0, len(gaiaText), len(gaiaText)+1)[:-1], BONNSAI_ages, yerr=[np.array(BONNSAI_ages_err)[:,0], np.array(BONNSAI_ages_err)[:,1]], color='k', fmt='o', markersize=0, capsize=0.2, capthick=0.2, elinewidth=0.2, zorder=5)

plt.scatter(np.linspace(0, len(gaiaText), len(gaiaText)+1)[:-1], 10**np.array(XGLO_ages)/1000000, edgecolor='k', linewidth=0.5, s=7, c='r', zorder=20)
plt.errorbar(np.linspace(0, len(gaiaText), len(gaiaText)+1)[:-1], 10**np.array(XGLO_ages)/1000000, yerr=[np.abs(10**(np.array(XGLO_ages)-np.array(XGLO_ages_err)[:,0]) - 10**np.array(XGLO_ages))/1000000, np.abs(10**(np.array(XGLO_ages)+np.array(XGLO_ages_err)[:,1]) - 10**np.array(XGLO_ages))/1000000], color='k', fmt='o', markersize=0, capsize=0.2, capthick=0.2, elinewidth=0.2, zorder=5)

plt.xlim(-1,len(gaiaText)+1)
plt.xticks(np.linspace(0,90,10),np.linspace(0,90,10).astype(int))
plt.ylim(-1,500)
plt.grid()
if MC_fileName == 'MC_AgeSamples':
    plt.savefig(f'Figures/candidateFinder/ageComparison_2_uncorrected.pdf',bbox_inches='tight',dpi=200)
else:
    plt.savefig(f'Figures/candidateFinder/ageComparison_2_corrected.pdf',bbox_inches='tight',dpi=200)
plt.show()

# and make figure showing the distribution of ages
plt.hist(10**np.array(XGLO_ages)/1000000, color='darkturquoise', bins=range(0,200,10), label=f'Own method ({len(XGLO_ages)} XGLOs)')
plt.hist(10**np.array(XGLO_ages)/1000000, histtype='step', color='k', bins=range(0,200,10))
plt.hist(BONNSAI_ages, color='orange', bins=range(0,200,10), alpha=0.5, label=f'BONNSAI ({len(np.where(np.isnan(BONNSAI_ages) == False)[0])} XGLOs)')
plt.hist(BONNSAI_ages, histtype='step', color='red', bins=range(0,200,10), alpha=0.5)
plt.xlabel(r'$\tau$ [Myr]')
plt.legend(fontsize=8)
if MC_fileName == 'MC_AgeSamples':
    plt.savefig(f'Figures/candidateFinder/XGLO_ageEstimation_uncorrected.pdf',bbox_inches='tight')
else:
    plt.savefig(f'Figures/candidateFinder/XGLO_ageEstimation_corrected.pdf',bbox_inches='tight')
plt.show()

#print(BONNSAI_ages, np.where(np.isnan(BONNSAI_ages) == False)[0])

#%%


hasRV = np.where(np.isnan(RV_GAIA) == False)
#print(hasRV)

# radial velocities from the model, compare to RVs of the few known stars
# otherwise, peculiar velocity in the radial component is 0
# find velocities for stars in a database, is not included in ALS3

# UPDATE: AS v_rad IS THE RADIAL COMPONENT IN THE PLANAR FIELD, SO b=0, BUT AS STARS ARE NOT
# AT b=0, WE MUST CORRECT THE RADIAL VELOCITY MEASURED BY A CERATIN AMOUNT
# IF THE STAR ACTUALLY WAS AT b=0, THE COMPLETE MODEL SHOULD BE SUBTRACTED, BUT AS b INCREASES,
# THE RADIAL COMPONENT BECOMES LESS PROMINENT, AS IT IS FURTHER UNALIGNED WITH THE RV DIRECTION,
# AND THUS MUST BE CORRECTED FOR BY A FACTOR OF cos(b), AS THIS CAUSES THE MODEL COMPONENT TO
# BE LESSENED THE HIGHER b BECOMES, WHICH IS MATHEMMATICALLY VALID

# ESSENTIALLY, IT REMOVES ONLY THE PART THAT THE RADIAL VELOCITY HAS DUE TO GALACTIC ROTATION,
# WHICH IS WHY IT MUST BE MULTIPLIED BY cos(b)

# (higher angle with the plane up to 90d causes the 'radial' component to need * cos(b) in it)

RV_meas = v_rad.copy()# * np.cos(np.radians(updatedLATs))
RV_meas_err = v_rad_err.copy()# * np.cos(np.radians(updatedLATs))
RV_model = np.full(len(updatedLATs), np.nan)
RV_model_err = np.full(len(updatedLATs), np.nan)

# now add known RVs to this list
RV_meas[hasRV] = RV_GAIA[hasRV]
RV_model[hasRV] = RV_GAIA[hasRV]
# and errors too
RV_meas_err[hasRV] = RV_GAIA_err[hasRV]
RV_model_err[hasRV] = RV_GAIA_err[hasRV]

# subtract model from array with model/real data, find peculiar RV
# DO NOT FORGET TO DEAL WITH LATITUDINAL COMPONENTS,
# IF B IS 90, THE SUBTRACTED AMOUNT IS 0, AS IT HAS NO ROTATIONAL COMPONENT
# b=0 is 100%, b=-90=90 is 0% rotational component
RV_corr = np.full(len(updatedLATs), np.nan)
RV_corr[hasRV] = RV_model[hasRV] - v_rad[hasRV] * np.cos(np.radians(updatedLATs[hasRV]))

RV_corr_err = np.full(len(updatedLATs), np.nan)
RV_corr_err[hasRV] = ((RV_model_err[hasRV])**2 + (v_rad_err[hasRV] * np.cos(np.radians(updatedLATs[hasRV])))**2)**0.5

# and with zeroes to use in the 3D to value conversion
RV_with_zeroes = np.zeros(len(updatedLATs))
RV_with_zeroes[hasRV] = RV_model[hasRV] - v_rad[hasRV] * np.cos(np.radians(updatedLATs[hasRV]))

RV_with_zeroes_err = np.zeros(len(updatedLATs))
RV_with_zeroes_err[hasRV] = ((RV_model_err[hasRV])**2 + (v_rad_err[hasRV] * np.cos(np.radians(updatedLATs[hasRV])))**2)**0.5

# correct error due to corrections
# because of solar movement, model has no errors, but LSR movement does
RV_err = RV_GAIA_err


# and make error array with zeroes instead of nans to use in 3D vector to value calculations
RV_err_zeroes = np.zeros(len(updatedLATs))
RV_err_zeroes[hasRV] = RV_GAIA_err[hasRV]


#%%


# transverse velocity
fig, ax = plt.subplots(1,3, figsize=(12,4), sharey=True)
fig.subplots_adjust(wspace=0)
#fig.suptitle(r'$v_{T,l}$ distributions', y=1)
ax[0].set_title('modelled values')
ax[0].scatter(x_map, y_map, s=1, edgecolor='none', c=v_t_l, cmap='bwr', vmin=-50, vmax=50)
ax[1].set_title('measured values')
ax[1].scatter(x_map, y_map, s=1, edgecolor='none', c=v_t_l_measured, cmap='bwr', vmin=-50, vmax=50)
ax[2].set_title('corrected, rotation removed')
s = ax[2].scatter(x_map, y_map, s=1, edgecolor='none', c=v_t_l_corr, cmap='bwr', vmin=-50, vmax=50)
fig.colorbar(s, ax=ax, label=r'$v_{T,l}$ [km/s]')
plt.savefig('Figures/candidateFinder/transverseVelocity_Distribution.pdf', dpi=200)
plt.show()


# proper motion in l
fig, ax = plt.subplots(1,3, figsize=(12,4), sharey=True)
fig.subplots_adjust(wspace=0)
#fig.suptitle(r'$\mu_{l}$ distributions', y=1)
ax[0].set_title('modelled values')
ax[0].scatter(x_map, y_map, s=1, edgecolor='none', c=pm_model_l, cmap='bwr', vmin=-5, vmax=5)
ax[1].set_title('measured values')
ax[1].scatter(x_map, y_map, s=1, edgecolor='none', c=updatedPM_long, cmap='bwr', vmin=-5, vmax=5)
ax[2].set_title('corrected, rotation removed')
s = ax[2].scatter(x_map, y_map, s=1, edgecolor='none', c=correctedPM_long, cmap='bwr', vmin=-5, vmax=5)
fig.colorbar(s, ax=ax, label=r'$\mu_{l}$ [mas/yr]')
plt.savefig('Figures/candidateFinder/properMotion_Distribution.pdf', dpi=200)
plt.show()


# radial velocity
fig, ax = plt.subplots(1,3, figsize=(12,4), sharey=True)
fig.subplots_adjust(wspace=0)
#fig.suptitle(r'v$_{rad}$ [km/s] distributions (known RVs only)', y=1)
ax[0].set_title('modelled values')
ax[0].scatter(x_map[hasRV], y_map[hasRV], s=1, edgecolor='none', c=v_rad[hasRV], cmap='bwr', vmin=-100, vmax=100)
ax[1].set_title('measured values')
ax[1].scatter(x_map[hasRV], y_map[hasRV], s=1, edgecolor='none', c=RV_meas[hasRV], cmap='bwr', vmin=-100, vmax=100)
ax[2].set_title('corrected, rotation removed')
s = ax[2].scatter(x_map[hasRV], y_map[hasRV], s=1, edgecolor='none', c=RV_corr[hasRV], cmap='bwr', vmin=-100, vmax=100)
fig.colorbar(s, ax=ax, label=r'$\mu_{l}$ [mas/yr]')
plt.savefig('Figures/candidateFinder/radVel_Distribution.pdf', dpi=200)
plt.show()

#%%

# plots to figure out if there is still any residue from movement of the sun through the LSR
# which can clearly be seen in the initial rotational correction for RV

# longitudinal velocity (only galactic rotation correction so far)
plt.scatter(-10000, -300, c='r', label='All ALS III stars, X')
plt.scatter(-10000, -300, c='b', label='All ALS III stars, Y')
plt.scatter(x_map, correctedPM_long, s=1, c='r', edgecolor='none')
plt.scatter(y_map, correctedPM_long, s=1, c='b', edgecolor='none')
plt.xlim(-4000,4000)
plt.ylim(-80,80)
plt.grid()
#plt.title('Logintudinal velocity, check for correction')
plt.ylabel(r'v$_{T,l}$ [km/s]')
plt.xlabel(r'X/Y$_{GP}$ [pc]')
plt.legend(fontsize=7)
plt.savefig('Figures/candidateFinder/transVel_l_corrected.pdf', dpi=200)
plt.show()

# latitudinal velocity (no correction yet)
plt.scatter(-10000, -300, c='b', label='All ALS III stars')
plt.scatter(z_map, correctedPM_lat, s=1, c='b', edgecolor='none')
plt.xlim(-2000,2000)
plt.ylim(-80,80)
plt.grid()
#plt.title('Latitudinal velocity, check for correction')
plt.ylabel(r'v$_{T,b}$ [km/s]')
plt.xlabel(r'Z$_{GP}$ [pc]')
plt.legend(fontsize=7)
plt.savefig('Figures/candidateFinder/transVel_b_corrected.pdf', dpi=200)
plt.show()

# RV (only galactic rotation correction so far)
plt.scatter(-10000, -300, c='b', label='All ALS III stars, modelled and measured')
plt.scatter(-10000, -300, c='r', label='Stars with measured RV')
plt.errorbar(y_map[hasRV], RV_with_zeroes[hasRV], yerr=RV_with_zeroes_err[hasRV], color='b', fmt='o', markersize=0.0, capsize=0.1, capthick=0.1, elinewidth=0.1, zorder=0)
plt.scatter(y_map, RV_with_zeroes, s=1, c='b', edgecolor='none')
plt.scatter(y_map[hasRV], RV_with_zeroes[hasRV], s=0.5, c='r', edgecolor='none')
#plt.plot(np.linspace(-4000,4000,1000), -10*np.arctan(0.001*np.linspace(-4000,4000,1000)), color='y', linewidth=3)
plt.xlim(-4000,4000)
plt.ylim(-150,150)
plt.grid()
##plt.title('Rotational correction RV, showing solar movement')
#plt.title('Rotationally corrected RV')
plt.ylabel(r'RV$_{corr}$ [km/s]')
plt.xlabel(r'Y$_{GP}$ [pc]')
plt.legend(fontsize=7)
plt.savefig('Figures/candidateFinder/radVel_corrected_SolarMovement_shown.pdf', dpi=200)
plt.show()


#%%

# convert l b and rv into cartesian coordinates
# through a whole heap of trigonometry

'''
# original function, try to rewrite it as I need to also do error propagation
# (which can be hell with dirty formulae)
def determineCartesianVelocities(RVs, vTls, vTbs, longs, lats):
    """
    Determines the cartesian x y z velocity components
    from given radial and transverse velocities,
    and corresponding longitudes and latitudes
    """
    v_x_rad = RVs * np.cos(np.radians(longs)) * np.sin(np.radians(np.multiply(np.add(lats, -90), -1)))
    v_y_rad = RVs * np.sin(np.radians(longs)) * np.sin(np.radians(np.multiply(np.add(lats, -90), -1)))
    v_z_rad = RVs * np.cos(np.radians(np.multiply(np.add(lats, -90), -1)))
    
    v_x_transv_l = np.multiply(vTls,-1) * np.sin(np.radians(longs))
    v_y_transv_l = vTls * np.cos(np.radians(longs))
    v_z_transv_l = np.zeros(len(vTls))
    
    v_x_transv_b = np.multiply(vTbs,-1) * np.cos(np.radians(np.multiply(np.add(lats, -90), -1)))*np.cos(np.radians(longs))
    v_y_transv_b = np.multiply(vTbs,-1) * np.cos(np.radians(np.multiply(np.add(lats, -90), -1)))*np.sin(np.radians(longs))
    v_z_transv_b = vTbs * np.sin(np.radians(np.multiply(np.add(lats, -90), -1)))
    
    v_x = v_x_transv_l + v_x_transv_b + v_x_rad
    v_y = v_y_transv_l + v_y_transv_b + v_y_rad
    v_z = v_z_transv_l + v_z_transv_b + v_z_rad
    
    return v_x, v_y, v_z
'''


def determineCartesianVelocities(RVs, vTls, vTbs, longs, lats, RVs_e=None, vTls_e=None, vTbs_e=None):
    """
    Determines the cartesian x y z velocity components
    from given radial and transverse velocities,
    and corresponding longitudes and latitudes
    IMPORTANT- input errors MUST be formatted as follows: [err_plus_array, err_min_array]
    """
    # simplify values to use in formulae
    l = np.radians(longs)
    b = np.radians(lats)
    cosl = np.cos(l)
    sinl = np.sin(l)
    cosb = np.cos(b)
    sinb = np.sin(b)

    # get components
    # radial
    v_x_rad = RVs * cosl * cosb
    v_y_rad = RVs * sinl * cosb
    v_z_rad = RVs * sinb
    # longitudinal transvere
    v_x_tl = np.multiply(vTls, -1) * sinl
    v_y_tl = vTls * cosl
    v_z_tl = 0.0
    # latitudinal transverse
    v_x_tb = np.multiply(vTbs, -1) * cosl * sinb
    v_y_tb = np.multiply(vTbs, -1) * sinl * sinb
    v_z_tb = vTbs * cosb

    # combine
    v_x = v_x_rad + v_x_tl + v_x_tb
    v_y = v_y_rad + v_y_tl + v_y_tb
    v_z = v_z_rad + v_z_tl + v_z_tb
    
    # and do error propagation
    # check if all errors to start from are given,
    # if not, just make the final errors zero
    if all(arraySpecified is not None for arraySpecified in (RVs_e, vTls_e, vTbs_e)):
        # luckily, propagation is easy, as all components are 1 error rpone value, and summed
        # so its just ( (error_of_value * c)**2 + (other_one * d)**2 )**0.5
        v_x_rad_e = RVs_e * cosl * cosb
        v_y_rad_e = RVs_e * sinl * cosb
        v_z_rad_e = RVs_e * sinb

        v_x_tl_e = np.multiply(vTls_e, -1) * sinl
        v_y_tl_e = vTls_e * cosl
        v_z_tl_e = 0.0

        v_x_tb_e = np.multiply(vTbs_e, -1) * cosl * sinb
        v_y_tb_e = np.multiply(vTbs_e, -1) * sinl * sinb
        v_z_tb_e = vTbs_e * cosb

        v_x_e = ((v_x_rad_e)**2 + (v_x_tl_e)**2 + (v_x_tb_e)**2)**0.5
        v_y_e = ((v_y_rad_e)**2 + (v_y_tl_e)**2 + (v_y_tb_e)**2)**0.5
        v_z_e = ((v_z_rad_e)**2 + (v_z_tl_e)**2 + (v_z_tb_e)**2)**0.5

    else:
        print('No or not all initial spherical errors were given, returning 0.0 errors')
        v_x_e = [np.zeros(len(RVs)),np.zeros(len(RVs))]
        v_y_e = [np.zeros(len(vTls)),np.zeros(len(vTls))]
        v_z_e = [np.zeros(len(vTbs)),np.zeros(len(vTbs))]


    return v_x, v_y, v_z, v_x_e, v_y_e, v_z_e


def determineSphericalVelocities(v_x, v_y, v_z, longs, lats, v_x_e=None, v_y_e=None, v_z_e=None):
    """
    Inverse of determineCartesianVelocities.
    Determines the radial and transverse velocities
    from given cartesian x y z velocity components,
    and corresponding longitudes and latitudes
    IMPORTANT- input errors MUST be formatted as follows: [err_plus_array, err_min_array]
    """
    # simplify (like in the previous function)
    l = np.radians(longs)
    b = np.radians(lats)
    cosl = np.cos(l)
    sinl = np.sin(l)
    cosb = np.cos(b)
    sinb = np.sin(b)

    # get components
    # x / U
    RV_x = v_x * cosl * cosb
    vTls_x = np.multiply(v_x, -1) * sinl
    vTbs_x = np.multiply(v_x, -1) * cosl * sinb
    # y / V
    RV_y = v_y * sinl * cosb
    vTls_y = v_y * cosl
    vTbs_y = np.multiply(v_y, -1) * sinl * sinb
    # z / W
    RV_z = v_z * sinb
    vTls_z = 0.0
    vTbs_z = v_z * cosb
    
    # combine
    RVs = RV_x + RV_y + RV_z
    vTls = vTls_x + vTls_y + vTls_z
    vTbs = vTbs_x + vTbs_y + vTbs_z

    # error propagation
    # check if all errors to start from are given,
    # otherwise, just make the final errors zero
    #if v_x_e == None or v_y_e == None or v_z_e == None:
    if all(arraySpecified is not None for arraySpecified in (v_x_e, v_y_e, v_z_e)):
        # luckily, propagation is easy, as all components are 1 error rpone value, and summed
        # so its just ( (error_of_value * c)**2 + (other_one * d)**2 )**0.5
        RV_x_e = v_x_e * cosl * cosb
        vTls_x_e = np.multiply(v_x_e, -1) * sinl
        vTbs_x_e = np.multiply(v_x_e, -1) * cosl * sinb

        RV_y_e = v_y_e * sinl * cosb
        vTls_y_e = v_y_e * cosl
        vTbs_y_e = np.multiply(v_y_e, -1) * sinl * sinb

        RV_z_e = v_z_e * sinb
        vTls_z_e = 0.0
        vTbs_z_e = v_z_e * cosb

        RVs_e = ((RV_x_e)**2 + (RV_y_e)**2 + (RV_z_e)**2)**0.5
        vTls_e = ((vTls_x_e)**2 + (vTls_y_e)**2 + (vTls_z_e)**2)**0.5
        vTbs_e = ((vTbs_x_e)**2 + (vTbs_y_e)**2 + (vTbs_z_e)**2)**0.5

    else:
        print('No or not all initial Cartesian errors were given, returning 0.0 errors')
        RVs_e = [np.zeros(len(v_x)),np.zeros(len(v_x))]
        vTls_e = [np.zeros(len(v_y)),np.zeros(len(v_y))]
        vTbs_e = [np.zeros(len(v_z)),np.zeros(len(v_z))]


    return RVs, vTls, vTbs, RVs_e, vTls_e, vTbs_e



# testing the two functions (get original dataset back)
#RVs1, vTls1, vTbs1 = [1,2,3],[3,2,1],[1,0,-1]
#RVs1_e, vTls1_e, vTbs1_e = [0.1,0.2,0.3],[0.01,0.02,0.03],[0.1,10,100]
#vx, vy, vz, vx_e, vy_e, vz_e = determineCartesianVelocities(RVs1,vTls1,vTbs1,[1,1,1],[1,1,1],RVs1_e, vTls1_e, vTbs1_e)
#RVs2, vTls2, vTbs2, RVs_e2, vTls_e2, vTbs_e2 = determineSphericalVelocities(vx, vy, vz, [1,1,1],[1,1,1],vx_e, vy_e, vz_e)
#print(f'Values:\nOriginal:{RVs1, vTls1, vTbs1}\nThrough funcs:{RVs2, vTls2, vTbs2}')
#print(f'Errors:\nOriginal:{RVs1_e, vTls1_e, vTbs1_e}\nThrough funcs:{RVs_e2, vTls_e2, vTbs_e2}')



#%%

# create a colormap for 3D velocity vectors
colors = PlaneElevation_nonABS[gaiaText]/1000
norm = Normalize(vmin=-1,vmax=1, clip=False)
norm(colors)
colormap = cm.bwr

# get x y z components of all stars
RV_corr_no_NAN = RV_corr.copy()
RV_corr_no_NAN[np.isnan(RV_corr_no_NAN)] = 0
v_x, v_y, v_z, v_x_e, v_y_e, v_z_e = determineCartesianVelocities(RV_corr_no_NAN, vT_corr_l, vT_corr_b, updatedLONGs, updatedLATs)


# x y z speeds
fig, ax = plt.subplots(1,3, figsize=(12,4), sharey=True)
fig.subplots_adjust(wspace=0)
#fig.suptitle('cartesian velocity distributions', y=1)
ax[0].set_title(r'v$_x$ (left/right)')
ax[0].set_ylabel('y [pc]')
ax[0].scatter(x_map[hasRV], y_map[hasRV], s=1, edgecolor='none', c=v_x[hasRV], cmap='bwr', vmin=-20, vmax=20)
ax[1].set_title(r'v$_y$ (up/down)')
ax[1].set_xlabel('x [pc]')
ax[1].scatter(x_map[hasRV], y_map[hasRV], s=1, edgecolor='none', c=v_y[hasRV], cmap='bwr', vmin=-20, vmax=20)
ax[2].set_title(r'v$_z$ (in/out)')
s = ax[2].scatter(x_map[hasRV], y_map[hasRV], s=1, edgecolor='none', c=v_z[hasRV], cmap='bwr', vmin=-20, vmax=20)
fig.colorbar(s, ax=ax, label=r'v$_{x,y,z}$ [km/s]')
plt.savefig('Figures/candidateFinder/v_xyz_distribution_before.pdf', dpi=200)
plt.show()


#%%

# check what the discrepancy is, and verify it is indeed caused by LSR relative motion

# make subselection of stars with measured RVs
testDISTs = updatedDISTs[hasRV]
testU = v_x[hasRV]
testV = v_y[hasRV]
testW = v_z[hasRV]

# filter on star proximity,
# local neighborhood is roughly 30-100 pc, zo choose a value inbetween, like 70 pc
within100 = np.where(testDISTs < 70)[0]

# filter subselection
print('Velocity trends:\n',
      f'v_x = {np.median(testU[within100])} pm {np.std(testU[within100])} km/s\n',
      f'v_y = {np.median(testV[within100])} pm {np.std(testV[within100])} km/s\n',
      f'v_z = {np.median(testW[within100])} pm {np.std(testW[within100])} km/s')




#%%

# correct for solar movement
# and propogate errors with this correction as well
def getLSRcorrections(RVs, vTls, vTbs, longs, lats, RVs_e, vTls_e, vTbs_e):
    """
    This function corrects for the movement of the sun with respect to the LSR,
    taken from Schönrich et al. (2010)
    IMPORTANT- input errors MUST be formatted as follows: [err_plus_array, err_min_array]
    """
    # get array length
    correctionSize = len(longs)
    # define values from paper and errors on these values
    U_sol = np.ones(correctionSize) * 11.1
    V_sol = np.ones(correctionSize) * 12.24
    W_sol = np.ones(correctionSize) * 7.25
    
    U_e = np.ones(correctionSize) * ((0.69)**2 + (0.75)**2)**0.5
    V_e = np.ones(correctionSize) * ((0.47)**2 + (0.47)**2)**0.5
    W_e = np.ones(correctionSize) * ((0.37)**2 + (0.36)**2)**0.5
    
    U_e_plus = np.ones(correctionSize) * 0.69
    V_e_plus = np.ones(correctionSize) * 0.47
    W_e_plus = np.ones(correctionSize) * 0.37
    
    U_e_min = np.ones(correctionSize) * 0.75
    V_e_min = np.ones(correctionSize) * 0.47
    W_e_min = np.ones(correctionSize) * 0.36
    
    # convert UVW to spherical coordinates (RV, vTl, vTb)
    RVs2, vTls2, vTbs2, RVs_e2, vTls_e2, vTbs_e2 = determineSphericalVelocities(U_sol, V_sol, W_sol, longs, lats, [U_e_plus,U_e_min],[V_e_plus,V_e_min],[W_e_plus,W_e_min])
    # add to measured values
    # with errors
    RVs_corr = RVs + RVs2
    vTls_corr = vTls + vTls2
    vTbs_corr = vTbs + vTbs2
    
    RVs_e_corr = ((np.array(RVs_e))**2 + (np.array(RVs_e2))**2)**0.5
    vTls_e_corr = ((np.array(vTls_e))**2 + (np.array(vTls_e2))**2)**0.5
    vTbs_e_corr = ((np.array(vTbs_e))**2 + (np.array(vTbs_e2))**2)**0.5
    
    
    return RVs_corr, vTls_corr, vTbs_corr, RVs_e_corr, vTls_e_corr, vTbs_e_corr

# do this by inverting what i used
# to convert transverse and radial velocities into cartesian ones
# RV starts with the same plus and min error, but due to LSR correction, gets different values
RVs_corr, vTls_corr, vTbs_corr, RVs_e_corr, vTls_e_corr, vTbs_e_corr = getLSRcorrections(RV_with_zeroes[hasRV], vT_corr_l[hasRV], vT_corr_b[hasRV], updatedLONGs[hasRV], updatedLATs[hasRV], [RV_with_zeroes_err[hasRV],RV_with_zeroes_err[hasRV]], [vT_corr_l_err_plus[hasRV],vT_corr_l_err_min[hasRV]], [vT_corr_b_err_plus[hasRV],vT_corr_b_err_min[hasRV]])

# IMPORTANT: the errors are now shaped as follows => err = [err_plus, err_min]

#RV_corr_no_NAN[gaiaText], vT_corr_l[gaiaText], vT_corr_b[gaiaText], updatedLONGs[gaiaText], updatedLATs[gaiaText], ((vT_corr_l_err_min[gaiaText])**2 + (vT_corr_l_err_plus[gaiaText])**2)**0.5, ((vT_corr_b_err_min[gaiaText])**2 + (vT_corr_b_err_plus[gaiaText])**2)**0.5, RV_corr_err[gaiaText]

#%%

# now for all corrected peculiar velocities, make a histogram for each velocity (RV, l, b)
# one collection for all stars that have an RV measurement
RVs_corr_all, vTls_corr_all, vTbs_corr_all, RVs_e_corr_all, vTls_e_corr_all, vTbs_e_corr_all = getLSRcorrections(RV_with_zeroes[hasRV], vT_corr_l[hasRV], vT_corr_b[hasRV], updatedLONGs[hasRV], updatedLATs[hasRV], [RV_with_zeroes_err[hasRV],RV_with_zeroes_err[hasRV]], [vT_corr_l_err_plus[hasRV],vT_corr_l_err_min[hasRV]], [vT_corr_b_err_plus[hasRV],vT_corr_b_err_min[hasRV]])
# and one for XGLOs only, RV measurements only
XGLO_hasRV = np.where(np.isnan(RV_model[gaiaText]) == False)[0]
PlaneElevation_nA_XGLO = PlaneElevation_nonABS[gaiaText].copy()

PlaneElevation_nA_RV = PlaneElevation_nonABS[hasRV]
#hasRV_XGLO = np.where(PlaneElevation_nonABS[gaiaText] >= topXelevation)[0]
PlaneElevation_nA_RV_XGLO = PlaneElevation_nA_XGLO[XGLO_hasRV]

RVs_corr_XGLO, vTls_corr_XGLO, vTbs_corr_XGLO, RVs_e_corr_XGLO, vTls_e_corr_XGLO, vTbs_e_corr_XGLO = getLSRcorrections(RV_with_zeroes[gaiaText], vT_corr_l[gaiaText], vT_corr_b[gaiaText], updatedLONGs[gaiaText], updatedLATs[gaiaText], [RV_with_zeroes_err[gaiaText],RV_with_zeroes_err[gaiaText]], [vT_corr_l_err_plus[gaiaText],vT_corr_l_err_min[gaiaText]], [vT_corr_b_err_plus[gaiaText],vT_corr_b_err_min[gaiaText]])


# histogram of all peculiar velocities and a cumulative figure
v_pec_all = (RVs_corr_all**2 + vTls_corr_all**2 + vTbs_corr_all**2)**0.5
v_pec_err_all = ((vTls_e_corr_all)**2 + (vTbs_e_corr_all)**2 + (RVs_e_corr_all)**2)**0.5
v_pec_err_min_all = v_pec_err_all[0]
v_pec_err_plus_all = v_pec_err_all[1]
v_pec_XGLO_all = (RVs_corr_XGLO**2 + vTls_corr_XGLO**2 + vTbs_corr_XGLO**2)**0.5
# now filter the XGLOs by which actually have RV measurements
v_pec_XGLO = v_pec_XGLO_all[XGLO_hasRV]

#print(len(v_pec_XGLO), len(PlaneElevation_nA_RV_XGLO))

print(f'There are {len(v_pec_all)} stars in the ALS III catalogue with Gaia DR3 radial velocity measurements.')

bins_used_RV = 400
dotSize = 5

plt.hist(RVs_corr_all, bins=bins_used_RV, range=[-450,450], color='darkturquoise', label='All ALS III stars')
plt.hist(RVs_corr_all, bins=bins_used_RV, range=[-450,450], color='k', histtype='step')
plt.hist(RVs_corr_XGLO, bins=int(bins_used_RV/8), range=[-450,450], color='r', histtype='step', label='XGLOs')
#plt.title(r'RV$_{pec}$ distribution for ALS III stars with RV')
plt.xlabel(r'RV$_{pec}$ [km/s]')
#plt.yscale('log')
plt.grid()
plt.legend()
plt.savefig('Figures/candidateFinder/v_pec_R_distributions_hist.pdf', dpi=150)
plt.show()

plt.scatter(RVs_corr_all, PlaneElevation_nA_RV, s=dotSize, edgecolor='none', c='darkturquoise', label='All ALS III stars')
plt.scatter(RVs_corr_XGLO, PlaneElevation_nonABS[gaiaText], s=dotSize, edgecolor='none', color='r', label='XGLOs')
#plt.title(r'RV$_{pec}$ distribution for ALS III stars with RV')
plt.xlabel(r'RV$_{pec}$ [km/s]')
plt.ylabel(r'Z$_{GP}$ [pc]')
plt.grid()
plt.legend()
plt.savefig('Figures/candidateFinder/v_pec_R_distributions.pdf', dpi=150)
plt.show()

plt.hist(vTls_corr_all, bins=bins_used_RV, range=[-450,450], color='darkturquoise', label='All ALS III stars')
plt.hist(vTls_corr_all, bins=bins_used_RV, range=[-450,450], color='k', histtype='step')
plt.hist(vTls_corr_XGLO, bins=int(bins_used_RV/8), range=[-450,450], color='r', histtype='step', label='XGLOs')
#plt.title(r'v$_{T, l}$ distribution for ALS III stars with RV')
plt.xlabel(r'v$_{T, l}$ [km/s]')
#plt.yscale('log')
plt.grid()
plt.legend()
plt.savefig('Figures/candidateFinder/v_pec_T_l_distributions_hist.pdf', dpi=150)
plt.show()

plt.scatter(vTls_corr_all, PlaneElevation_nA_RV, s=dotSize, edgecolor='none', c='darkturquoise', label='All ALS III stars')
plt.scatter(vTls_corr_XGLO, PlaneElevation_nonABS[gaiaText], s=dotSize, edgecolor='none', color='r', label='XGLOs')
#plt.title(r'v$_{T, l}$ distribution for ALS III stars with RV')
plt.xlabel(r'v$_{T, l}$ [km/s]')
plt.ylabel(r'Z$_{GP}$ [pc]')
plt.grid()
plt.legend()
plt.savefig('Figures/candidateFinder/v_pec_T_l_distributions.pdf', dpi=150)
plt.show()

plt.hist(vTbs_corr_all, bins=bins_used_RV, range=[-450,450], color='darkturquoise', label='All ALS III stars')
plt.hist(vTbs_corr_all, bins=bins_used_RV, range=[-450,450], color='k', histtype='step')
plt.hist(vTbs_corr_XGLO, bins=int(bins_used_RV/8), range=[-450,450], color='r', histtype='step', label='XGLOs')
#plt.title(r'v$_{T, b}$ distribution for ALS III stars with RV')
plt.xlabel(r'v$_{T, b}$ [km/s]')
#plt.yscale('log')
plt.grid()
plt.legend()
plt.savefig('Figures/candidateFinder/v_pec_T_b_distributions_hist.pdf', dpi=150)
plt.show()

plt.scatter(vTbs_corr_all, PlaneElevation_nA_RV, s=dotSize, edgecolor='none', c='darkturquoise', label='All ALS III stars')
plt.scatter(vTbs_corr_XGLO, PlaneElevation_nonABS[gaiaText], s=dotSize, edgecolor='none', color='r', label='XGLOs')
#plt.title(r'v$_{T, b}$ distribution for ALS III stars with RV')
plt.xlabel(r'v$_{T, b}$ [km/s]')
plt.ylabel(r'Z$_{GP}$ [pc]')
plt.grid()
plt.legend()
plt.savefig('Figures/candidateFinder/v_pec_T_b_distributions.pdf', dpi=150)
plt.show()


plt.scatter(v_pec_all, PlaneElevation_nA_RV, s=dotSize, edgecolor='none', c='darkturquoise', label='All ALS III stars')
plt.scatter(v_pec_XGLO, PlaneElevation_nA_RV_XGLO, s=dotSize, edgecolor='none', color='r', label='XGLOs')
plt.vlines(30, ymin=-2000, ymax=2000, linestyle='dashed', color='k', linewidth=2, label='30 km/s runaway threshold')
plt.grid()
plt.xlabel(r'v$_{pec}$ [km/s]')
plt.ylabel(r'Z$_{GP}$ [pc]')
plt.legend()
plt.show()

plt.hist(v_pec_all, bins=420, range=[0,max(v_pec_all)], color='darkturquoise', label='All ALS III stars')
plt.hist(v_pec_all, bins=420, range=[0,max(v_pec_all)], histtype='step', color='k', linewidth=0.75)
plt.hist(v_pec_XGLO, bins=42, range=[0,max(v_pec_all)], histtype='step', color='r', label='XGLOs')
plt.xlabel(r'v$_{pec}$ [km/s]')
#plt.yscale('log')
plt.vlines(30, ymin=0, ymax=200, linestyle='dashed', linewidth=2, color='k', label='30 km/s runaway threshold')
plt.grid()
plt.legend()
plt.show()


# and make cumulative distribution function
hist_all, base_all = np.histogram(v_pec_all, bins=500)
hist_XGLO, base_XGLO = np.histogram(v_pec_XGLO, bins=200)
cumulative_all = np.cumsum(hist_all)
cumulative_XGLO = np.cumsum(hist_XGLO)
# for plotting niceness, add a (0,0) at the front and (max(v_pec_all),len(v_pec_all)) at the end
# to make cumulative of XGLOs plot neater
# at (0,0)
base_XGLO = np.insert(base_XGLO, 0, 0)
cumulative_XGLO = np.insert(cumulative_XGLO, 0, 0)
# go straight up at first datapoint
base_XGLO = np.insert(base_XGLO, 1, base_XGLO[1])
cumulative_XGLO = np.insert(cumulative_XGLO, 1, 0)

base_XGLO = np.append(base_XGLO, base_all[-1])
base_XGLO = np.append(base_XGLO, base_all[-1])
cumulative_XGLO = np.append(cumulative_XGLO, len(v_pec_XGLO))
cumulative_XGLO = np.append(cumulative_XGLO, len(v_pec_XGLO))

#%%

plt.plot(base_all[:-1], np.divide(cumulative_all, max(cumulative_all)), c='darkturquoise', label='All ALS III stars')
plt.plot(base_XGLO[:-1], np.divide(cumulative_XGLO, max(cumulative_XGLO)), c='r', label='XGLOs')
plt.xlabel(r'v$_{pec}$ [km/s]')
#plt.yscale('log')
plt.vlines(30, ymin=0, ymax=1, linestyle='dashed', color='k', linewidth=2, label='30 km/s runaway threshold')
plt.vlines(154, ymin=0, ymax=1, linestyle='dashed', color='k', linewidth=1)
plt.vlines(396, ymin=0, ymax=1, linestyle='dashed', color='k', linewidth=1)
#plt.hlines(0.73, xmin=0, xmax=550, color='k', linestyle='dashed', linewidth=1, label='>73%')
plt.hlines(0.98, xmin=0, xmax=550, color='k', linestyle='dashed', linewidth=1, label='>98%')
#plt.ylim(0.5,1)
#plt.xlim(0,100)
plt.grid()
plt.legend()
plt.savefig('Figures/candidateFinder/cumulative_distr.pdf',dpi=200)
plt.show()

#%%

# also one where I include data where all stars with v lower than 15, 30 and 45 km/s are excluded
velExcl = [15,30,45]
#velExcl = [30]

plt.plot(base_all[:-1], np.divide(cumulative_all, max(cumulative_all)), c='darkturquoise', label='All ALS III stars')
plt.plot(base_XGLO[:-1], np.divide(cumulative_XGLO, max(cumulative_XGLO)), c='r', label='XGLOs')

for i in range(len(velExcl)):
    v_pec_excl = v_pec_all[np.where(v_pec_all >= velExcl[i])[0]]
    hist_vEx, base_vEx = np.histogram(v_pec_excl, bins=500)
    cumulative_vEx = np.cumsum(hist_vEx)
    # fully opaque when v is 0 km/s, half when its any other value
    if velExcl[i] == 30:
        plt.plot(base_vEx[:-1], np.divide(cumulative_vEx, max(cumulative_vEx)), label=rf'v$_{{pec}}$ > {velExcl[i]} km/s')
    else:
        plt.plot(base_vEx[:-1], np.divide(cumulative_vEx, max(cumulative_vEx)), label=rf'v$_{{pec}}$ > {velExcl[i]} km/s', alpha=0.2)
plt.xlabel(r'v$_{pec}$ [km/s]')
#plt.yscale('log')
plt.vlines(30, ymin=0, ymax=1, linestyle='dashed', color='k', linewidth=2, label='30 km/s runaway threshold')
#plt.vlines(135, ymin=0, ymax=1, linestyle='dashed', color='g', linewidth=1)
plt.vlines(154, ymin=0, ymax=1, linestyle='dashed', color='k', linewidth=1)
plt.vlines(396, ymin=0, ymax=1, linestyle='dashed', color='k', linewidth=1)
#plt.hlines(0.73, xmin=0, xmax=550, color='k', linestyle='dashed', linewidth=1, label='>73%')
plt.hlines(0.98, xmin=0, xmax=550, color='k', linestyle='dashed', linewidth=1, label='>98%')
#plt.ylim(0.5,1)
#plt.xlim(0,100)
plt.grid()
plt.legend(fontsize=8)
plt.savefig('Figures/candidateFinder/cumulative_distr_detailed.pdf',dpi=200)
plt.show()

#%%

# now, make a scale length of peculiar velocities, and see which stars are moving the fastest
# best 1% of runaways, so above 4.6 scale speeds
hist_all, base_all = np.histogram(v_pec_all, bins=420)

baseValue, baseValue_err, scaleHeight, scaleHeight_err = computeScaleHeight(v_pec_all[np.where(v_pec_all > 19)[0]], plot_img = False, img_title = "scaleSpeeds")

#print(baseValue, baseValue_err, scaleHeight, scaleHeight_err)
# get exponential of e for scaleheight to determine how much would be above 1%
# e^x = n -> ln(n) = x
# i.e. e^(-x) = 0.01, find x, which is ln(100)
topPortion = np.log(100)
# same criteria for cutoff as used with XGLOs, 11.7... scale heights
topPortion_XGLO_sh = np.log((1/np.exp(-outsideScaleHeight)))
#topPortion = topPortion_XGLO_sh

topPortionPercentage = np.exp(-topPortion)*100
print(f'The top {round(topPortionPercentage,5)}% of peculiar velocities are above {round(topPortion*scaleHeight,2)} km/s using a scaleheight approach beyond the peak at ~19 km/s')

plt.hist(v_pec_all, bins=420, range=[0,max(v_pec_all)], color='darkturquoise', label='All ALS III stars')
plt.hist(v_pec_all, bins=420, range=[0,max(v_pec_all)], histtype='step', color='k', linewidth=0.75)
plt.plot(np.linspace(0,500,100), stellarScaleHeight(np.linspace(0,500,100), baseValue, scaleHeight), color='orange', label=f'Scale speed fit, {round(scaleHeight,2)} $\pm$ {round(scaleHeight_err,2)} km/s')
plt.hist(v_pec_XGLO, bins=42, range=[0,max(v_pec_all)], histtype='step', color='r', label='XGLOs')
plt.xlabel(r'v$_{pec}$ [km/s]')
#plt.yscale('log')
plt.ylim(0, 200)
plt.xlim(0, 200)
plt.vlines(30, ymin=0, ymax=200, linestyle='dashed', linewidth=2, color='k', label='30 km/s runaway threshold')
plt.vlines(topPortion*scaleHeight, ymin=0, ymax=200, color='green')
plt.fill_betweenx(np.linspace(0,500,1000), topPortion*scaleHeight, 500, color='g', alpha=0.2, label=f'{round(topPortionPercentage,5)}% of runaway distribution\n4.6 scale speeds, {round(np.log(100)*scaleHeight,2)} km/s')
plt.grid()
plt.legend(fontsize=9)
plt.savefig('Figures/candidateFinder/v_pec_scaleSpeed_exp.pdf', dpi=200)
plt.show()


# make selection of top 1% runaways
topRunaways = np.where(v_pec_all > topPortion*scaleHeight)[0]
#print(len(topRunaways), len(v_pec), len(PlaneElevation_nA_RV[topRunaways]), len(PlaneElevation_nonABS[hasRV]))
topRunaways_XGLO = np.where(v_pec_XGLO > topPortion*scaleHeight)[0]
#PlaneElevation_nA_RV_XGLO

print(f'This selection using scale height fitting finds {len(topRunaways)} runaways, including {len(topRunaways_XGLO)} XGLOs')

# now make the same images, but now with the top 1% runaways highlighted as well as XGLOs

plt.scatter(v_pec_all[topRunaways], PlaneElevation_nA_RV[topRunaways], s=dotSize, c='white', edgecolor='g', linewidth=1.4, label=f'Top {round(topPortionPercentage,5)}% runaways')
plt.scatter(v_pec_all, PlaneElevation_nA_RV, s=dotSize, edgecolor='none', c='darkturquoise', label='All ALS III stars')
plt.scatter(v_pec_XGLO, PlaneElevation_nA_RV_XGLO, s=dotSize, edgecolor='none', color='r', label='XGLOs')
plt.vlines(30, ymin=-2000, ymax=2000, linestyle='dashed', color='k', linewidth=2, label='30 km/s runaway threshold')
plt.grid()
plt.xlabel(r'v$_{pec}$ [km/s]')
plt.ylabel(r'Z$_{GP}$ [pc]')
plt.legend(fontsize=8)
plt.savefig('Figures/candidateFinder/v_pec_runaway_and_XGLO_exp.pdf', dpi=300)
plt.show()


#%%

# do another form of analysis, where instead of fitting an exponential to the data
# leaving out the v_pec < 15 km/s, fit a skewed normal distribution and get the threshold for
# the xth quartile which holds 1% of datapoints, might be a bit better statistically, and will
# probably produce a similar threshold

# 1% below and 1% above for distributions
lowerErr = 0.01
upperErr = 0.99
#ae, loce, scalee = stats.skewnorm.fit(v_pec_all)
#v_pec_skewNormErrors_1 = stats.skewnorm.ppf([lowerErr, upperErr], ae, loce, scalee)
#v_pec_err = np.abs(np.array(v_pec_skewNormErrors_1) - np.median(v_pec_all))
ae, loce, scalee = stats.lognorm.fit(v_pec_all[np.where(v_pec_all < 250)[0]])
v_pec_skewNormErrors_1 = stats.lognorm.ppf([lowerErr, upperErr], ae, loce, scalee)
v_pec_err = np.abs(np.array(v_pec_skewNormErrors_1) - np.median(v_pec_all))

print(f'The top {round(topPortionPercentage,5)}% of peculiar velocities are above {round(v_pec_skewNormErrors_1[1],2)} km/s using a lognormal fitted approach')


plt.hist(v_pec_all, bins=420, range=[0,max(v_pec_all)], color='darkturquoise', label='All ALS III stars')
plt.hist(v_pec_all, bins=420, range=[0,max(v_pec_all)], histtype='step', color='k', linewidth=0.75)
plt.hist(v_pec_XGLO, bins=42, range=[0,max(v_pec_all)], histtype='step', color='r', label='XGLOs')
plt.plot(np.linspace(0,400, 1000), 5400*stats.lognorm.pdf(np.linspace(0,400, 1000), ae, loce, scalee), color='yellow')
plt.axvline(v_pec_skewNormErrors_1[1], color='g')
plt.xlabel(r'v$_{pec}$ [km/s]')
#plt.yscale('log')
plt.ylim(0, 200)
plt.xlim(0, 200)
plt.vlines(30, ymin=0, ymax=200, linestyle='dashed', linewidth=2, color='k', label='30 km/s runaway threshold')
plt.fill_betweenx(np.linspace(0,500,1000), v_pec_skewNormErrors_1[1], 500, color='g', alpha=0.2, label=f'{round(topPortionPercentage,5)}% of runaway distribution\n> {round(v_pec_skewNormErrors_1[1],2)} km/s')
plt.grid()
plt.legend(loc='upper right', fontsize=9)
plt.savefig('Figures/candidateFinder/v_pec_scaleSpeed_logNorm.pdf', dpi=200)
plt.show()

print(f'{len(np.where(v_pec_all >= 30)[0])} of {len(v_pec_all)} ALS III stars have peculiar velocities greater than 30 km/s ({np.round(100*(len(np.where(v_pec_all >= 30)[0]) / len(v_pec_all)),3)}%), and {len(np.where(v_pec_all >= 15)[0])} greater than 15 km/s ({np.round(100*(len(np.where(v_pec_all >= 15)[0]) / len(v_pec_all)),3)}%).')

# make selection of top 1% runaways
topRunaways = np.where(v_pec_all > v_pec_skewNormErrors_1[1])[0]
#print(len(topRunaways), len(v_pec), len(PlaneElevation_nA_RV[topRunaways]), len(PlaneElevation_nonABS[hasRV]))
topRunaways_XGLO = np.where(v_pec_XGLO > v_pec_skewNormErrors_1[1])[0]
#PlaneElevation_nA_RV_XGLO

print(f'This selection using skewed normal fitting finds {len(topRunaways)} runaways, including {len(topRunaways_XGLO)} XGLOs')

# now make the same images, but now with the top 1% runaways highlighted as well as XGLOs

plt.scatter(v_pec_all[topRunaways], PlaneElevation_nA_RV[topRunaways], s=dotSize, c='white', edgecolor='g', linewidth=1.4, label=f'Top {round(topPortionPercentage,5)}% runaways')
plt.scatter(v_pec_all, PlaneElevation_nA_RV, s=dotSize, edgecolor='none', c='darkturquoise', label='All ALS III stars')
plt.scatter(v_pec_XGLO, PlaneElevation_nA_RV_XGLO, s=dotSize, edgecolor='none', color='r', label='XGLOs')
plt.vlines(30, ymin=-2000, ymax=2000, linestyle='dashed', color='k', linewidth=2, label='30 km/s runaway threshold')
plt.grid()
plt.xlabel(r'v$_{pec}$ [km/s]')
plt.ylabel(r'Z$_{GP}$ [pc]')
plt.legend(fontsize=8)
plt.savefig('Figures/candidateFinder/v_pec_runaway_and_XGLO_logNorm.pdf', dpi=300)
plt.show()


# test if i can get the correct selection using double selections [hasRV][topRunaways]
# IT WORKS
#print(PlaneElevation_nA_RV[topRunaways])
#print(PlaneElevation_nonABS[hasRV][topRunaways])
#print(PlaneElevation_nonABS[hasRV][topRunaways][0])


# for these stars now gather the SIMBAD ids

#runawayStarsToRetrieve = updatedNames[hasRV][topRunaways]
#runawayStarData, runawayStarIndices, runawaySIMBAD_IDs = getSIMBADdata(runawayStarsToRetrieve)

#%%


# make csv file of these runaways to use in traceback script

# then cross correlate that with XGLOs
# stars far above the plane definitely runaways, but stars close to plane can be more massive




#%%



# for plotting, replace all nans in RV_corr with zero,
# as we dont have any data, we will assume the peculiar RV is zero
# (i.e. the observed RV would be exactly what the model predicts)
RV_corr_no_NAN = RV_corr.copy()
RV_corr_no_NAN[np.isnan(RV_corr_no_NAN)] = 0

# replace all values with the corrected ones
# (RV measured source only)
# make copies so that the original are not overwritten
# annoying when rerunning some cells
RV_LSR_corr = RV_corr_no_NAN.copy()
vTl_LSR_corr = vT_corr_l.copy()
vTb_LSR_corr = vT_corr_b.copy()

# replace values with LSR correction
RV_LSR_corr[hasRV] = RVs_corr
vTl_LSR_corr[hasRV] = vTls_corr
vTb_LSR_corr[hasRV] = vTbs_corr

# convert to cartesian
v_x_LSR, v_y_LSR, v_z_LSR, v_x_LSR_e, v_y_LSR_e, v_z_LSR_e = determineCartesianVelocities(RV_LSR_corr, vTl_LSR_corr, vTb_LSR_corr, updatedLONGs, updatedLATs)



# check again for movement in local neighborhood, see if it is (basically) nulled out
# using both the median and figure approach

# make subselection of stars with measured RVs
testDISTs = updatedDISTs[hasRV]
testU = v_x_LSR[hasRV]
testV = v_y_LSR[hasRV]
testW = v_z_LSR[hasRV]

# filter on star proximity,
# local neighborhood is roughly 30-100 pc, zo choose a value inbetween, like 70 pc
within100 = np.where(testDISTs < 70)[0]

# filter subselection
print('Velocity trends:\n',
      f'v_x = {np.median(testU[within100])} pm {np.std(testU[within100])} km/s\n',
      f'v_y = {np.median(testV[within100])} pm {np.std(testV[within100])} km/s\n',
      f'v_z = {np.median(testW[within100])} pm {np.std(testW[within100])} km/s')


fig, ax = plt.subplots(1,3, figsize=(12,4), sharey=True)
fig.subplots_adjust(wspace=0)
#fig.suptitle('cartesian velocity distributions', y=1)
ax[0].set_title(r'v$_x$ (left/right)')
ax[0].set_ylabel('y [pc]')
ax[0].scatter(x_map[hasRV], y_map[hasRV], s=1, edgecolor='none', c=v_x_LSR[hasRV], cmap='bwr', vmin=-20, vmax=20)
ax[1].set_title(r'v$_y$ (up/down)')
ax[1].set_xlabel('x [pc]')
ax[1].scatter(x_map[hasRV], y_map[hasRV], s=1, edgecolor='none', c=v_y_LSR[hasRV], cmap='bwr', vmin=-20, vmax=20)
ax[2].set_title(r'v$_z$ (in/out)')
s = ax[2].scatter(x_map[hasRV], y_map[hasRV], s=1, edgecolor='none', c=v_z_LSR[hasRV], cmap='bwr', vmin=-20, vmax=20)
fig.colorbar(s, ax=ax, label=r'v$_{x,y,z}$ [km/s]')
plt.savefig('Figures/candidateFinder/v_xyz_distribution_after.pdf', dpi=200)
plt.show()



#%%

# create a colormapping for which stars have RV and can be seen in 3D, and which dont
# those that dont will be given RV_pec = 0.0 km/s,
# as we assume it will bbe the same as its surroundings
hasRV_subset = np.where(np.isnan(RV_model[gaiaText]) == False)

# green neams it has RV, blue means it doesnt
# use inverted colors, as these can be seen best against colormap
edgecolors_RV = ['black'] * len(gaiaText)
edgecolors_RV = np.array(edgecolors_RV)
edgecolors_RV[hasRV_subset] = 'lime'
# and now add color for starss that have non-Gaia RVs
edgecolors_RV[changeIndices] = 'red'


#%%


#'''
# even though there is an LSR thing after this,
# the velocities displayed here are corrected for Galactic rotation AND LSR movement

def createAnimation(frameAmount, makeFrames = False):
    # 3D animation
    if makeFrames == True:
        for i in tqdm(range(frameAmount)):
            # Create scatter plot
            fig = plt.figure(figsize=(8,6))
            ax = fig.add_subplot(111, projection='3d')
            
            # add arms
            for k in range(len(gal_arms_R2019)):
                arm_x, arm_y = getArmPositions(gal_arms_R2019[k], 1000, modelToUse='R2019')
                arm_z = np.zeros(len(arm_x))
                ax.scatter3D(arm_x, arm_y, arm_z, c=f'{gal_arm_colors_R2019[k]}', marker='o', s=1, edgecolors='none')
        
            # add misc objects (galactic core)
            for j in range(1):
                ax.scatter3D(misc_object_coords[j][0]/1000, misc_object_coords[j][1]/1000, misc_object_coords[j][2]/1000, c='k', marker='*', edgecolors='none')
                ax.text(misc_object_coords[j][0]/1000, misc_object_coords[j][1]/1000, misc_object_coords[j][2]/1000, f' {misc_object_names[j]}', size=6)
            # plot star data
            scatPlot = ax.scatter3D(x_map/1000, y_map/1000, z_map/1000, c=PlaneElevation_nonABS/1000, cmap='coolwarm', vmin=-topXelevation/4000, vmax=topXelevation/4000, marker='o', s=0.2, edgecolors='none')
            ax.scatter3D(x_map[gaiaText]/1000, y_map[gaiaText]/1000, z_map[gaiaText]/1000, c=PlaneElevation_nonABS[gaiaText]/1000, cmap='bwr', vmin=-1, vmax=1, marker='o', s=3, edgecolors=edgecolors_RV, linewidth=0.42)
            # add names of top X stars
            #for k in range(len(gaiaText)):
            #    ax.text(x_names[k]/1000, y_names[k]/1000, z_names[k]/1000, f'   {distLabel} = {round(z_names[k]/1000, 3)}kpc, {errLabel} = {round(gaiaErr[k])}', size=1.5)
            
            # add vectors for 3D movement
            ax.quiver(x_map[gaiaText]/1000, y_map[gaiaText]/1000, z_map[gaiaText]/1000, v_x_LSR[gaiaText], v_y_LSR[gaiaText], v_z_LSR[gaiaText], color=colormap(norm(colors)), linewidth=0.25, length=0.005, arrow_length_ratio=0.2)
            # and make a scale representation, using the same scalings as the quiver above
            ax.quiver(-8,-8,1.5, 0,0,100, color='k', linewidth=0.25, length=0.005, arrow_length_ratio=0.2)
            ax.text(-8,-8,1.75, r' $v \, = \, 100$ km/s', fontsize=5)
            
            ax.set_xlabel(r'X$_{GP}$ [kpc]')
            ax.set_ylabel(r'Y$_{GP}$ [kpc]')
            ax.set_zlabel(r'Z$_{GP}$ [kpc]')
            ax.axes.set_xlim3d(-10, 10)
            ax.axes.set_ylim3d(-10, 10)
            ax.axes.set_zlim3d(-2, 2)
            ax.set_title('XGLOs and their peculiar velocities')
            ax.view_init(20, (360/frameAmount)*i)
            #fig.colorbar(scatPlot, ax=ax, location='bottom', shrink=0.42, label=r'$Z_{GP}$ [kpc]')
            plt.savefig(f'Figures/candidateFinder/3D_frames/{i:03d}.png', dpi=300)
            plt.close()

#createAnimation(300, True)






#%%

# values to update:
# 'v_pec,T,l [km/s]', 'v_pec_e-,T,l [km/s]', 'v_pec_e+,T,l [km/s]', 'v_pec,T,b [km/s]', 'v_pec_e-,T,l [km/s]', 'v_pec_e+,T,l [km/s]', 'RV_pec [km/s]', 'RV_pec_e [km/s]', 'v_pec [km/s]', 'v_pec_e- [km/s]', 'v_pec_e+ [km/s]'
# vT_corr_l[gaiaText], vT_corr_l_err_min[gaiaText], vT_corr_l_err_plus[gaiaText], vT_corr_b[gaiaText], vT_corr_b_err_min[gaiaText], vT_corr_b_err_plus[gaiaText], RV_corr[gaiaText], RV_corr_err[gaiaText], v_pec_total[gaiaText], v_pec_total_err_min[gaiaText], v_pec_total_err_plus[gaiaText]

# the new versions are:
# RVs_corr, vTls_corr, vTbs_corr, RVs_e_corr, vTls_e_corr, vTbs_e_corr
# and better errors (to be added, upper and lower need to be specified)

# NOTE: this is for XGLOs ONLY!!!
# it uses the same variable names as i used for the collection of all ALS III stars with RV
# measurements, but now it contains ONLY the XGLOs to be added to the csv file in a bit
RVs_corr, vTls_corr, vTbs_corr, RVs_e_corr, vTls_e_corr, vTbs_e_corr = getLSRcorrections(RV_with_zeroes[gaiaText], vT_corr_l[gaiaText], vT_corr_b[gaiaText], updatedLONGs[gaiaText], updatedLATs[gaiaText], [RV_with_zeroes_err[gaiaText],RV_with_zeroes_err[gaiaText]], [vT_corr_l_err_plus[gaiaText],vT_corr_l_err_min[gaiaText]], [vT_corr_b_err_plus[gaiaText],vT_corr_b_err_min[gaiaText]])



# now replace the values for peculiar rv with 0.0 for stars without rv measurement
# as we dont know this, and will assume that it moves with its environment,
# and thus has no movement in its own rest frame, so RV_pec = 0,
# but the errors stay due to LSR correction
hasNoRV_subset = np.where(np.isnan(RV_GAIA[gaiaText]) == True)
RVs_corr[hasNoRV_subset] = 0.0
RVs_e_corr[0][hasNoRV_subset] = 0.0
RVs_e_corr[1][hasNoRV_subset] = 0.0

# also calculate the total peculiar velocity and its error
v_pec_total = ((vTls_corr)**2 + (vTbs_corr)**2 + (RVs_corr)**2)**0.5
v_pec_total_err = ((vTls_e_corr)**2 + (vTbs_e_corr)**2 + (RVs_e_corr)**2)**0.5
v_pec_total_err_plus = v_pec_total_err[0]
v_pec_total_err_min = v_pec_total_err[1]
#v_pec_total_err_min = ((vT_corr_l_err_min)**2 + (vT_corr_b_err_min)**2 + (RV_err_zeroes)**2)**0.5
#v_pec_total_err_plus = ((vT_corr_l_err_plus)**2 + (vT_corr_b_err_plus)**2 + (RV_err_zeroes)**2)**0.5


#%%

# also make figures of vpec over altitude, only using proper motions, no radial component
v_pec_proper = ((vTls_corr)**2 + (vTbs_corr)**2)**0.5 * (vTbs_corr / np.abs(vTbs_corr))
v_pec_proper_err = ((vTls_e_corr)**2 + (vTbs_e_corr)**2)**0.5
v_pec_proper_err_plus = v_pec_proper_err[0]
v_pec_proper_err_min = v_pec_proper_err[1]

# and get definitions for histogram figures
left, width = 0.1, 1
bottom, height = 0.1, 1
spacing = 0


rect_scatter = [left, bottom, width, height]
rect_histx = [left, bottom + height + spacing, width, 0.2]
rect_histy = [left + width + spacing, bottom, 0.2, height]

# start with a square Figure
fig = plt.figure(figsize=(3, 3))

ax = fig.add_axes(rect_scatter)
ax_histx = fig.add_axes(rect_histx, sharex=ax)
ax_histy = fig.add_axes(rect_histy, sharey=ax)

# no labels
ax_histx.tick_params(axis="x", labelbottom=False)
ax_histy.tick_params(axis="y", labelleft=False)

# the scatter plot:
ax.errorbar(np.abs(v_pec_proper), np.abs(PlaneElevation_nonABS[gaiaText]/1000), xerr=[v_pec_proper_err_plus, v_pec_proper_err_min], yerr=[PlaneElevatione_min[gaiaText]/1000, PlaneElevatione_plus[gaiaText]/1000], c='k', fmt='o', markersize=0, capsize=0.5, capthick=0.5, elinewidth=0.5, zorder=2)
sc = ax.scatter(np.abs(v_pec_proper), np.abs(PlaneElevation_nonABS[gaiaText]/1000), edgecolor='k', linewidth=0.5, s=20, c=SpecValues, cmap=specCmap, zorder=10)
cbar = fig.colorbar(sc, ax=ax_histy, ticks=np.linspace(0.5,len(SpecIDs)-1.5,len(SpecIDs)), label='Spectral type', aspect=40, pad=0)
cbar.ax.set_yticklabels(SpecIDs)

# now determine nice limits by hand:
binwidth = 10
xymax = max(np.max(np.abs(np.abs(v_pec_proper))), np.max(np.abs(np.abs(PlaneElevation_nonABS[gaiaText]/1000))))
lim = (int(xymax/binwidth) + 1) * binwidth

#bins = np.arange(-lim, lim + binwidth, binwidth)
ax_histx.hist(np.abs(v_pec_proper), bins=range(0,350,14))
ax_histx.set_xlim(0,360)
ax.set_xlim(0,360)
ax_histy.hist(np.abs(PlaneElevation_nonABS[gaiaText]/1000), bins=14, orientation='horizontal')

ax.set_xlabel(r'$v_{pec}$ [km/s]')
ax.set_ylabel(r'Z$_{GP}$ [kpc]')
plt.savefig('Figures/candidateFinder/vpecOverAlt_ABS.pdf', dpi=200, bbox_inches='tight')
plt.show()




fig = plt.figure(figsize=(3, 3))

ax = fig.add_axes(rect_scatter)
ax_histx = fig.add_axes(rect_histx, sharex=ax)
ax_histy = fig.add_axes(rect_histy, sharey=ax)

# no labels
ax_histx.tick_params(axis="x", labelbottom=False)
ax_histy.tick_params(axis="y", labelleft=False)

# the scatter plot:
sc = ax.scatter((v_pec_proper), (PlaneElevation_nonABS[gaiaText]/1000), edgecolor='k', linewidth=0.5, s=20, c=SpecValues, cmap=specCmap, zorder=10)
cbar = fig.colorbar(sc, ax=ax_histy, ticks=np.linspace(0.5,len(SpecIDs)-1.5,len(SpecIDs)), label='Spectral type', aspect=40, pad=0)
cbar.ax.set_yticklabels(SpecIDs)

# now determine nice limits by hand:
binwidth = 10
xymax = max(np.max(np.abs((v_pec_proper))), np.max((np.abs(PlaneElevation_nonABS[gaiaText]/1000))))
lim = (int(xymax/binwidth) + 1) * binwidth

#bins = np.arange(-lim, lim + binwidth, binwidth)
ax_histx.hist((v_pec_proper), bins=range(-400,400,28))
ax_histy.hist((PlaneElevation_nonABS[gaiaText]/1000), bins=28, orientation='horizontal')

ax.set_xlabel(r'$v_{pec}$ [km/s]')
ax.set_ylabel(r'Z$_{GP}$ [kpc]')
plt.savefig('Figures/candidateFinder/vpecOverAlt.pdf', dpi=200, bbox_inches='tight')
plt.show()



#sc = plt.scatter(v_pec_proper, PlaneElevation_nonABS[gaiaText]/1000, edgecolor='k', linewidth=0.5, s=10, c=SpecValues, cmap=specCmap, zorder=10)
#cbar = plt.colorbar(sc, ticks=np.linspace(0.5,len(SpecIDs)-1.5,len(SpecIDs)), label='Spectral type')
#cbar.ax.set_yticklabels(SpecIDs)
#plt.xlabel(r'$v_{pec}$ [km/s]')
#plt.ylabel(r'Z$_{GP}$ [kpc]')
#plt.savefig('Figures/candidateFinder/vpecOverAlt.pdf', dpi=200)
#plt.show()

#sc = plt.scatter(np.abs(v_pec_proper), np.abs(PlaneElevation_nonABS[gaiaText]/1000), edgecolor='k', linewidth=0.5, s=10, c=SpecValues, cmap=specCmap, zorder=10)
#cbar = plt.colorbar(sc, ticks=np.linspace(0.5,len(SpecIDs)-1.5,len(SpecIDs)), label='Spectral type')
#cbar.ax.set_yticklabels(SpecIDs)
#plt.xlabel(r'$v_{pec}$ [km/s]')
#plt.ylabel(r'Z$_{GP}$ [kpc]')
#plt.savefig('Figures/candidateFinder/vpecOverAlt_ABS.pdf', dpi=200)
#plt.show()

#%%



# once we have the fully corrected peculiar velocities, plot these
runawaySizeMask = 0.05 + (3 * np.divide(PlaneElevation, 2000))# * np.divide(1,np.divide(pecVel, 30)))**2

# the same as the first aitoff image, but now with proper motion vectors in l and b

# extra step to get vectors the same color as the dots in the plot, with cmap and ranges n all
colors = PlaneElevation[gaiaText]/1000
norm = Normalize(vmin=0,vmax=2, clip=False)
norm(colors)
colormap = cm.gnuplot

# make a edgecolor map, toshow which stars have an RV measurement, and can be seen in 3D,
# or if it doesnt, and can only be seen truly in 2D (for which I assume v_pec_RV = 0 for 3D)


fig = plt.figure()
ax = fig.add_subplot(projection="aitoff")
plt.grid(True, linewidth=0.2)
#plt.title(r"Corrected $v_{pec}$ of XGLOs", y=1.1)
ax.invert_xaxis()
distLabel = r'Z$_{GP}$'
#plt.scatter(np.radians(aitoff_LONGs), np.radians(updatedLATs), c=PlaneElevation/1000, cmap='bwr', vmin=0,vmax=2, s=runawaySizeMask, edgecolors='none')
plt.scatter(np.radians(aitoff_LONGs), np.radians(updatedLATs), c=PlaneElevation/1000, cmap='gnuplot', vmin=0,vmax=2, s=sizeMask, edgecolors='none')
plt.scatter(np.radians(aitoff_LONGs[gaiaText]), np.radians(updatedLATs[gaiaText]), c=PlaneElevation[gaiaText]/1000, cmap='gnuplot', vmin=0,vmax=2, s=sizeMask[gaiaText], edgecolors=edgecolors_RV, linewidth=0.1+0.1*sizeMask[gaiaText])
plt.colorbar(location='bottom', aspect=50, label=r'Z$_{GP}$ [$kpc$]')
plt.quiver(np.radians(aitoff_LONGs[gaiaText]), np.radians(updatedLATs[gaiaText]), vTls_corr, vTbs_corr, color=colormap(norm(colors)), width=1/1000, scale=2000)
plt.quiver(np.radians(12), np.radians(65), 0, 100, color='k', width=1/1000, scale=2000)
plt.text(np.radians(13), np.radians(72), r' $v \, = \, 100$ km/s', fontsize=5)
plt.text(np.radians(16), np.radians(69), '(size independent of position on map)', fontsize=1.8)

for i in range(len(constNames)):
    plt.text(np.radians(plottableConstLONGs[i]), np.radians(contsLATs[i]), f' {constNames[i]}', size=6)
    plt.scatter(np.radians(plottableConstLONGs[i]), np.radians(contsLATs[i]), c='green', s=10, marker='x', linewidth=0.42)

# display values and errors of proper motions
#for j in gaiaText:
#    plt.text(np.radians(aitoff_LONGs[j]), np.radians(updatedLATs[j]), f'    ({int(100*round(vT_corr_l[j],2))/100}, {int(100*round(vT_corr_b[j],2))/100}) km/s\n    ±({int(100*round(vT_corr_l_err_plus[j],2))/100}, {int(100*round(vT_corr_b_err_plus[j],2))/100}) km/s', size=1.25)

plt.xticks(np.radians([-150, -120, -90, -60, -30, 0, 30, 60, 90, 120, 150]), ([150, 120, 90, 60, 30, 0, 330, 300, 270, 240, 210]), size=6)
plt.yticks(size=6)
#plt.legend()
plt.savefig('Figures/candidateFinder/runawayCandidates_FINAL_2D.pdf', dpi=500)
plt.show()


#%%


# also make a figure (for the poster mostly) that shows all XGLOs in l,b space,
# with vectors showing uncorrected proper motion in km/s along these axes
#plt.scatter(updatedLONGs[gaiaText], updatedLATs[gaiaText])
#plt.scatter(updatedLONGs, PlaneElevation_nonABS, c='r', s=0.3, edgecolor='none')
#plt.quiver(updatedLONGs[gaiaText], updatedLATs[gaiaText], vTls_corr, vTbs_corr, width=2/1000)
#plt.quiver([0], [np.pi], [0], [100], width=2/1000)
#plt.savefig('Figures/candidateFinder/properMotions_KMS_map_corrected.png', dpi=200)
#plt.show()

# also make a figure (for the poster mostly) that shows all XGLOs in l,b space,
# with vectors showing uncorrected proper motion in km/s along these axes
plt.scatter(aitoff_LONGs[gaiaText], updatedLATs[gaiaText], s=15,edgecolor='none', marker='*', zorder=15)
plt.scatter(0,0,s=20,c='k')
#plt.scatter(updatedLONGs, PlaneElevation_nonABS, c='r', s=0.3, edgecolor='none')
plt.quiver(aitoff_LONGs[gaiaText], updatedLATs[gaiaText], vTls_corr, vTbs_corr, width=2/1000, zorder=20)
plt.quiver(130, 60, [0], [100], width=2/1000)
plt.quiver(130, 60, [100], [0], width=2/1000)
plt.text(130, 60, '100 km/s ', fontsize=7, horizontalalignment='right')
plt.ylim(-90,90)
plt.yticks(np.linspace(-90,90,13), np.linspace(-90,90,13))
plt.xticks(np.linspace(-180,180,13), np.linspace(-180,180,13))
plt.grid(linewidth=0.25)
for i in [9,18,22,29]:
    plt.text(aitoff_LONGs[gaiaText][i], updatedLATs[gaiaText][i], f'{SIMBAD_IDs[i]}', fontsize=5)
plt.savefig('Figures/candidateFinder/properMotions_KMS_map_corrected_b.pdf', dpi=200)
plt.show()

plt.scatter(aitoff_LONGs[gaiaText], updatedLATs[gaiaText], s=6, edgecolor='none', zorder=15)
plt.gca().set_aspect(360/180 * 9/16)
plt.quiver(aitoff_LONGs[gaiaText], updatedLATs[gaiaText], vTls_corr, vTbs_corr, width=2/1000, zorder=20)
plt.ylim(-90,90)
plt.yticks(np.linspace(-90,90,13), np.linspace(-90,90,13))
plt.xticks(np.linspace(-180,180,13), np.linspace(-180,180,13))
plt.savefig('Figures/candidateFinder/properMotions_KMS_map_corrected_b_presentation.pdf', dpi=400)
plt.show()

# also make a figure (for the poster mostly) that shows all XGLOs in l,b space,
# with vectors showing uncorrected proper motion in km/s along these axes
plt.scatter(aitoff_LONGs[gaiaText], PlaneElevation_nonABS[gaiaText], s=15,edgecolor='none', marker='*',zorder=15)
plt.scatter(0,0,s=20,c='k')
#plt.scatter(updatedLONGs, PlaneElevation_nonABS, c='r', s=0.3, edgecolor='none')
plt.quiver(aitoff_LONGs[gaiaText], PlaneElevation_nonABS[gaiaText], vTls_corr, vTbs_corr, width=2/1000, zorder=20)
plt.quiver(130, 1500, [0], [100], width=2/1000)
plt.quiver(130, 1500, [100], [0], width=2/1000)
plt.text(130, 1500, '100 km/s ', fontsize=7, horizontalalignment='right')
plt.yticks(np.linspace(-2000,2000,11), np.linspace(-2000,2000,11))
plt.xticks(np.linspace(-180,180,13), np.linspace(-180,180,13))
plt.grid(linewidth=0.25)
plt.savefig('Figures/candidateFinder/properMotions_KMS_map_corrected_Z.pdf', dpi=200)
plt.show()


#%%

# now make one for the extreme velocity stars

fig = plt.figure()
ax = fig.add_subplot(projection="aitoff")
plt.grid(True, linewidth=0.2)
#plt.title(r" $v_{pec}$ for extreme velocity stars", y=1.1)
ax.invert_xaxis()
distLabel = r'Z$_{GP}$'
#plt.scatter(np.radians(aitoff_LONGs), np.radians(updatedLATs), c=PlaneElevation/1000, cmap='bwr', vmin=0,vmax=2, s=runawaySizeMask, edgecolors='none')
plt.scatter(np.radians(aitoff_LONGs), np.radians(updatedLATs), c=PlaneElevation/1000, cmap='gnuplot', vmin=0,vmax=2, s=sizeMask, edgecolors='none')
plt.scatter(np.radians(aitoff_LONGs[hasRV][topRunaways]), np.radians(updatedLATs[hasRV][topRunaways]), c=PlaneElevation[hasRV][topRunaways]/1000, cmap='gnuplot', vmin=0,vmax=2, s=sizeMask[hasRV][topRunaways], edgecolors='k', linewidth=0.1+0.1*sizeMask[hasRV][topRunaways])
plt.colorbar(location='bottom', aspect=50, label=r'Z$_{GP}$ [$kpc$]')
plt.quiver(np.radians(aitoff_LONGs[hasRV][topRunaways]), np.radians(updatedLATs[hasRV][topRunaways]), vTls_corr_all[topRunaways], vTbs_corr_all[topRunaways], color=colormap(norm(colors)), width=1/1000, scale=2000)
plt.quiver(np.radians(12), np.radians(65), 0, 100, color='k', width=1/1000, scale=2000)
plt.text(np.radians(13), np.radians(72), r' $v \, = \, 100$ km/s', fontsize=5)
plt.text(np.radians(16), np.radians(69), '(size independent of position on map)', fontsize=1.8)

for i in range(len(constNames)):
    plt.text(np.radians(plottableConstLONGs[i]), np.radians(contsLATs[i]), f' {constNames[i]}', size=6)
    plt.scatter(np.radians(plottableConstLONGs[i]), np.radians(contsLATs[i]), c='green', s=10, marker='x', linewidth=0.42)

# display values and errors of proper motions
#for j in gaiaText:
#    plt.text(np.radians(aitoff_LONGs[j]), np.radians(updatedLATs[j]), f'    ({int(100*round(vT_corr_l[j],2))/100}, {int(100*round(vT_corr_b[j],2))/100}) km/s\n    ±({int(100*round(vT_corr_l_err_plus[j],2))/100}, {int(100*round(vT_corr_b_err_plus[j],2))/100}) km/s', size=1.25)

plt.xticks(np.radians([-150, -120, -90, -60, -30, 0, 30, 60, 90, 120, 150]), ([150, 120, 90, 60, 30, 0, 330, 300, 270, 240, 210]), size=6)
plt.yticks(size=6)
#plt.legend()
plt.savefig('Figures/candidateFinder/extremeRunaways_FINAL_2D.pdf', dpi=500)
plt.show()





#%%


# make histograms of peculiar velocities, both uncorrected (i.e. measured) and corrdcted
v_pec_tot_uncorr = (updatedPM_long[gaiaText]**2+ updatedPM_lat[gaiaText]**2 + RV_model[gaiaText]**2)**0.5
v_pec_tot_corr = (vTls_corr**2 + vTbs_corr**2 + RVs_corr**2)**0.5
plt.hist(v_pec_tot_uncorr, bins=range(0,500,20), color='orange', label='uncorrected')
plt.hist(v_pec_tot_uncorr, bins=range(0,500,20), histtype='step', color='grey')
plt.hist(v_pec_tot_corr, bins=range(0,500,20), color='darkturquoise', alpha=0.6, label='corrected')
plt.hist(v_pec_tot_corr, bins=range(0,500,20),  histtype='step', color='k', alpha=0.6)
plt.vlines([30], ymin=0, ymax=21, color='k', linestyle='dashed', linewidth=1, label='30 km/s threshold')
plt.ylim(0,21)
plt.yticks([0,5,10,15,20],[0,5,10,15,20])
plt.xlabel('v$_{tot}$ [km/s]')
plt.legend()
plt.savefig('Figures/candidateFinder/velocityHist_un_corrected.pdf', dpi=200)
plt.show()



plt.hist(v_pec_tot_corr, bins=range(0,500,20), color='darkturquoise', label=r'corrected v$_{pec}$')
plt.hist(v_pec_tot_corr, bins=range(0,500,20),  histtype='step', color='k')
plt.vlines([30], ymin=0, ymax=21, color='k', linestyle='dashed', linewidth=1, label='30 km/s threshold')
plt.ylim(0,21)
plt.yticks([0,5,10,15,20],[0,5,10,15,20])
plt.xlabel('v$_{tot}$ [km/s]')
#plt.legend()
plt.savefig('Figures/candidateFinder/velocityHist_corrected.pdf', dpi=200)
plt.show()

#%%

# also make figure showing current speeds over elevations

# make color coding for above/under plane
is_below_color = np.where(PlaneElevation_nonABS[gaiaText] <= 0.0)[0]

# green neams it has RV, blue means it doesnt
# use inverted colors, as these can be seen best against colormap
is_below_arr = ['green'] * len(gaiaText)
is_below_arr = np.array(is_below_arr)
is_below_arr[is_below_color] = 'red'
# also add those which dont have RV, make black
is_below_arr[np.where(np.isnan(RV_model[gaiaText]) == True)[0]] = 'k'

plt.scatter(-1000,-1000, color='red', label='XGLO above plane')
plt.scatter(-1000,-1000, color='green', label='XGLO below plane')
plt.scatter(-1000,-1000, color='k', label='no RV known')
plt.scatter(v_pec_tot_corr*(vTbs_corr/np.abs(vTbs_corr)), PlaneElevation[gaiaText], color=is_below_arr, zorder=5, s=8, edgecolor='k', linewidth=0.2)
plt.errorbar(v_pec_tot_corr*(vTbs_corr/np.abs(vTbs_corr)), PlaneElevation[gaiaText], color='k', xerr=[v_pec_total_err_min, v_pec_total_err_plus], yerr=[PlaneElevatione_min[gaiaText], PlaneElevatione_plus[gaiaText]], fmt='o', markeredgecolor='none', markersize=1, capsize=0.25, capthick=0.25, elinewidth=0.25)
plt.vlines([-30,30], ymin=600, ymax=2200, color='k', linestyle='dashed', linewidth=1, label='30 km/s threshold')
plt.xlabel('v$_{pec, tot}$ [km/s]')
plt.ylabel(r'Z$_{GP}$ [pc]')
plt.ylim(600,2200)
plt.xlim(-500,500)
plt.grid()
plt.legend()
plt.savefig('Figures/candidateFinder/XGLO_heights_and_speeds.pdf', dpi=200)
plt.show()

plt.scatter(-1000,-1000, color='red', label='XGLO above plane')
plt.scatter(-1000,-1000, color='green', label='XGLO below plane')
plt.scatter(-1000,-1000, color='k', label='no RV known')
plt.scatter(v_pec_tot_corr, PlaneElevation[gaiaText], color=is_below_arr, zorder=5, s=8, edgecolor='k', linewidth=0.2)
plt.errorbar(v_pec_tot_corr, PlaneElevation[gaiaText], color='k', xerr=[v_pec_total_err_min, v_pec_total_err_plus], yerr=[PlaneElevatione_min[gaiaText], PlaneElevatione_plus[gaiaText]], fmt='o', markeredgecolor='none', markersize=1, capsize=0.25, capthick=0.25, elinewidth=0.25)
plt.vlines([30], ymin=600, ymax=2200, color='k', linestyle='dashed', linewidth=1, label='30 km/s threshold')
plt.xlabel('v$_{pec, tot}$ [km/s]')
plt.ylabel(r'Z$_{GP}$ [pc]')
plt.ylim(600,2200)
plt.xlim(-5,500)
plt.grid()
plt.legend()
plt.savefig('Figures/candidateFinder/XGLO_heights_and_speeds_abs.pdf', dpi=200)
plt.show()

plt.scatter(-1000,-1000, color='red', label='XGLO above plane')
plt.scatter(-1000,-1000, color='green', label='XGLO below plane')
plt.scatter(-1000,-1000, color='k', label='no RV known')
plt.scatter(vTbs_corr, PlaneElevation[gaiaText], color=is_below_arr, zorder=5, s=8, edgecolor='k', linewidth=0.2)
plt.errorbar(vTbs_corr, PlaneElevation[gaiaText], color='k', xerr=[vTbs_e_corr[0], vTbs_e_corr[1]], yerr=[PlaneElevatione_min[gaiaText], PlaneElevatione_plus[gaiaText]], fmt='o', markeredgecolor='none', markersize=1, capsize=0.25, capthick=0.25, elinewidth=0.25)
#plt.vlines([-30,30], ymin=600, ymax=2200, color='k', linestyle='dashed', linewidth=1, label='30 km/s threshold')
plt.xlabel('v$_{pec, T,b}$ [km/s]')
plt.ylabel(r'Z$_{GP}$ [pc]')
plt.ylim(600,2200)
plt.xlim(-250,250)
plt.grid()
plt.legend()
plt.savefig('Figures/candidateFinder/XGLO_heights_and_speeds_vbOnly.pdf', dpi=200)
plt.show()

plt.scatter(-1000,-1000, color='red', label='XGLO above plane')
plt.scatter(-1000,-1000, color='green', label='XGLO below plane')
plt.scatter(-1000,-1000, color='k', label='no RV known')
plt.scatter(v_z_LSR[gaiaText], PlaneElevation[gaiaText], color=is_below_arr, zorder=5, s=8, edgecolor='k', linewidth=0.2)
plt.errorbar(v_z_LSR[gaiaText], PlaneElevation[gaiaText], color='k', xerr=[np.array(v_z_LSR_e)[0][gaiaText], np.array(v_z_LSR_e)[1][gaiaText]], yerr=[PlaneElevatione_min[gaiaText], PlaneElevatione_plus[gaiaText]], fmt='o', markeredgecolor='none', markersize=1, capsize=0.25, capthick=0.25, elinewidth=0.25)
#plt.vlines([-30,30], ymin=600, ymax=2200, color='k', linestyle='dashed', linewidth=1, label='30 km/s threshold')
plt.xlabel('v$_{pec, z}$ [km/s]')
plt.ylabel(r'Z$_{GP}$ [pc]')
plt.ylim(600,2200)
plt.xlim(-250,250)
plt.grid()
plt.legend()
plt.savefig('Figures/candidateFinder/XGLO_heights_and_speeds_zOnly.pdf', dpi=200)
plt.show()

#%%

plt.hist(v_z_LSR, bins=100)
plt.show()

plt.hist(v_z_LSR[gaiaText], bins=42)
plt.show()

#print(len(np.where(np.abs(v_z_LSR)[gaiaText] < 1)[0]), len(np.where(np.abs(v_z_LSR)[gaiaText] < 5)[0]), len(np.where(np.abs(v_z_LSR)[gaiaText] < 10)[0]), len(np.where(np.abs(v_z_LSR)[gaiaText] < 30)[0]))

currentDirection = v_z_LSR * PlaneElevation_nonABS
currentDirection = currentDirection / np.abs(currentDirection)

print(f'{len(np.where(currentDirection[gaiaText] > 0)[0])} are moving away from the plane, {len(np.where(currentDirection[gaiaText] < 0)[0])} toward')
print(f'and {len(np.where(np.abs(v_z_LSR)[gaiaText] < 5)[0])} are moving with less than 5 km/s up or down')


#%%

print(updatedRUWE[gaiaText])
plt.hist(updatedRUWE[gaiaText], bins=42)
plt.title('RUWE')
plt.show()


#%%

#%%

#%%

# huge differences in HRD position after correction
# CPD-61 455 - post AGB star / B0.5-1IV-V+K0:, beyond BP-RP=-1, way too blue
# PG 2120+062 - hot subdwarf candidate / sdO9VHe17, one magnitude BP-RP away from ms to the neg side, too blue
# IRAS 01005+7910 - post AGB star / B1.7Ibeq, 0.6 mag left of main sequence, too blue

# smaller weird ones
# LSE 240 - OB type, bit bluer than MS
# BD+23 2769 - B2Vs, a bit too far blue than MS
# PG 1511+367 - B2 horizontal branch star, also a bit bluer than MS


#%%
# ---------------------------------------------------
# with all data gathered,
# write important details to a file
# one detailed one, with all values basically in it
# ---------------------------------------------------


#candidate_headerArray_detailed = ['GAIA DR3 ID', 'SIMBAD ID', 'RA [hh:mm:ss]', 'Dec [dd:mm:ss]', 'Galactic longitude l [d]', 'Galactic latitude b [d]', 'Parallax [mas]', 'Parallax error [mas]', 'Distance [pc]', 'Distance, lower error [pc]', 'Distance, upper error [pc]', 'Plane Elevation [pc]', 'Plane Elevation, lower error [pc]', 'Plane Elevation, upper error [pc]', 'Proper motion in l [mas/yr]', 'Proper motion error in l [mas/yr]', 'Proper motion in b [mas/yr]', 'Proper motion error in b [mas/yr]', 'Radial velocity [km/s]', 'Radial velocity error [km/s]', 'Peculiar velocity in l [km/s]', 'Peculiar velocity lower error in l [km/s]', 'Peculiar velocity upper error in l [km/s]', 'Peculiar velocity in b [km/s]', 'Peculiar velocity lower error in b [km/s]', 'Peculiar velocity upper error in b [km/s]', 'Peculiar radial velocity [km/s]', 'Peculiar radial velocity lower error [km/s]', 'Peculiar radial velocity upper error [km/s]', 'Total peculiar velocity [km/s]', 'Total peculiar velocity lower error [km/s]', 'Total peculiar velocity upper error [km/s]', 'Spectral Type', 'V-band extinction [mag]', 'V-band extinction error [mag]']
#candidate_headerArray_detailed = ['GAIA DR3 ID', 'SIMBAD ID', 'RA [hh:mm:ss]', 'Dec [dd:mm:ss]', 'l [d]', 'b [d]', 'Parallax [mas]', 'Parallax_e [mas]', 'Plane Elevation [pc]', 'Plane Elevation_e- [pc]', 'Plane Elevation_e+ [pc]', 'pm_l [mas/yr]', 'pm_e_l [mas/yr]', 'pm_b [mas/yr]', 'pm_e_b [mas/yr]', 'RV [km/s]', 'RV_e [km/s]', 'v_pec,T,l [km/s]', 'v_pec_e-,T,l [km/s]', 'v_pec_e+,T,l [km/s]', 'v_pec,T,b [km/s]', 'v_pec_e-,T,b [km/s]', 'v_pec_e+,T,b [km/s]', 'RV_pec [km/s]', 'RV_pec_e- [km/s]', 'RV_pec_e+ [km/s]', 'v_pec [km/s]', 'v_pec_e- [km/s]', 'v_pec_e+ [km/s]', 'Spectral Type', 'A_V [mag]', 'A_V_e [mag]']
#candidate_columnArray_detailed = [updatedNames[gaiaText], SIMBAD_IDs, updatedRAs[gaiaText], updatedDECs[gaiaText], updatedLONGs[gaiaText], updatedLATs[gaiaText], updatedPRLXs[gaiaText], updatede_PRLXs[gaiaText], updatedDISTs[gaiaText], updatede_DISTs_min[gaiaText], updatede_DISTs_plus[gaiaText], PlaneElevation_nonABS[gaiaText], PlaneElevatione_min[gaiaText], PlaneElevatione_plus[gaiaText], updatedPM_long[gaiaText], updatedPM_long_err[gaiaText], updatedPM_lat[gaiaText], updatedPM_lat_err[gaiaText], RV_model[gaiaText], RV_GAIA_err[gaiaText], vTls_corr, vTls_e_corr[1], vTls_e_corr[0], vTbs_corr, vTbs_e_corr[1], vTbs_e_corr[0], RVs_corr, RVs_e_corr[1], RVs_e_corr[0], v_pec_total, v_pec_total_err_min, v_pec_total_err_plus, candidateSpecTypes, AVs[gaiaText], sAVs[gaiaText]]

# NOTE: due to how I used upper and lower errors and formatting of the to be written file, i invert
# the position, making sure what came from the LSR correction, with errors as [upper, lower]
# is now saved as [lower, upper]

#candidate_headerArray = ['XGLO ID', 'GAIA DR3 ID', 'SIMBAD ID', 'RA [hh:mm:ss]', 'Dec [dd:mm:ss]', 'Galactic longitude l [d]', 'Galactic latitude b [d]', 'Parallax [mas]', 'Parallax error [mas]', 'RUWE', 'Distance [pc]', 'Distance, lower error [pc]', 'Distance, upper error [pc]', 'Plane Elevation [pc]', 'Plane Elevation, lower error [pc]', 'Plane Elevation, upper error [pc]', 'Gaia DR3 G band apparent magnitude [mag]', 'Gaia DR3 G band apparent magnitude error [mag]', '2MASS J band apparent magnitude [mag]', '2MASS J band apparent magnitude error [mag]', '2MASS  band apparent magnitude [mag]', '2MASS H band apparent magnitude error [mag]', '2MASS K band apparent magnitude [mag]', '2MASS K band apparent magnitude error [mag]', 'Proper motion in l [mas/yr]', 'Proper motion error in l [mas/yr]', 'Proper motion in b [mas/yr]', 'Proper motion error in b [mas/yr]', 'Radial velocity [km/s]', 'Radial velocity error [km/s]', 'Peculiar velocity in l [km/s]', 'Peculiar velocity lower error in l [km/s]', 'Peculiar velocity upper error in l [km/s]', 'Peculiar velocity in b [km/s]', 'Peculiar velocity lower error in b [km/s]', 'Peculiar velocity upper error in b [km/s]', 'Peculiar radial velocity [km/s]', 'Peculiar radial velocity lower error [km/s]', 'Peculiar radial velocity upper error [km/s]', 'Total peculiar velocity [km/s]', 'Total peculiar velocity lower error [km/s]', 'Total peculiar velocity upper error [km/s]', 'V-band extinction, NIR-method [mag]', 'V-band extinction error, NIR-method [mag]', 'V-band extinction, dustmap-method [mag]', 'V-band extinction error, dustmap-method [mag]', 'Spectral Type', 'Spectral Peculiarities', 'NIR corrected isochrone fitted age [Myr]', 'NIR corrected isochrone age lower error [Myr]', 'NIR corrected isochrone age upper error [Myr]', 'Dustmap corrected isochrone fitted age [Myr]', 'Dustmap corrected isochrone age lower error [Myr]', 'Dustmap corrected isochrone age upper error [Myr]', 'BONNSAI age estimate [Myr]', 'BONNSAI age lower error [Myr]', 'BONNSAI age upper error [Myr]']
#candidate_columnArray = [XGLO_IDs, updatedNames[gaiaText], SIMBAD_IDs, updatedRAs[gaiaText], updatedDECs[gaiaText], updatedLONGs[gaiaText], updatedLATs[gaiaText], updatedPRLXs[gaiaText], updatede_PRLXs[gaiaText], updatedRUWE[gaiaText], updatedDISTs[gaiaText], updatede_DISTs_min[gaiaText], updatede_DISTs_plus[gaiaText], PlaneElevation_nonABS[gaiaText], PlaneElevatione_min[gaiaText], PlaneElevatione_plus[gaiaText], updatedGmag[gaiaText], updatedGmag_err[gaiaText], updatedJmag[gaiaText], updatedJmag_err[gaiaText], updatedHmag[gaiaText], updatedHmag_err[gaiaText], updatedKmag[gaiaText], updatedKmag_err[gaiaText], updatedPM_long[gaiaText], updatedPM_long_err[gaiaText], updatedPM_lat[gaiaText], updatedPM_lat_err[gaiaText], RV_model[gaiaText], RV_GAIA_err[gaiaText], vTls_corr, vTls_e_corr[1], vTls_e_corr[0], vTbs_corr, vTbs_e_corr[1], vTbs_e_corr[0], RVs_corr, RVs_e_corr[1], RVs_e_corr[0], v_pec_total, v_pec_total_err_min, v_pec_total_err_plus, AV_NIR, sAV_NIR, AV_dustmap, sAV_dustmap, specTypeManual, simbad_peculs, 10**np.array(XGLO_NIR_ages)/1000000, np.abs(10**(np.array(XGLO_NIR_ages)-np.array(XGLO_NIR_ages_err)[:,0]) - 10**np.array(XGLO_NIR_ages))/1000000, np.abs(10**(np.array(XGLO_NIR_ages)+np.array(XGLO_NIR_ages_err)[:,1]) - 10**np.array(XGLO_NIR_ages))/1000000, 10**np.array(XGLO_dustmap_ages)/1000000, np.abs(10**(np.array(XGLO_dustmap_ages)-np.array(XGLO_dustmap_ages_err)[:,0]) - 10**np.array(XGLO_dustmap_ages))/1000000, np.abs(10**(np.array(XGLO_dustmap_ages)+np.array(XGLO_dustmap_ages_err)[:,1]) - 10**np.array(XGLO_dustmap_ages))/1000000, BONNSAI_ages, BONNSAI_ages_err_min, BONNSAI_ages_err_plus]

candidate_headerArray = ['XGLO ID', 'GAIA DR3 ID', 'SIMBAD ID', 'RA [hh:mm:ss]', 'Dec [dd:mm:ss]', 'Galactic longitude l [d]', 'Galactic latitude b [d]', 'Parallax [mas]', 'Parallax error [mas]', 'RUWE', 'Distance [pc]', 'Distance, lower error [pc]', 'Distance, upper error [pc]', 'Plane Elevation [pc]', 'Plane Elevation, lower error [pc]', 'Plane Elevation, upper error [pc]', 'Gaia DR3 G band apparent magnitude [mag]', 'Gaia DR3 G band apparent magnitude error [mag]', '2MASS J band apparent magnitude [mag]', '2MASS J band apparent magnitude error [mag]', '2MASS  band apparent magnitude [mag]', '2MASS H band apparent magnitude error [mag]', '2MASS K band apparent magnitude [mag]', '2MASS K band apparent magnitude error [mag]', 'Proper motion in l [mas/yr]', 'Proper motion error in l [mas/yr]', 'Proper motion in b [mas/yr]', 'Proper motion error in b [mas/yr]', 'Radial velocity [km/s]', 'Radial velocity error [km/s]', 'Peculiar velocity in l [km/s]', 'Peculiar velocity lower error in l [km/s]', 'Peculiar velocity upper error in l [km/s]', 'Peculiar velocity in b [km/s]', 'Peculiar velocity lower error in b [km/s]', 'Peculiar velocity upper error in b [km/s]', 'Peculiar radial velocity [km/s]', 'Peculiar radial velocity lower error [km/s]', 'Peculiar radial velocity upper error [km/s]', 'Total peculiar velocity [km/s]', 'Total peculiar velocity lower error [km/s]', 'Total peculiar velocity upper error [km/s]', 'V-band extinction, NIR-method [mag]', 'V-band extinction error, NIR-method [mag]', 'V-band extinction, dustmap-method [mag]', 'V-band extinction error, dustmap-method [mag]', 'Spectral Type', 'Spectral Peculiarities', 'NIR corrected isochrone fitted age [Myr]', 'NIR corrected isochrone age lower error [Myr]', 'NIR corrected isochrone age upper error [Myr]', 'Dustmap corrected isochrone fitted age [Myr]', 'Dustmap corrected isochrone age lower error [Myr]', 'Dustmap corrected isochrone age upper error [Myr]', 'NIR corrected isochrone fitted mass [Msol]', 'NIR corrected isochrone mass lower error [Msol]', 'NIR corrected isochrone mass upper error [Msol]', 'Dustmap corrected isochrone fitted mass [Msol]', 'Dustmap corrected isochrone mass lower error [Msol]', 'Dustmap corrected isochrone mass upper error [Msol]', 'BONNSAI age estimate [Myr]', 'BONNSAI age lower error [Myr]', 'BONNSAI age upper error [Myr]']
candidate_columnArray = [XGLO_IDs, updatedNames[gaiaText], SIMBAD_IDs, updatedRAs[gaiaText], updatedDECs[gaiaText], updatedLONGs[gaiaText], updatedLATs[gaiaText], updatedPRLXs[gaiaText], updatede_PRLXs[gaiaText], updatedRUWE[gaiaText], updatedDISTs[gaiaText], updatede_DISTs_min[gaiaText], updatede_DISTs_plus[gaiaText], PlaneElevation_nonABS[gaiaText], PlaneElevatione_min[gaiaText], PlaneElevatione_plus[gaiaText], updatedGmag[gaiaText], updatedGmag_err[gaiaText], updatedJmag[gaiaText], updatedJmag_err[gaiaText], updatedHmag[gaiaText], updatedHmag_err[gaiaText], updatedKmag[gaiaText], updatedKmag_err[gaiaText], updatedPM_long[gaiaText], updatedPM_long_err[gaiaText], updatedPM_lat[gaiaText], updatedPM_lat_err[gaiaText], RV_model[gaiaText], RV_GAIA_err[gaiaText], vTls_corr, vTls_e_corr[1], vTls_e_corr[0], vTbs_corr, vTbs_e_corr[1], vTbs_e_corr[0], RVs_corr, RVs_e_corr[1], RVs_e_corr[0], v_pec_total, v_pec_total_err_min, v_pec_total_err_plus, AV_NIR, sAV_NIR, AV_dustmap, sAV_dustmap, specTypeManual, simbad_peculs, 10**np.array(XGLO_NIR_ages)/1000000, np.abs(10**(np.array(XGLO_NIR_ages)-np.array(XGLO_NIR_ages_err)[:,0]) - 10**np.array(XGLO_NIR_ages))/1000000, np.abs(10**(np.array(XGLO_NIR_ages)+np.array(XGLO_NIR_ages_err)[:,1]) - 10**np.array(XGLO_NIR_ages))/1000000, 10**np.array(XGLO_dustmap_ages)/1000000, np.abs(10**(np.array(XGLO_dustmap_ages)-np.array(XGLO_dustmap_ages_err)[:,0]) - 10**np.array(XGLO_dustmap_ages))/1000000, np.abs(10**(np.array(XGLO_dustmap_ages)+np.array(XGLO_dustmap_ages_err)[:,1]) - 10**np.array(XGLO_dustmap_ages))/1000000, XGLO_NIR_masses, np.array(XGLO_NIR_masses_err)[:,0], np.array(XGLO_NIR_masses_err)[:,1], XGLO_dustmap_masses, np.array(XGLO_dustmap_masses_err)[:,0], np.array(XGLO_dustmap_masses_err)[:,1], BONNSAI_ages, BONNSAI_ages_err_min, BONNSAI_ages_err_plus]


# ALSO: add J H and K and RUWE to the csv file




# also make a file with runaway extremes, and use that to also trace back and look into,
# compare with extraplanar stars
#runaway_headerArray = []
#runaway_columnArray = []


# and one where I only include the absolute minimum,
# making it a super compact csv
# also add fluff, like which constellation is most near instead of galactic coordinates
# and for this short list, combine upper and lower errors into just one
# instead of finding each myself, I searched online for a list of these
constellation_Names = ["Andromeda", "Antlia", "Apus", "Aquarius", "Aquila", "Ara", "Aries", "Auriga", "Boötes", "Caelum", "Camelopardalis", "Cancer", "CanesVenatici", "CanisMajor", "CanisMinor", "Capricornus", "Carina", "Cassiopeia", "Centaurus", "Cepheus", "Cetus", "Chamaeleon", "Circinus", "Columba", "ComaBerenices", "CoronaAustralis", "CoronaBorealis", "Corvus", "Crater", "Crux", "Cygnus", "Delphinus", "Dorado", "Draco", "Equuleus", "Eridanus", "Fornax", "Gemini", "Grus", "Hercules", "Horologium", "Hydra", "Hydrus", "Indus", "Lacerta", "Leo", "LeoMinor", "Lepus", "Libra", "Lupus", "Lynx", "Lyra", "Mensa", "Microscopium", "Monoceros", "Musca", "Norma", "Octans", "Ophiuchus", "Orion", "Pavo", "Pegasus", "Perseus", "Phoenix", "Pictor", "Pisces", "PiscisAustrinus", "Puppis", "Pyxis", "Reticulum", "Sagitta", "Sagittarius", "Scorpius", "Sculptor", "Scutum", "Serpens", "Sextans", "Taurus", "Telescopium", "Triangulum", "TriangulumAustrale", "Tucana", "UrsaMajor", "UrsaMinor", "Vela", "Virgo", "Volans", "Vulpecula"]
constellation_ls = [1.22175941e+02,2.68688030e+02,3.14512800e+02,4.95978857e+01,4.15846105e+01,3.34210309e+02,1.53962276e+02,1.70471532e+02,4.91625520e+01,2.40869021e+02,1.45020243e+02,2.05540308e+02,1.10759813e+02,2.32586610e+02,2.13690523e+02,2.74443602e+01,2.77542430e+02,1.24003329e+02,3.05511365e+02,1.09180548e+02,1.69521355e+02,2.98031598e+02,3.16937748e+02,2.37816415e+02,3.46976811e+02,3.56792502e+02,4.84600744e+01,2.86780227e+02,2.70201877e+02,2.96537929e+02,7.56120418e+01,5.97612531e+01,2.75392755e+02,9.53927551e+01,5.36607877e+01,2.06266145e+02,2.26433057e+02,1.95859562e+02,3.40871486e+02,5.17191790e+01,2.78208519e+02,2.56989068e+02,2.97100631e+02,3.39344714e+02,1.03045802e+02,2.45336693e+02,1.98142128e+02,2.20078238e+02,3.43355508e+02,3.25563006e+02,1.69168316e+02,6.10837649e+01,2.86087180e+02,1.51692164e+01,2.22807105e+02,2.98527884e+02,3.23121377e+02,3.11144201e+02,1.43288133e+01,1.99415183e+02,3.25398163e+02,8.68646979e+01,1.45563006e+02,2.99399067e+02,2.56723322e+02,1.38368403e+02,1.51692164e+01,2.43838811e+02,2.54707057e+02,2.72166396e+02,4.72741181e+01,1.12167615e+01,3.44588104e+02,2.84058921e-01,1.80864322e+01,1.78202054e+01,2.39101127e+02,1.76118855e+02,3.46689314e+02,1.40174668e+02,3.23507916e+02,3.26298981e+02,1.55697407e+02,1.10810128e+02,2.58799678e+02,3.07617928e+02,2.82605381e+02,6.65852211e+01]
constellation_bs = [-25.45003449,19.85916074,-17.05631684,-50.2179568,-9.19535875,-11.19494324,-35.58719321,9.74847337,65.58801006,-40.99122509,35.66359311,32.00070335,76.68214153,-10.4028044,12.94099476,-36.93246973,-9.09998578,-2.85393476,15.7988021,11.85037392,-66.45110544,-18.20536659,-3.6786331,-37.0292947,80.32764074,-18.57617584,48.78649395,41.25289613,35.69198354,2.23163335,5.28856952,-24.7730942,-36.08797341,36.08797341,-25.58998956,-59.7803364,-61.71763393,10.78898187,-56.77282505,36.02711401,-50.50593178,27.19907741,-41.34271389,-47.73547695,-7.92616025,61.54489341,52.46411778,-33.14567836,37.58215352,12.14825528,36.00209319,25.07449103,-29.45319956,-39.64509606,-2.66201996,-7.56930382,7.76422008,-34.21788119,13.04699155,-14.50762368,-31.21121532,-39.9416508,-12.14825528,-67.06947917,-38.07091951,-51.71224285,-39.64509606,-5.67681406,10.48898131,-44.23314175,4.92826916,-12.87554754,17.23405598,-84.48714229,6.65475124,46.80952888,40.72149273,-27.82207094,-21.75701002,-30.56578139,-11.27956086,-43.54867367,52.16985502,38.15763752,-0.50733066,62.7938193,-19.80224693,-8.25534254]
closestConstellations = []
closestConstellations_angDist = []

# function to determine the closest constellation using galactic coords
def nearest_constellation(star_l, star_b, names, l_array, b_array):
    """
    Find nearest constellation centroid to a star
    given separate arrays.
    """
    star_l, star_b, l_array, b_array = map(np.radians, [star_l, star_b, l_array, b_array])

    cos_d = (np.sin(star_b) * np.sin(b_array) + np.cos(star_b) * np.cos(b_array) * np.cos(star_l - l_array))
    
    distances = np.degrees(np.arccos(np.clip(cos_d, -1.0, 1.0)))

    idx = np.argmin(distances)

    return names[idx], distances[idx]


# find for all candidates
for i in gaiaText:
    name, distance = nearest_constellation(updatedLONGs[i], updatedLATs[i], constellation_Names, constellation_ls, constellation_bs)
    closestConstellations.append(name)
    closestConstellations_angDist.append(distance)


candidate_headerArray_compact = ['GAIA DR3 ID', 'SIMBAD ID', 'Right Ascension [hh:mm:ss]', 'Declination [dd:mm:ss]', 'Closest constellation', 'Angular distance to closest constellation [deg]', 'Plane Elevation [pc]', 'Plane Elevation error [pc]', 'Peculiar velocity in l [km/s]', 'Peculiar velocity error in l [km/s]', 'Peculiar velocity in b [km/s]', 'Peculiar velocity error in b [km/s]', 'Peculiar radial velocity [km/s]', 'Peculiar radial velocity error [km/s]', 'Total peculiar velocity [km/s]', 'Total peculiar velocity error [km/s]', 'Spectral Type', 'V-band extinction [mag]', 'V-band extinction error [mag]', 'XGLO ID']
candidate_columnArray_compact = [updatedNames[gaiaText], SIMBAD_IDs, updatedRAs[gaiaText], updatedDECs[gaiaText], closestConstellations, closestConstellations_angDist, PlaneElevation_nonABS[gaiaText], ((PlaneElevatione_min[gaiaText])**2 + (PlaneElevatione_plus[gaiaText])**2)**0.5, vTls_corr, ((vTls_e_corr[1])**2 + (vTls_e_corr[0])**2)**0.5, vTbs_corr, ((vTbs_e_corr[1])**2 + (vTbs_e_corr[0])**2)**0.5, RVs_corr, ((RVs_e_corr[1])**2 + (RVs_e_corr[0])**2)**0.5, v_pec_total, ((v_pec_total_err_min)**2 + (v_pec_total_err_plus)**2)**0.5, candidateSpecTypes, AVs[gaiaText], sAVs[gaiaText], XGLO_IDs]


# use SIMBAD_IDs instead of candidateSIMBADnames, as SIMBAD_IDs contains all IDs,
# and candidateSIMBADnames does not for whatever reason, possibly an issue with SIMBAD

# create the files
# detailed file
if MC_fileName == 'MC_AgeSamples':
    writeCSV('XGLOs_details_uncorrected', updatedNames[gaiaText], candidate_headerArray, candidate_columnArray)
else:
    writeCSV('XGLOs_details', updatedNames[gaiaText], candidate_headerArray, candidate_columnArray)
#writeCSV('XGLOs_details_updatedRotCurve', updatedNames[gaiaText], candidate_headerArray, candidate_columnArray)


# file with extreme runaways
#RVs_corr_all, vTls_corr_all, vTbs_corr_all, RVs_e_corr_all, vTls_e_corr_all, vTbs_e_corr_all = getLSRcorrections(RV_with_zeroes[hasRV], vT_corr_l[hasRV], vT_corr_b[hasRV], updatedLONGs[hasRV], updatedLATs[hasRV], [RV_with_zeroes_err[hasRV],RV_with_zeroes_err[hasRV]], [vT_corr_l_err_plus[hasRV],vT_corr_l_err_min[hasRV]], [vT_corr_b_err_plus[hasRV],vT_corr_b_err_min[hasRV]])
#v_pec = (RVs_corr_all**2 + vTls_corr_all**2 + vTbs_corr_all**2)**0.5
# v_pec is only as long as hasRV has indices
#topRunaways = np.where(v_pec > topPortion*scaleHeight)[0]
# so topRunaways is a selection within the hasRV slection
# first, use the original complete arrays toghether with hasRV instead of gaiaText to get all,
# and then only use the [topRunaways] from that second array for values to save to a file

# to fix:
# runaway SIMBAD_IDs, specTypeManual and simbad_peculs

# also, for the updates velocities, as there is an extra selection filter, put the [0] or [1] in front
# otherwise, errors due to array structure
runaway_headerArray = ['GAIA DR3 ID', 'SIMBAD ID', 'RA [hh:mm:ss]', 'Dec [dd:mm:ss]', 'Galactic longitude l [d]', 'Galactic latitude b [d]', 'Parallax [mas]', 'Parallax error [mas]', 'Distance [pc]', 'Distance, lower error [pc]', 'Distance, upper error [pc]', 'Plane Elevation [pc]', 'Plane Elevation, lower error [pc]', 'Plane Elevation, upper error [pc]', 'Proper motion in l [mas/yr]', 'Proper motion error in l [mas/yr]', 'Proper motion in b [mas/yr]', 'Proper motion error in b [mas/yr]', 'Radial velocity [km/s]', 'Radial velocity error [km/s]', 'Peculiar velocity in l [km/s]', 'Peculiar velocity lower error in l [km/s]', 'Peculiar velocity upper error in l [km/s]', 'Peculiar velocity in b [km/s]', 'Peculiar velocity lower error in b [km/s]', 'Peculiar velocity upper error in b [km/s]', 'Peculiar radial velocity [km/s]', 'Peculiar radial velocity lower error [km/s]', 'Peculiar radial velocity upper error [km/s]', 'Total peculiar velocity [km/s]', 'Total peculiar velocity lower error [km/s]', 'Total peculiar velocity upper error [km/s]', 'V-band extinction [mag]', 'V-band extinction error [mag]', 'Spectral Type', 'Spectral Peculiarities']
#runaway_columnArray = [updatedNames[hasRV][topRunaways], runawaySIMBAD_IDs, updatedRAs[hasRV][topRunaways], updatedDECs[hasRV][topRunaways], updatedLONGs[gaiaText], updatedLATs[hasRV][topRunaways], updatedPRLXs[hasRV][topRunaways], updatede_PRLXs[hasRV][topRunaways], updatedDISTs[hasRV][topRunaways], updatede_DISTs_min[hasRV][topRunaways], updatede_DISTs_plus[hasRV][topRunaways], PlaneElevation_nonABS[hasRV][topRunaways], PlaneElevatione_min[hasRV][topRunaways], PlaneElevatione_plus[hasRV][topRunaways], updatedPM_long[hasRV][topRunaways], updatedPM_long_err[hasRV][topRunaways], updatedPM_lat[hasRV][topRunaways], updatedPM_lat_err[hasRV][topRunaways], RV_model[hasRV][topRunaways], RV_GAIA_err[hasRV][topRunaways], vTls_corr_all[topRunaways], vTls_e_corr_all[topRunaways][1], vTls_e_corr_all[topRunaways][0], vTbs_corr_all[topRunaways], vTbs_e_corr_all[topRunaways][1], vTbs_e_corr_all[topRunaways][0], RVs_corr_all[topRunaways], RVs_e_corr_all[topRunaways][1], RVs_e_corr_all[topRunaways][0], v_pec_all[topRunaways], v_pec_err_min_all[topRunaways], v_pec_err_plus_all[topRunaways], AVs[hasRV][topRunaways], sAVs[hasRV][topRunaways], IR_ex[hasRV][topRunaways], IR_ex_err[hasRV][topRunaways], np.zeros(len(runawaySIMBAD_IDs)), np.zeros(len(runawaySIMBAD_IDs))]
tempNANarray = np.empty(len(updatedNames[hasRV][topRunaways]))
tempNANarray[:] = np.nan
runaway_columnArray = [updatedNames[hasRV][topRunaways], tempNANarray, updatedRAs[hasRV][topRunaways], updatedDECs[hasRV][topRunaways], updatedLONGs[hasRV][topRunaways], updatedLATs[hasRV][topRunaways], updatedPRLXs[hasRV][topRunaways], updatede_PRLXs[hasRV][topRunaways], updatedDISTs[hasRV][topRunaways], updatede_DISTs_min[hasRV][topRunaways], updatede_DISTs_plus[hasRV][topRunaways], PlaneElevation_nonABS[hasRV][topRunaways], PlaneElevatione_min[hasRV][topRunaways], PlaneElevatione_plus[hasRV][topRunaways], updatedPM_long[hasRV][topRunaways], updatedPM_long_err[hasRV][topRunaways], updatedPM_lat[hasRV][topRunaways], updatedPM_lat_err[hasRV][topRunaways], RV_model[hasRV][topRunaways], RV_GAIA_err[hasRV][topRunaways], vTls_corr_all[topRunaways], vTls_e_corr_all[1][topRunaways], vTls_e_corr_all[0][topRunaways], vTbs_corr_all[topRunaways], vTbs_e_corr_all[1][topRunaways], vTbs_e_corr_all[0][topRunaways], RVs_corr_all[topRunaways], RVs_e_corr_all[1][topRunaways], RVs_e_corr_all[0][topRunaways], v_pec_all[topRunaways], v_pec_err_min_all[topRunaways], v_pec_err_plus_all[topRunaways], AVs[hasRV][topRunaways], sAVs[hasRV][topRunaways], tempNANarray, tempNANarray]

if MC_fileName == 'MC_AgeSamples':
    writeCSV('extremeRunaways_details_uncorrected', updatedNames[hasRV][topRunaways], runaway_headerArray, runaway_columnArray)
else:
    writeCSV('extremeRunaways_details', updatedNames[hasRV][topRunaways], runaway_headerArray, runaway_columnArray)




# compact file and written text file about the data
#writeCSV('XGLOs_compact', updatedNames[gaiaText], candidate_headerArray_compact, candidate_columnArray_compact)
# now make a text file easily readable from the csv
#printCSV('XGLOs_compact', False, True)

#%%


print('end of file')


























