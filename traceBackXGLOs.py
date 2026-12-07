### Code by Rembrand Ruppert, BSc (now MSc)
### Master thesis 2025-2026, under prof. dr. Lex Kaper
### As well as the paper Ruppert & Kaper, 2026 (in prep.)
### Massive Stars at Extreme Heights above the Galactic Plane


# This code aims to read stored reduced data collected by candidateFinder.py,
# using it to trace back star paths and find the time since each left the galactic plane
# and the path they took, tracing back their origin cluster (or find something else),
# by using current peculiar velocities and the galactic potential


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
from scipy.interpolate import interpn, interp1d
import matplotlib.colors as colors
from matplotlib.colors import Normalize, TwoSlopeNorm
import matplotlib.cm as cm
import os
import csv
from scipy import interpolate, stats
from astroquery.gaia import Gaia
from astroquery.simbad import Simbad
import galpy.potential.Potential as gp_POT
# all documentation states it is 'bovy_conversion', but if I look in the sourcecode,
# the function to convert natural to physical units is now called simply 'conversion'
from galpy.util import conversion
from galpy.potential import NFWPotential, vcirc, evaluatePotentials, plotRotcurve, calcRotcurve, evaluateRforces, evaluatezforces
from galpy.orbit import Orbit
from galpy.potential.mwpotentials import MWPotential2014, McMillan17
import SpiralMap as sp
from SpiralMap import polar_style
import time


#%%

# import functions from other scripts
### IMPORTANT: CODE NEEDS TO BE REWRITTEN TO USE IMPORT, UNTIL THEN USE COPIED VERSIONS ###
#from candidateFinder import readALS3data, readCSV, cartesianConversion, determineCartesianVelocities, determineSphericalVelocities, getArmPositions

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


def readCSV(fileName):
    """
    Reads a specified csv file, and returns a 1d array of the header (row 0), as well as a 2D array
    for all data (a subarray per row, all stored in one encapsulating array)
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

    return np.array(headerArray), np.array(columnArray)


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


def determineCartesianVelocities(RVs, vTls, vTbs, longs, lats, RVs_e=None, vTls_e=None, vTbs_e=None):
    """
    Determines the cartesian x y z velocity components
    from given radial and transverse velocities,
    and corresponding longitudes and latitudes
    IMPORTANT- input errors MUST be formatted as follows: [err_lower_array, err_upper_array]
    """
    # for now, set all nan RV values to 0.0
    RVs[np.isnan(RVs)] = 0.0
    RVs_e[0][np.isnan(RVs_e[0])] = 0.0
    RVs_e[1][np.isnan(RVs_e[1])] = 0.0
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
    IMPORTANT- input errors MUST be formatted as follows: [err_lower_array, err_upper_array]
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




#%%

# read in all data and get parameters for everything
#########

# read full ALS3 dataset
ratioValue = 5
updatedNames, updatedRAs, updatedDECs, updatedPRLXs, updatede_PRLXs, updatedRUWE, updatedDISTs, updatede_DISTs_min, updatede_DISTs_plus, updatedLONGs, updatedLATs, updatede_LONGs, updatede_LATs, updatedGmag, updatedGmag_err, updatedGmag_BP, updatedGmag_BP_err, updatedGmag_RP, updatedGmag_RP_err, updatedGmag_ABS, updatedGmag_ABS_err, updatedJmag, updatedJmag_err, updatedHmag, updatedHmag_err, updatedKmag, updatedKmag_err, updatedPM_long, updatedPM_long_err, updatedPM_lat, updatedPM_lat_err, updatedSpecTypes = readALS3data('ALS3', ratioValue)

# get elevations
starElevations_ALS3 = updatedDISTs * np.sin(np.radians(updatedLATs))
# and longitudes to plot in aitoff projection
aitoff_LONGs_ALS3 = updatedLONGs * -1
aitoff_LONGs_ALS3[aitoff_LONGs_ALS3 < -180] += 360
# and convert to xyz
x_ALS3, y_ALS3, z_ALS3 = cartesianConversion(updatedDISTs, updatedLONGs, updatedLATs)

XGLO_fileName = 'XGLOs_details' # 'XGLOs_details' / 'XGLOs_details_uncorrected'
chosenExtinctionMethod = '2MASS' #  '2MASS' / 'sfdmap2'

# read reduced data
XGLOs_header, XGLOs_columns = readCSV(XGLO_fileName)
# get arrays from column
#print(XGLOs_header)
XGLO_IDs_sorted = XGLOs_columns[0].astype(float)
XGLO_GAIA = XGLOs_columns[1]
XGLO_SIMBAD = XGLOs_columns[2]
XGLO_RA = XGLOs_columns[3]
XGLO_DEC = XGLOs_columns[4]
XGLO_LONG = XGLOs_columns[5].astype(float)
XGLO_LAT = XGLOs_columns[6].astype(float)
XGLO_RUWE = XGLOs_columns[7]#.astype(float)
XGLO_PRLX = XGLOs_columns[8].astype(float)
XGLO_PRLX_e = XGLOs_columns[9].astype(float)
XGLO_DIST = XGLOs_columns[10].astype(float)
XGLO_DIST_emin = XGLOs_columns[11].astype(float)
XGLO_DIST_eplus = XGLOs_columns[12].astype(float)
XGLO_ELEV = XGLOs_columns[13].astype(float)
XGLO_ELEV_emin = XGLOs_columns[14].astype(float)
XGLO_ELEV_eplus = XGLOs_columns[15].astype(float)
XGLO_G = XGLOs_columns[16].astype(float)
XGLO_G_err = XGLOs_columns[17].astype(float)
XGLO_J = XGLOs_columns[18].astype(float)
XGLO_J_err = XGLOs_columns[19].astype(float)
XGLO_H = XGLOs_columns[20].astype(float)
XGLO_H_err = XGLOs_columns[21].astype(float)
XGLO_K = XGLOs_columns[22].astype(float)
XGLO_K_err = XGLOs_columns[23].astype(float)
XGLO_PM_L = XGLOs_columns[24].astype(float)
XGLO_PM_L_e = XGLOs_columns[25].astype(float)
XGLO_PM_B = XGLOs_columns[26].astype(float)
XGLO_PM_B_e = XGLOs_columns[27].astype(float)
XGLO_RV = XGLOs_columns[28].astype(float)
XGLO_RV_e = XGLOs_columns[29].astype(float)
XGLO_PV_L = XGLOs_columns[30].astype(float)
XGLO_PV_L_emin = XGLOs_columns[31].astype(float)
XGLO_PV_L_eplus = XGLOs_columns[32].astype(float)
XGLO_PV_B = XGLOs_columns[33].astype(float)
XGLO_PV_B_emin = XGLOs_columns[34].astype(float)
XGLO_PV_B_eplus = XGLOs_columns[35].astype(float)
XGLO_PV_R = XGLOs_columns[36].astype(float)
XGLO_PV_R_emin = XGLOs_columns[37].astype(float)
XGLO_PV_R_eplus = XGLOs_columns[38].astype(float)
XGLO_PV_TOT = XGLOs_columns[39].astype(float)
XGLO_PV_TOT_emin = XGLOs_columns[40].astype(float)
XGLO_PV_TOT_eplus = XGLOs_columns[41].astype(float)
XGLO_AV = XGLOs_columns[42].astype(float)
XGLO_AV_e = XGLOs_columns[43].astype(float)
XGLO_AV_dustmap = XGLOs_columns[44].astype(float)
XGLO_AV_dustmap_e = XGLOs_columns[45].astype(float)
XGLO_SPEC = XGLOs_columns[46]
XGLO_SPEC_PEC = XGLOs_columns[47]
XGLO_age = XGLOs_columns[48].astype(float)
XGLO_age_emin = XGLOs_columns[49].astype(float)
XGLO_age_eplus = XGLOs_columns[50].astype(float)
XGLO_dustmap_age = XGLOs_columns[51].astype(float)
XGLO_dustmap_age_emin = XGLOs_columns[52].astype(float)
XGLO_dustmap_age_eplus = XGLOs_columns[53].astype(float)
XGLO_mass = XGLOs_columns[54].astype(float)
XGLO_mass_emin = XGLOs_columns[55].astype(float)
XGLO_mass_eplus = XGLOs_columns[56].astype(float)
XGLO_dustmap_mass = XGLOs_columns[57].astype(float)
XGLO_dustmap_mass_emin = XGLOs_columns[58].astype(float)
XGLO_dustmap_mass_eplus = XGLOs_columns[59].astype(float)
XGLO_BONNSAI_age = XGLOs_columns[60].astype(float)
XGLO_BONNSAI_age_emin = XGLOs_columns[61].astype(float)
XGLO_BONNSAI_age_eplus = XGLOs_columns[62].astype(float)



print(XGLO_IDs_sorted)

# and make a new array, combining my own model and BONNSAI results, and keep track of which indices
# i replaced with my own values for coloring
#XGLO_true_age = []
#XGLO_true_age_emin = []
#XGLO_true_age_eplus = []


def getCorrectAges(chosenExtinctionMethod):
    if chosenExtinctionMethod == '2MASS':
        # always use own model, NIR method
        XGLO_true_age = XGLO_age
        XGLO_true_age_emin = XGLO_age_emin
        XGLO_true_age_eplus = XGLO_age_eplus
    else:
        # dustmap method
        XGLO_true_age = XGLO_dustmap_age
        XGLO_true_age_emin = XGLO_dustmap_age_emin
        XGLO_true_age_eplus = XGLO_dustmap_age_eplus
    # and convert to numpy arrays for handier use
    XGLO_true_age = np.array(XGLO_true_age)
    XGLO_true_age_emin = np.array(XGLO_true_age_emin)
    XGLO_true_age_eplus = np.array(XGLO_true_age_eplus)
    
    return XGLO_true_age, XGLO_true_age_emin, XGLO_true_age_eplus

XGLO_true_age, XGLO_true_age_emin, XGLO_true_age_eplus = getCorrectAges(chosenExtinctionMethod)



# and longitudes to plot in aitoff projection
XGLO_aitoff_LONGs = XGLO_LONG * -1
XGLO_aitoff_LONGs[XGLO_aitoff_LONGs < -180] += 360
# and convert to xyz
x_XGLO, y_XGLO, z_XGLO, x_XGLO_e, y_XGLO_e, z_XGLO_e = cartesianConversion_withErr(XGLO_DIST, XGLO_LONG, XGLO_LAT, [XGLO_DIST_emin, XGLO_DIST_eplus])

# convert rv andl and b velocities to cartesian values to use further
XGLO_v_x, XGLO_v_y, XGLO_v_z, XGLO_v_x_e, XGLO_v_y_e, XGLO_v_z_e = determineCartesianVelocities(XGLO_PV_R, XGLO_PV_L, XGLO_PV_B, XGLO_LONG, XGLO_LAT, [XGLO_PV_R_emin,XGLO_PV_R_eplus], [XGLO_PV_L_emin,XGLO_PV_L_eplus], [XGLO_PV_B_emin,XGLO_PV_B_eplus])
#print(XGLO_v_x, XGLO_v_y, XGLO_v_z, XGLO_v_x_e, XGLO_v_y_e, XGLO_v_z_e)

# get galactic arm model in x and y arrays for 3D plotting
# Reid 2019
gal_arms_R2019 = [['3-kpc', 15, -4.2, -4.2, 3.52, 15, 18, 0.18], 
                  ['Norma', 18, -1, 19.5, 4.46, 5, 54, 0.14], 
                  ['Sct-Cen', 23, 14.1, 12.1, 4.91, 0, 104, 0.23], 
                  ['Sgr-Car', 24, 17.1, 1, 6.04, 2, 97, 0.27], 
                  ['Local', 9, 11.4, 11.4, 8.26, -8, 34, 0.31], 
                  ['Perseus', 40, 10.3, 8.7, 8.87, -23, 115, 0.35], 
                  ['Outer', 18, 3, 9.4, 12.24, -16, 71, 0.65]]
gal_arm_colors_R2019 = ['pink', 'brown', 'purple', 'red', 'green', 'orange', 'blue']

# get misc object 3D coords
MW_core = [8277 * np.cos(0) * np.sin(np.radians(np.add(0, 90))), 8277 * np.cos(np.radians(90)) * np.sin(np.radians(np.add(0, 90))), 8277 * np.cos(np.radians(np.add(0, 90)))]
# 302.79, -44.30
SMC = [62440 * np.cos(np.radians(302.79)) * np.sin(np.radians(np.add(-44.30, 90))), 62440 * np.cos(np.radians(302.79)) * np.sin(np.radians(np.add(-44.30, 90))), 62440 * np.cos(np.radians(np.add(-44.30, 90)))]
# 280.46, -32.89
LMC = [49970 * np.cos(np.radians(280.46)) * np.sin(np.radians(np.add(-32.89, 90))), 49970 * np.cos(np.radians(280.46)) * np.sin(np.radians(np.add(-32.89, 90))), 49970 * np.cos(np.radians(np.add(-32.89, 90)))]
misc_object_names = ['Sgr A*', 'SMC', 'LMC']
misc_object_coords = [MW_core, SMC, LMC]
# and 2D constellation names and coordinates
constNames = ['Andromeda', 'Aquarius', 'Aries', 'Hercules', 'Leo', 'Libra', 'LMC', 'Orion', 'Ursa Major', 'Polaris', 'Phoenix', 'SMC', 'Sextantis', 'Puppis']
constLONGs = [121, 52, 145, 57, 220, 345, 280, 205, 140, 123.28, 300, 303, 245, 252]
plottableConstLONGs = np.array(constLONGs) * -1
plottableConstLONGs[plottableConstLONGs < -180] += 360
contsLATs = [-21, -51, -35, 38, 58, 35, -34, -17, 56, 26.46, -71, -44, 44, -9]


#%%

# recreate plots to check if everything works

colors = np.abs(XGLO_ELEV)/1000
norm = Normalize(vmin=0,vmax=2, clip=False)
norm(colors)
colormap = cm.gnuplot
sizeMask_ALS3 = 0.05 + (3 * np.divide(starElevations_ALS3, 2000))**2
sizeMask_XGLO = 0.05 + (3 * np.divide(XGLO_ELEV, 2000))**2

fig = plt.figure()
ax = fig.add_subplot(projection="aitoff")
plt.grid(True, linewidth=0.2)
#plt.title(r"Corrected $v_{pec}$ of ALS3 OB-type candidates TEST", y=1.1)
ax.invert_xaxis()
distLabel = r'd$_{GP}$'
# ALS3
plt.scatter(np.radians(aitoff_LONGs_ALS3), np.radians(updatedLATs), c=np.abs(starElevations_ALS3)/1000, cmap='gnuplot', vmin=0,vmax=2, s=sizeMask_ALS3, edgecolors='none')
plt.colorbar(location='bottom', aspect=50, label=r'd$_{GP}$ [$kpc$]')
# XGLOs
plt.scatter(np.radians(XGLO_aitoff_LONGs), np.radians(XGLO_LAT), c=np.abs(XGLO_ELEV)/1000, cmap='gnuplot', vmin=0,vmax=2, s=sizeMask_XGLO, edgecolors='none')
plt.quiver(np.radians(XGLO_aitoff_LONGs), np.radians(XGLO_LAT), XGLO_PV_L, XGLO_PV_B, color=colormap(norm(colors)), width=1/1000, scale=2000)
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
plt.savefig('Figures/traceBackXGLOs/TEST_AITOFF.pdf', dpi=500)
plt.show()






fig, ax = plt.subplots(figsize=(10,10))
#plt.title('ALS3 spatial distribution TEST')
# make 2d plots of the distribution

# add spiral arms to top down view
spirals = sp.main_(Rsun=8.34,print_=False)
#use_model = 'GaiaPVP_cont_2022' # denisty plot, use on top of star distribution, not spiral arms
use_model = 'Reid_2019'
use_arm = 'all'
plotattrs = {'plot':True,'coordsys':'HC','markersize':1,'markSunGC':True,'polarproj':False,'linewidth':5}
spirals.readout(plotattrs,model=use_model,arm=use_arm)

ax.scatter(20, 20, c='royalblue', edgecolor='firebrick', s=10,linewidth=1, label='Full ALS3 sample')
ax.scatter(20, 20, c='b', edgecolor='r', label='ALS3 subsample')
# all ALS3 stars
ax.scatter(x_ALS3/1000, y_ALS3/1000, c=starElevations_ALS3, cmap='coolwarm', vmin=-200, vmax=200, s=4, edgecolor='none', zorder=5)
# XGLOs
ax.scatter(x_XGLO/1000, y_XGLO/1000, c=XGLO_ELEV, cmap='bwr', vmin=-2000, vmax=2000, edgecolor='k', linewidth=1, s=20, zorder=10)
for i in range(len(x_XGLO_e[0])):
    line_x = np.array([x_XGLO[i] - x_XGLO_e[0][i], x_XGLO[i] + x_XGLO_e[1][i]])
    line_y = np.array([y_XGLO[i] - y_XGLO_e[0][i], y_XGLO[i] + y_XGLO_e[1][i]])
    ax.plot(line_x/1000, line_y/1000, color='k', linewidth=1, zorder=5)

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
plt.savefig('Figures/traceBackXGLOs/TEST_Spatial_Map.pdf', dpi=500)
plt.show()


# redo quiver colors
colors = XGLO_ELEV/1000
norm = Normalize(vmin=-1,vmax=1, clip=False)
norm(colors)
colormap = cm.bwr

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
# ALS3
scatPlot = ax.scatter3D(x_ALS3/1000, y_ALS3/1000, z_ALS3/1000, c=starElevations_ALS3/1000, cmap='coolwarm', vmin=-0.2, vmax=0.2, marker='o', s=0.2, edgecolors='none')
# XGLOs
ax.scatter3D(x_XGLO/1000, y_XGLO/1000, z_XGLO/1000, c=XGLO_ELEV/1000, cmap='bwr', vmin=-1, vmax=1, marker='o', s=3, edgecolors='k', linewidth=0.42)
# add names of top X stars
#for k in range(len(gaiaText)):
#    ax.text(x_names[k]/1000, y_names[k]/1000, z_names[k]/1000, f'   {distLabel} = {round(z_names[k]/1000, 3)}kpc, {errLabel} = {round(gaiaErr[k])}', size=1.5)

# add vectors for 3D movement
ax.quiver(x_XGLO/1000, y_XGLO/1000, z_XGLO/1000, XGLO_v_x, XGLO_v_y, XGLO_v_z, color=colormap(norm(colors)), linewidth=0.25, length=0.005, arrow_length_ratio=0.2)
# and make a scale representation, using the same scalings as the quiver above
ax.quiver(-8,-8,1.5, 0,0,100, color='k', linewidth=0.25, length=0.005, arrow_length_ratio=0.2)
ax.text(-8,-8,1.75, r' $v \, = \, 100$ km/s', fontsize=5)

ax.set_xlabel(r'X$_{GP}$ [kpc]')
ax.set_ylabel(r'Y$_{GP}$ [kpc]')
ax.set_zlabel(r'Z$_{GP}$ [kpc]')
ax.axes.set_xlim3d(-10, 10)
ax.axes.set_ylim3d(-10, 10)
ax.axes.set_zlim3d(-2, 2)
ax.set_title('XGLOs and their peculiar velocities TEST')
ax.view_init(20, 290)
plt.savefig('Figures/traceBackXGLOs/TEST_3D_Map.pdf', dpi=500)
plt.show()





#%%



# testing is done, now for tracing back time

def solPotentialAccel(r):
    """
    A simple spherical gravitational potential, originating from a point source of mass M [kg],
    calculating the acceleration on a particle at a distance of r = [x,y,z] [m].
    The secondary/particle mass is assumed to be low enough for it to be negligible.
    """
    M = 1.989 * 10**30
    r_tot = (r[0]**2 + r[1]**2 + r[2]**2)**0.5
    G = 6.6743 * 10**(-11) # [m3 kg-1 s-2]
    # froce from potential is d(Pot)/dr, and Pot = -GmM/r, and F then will be -GmM/r^2,
    # so accelration then is F/m = -GM/r^2
    return - ((G*M*r) / (r_tot**3))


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


def getNumericalStep_Leapfrog(pos, vel, dt, Potential, Pot, r0, v0):
    """
    This function calculates a step numerically for a particle with a certain position and speed,
    inside a certain potential, using a leapfrog method, conserving energy, unlike Euler steps.
    The leapfrog process consists of a kick-drift-kick method, calculating half steps.
    
    M_Pot is for now, to change the potential intensity, but can be removed later
    """
    # first kick
    accel = Potential(pos, Pot, r0, v0)
    vel_half = vel + 0.5 * dt * accel
    
    # drift
    pos_new = pos + dt * vel_half
    
    # second kick
    accel_new = Potential(pos_new, Pot, r0, v0)
    vel_new = vel_half + 0.5 * dt * accel_new

    # return updated position and speed
    return pos_new, vel_new


def getNumericalStep_Hayashi(pos, vel, dt, Potential, Pot, r0, v0):
    """
    This function calculates a step numerically for a particle with a certain position and speed,
    inside a certain potential, using a 4th order Hayashi integrator, conserving energy,
    unlike Euler steps.
    
    M_Pot is for now, to change the potential intensity, but can be removed later
    """
    # first kick
    accel = Potential(pos, Pot, r0, v0)
    vel_half = vel + 0.5 * dt * accel
    
    # drift
    pos_new = pos + dt * vel_half
    
    # second kick
    accel_new = Potential(pos_new, Pot, r0, v0)
    vel_new = vel_half + 0.5 * dt * accel_new

    # return updated position and speed
    return pos_new, vel_new




#%%
# test

# set initial [arameters]
# r = 1 AU = 1.5*10^8 km
pc_to_m = 3.08567758128 * 10**16
r = np.array([-8000*pc_to_m,0,20*pc_to_m])
v = np.array([(11.1)*1000, (220+12.24)*1000, (7.25)*1000])

# list to store path in
trajectory = []

# now iterate over a certain timespan, tracking positions
# and with the potential centered at [0,0,0]
# i.e. the positional values are the distance to 0 and the center of the potential

years = 220 * 10**6
for i in tqdm(range(int(years/(10**5)))):
    dt = 86700 * 365 * 10**5 # [s]
    r, v = getNumericalStep_Leapfrog(r, v, dt, MW_PotentialAccel, MWPotential2014, 8, 220)
    trajectory.append(r.copy())

trajectory = np.array(trajectory)


# now plot the orbit, to see if it works (or not)
fig = plt.figure()
ax = fig.add_subplot(projection='3d')
#fig.suptitle('3D gravity test, Sol-MW orbit')
ax.scatter(0,0,0, s=30, c='k')
ax.scatter(r[0]/(pc_to_m*1000), r[1]/(pc_to_m*1000), r[2]/(pc_to_m*1000), s=10, c='b')
ax.plot(trajectory[:,0]/(pc_to_m*1000), trajectory[:,1]/(pc_to_m*1000), trajectory[:,2]/(pc_to_m*1000), linewidth=1, c='r')

ax.set_xlabel('X [kpc]')
ax.set_ylabel('Y [kpc]')
ax.set_zlabel('Z [kpc]')

plt.tight_layout()
plt.savefig('Figures/traceBackXGLOs/TEST_leapfrog_SunMW_orbit_220Myr.pdf', dpi=500)
plt.show()


#%%



# now that the gravity sim works, time to trace back XGLOs
# reverse curent speed and run grav sim, stopping when it reaches the plane (z=0)
# by reversing the speed, we effectively run a reverse-time simulation



# for stars without RV, see if this can be estimated using their position and speeds
# do this first for stars with an RV, and compare calculated results with actual RVs
# and maybe just do iterative steps, see if RV makes any difference at all

def getGalacticRotationVelocityComponents(x, y, GalacticModel, r0, v0):
    """
    Takes the x and y position of a star or datapoint, and uses these to
    determine galactocentric distance, and determines the rotational velocity at that distance,
    which has been removed in the previous script to find peculiar velocities
    The inputted x, y and r0 must be in kpc, centered around the Sun,
    and r0 in km/s, and the resulting rotational velocity returned is in km/s
    """
    R_kpc = (((((x-8)))**2 + (y)**2)**0.5)
    v_c = vcirc(GalacticModel, R_kpc/r0) * 220 / vcirc(GalacticModel, 1)
    theta = np.arctan2(y, x-8) - (np.pi/2)
    v_rot_x = v_c * np.cos(theta)
    v_rot_y = v_c * np.sin(theta)
    
    return v_rot_x, v_rot_y


# functions for calculating tracebacks 2D and 3D
def XGLO_Tracing_3D(v_x, v_y, v_z, x, y, z):
    """
    Calculates the time-of-flight and trajectory of a star in 3D space
    Needed are x,y,z speeds and positions.
    Errors are used through the MC fucntion, giving randomised parameters
    """
    pc_to_m = 3.08567758128 * 10**16
    # make r and v arrays
    r = np.array([x*pc_to_m,y*pc_to_m,z*pc_to_m])
    # reverse speeds to do reverse-time simulations
    v = -1*np.array([v_x,v_y,v_z])
    
    # before doing any calculations, first check if the star is bound to the potential
    # if not, save data as nan or inf or something, and then when reading back, use these entries
    # as x% chance to become unbound
    
    # initial bound check
    gravity = MW_PotentialAccel(r, MWPotential2014, 8, 220)
    boundnessCheck = unboundCheck(r, v, gravity)
    
    # list to store path in
    trajectory = []
    speeds = []

    # for every step, add onto the time for ToF
    # keep simulating until the star either exits the system (unbound), or reached the plane
    ToF = 0
    if z > 0:
        # above plane, end when it reaches 0 or lower
        while r[2] > 0:
            # if the simulation is going on forever, stop it at 100 Gyr
            if ToF / (86700 * 365 * 1000000000) > 20:
                print('Sim running longer than 100 Gyr, stopping current run...')
                break
            
        #while ToF < 86700 * 365 *300000000:
            #dt = 86700 * 365 *500 # 1 *x years in [s]
            # implement dynamical timesteps per iteration, based on dt = 1/2000 * sqrt(r/a) [s]
            
            # due to possibly too large or low values,
            # resulting in zero accel and division by zero,
            # make a change so that the dynamical timestep functions as is within a gal. radius,
            # but outside this radius, it adopts a constant timestep dt it dynamically would have
            # at that threshold, i.e. anything beyond 20 kpc radius has a 20 kpc radius dt
            max_threshold_pc = 20
            if (r[0]**2 + r[1]**2 + r[2]**2)**0.5 / (pc_to_m) > max_threshold_pc*1000:
                gravity = MW_PotentialAccel(np.array([max_threshold_pc*1000*pc_to_m, 0.1, 0.1]), MWPotential2014, 8, 220)
                dt = 0.0005*(max_threshold_pc*1000*pc_to_m * (gravity[0]**2 + gravity[1]**2 + gravity[2]**2)**(-0.5))**0.5
            else:
                gravity = MW_PotentialAccel(r, MWPotential2014, 8, 220)
                dt = 0.0005*((r[0]**2 + r[1]**2 + r[2]**2)**0.5 * (gravity[0]**2 + gravity[1]**2 + gravity[2]**2)**(-0.5))**0.5
            
            r, v = getNumericalStep_Leapfrog(r, v, dt, MW_PotentialAccel, MWPotential2014, 8, 220)
            trajectory.append(r.copy())
            speeds.append(v.copy())
            ToF += dt
    else:
        # below plane, end when it reches 0 or higher
        while r[2] < 0:
            # if the simulation is going on forever, stop it at 100 Gyr
            if ToF / (86700 * 365 * 1000000000) > 20:
                print('Sim running longer than 20 Gyr, stopping current run...')
                break
            
        #while ToF < 86700 * 365 *300000000:
            #dt = 86700 * 365 *500
            # implement dynamical timesteps per iteration, based on dt = 1/2000 * sqrt(r/a) [s]
            max_threshold_pc = 20
            if (r[0]**2 + r[1]**2 + r[2]**2)**0.5 / (pc_to_m) > max_threshold_pc*1000:
                gravity = MW_PotentialAccel(np.array([max_threshold_pc*1000*pc_to_m, 0.1, 0.1]), MWPotential2014, 8, 220)
                dt = 0.0005*(max_threshold_pc*1000*pc_to_m * (gravity[0]**2 + gravity[1]**2 + gravity[2]**2)**(-0.5))**0.5
            else:
                gravity = MW_PotentialAccel(r, MWPotential2014, 8, 220)
                dt = 0.0005*((r[0]**2 + r[1]**2 + r[2]**2)**0.5 * (gravity[0]**2 + gravity[1]**2 + gravity[2]**2)**(-0.5))**0.5

            r, v = getNumericalStep_Leapfrog(r, v, dt, MW_PotentialAccel, MWPotential2014, 8, 220)
            trajectory.append(r.copy())
            speeds.append(v.copy())
            ToF += dt

    trajectory = np.array(trajectory)
    # and reverse the speeds again to get the speeds the star actually had at those timesteps
    speeds = -1 * np.array(speeds)
    
    if ToF / (86700 * 365 * 1000000000) > 10:
        plt.scatter(trajectory[:,0]/pc_to_m/1000, trajectory[:,1]/pc_to_m/1000, s=0.05+np.divide(np.abs(trajectory[:,2]), max(np.abs(trajectory[:,2]))), edgecolor='none')
        plt.xlabel('x [pc]')
        plt.ylabel('y [pc]')
        #plt.title(f'{round(ToF/(86700 * 365 * 1000000000),2)} Gyr')
        plt.show()
        
    # for testing, if the system is unbound, plot the trajectory, to see where it ends up
    #if boundnessCheck == False:
    #    plt.scatter(trajectory[:,0]/pc_to_m/1000, trajectory[:,1]/pc_to_m/1000, s=0.05+np.divide(np.abs(trajectory[:,2]), max(np.abs(trajectory[:,2]))), edgecolor='none')
    #    plt.xlabel('x [pc]')
    #    plt.ylabel('y [pc]')
    #    #plt.title(f'{round(ToF/(86700 * 365 * 1000000),2)} Myr, not bound to Milky Way')
    #    plt.show()

    
    return ToF, trajectory, speeds, boundnessCheck


def XGLO_Tracing_2D(pm_l, pm_b, l, b):
    """
    Calculates the time-of-flight and trajectory of a star in 2D space
    Needed are l,b speeds and positions, along with their errors
    """
    ToF = 0
    trajectory = 0
    return ToF, trajectory


def unboundCheck(r, v, a):
    """
    Checks the current position and velocity against the felt gravitational forces,
    and sees if the conditions are sufficient enough for the system to be unbound.
    For normal simulations (forward in time), this means the star will leave the potential,
    for reversed simulations (back in time), this means the source was not bound to the system,
    as the forces in it would be insufficient to keep it bound previously in time, so the object
    either originated from outside of the potential or had a large speed added to it at ejection
    """
    # set bound status as true, and change if it turns out its unbound
    isBound = True
    
    # get escape velocity in all directions
    # based off of v_esc = sqrt(2GM/r), and if we substitute GM/r^2 which is the acceleration
    # experienced by the particle, so it can be rewritten as v_esc = sqrt(2ar), and use this one
    # with the known accelerations in all directions
    v_esc = (np.abs(2*np.array(a)*np.array(r)))**0.5
    
    #print(v_esc)
    #print(v)
    #print(((v_esc[0])**2 + (v_esc[1])**2 + (v_esc[2])**2)**0.5)
    #print(((v[0])**2 + (v[1])**2 + (v[2])**2)**0.5)
    
    # as this escape velocity is directly away from the centre of the potential, or rather away
    # from the direction of increase in potential energy, we need to correct for the actual
    # movement of the particle, which will most often not be directly away from the potential
    
    # but maybe no needed, as v_esc is independent of angle
    # positional angles with respect to galactic center
    r_az = np.arctan2(r[1], r[0]) - (np.pi/2)
    r_alt = np.arctan((r[0]**2 + r[1]**2)**0.5/r[2])
    
    v_az = np.arctan2(v[1], v[0]) - (np.pi/2)
    v_alt = np.arctan((v[0]**2 + v[1]**2)**0.5/v[2])
    #print(r_az, r_alt, v_az, v_alt)
    
    
    #print(((v_esc[0])**2 + (v_esc[1])**2 + (v_esc[2])**2)**0.5)
    #print(((v[0])**2 + (v[1])**2 + (v[2])**2)**0.5)
    # set off against predicted escape velocity
    
    if ((v[0])**2 + (v[1])**2 + (v[2])**2)**0.5 > ((v_esc[0])**2 + (v_esc[1])**2 + (v_esc[2])**2)**0.5:
        # if the current speed is higher than v_esc, its unbound
        isBound = False
        #print(v_esc)
        #print(v)
        #print(((v_esc[0])**2 + (v_esc[1])**2 + (v_esc[2])**2)**0.5)
        #print(((v[0])**2 + (v[1])**2 + (v[2])**2)**0.5)
        
        #print(f'Bound: {isBound}')
    
    return isBound


def resamplePath(trajectory_before, N):
    """
    Resamples trajectory arrays to a specified length, to store them and use them.
    """
    # get distances between points in array
    diffs = np.diff(trajectory_before, axis=0)
    segmentLengths = np.linalg.norm(diffs, axis=1)
    
    # cumulative arc lengths
    s = np.concatenate([[0], np.cumsum(segmentLengths)])
    s /= s[-1]  # normalize to [0, 1]

    # new uniform arc-length parameter
    s_new = np.linspace(0, 1, N)
    
    # interpolate
    interp = interp1d(s, trajectory_before, axis=0)
    
    # return interpolation
    return interp(s_new)


def ToF_err_MC_linear(XGLO_id, N, values, errors_m, errors_p, NumericalMethod, correlated_value_indices=None):
    """
    Use values and errors_m/errors_p to create a parameter space,
    and then take N randomly distributed datapoints from this parameter space
    (between value-err and value+err), and run these through the same NumericalMethod
    as the 'true' measurement, resulting in a mean, median and standard deviation
    of the distribution of resulting ToF
    For correlating errors, like x,y,z, which come from 1 error in distance, place in
    correlated_value_indices, which is an array of indices with correlating values.
    If multiple correlations exist, make subarrays, i.e. [[c_1_x, c_1_y, c_1_z], [c_2_x, ...], ...]
    For one existing correlation, input as [[index_1, index_2, ...]], EXPLICITLY 2 BRACKETS
    """
    # create parameter space distribution
    # i.e. make arrays for all values with length N,
    # values ranging between value - err and value + err

    # as values and errors will be of the format:
    # [value/error_x, value/error_y, ...]
    # make the MC_values array the shape of:
    # [[value_x_1, value_y_1, ...], [value_x_2, value_y_2, ...], ...]
    MC_values = []
    MC_ToFs = []
    
    # create list for storing all MC trajectories, used later for likely region
    MC_trajectories = []
    MC_speeds = []
    
    #print(values, errors_m, errors_p)
    
    for i in range(N):
        # create single random variable set
        MC_point = []
        
        # get ranges all values can be in
        error_ranges = np.array(errors_m) + np.array(errors_p)
        # make array of random 0-1 values with the same size
        randomised_arr = np.random.rand(len(values))
        # now for all correlated values, to get them correlated, look at the first index,
        # and change the other randomised values to this first instance
        if correlated_value_indices != None:
            # not none, i.e. it has an array

            for j in range(len(correlated_value_indices)):
                # get the first index, and use this to get the random value to copy to others
                # this is under the assumption that it has at least 2 indices per subarray
                # otherwise there is no correlation ofcourse
                corr_index = correlated_value_indices[j][0]
                rand_val = randomised_arr[corr_index]
                # now replace other(s)
                for k in range(len(correlated_value_indices[j])):
                    randomised_arr[correlated_value_indices[j][k]] = rand_val

        
        # now that the random values have been correlated,
        # use the values and error ranges to make these into new MC values
        
        # first, store the name in a seperate variable
        #targetName = values.copy()[0]
        # and set it in original array to a number, to make summing work
        #values[0] = 0.0
        
        #print(randomised_arr)
        
        newMC_params = np.array(values) + ((error_ranges * randomised_arr) - np.array(errors_m))
        
        # as the very first index is the name of the XGLO, use this to specify the MC code
        # just use the iteration, as strings are annoying and may slow everything down
        #newMC_params[0] = i
        '''
        for j in range(len(values)):
            # go through all values, and get a random value +- error thing
            # as values can have upper and lower errors,
            # use these values to randomise between
            
            # for correlating errors, now check if the item in values[i] is a subarray
            # if so, then the values in these must get correlating error values
            
            # if not, and is a single value, follow the normal steps
            
            # find max range between error values
            error_range = (errors_m[j] + errors_p[j])
            # multiply a randomised 0-1 value with this, making it a value randomly chosen
            # between 0 and maximum difference in error, and then subtract lower error,
            # creating a random value between -lower error and +upper error
            randomised_error = np.random.random() * error_range - errors_m[j]
            MC_value = values[j] + randomised_error
            # store randomised value in an array for a single datapoint
            MC_point.append(MC_value)
        '''
            
        # after all values have been determined for that single datapoint,
        # store that entire datapoint in an array where each index is a seperate datapoint
        #MC_values.append(MC_point)
        #print(newMC_params)
        MC_values.append(newMC_params)

    
    # make randomised array a numpy array to use correctly
    MC_values = np.array(MC_values)
    
    # run these datapoints through the same NumericalMethod as the original,
    # zero error datapoint, and retrieve ToFs
    for i in range(len(MC_values)):
        current_MC = MC_values[i]
        MC_ToF, MC_trajectory, MC_speed = NumericalMethod(*current_MC)

        # and only save if the sim doesnt go on forever, i.e. with a ToF lower than the break
    # will be the case for almost all XGLO MC samples, but just to weed out the annoying cases
        if ToF / (86700 * 365 * 1000000000) < 10:
            MC_ToFs.append(MC_ToF)
            
            # before saving the trajectory, we need to interpolate and reshape it in length,
            # as to not create numpy headaches
            MC_trajectory_resampled = resamplePath(MC_trajectory, 10000)
            MC_speed_resampled = resamplePath(MC_speed, 10000)
            # now that it has a specific array shape, store
            MC_trajectories.append(MC_trajectory_resampled)
            MC_speeds.append(MC_speed_resampled)
        
    # make results also a numpy array
    MC_ToFs = np.array(MC_ToFs)
    
    # make histogram of all ToFs
    plt.hist(MC_ToFs/(86700 * 365 * 1000000), bins=18)
    #plt.title(f'ToF MC, {XGLO_id}, {N} samples')
    plt.ylabel('simulation counts')
    plt.xlabel('ToF [Myr]')
    XGLO_write_id = XGLO_id.replace('*','')
    #plt.savefig(f'Figures/traceBackXGLOs/IndividualTraceBacks/{XGLO_write_id}_ToF_MC.png', dpi=100)
    plt.show()
    
    # from this set of ToFs, find the mean, median, standard deviation and covariance,
    # and find the 95% confidence region
    ToF_mean = np.mean(MC_ToFs)
    ToF_median = np.median(MC_ToFs)
    ToF_std = np.std(MC_ToFs)
    
    # also, when the 95% quartile is found and known, make contours to show the most likely
    # trajectory region of the 'true' datapoint, which should be very similar to the 'true' one
    # do this by looking at the median trajectory, and per dimension (x,y,z), get upper and lower
    # errors for 1 or 2 sigma, resulting in a region around the median trajectory, symbolising
    # the most likely region the trajectory moves through
    
    # make one for 3D and one for 2D, as both will be needed
    # 3D (x,y,z):
    MC_trajectory_mean_x = np.mean(MC_trajectories, axis=0)
    MC_trajectory_std_x = np.std(MC_trajectories, axis=0)
    MC_traj_region_x = [MC_trajectory_mean_x - MC_trajectory_std_x, MC_trajectory_mean_x + MC_trajectory_std_x]
    MC_trajectory_mean_y = np.mean(MC_trajectories, axis=0)
    MC_trajectory_std_y = np.std(MC_trajectories, axis=0)
    MC_traj_region_y = [MC_trajectory_mean_y - MC_trajectory_std_y, MC_trajectory_mean_y + MC_trajectory_std_y]
    MC_trajectory_mean_z = np.mean(MC_trajectories, axis=0)
    MC_trajectory_std_z = np.std(MC_trajectories, axis=0)
    MC_traj_region_z = [MC_trajectory_mean_z - MC_trajectory_std_z, MC_trajectory_mean_z + MC_trajectory_std_z]

    # now put into single argument to return, and use in plotting the trajectory and likely range
    MC_trajectory_region = [MC_traj_region_x, MC_traj_region_y, MC_traj_region_z]

    # 2D (l,b):
    #...
    #MC_trajectories = [MC_traj_region_l, MC_traj_region_b]

    return MC_ToFs, ToF_mean, ToF_median, ToF_std, MC_trajectories, MC_trajectory_region, MC_speeds


def ToF_err_MC_gaussian(XGLO_id, N, values, errors_m, errors_p, NumericalMethod, correlated_value_indices=None):
    """
    Use values and errors_m/errors_p to create a parameter space,
    and then take N randomly distributed datapoints from this parameter space
    NOW WITH A GAUSSIAN PRIOR INSTEAD OF LINEAR
    (between value-err and value+err), and run these through the same NumericalMethod
    as the 'true' measurement, resulting in a mean, median and standard deviation
    of the distribution of resulting ToF
    For correlating errors, like x,y,z, which come from 1 error in distance, place in
    correlated_value_indices, which is an array of indices with correlating values.
    If multiple correlations exist, make subarrays, i.e. [[c_1_x, c_1_y, c_1_z], [c_2_x, ...], ...]
    For one existing correlation, input as [[index_1, index_2, ...]], EXPLICITLY 2 BRACKETS
    """
    # create parameter space distribution
    # i.e. make arrays for all values with length N,
    # values ranging between value - err and value + err

    # as values and errors will be of the format:
    # [value/error_x, value/error_y, ...]
    # make the MC_values array the shape of:
    # [[value_x_1, value_y_1, ...], [value_x_2, value_y_2, ...], ...]
    MC_values = []
    MC_ToFs = []
    
    # create list for storing all MC origins, used later for likely region
    MC_trajectory_regions = []
    MC_ej_speeds = []
    MC_maxHeights = []
    MC_isBound = []
    
    #print(values, errors_m, errors_p)
    
    for i in range(N):
        # create single random variable set
        MC_point = []
        
        # get ranges all values can be in
        error_ranges = np.array(errors_m) + np.array(errors_p)
        # make array of random 0-1 values with the same size as quartiles
        randomised_quartile = np.random.rand(len(values))
        
        # now for all correlated values, to get them correlated, look at the first index,
        # and change the other randomised values to this first instance
        if correlated_value_indices != None:
            # not none, i.e. it has an array

            for j in range(len(correlated_value_indices)):
                # get the first index, and use this to get the random value to copy to others
                # this is under the assumption that it has at least 2 indices per subarray
                # otherwise there is no correlation ofcourse
                corr_index = correlated_value_indices[j][0]
                rand_val = randomised_quartile[corr_index]
                # now replace other(s)
                for k in range(len(correlated_value_indices[j])):
                    randomised_quartile[correlated_value_indices[j][k]] = rand_val

        # use the 0-1 value as a quartile/fraction value,
        # and then use the known upper and lower errors
        # to get a value for the specific parameters
        # this is with loc=0 (centered around value) and scale = 1 (width)
        randomised_norm = stats.norm.ppf(randomised_quartile)

        err_tot = (np.array(errors_m)**2 + np.array(errors_p)**2)**0.5
        newMC_params = np.array(values) + err_tot * randomised_norm

        #newMC_params = np.array(values) + ((error_ranges * randomised_err) - np.array(errors_m))
        
        # as the very first index is the name of the XGLO, use this to specify the MC code
        # just use the iteration, as strings are annoying and may slow everything down
        #newMC_params[0] = i
        '''
        for j in range(len(values)):
            # go through all values, and get a random value +- error thing
            # as values can have upper and lower errors,
            # use these values to randomise between
            
            # for correlating errors, now check if the item in values[i] is a subarray
            # if so, then the values in these must get correlating error values
            
            # if not, and is a single value, follow the normal steps
            
            # find max range between error values
            error_range = (errors_m[j] + errors_p[j])
            # multiply a randomised 0-1 value with this, making it a value randomly chosen
            # between 0 and maximum difference in error, and then subtract lower error,
            # creating a random value between -lower error and +upper error
            randomised_error = np.random.random() * error_range - errors_m[j]
            MC_value = values[j] + randomised_error
            # store randomised value in an array for a single datapoint
            MC_point.append(MC_value)
        '''
            
        # after all values have been determined for that single datapoint,
        # store that entire datapoint in an array where each index is a seperate datapoint
        #MC_values.append(MC_point)
        #print(newMC_params)
        MC_values.append(newMC_params)

    
    # make randomised array a numpy array to use correctly
    MC_values = np.array(MC_values)
    
    """
    # make histograms to check if it works
    # IT WORKS, with 3000 samples, I get AND a normal distribution AND correlation for position
    hist_check = []
    for i in range(len(newMC_params)):
        hist_check.append([])
        
    for i in range(len(MC_values)):
        for j in range(len(MC_values[i])):
            hist_check[j].append(MC_values[i][j])
    
    for i in range(len(hist_check)):
        plt.axvline(values[i], color='k', linestyle='dashed', linewidth=2)
        plt.axvline(values[i]-errors_m[i], color='k', linestyle='dotted', linewidth=1)
        plt.axvline(values[i]+errors_p[i], color='k', linestyle='dotted', linewidth=1)
        plt.hist(hist_check[i], bins=20)
        plt.show()
    #"""
    
    # run these datapoints through the same NumericalMethod as the original,
    # zero error datapoint, and retrieve ToFs
    for i in range(len(MC_values)):
        current_MC = MC_values[i]
        MC_ToF, MC_trajectory, MC_speed, boundnessCheck = NumericalMethod(*current_MC)
        
        # only append if the system is bound
        # or if the ToF is reasonable, under 10 Gyr
        if MC_ToF / (86700 * 365 * 1000000) < 10000:
            #if boundnessCheck == True:
            # for RV known stars, speeds are empty, find out why
            #print(MC_ToF, MC_trajectory, MC_speed)
            MC_ToFs.append(MC_ToF)
            
            # before saving the trajectory, we need to interpolate and reshape it in length,
            # as to not create numpy headaches
            MC_trajectory_resampled = resamplePath(MC_trajectory, 10000)
            MC_speed_resampled = resamplePath(MC_speed, 10000)
            # now that it has a specific array shape, store
            # append origin pos, [x,y,z]
            MC_trajectory_regions.append(MC_trajectory_resampled[-1])
            # append ejection speed, [x,y,z]
            MC_ej_speeds.append(MC_speed_resampled[-1])
            # be careful to use absolute here,
            # and then multiply again by - if the first value in the array (current z pos) is negative
            if MC_trajectory[0][2] > 0:
                # initially above the plane
                MC_maxHeights.append(max(abs(MC_trajectory_resampled[:,2])))
            else:
                # initially below the plane
                MC_maxHeights.append(-1*max(abs(MC_trajectory_resampled[:,2])))
            MC_isBound.append(boundnessCheck)
    
    # make results also a numpy array
    MC_ToFs = np.array(MC_ToFs)
    
    # in case for some reason the ToF becomes inf, remove all data at that index,
    # i.e. ToF, trajectory and speed
    """
    if any(np.isinf(MC_ToFs)) == True:
        print(f'WARNING: {len(np.where(np.isinf(MC_ToFs) == True)[0])} infinite ToF(s) detected, removing sample(s) from collection...')
        #print(MC_ToFs, MC_trajectory_regions, MC_ej_speeds)
        # find index/indices where there is an infinite ToF i.e. systematic error
        inf_indices = np.where(np.isinf(MC_ToFs) == True)[0]
        # remove each index where this is the case
        MC_ToFs = np.delete(MC_ToFs, inf_indices)
        MC_trajectory_regions = np.delete(MC_trajectory_regions, inf_indices, axis=0)
        MC_ej_speeds = np.delete(MC_ej_speeds, inf_indices, axis=0)
        MC_maxHeights = np.delete(MC_maxHeights, inf_indices, axis=0)
        #print(MC_ToFs, MC_trajectory_regions, MC_ej_speeds)
    #"""
    # also, as some extreme cases have a ToF of > 10 Gyr, remove any that are above this
    # (maybe, still need to see how bad it is)
    # ...
    
    # make histogram of all ToFs
    plt.hist(MC_ToFs/(86700 * 365 * 1000000), bins=18)
    #plt.title(f'ToF MC, {XGLO_id}, {N} samples')
    plt.ylabel('simulation counts')
    plt.xlabel('ToF [Myr]')
    #XGLO_write_id = XGLO_id.replace('*','')
    #plt.savefig(f'Figures/traceBackXGLOs/IndividualTraceBacks/{XGLO_write_id}_ToF_MC.png', dpi=100)
    plt.show()
    
    # double check if the saved arrays that are returned have infs removed properly,
    # seen in length of array, which is original - amount of infs, which is also printed
    #print(np.array(MC_ToFs).shape, np.array(MC_trajectory_regions).shape, np.array(MC_ej_speeds).shape)

    return MC_ToFs, MC_trajectory_regions, MC_ej_speeds, MC_maxHeights, MC_isBound


def ReverseTime(r, v, ToF):
    """
    A simple script that reverses gravitational effects up to a point in time, given a ToF,
    returning the spatial distributions of given data at that point back in time
    """
    t = 0
    v *= -1
    while t < ToF:
        dt = 86700 * 365 *10000
        r, v = getNumericalStep_Leapfrog(r, v, dt, MW_PotentialAccel, MWPotential2014, 8, 220)
        t += dt
    return r, v


def ForwardTime(r, v, extraTime):
    """
    A simple script that forwards gravitational effects up to a point in time, given an amount of time,
    returning the spatial distributions of given data at that point forward in time
    """
    t = 0
    while t < extraTime:
        dt = 86700 * 365 *10000
        r, v = getNumericalStep_Leapfrog(r, v, dt, MW_PotentialAccel, MWPotential2014, 8, 220)
        t += dt
    return r, v


# XGLO_v_x, XGLO_v_y, XGLO_v_z, XGLO_v_x_e, XGLO_v_y_e, XGLO_v_z_e
# XGLO_PV_R, XGLO_PV_L, XGLO_PV_B, XGLO_LONG, XGLO_LAT
# remove errors, will be done with randomised parameters in MC function
# rv, rv_e, pm_l, pm_l_e, pm_b, pm_b_e, v_x, v_x_e, v_y, v_y_e, v_z, v_z_e, x, x_e, y, y_e, z, z_e, l, b
def traceBackXGLO(XGLO_id, rv, rv_e, pm_l, pm_l_e, pm_b, pm_b_e, v_x, v_x_e, v_y, v_y_e, v_z, v_z_e, x, x_e, y, y_e, z, z_e, l, b, N):
    """
    Trace back the path of an XGLO from their current position to the Galactic plane,
    Using their speeds (*-1 for time reversal), returning the time-of-flight and trajectory.
    For errors, the plus and minus errors in position and speed is used, and simulated,
    creating a 1-sigma upper and lower trajectory error in 3 dimensionss
    x,y,z are inputted as pc,
    v_x,y,z as km/s,
    etc.
    """
    pc_to_m = 3.08567758128 * 10**16
    # check if the star has a known RV, for which the value and error would be nan
    if np.isnan(rv) == False:
        # if it does, do 3D traceback (x,y,z)
        print(f'XGLO {XGLO_id} has RV')
        ToF, trajectory, speeds, boundnessCheck = XGLO_Tracing_3D(v_x, v_y, v_z, x, y, z)
        #print(v_x, v_y, v_z, x, y, z)
        #print(ToF, trajectory, speeds)
        # and calculate errors on this ToF and alternate trajectories within parameter space
        values = [v_x, v_y, v_z, x, y, z]
        errors_m = [v_x_e[0], v_y_e[0], v_z_e[0], x_e[0], y_e[0], z_e[0]]
        errors_p = [v_x_e[1], v_y_e[1], v_z_e[1], x_e[1], y_e[1], z_e[1]]
        # correlated errors are in position; the last 3 values
        correlations = [[3,4,5]]
        MC_ToFs, MC_origin_regions, MC_ej_speeds, MC_maxHeights, MC_isBound = ToF_err_MC_gaussian(XGLO_id, N, values, errors_m, errors_p, XGLO_Tracing_3D, correlations)
    # if it does not, do 2D traceback (long,lat)
    else:
        print(f'XGLO {XGLO_id} does not have RV')
        
        # one possibility; set error on RV to like 200, that way, with the MC method,
        # it can give a decent probable distribution
        
        # just for fun, see what happens in 3D space for stars without RVs
        ToF, trajectory, speeds, boundnessCheck = XGLO_Tracing_3D(v_x, v_y, v_z, x, y, z)
        #print(v_x, v_y, v_z, x, y, z)
        #print(ToF, trajectory, speeds)
        #ToF, trajectory, speeds = XGLO_Tracing_2D(pm_l, pm_l_e, pm_b, pm_b_e, l, b)
        
        # and calculate errors on this ToF and alternate trajectories within parameter space
        values = [v_x, v_y, v_z, x, y, z]
        #print(v_x_e, v_y_e, v_z_e, x_e, y_e, z_e)
        errors_m = [v_x_e[0], v_y_e[0], v_z_e[0], x_e[0], y_e[0], z_e[0]]
        errors_p = [v_x_e[1], v_y_e[1], v_z_e[1], x_e[1], y_e[1], z_e[1]]
        # correlated errors are in position; the last 3 values
        correlations = [[3,4,5]]
        MC_ToFs, MC_origin_regions, MC_ej_speeds, MC_maxHeights, MC_isBound = ToF_err_MC_gaussian(XGLO_id, N, values, errors_m, errors_p, XGLO_Tracing_3D, correlations)
    
    #print(MC_speeds)
    
    # when MC data has been calculated, get all plane positions and ejection speeds into new arrays
    ejection_positions= []
    ejection_speeds = []
    for i in range(len(MC_ToFs)):
        end_pos = MC_origin_regions[i]
        end_pos_x = end_pos[0]
        end_pos_y = end_pos[1]
        MC_end_speed = MC_ej_speeds[i]
        ejection_positions.append([end_pos_x, end_pos_y])
        ejection_speeds.append([MC_end_speed[0], MC_end_speed[1], MC_end_speed[2]])
    
    # no matter dimensions (2D/3D), convert ToF from seconds to Myr
    ToF_Myr = ToF / (86700 * 365 * 1000000)
    
    # and get final speed, which would be first 'ejection' speed from the plane
    ejection_speed = [speeds[-1][0], speeds[-1][1], speeds[-1][2]]
    likely_origin = [trajectory[-1][0], trajectory[-1][1]]
    # be careful to use absolute here,
    # and then multiply again by - if the first value in the array (current z pos) is negative
    if trajectory[0][2] > 0:
        # initially above the plane
        maxHeight = max(abs(trajectory[:,2]))
    else:
        # initially below the plane
        maxHeight = -1 * max(abs(trajectory[:,2]))
    
    #print(ToF, likely_origin, ejection_speed, maxHeight)

    # and create one value thats rounded to x.xxx Myr to use in plots
    ToF_rounded = round(ToF_Myr, 3)
    print(f'{XGLO_id} time-of-flight: {ToF_rounded} Myr')
    
    
    # ALSO, ADD MAX REACHED HEIGHT TO SAVED DATA
    
    # now that MC sample details have been calculated, store these in the overarching file
    #print(MC_fileName, f'{XGLO_id}', likely_origin, ToF, ejection_speed, maxHeight, ejection_positions[0], MC_ToFs[0], ejection_speeds[0], MC_maxHeights[0])
    writeMCdetails(MC_fileName, f'{XGLO_id}', likely_origin, ToF, ejection_speed, maxHeight, ejection_positions, MC_ToFs, ejection_speeds, MC_maxHeights, MC_isBound, False)
    
    # then once the trajectories and ToFs are known, plot them in either 2D or 3D
    # 3D plot (x-y,x-z and y-z plots in a row, 3x1)
    
    """
    # now plot the orbit
    # axes are in kpc units
    fig = plt.figure()
    ax = fig.add_subplot(projection='3d')#, computed_zorder=False)
    # for now, make 3d plots, and add in title if there is RV or not
    if np.isnan(rv) == False:
        fig.suptitle(f'{XGLO_id} trajectory\nToF: {ToF_rounded} Myr, RV: Y')
    else:
        fig.suptitle(f'{XGLO_id} trajectory\nToF: {ToF_rounded} Myr, RV: N')
    # plot vline for current position and x-y projected trajectory
    ax.plot([x/1000,x/1000], [y/1000,y/1000], [z/1000,0], linestyle='--', linewidth=0.3, color='k', alpha=0.5, zorder=3)
    ax.plot(trajectory[:,0]/(pc_to_m*1000), trajectory[:,1]/(pc_to_m*1000), trajectory[:,2]*0, linewidth=0.3, color='k', alpha=0.5, zorder=3)
    
    # add MC trajectories
    for i in range(len(MC_trajectories)):
        ax.plot(MC_trajectories[i][:,0]/(pc_to_m*1000), MC_trajectories[i][:,1]/(pc_to_m*1000), MC_trajectories[i][:,2]/(pc_to_m*1000), linewidth=0.5, color='gray', alpha=0.5, zorder=2)
    """
    
    """
    # plot time reversed star and arm data
    # retrace all ALS3 stars using the ToF

    star_R_kpc = ((((((x_ALS3/1000)-8)))**2 + (y_ALS3/1000)**2)**0.5)
    v_c = vcirc(MWPotential2014, star_R_kpc/8) * 220 / vcirc(MWPotential2014, 8/8)
    star_theta = np.arctan2(y_ALS3/1000, (x_ALS3/1000)-8) - (np.pi/2)
    # go from km/s to m/s
    star_v_x = v_c * np.cos(star_theta) * 1000
    star_v_y = v_c * np.sin(star_theta) * 1000
    # use ToF in seconds, arm positions in meters, and v in m/s
    star_ToF_pos, star_ToF_vel = ReverseTime(np.array([((x_ALS3/1000)-8)*1000*pc_to_m, (y_ALS3/1000)*1000*pc_to_m, np.zeros(len(x_ALS3))]), np.array([star_v_x, star_v_y, np.zeros(len(star_v_x))]), ToF)
    # plot, and correctly transform from meters to kpc
    # and an opaque traced back arm configuration,
    ax.scatter3D(star_ToF_pos[0]/(pc_to_m*1000), star_ToF_pos[1]/(pc_to_m*1000), np.zeros(len(star_ToF_pos[0])), c='k', s=0.042, edgecolors='none', zorder=0)
    #ax.scatter3D(x_ALS3/1000, y_ALS3/1000, z_ALS3/1000, c=starElevations_ALS3/1000, cmap='coolwarm', vmin=-0.2, vmax=0.2, marker='o', s=0.2, edgecolors='none', zorder=5)

    # use ToF to esitmate the change in spiral arms
    for k in range(len(gal_arms_R2019)):
        arm_x, arm_y = getArmPositions(gal_arms_R2019[k], 1000, modelToUse='R2019')
        arm_z = np.zeros(len(arm_x))
        # add smei-transparent lines for where spiral arms are now
        #ax.plot(arm_x-8, arm_y, np.zeros(len(arm_x)), c='k', linewidth=0.4, zorder=5)#, alpha=0.1)
        # give arms circular speeds, to simulate how these moved back in time
        # DO NOT use / 1000 here, VALUES ARE ALREADY IN KPC, NOT PC LIKE STARS ARE
        R_kpc = (((((arm_x-8)))**2 + (arm_y)**2)**0.5)
        v_c = vcirc(MWPotential2014, R_kpc/8) * 220 / vcirc(MWPotential2014, 8/8)
        arm_theta = np.arctan2(arm_y, arm_x-8) - (np.pi/2)
        # go from km/s to m/s
        arm_v_x = v_c * np.cos(arm_theta) * 1000
        arm_v_y = v_c * np.sin(arm_theta) * 1000
        # use ToF in seconds, arm positions in meters, and v in m/s
        arm_ToF_pos, arm_ToF_vel = ReverseTime(np.array([(arm_x-8)*1000*pc_to_m, arm_y*1000*pc_to_m, np.zeros(len(arm_x))]), np.array([arm_v_x, arm_v_y, np.zeros(len(arm_v_x))]), ToF)
        # plot, and correctly transform from meters to kpc
        # and an opaque traced back arm configuration,
        ax.plot(arm_ToF_pos[0]/(pc_to_m*1000), arm_ToF_pos[1]/(pc_to_m*1000), np.zeros(len(arm_ToF_pos[0])), c='purple', linewidth=0.8, zorder=2, alpha=0.6)
    #"""

    """
    # plot Galactic center, current location and trajectory
    # color code trajectory using total v values, visualising max and min speeds
    ax.scatter(0,0,0, s=10, c='k', label='Sgr A*', zorder=7)
    ax.plot(trajectory[:,0]/(pc_to_m*1000), trajectory[:,1]/(pc_to_m*1000), trajectory[:,2]/(pc_to_m*1000), linewidth=0.69, c='r', label='Traced trajectory', zorder=7)
    ax.scatter(trajectory[-1,0]/(pc_to_m*1000), trajectory[-1,1]/(pc_to_m*1000), trajectory[-1,2]/(pc_to_m*1000), marker='x', linewidths=0.69, s=5, c='g', label='Likely origin', zorder=8)
    ax.scatter(x/1000, y/1000, z/1000, s=2, c='b', label='Current location', zorder=10)
    # DOT APPEARS BEHIND ALL OTHER THINGS, FIGURE OUT WHY AND FIX
    # also add the positional error, gotten from parallax, and draw behind dot
    ax.plot([(x-x_e[0])/1000, (x+x_e[1])/1000], [(y-y_e[0])/1000, (y+y_e[1])/1000], [(z-z_e[0])/1000, (z+z_e[1])/1000], linewidth=1, color='k', zorder=8)
    
    ax.set_xlabel('X [kpc]')
    ax.set_ylabel('Y [kpc]')
    ax.set_zlabel('Z [kpc]')
    # regular full Galaxy limits
    ax.set_xlim(-14,14)
    ax.set_ylim(-14,14)
    ax.set_zlim(-2,2)
    # for sol testing
    #ax.set_xlim(-8.1,-7.9)
    #ax.set_ylim(-1,0.4)
    #ax.set_zlim(-0.05,0.05)
    
    #ax.view_init(90, 0)
    plt.tight_layout()
    ax.legend(fontsize=7)
    # as some XGLOs have a star in their name (*), remove this before saving,
    # as it is an unsupported character
    XGLO_write_id = XGLO_id.replace('*','')
    if np.isnan(rv) == True:
        plt.savefig(f'Figures/traceBackXGLOs/IndividualTraceBacks/{XGLO_write_id}.png', dpi=500)
    plt.show()
    """
    
    """
    # x-y plane with points where the MC trajectories reach z=0
    for i in range(len(MC_trajectories)):
        x = MC_trajectories[i][:,0]/(pc_to_m*1000)
        y = MC_trajectories[i][:,1]/(pc_to_m*1000)
        plt.scatter(x[-1], y[-1])
    plt.xlim(-x[-1]-2,x[-1]+2)
    plt.ylim(-y[-1]-2,y[-1]+2)
    plt.scatter(trajectory[-1,0]/(pc_to_m*1000), trajectory[-1,1]/(pc_to_m*1000), trajectory[-1,2]/(pc_to_m*1000), marker='x', c='g', label='Likely origin')
    plt.xlabel(r'X$_{GP}$ [kpc]')
    plt.ylabel(r'Y$_{GP}$ [kpc]')
    plt.savefig(f'Figures/traceBackXGLOs/IndividualTraceBacks/{XGLO_write_id}_zoomed_plane.png', dpi=100)
    plt.show()
    """
    
    # instead of a 3x1 spatial plot, make a single x-y plane plot, with Sgr A* as point,
    # and rings at solar orbit (~8 kpc), as well as added spiral arms reversed in time
    # leave ALS3 stars out of it, clouds up image
    """
    fig, (ax1, ax2, ax3) = plt.subplots(1,3, figsize=(12,3.5))
    plt.subplots_adjust(wspace=0.4, bottom=0.2)
    if np.isnan(rv) == False:
        fig.suptitle(f'{XGLO_id} trajectory\nToF: {ToF_rounded} Myr, RV: Y')
    else:
        fig.suptitle(f'{XGLO_id} trajectory\nToF: {ToF_rounded} Myr, RV: N')
    for i in range(len(MC_trajectories)):
        x = MC_trajectories[i][:,0]/(pc_to_m*1000)
        y = MC_trajectories[i][:,1]/(pc_to_m*1000)
        z = MC_trajectories[i][:,2]/(pc_to_m*1000)
        ax1.plot(x, y, color='gray', linewidth=0.2, alpha=0.5)
        ax1.scatter(0,0,c='k')
        ax1.set_xlim(-14,14)
        ax1.set_ylim(-14,14)
        ax1.set_xlabel(r'X$_{GP}$ [kpc]')
        ax1.set_ylabel(r'Y$_{GP}$ [kpc]')
        ax1.grid()
        ax2.plot(x, z, color='gray', linewidth=0.2, alpha=0.5)
        ax2.scatter(0,0,c='k')
        ax2.set_xlim(-14,14)
        ax2.set_ylim(-2.5,2.5)
        ax2.set_xlabel(r'X$_{GP}$ [kpc]')
        ax2.set_ylabel(r'Z$_{GP}$ [kpc]')
        ax2.grid()
        ax3.plot(y, z, color='gray', linewidth=0.2, alpha=0.5)
        ax3.scatter(0,0,c='k')
        ax3.set_xlim(-14,14)
        ax3.set_ylim(-2.5,2.5)
        ax3.set_xlabel(r'Y$_{GP}$ [kpc]')
        ax3.set_ylabel(r'Z$_{GP}$ [kpc]')
        ax3.grid()
    if np.isnan(rv) == True:
        plt.savefig(f'Figures/traceBackXGLOs/IndividualTraceBacks/{XGLO_write_id}_3x1.png', dpi=200)
    plt.show()
    """
    
    # 2D plot (aitoff projection with path)
    
    
    # return all ToFs and trajectories for all XGLOs
    return ToF_Myr, trajectory


def writeMCdetails(fileName, XGLO_id, XGLO_origin, XGLO_ToF, XGLO_end_speed, XGLO_maxHeight, MC_end_coords, MC_ToFs, MC_end_speeds, MC_maxHeights, MC_isBound, needsOverhaul=False, writeData=True):
    """
    Writes the outcomes of the Monte Carlo simulations, i.e. their xy origin coordinates
    and speeds, into a file.
    If a file does not exist, create it
    The file has a specific header;
    ['XGLO_id', 'XGLO_origin_x', XGLO_origin_y, 'XGLO_ToF', 'XGLO_end_speed', 'XGLO_maxHeight', 'MC_end_x', 'MC_end_y', 'MC_ToFs', 'MC_end_speeds', 'MC_maxHeight', 'MC_isBound']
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
            fileHeader = ['XGLO_id', 'XGLO_origin_x [m]', 'XGLO_origin_y [m]', 'XGLO_ToF [s]', 'XGLO_end_speed x [m/s]', 'XGLO_end_speed y [m/s]', 'XGLO_end_speed z [m/s]', 'XGLO_maxHeight [m]', 'MC_end_x [m]', 'MC_end_y [m]', 'MC_ToF [s]', 'MC_end_speed x [m/s]', 'MC_end_speed y [m/s]', 'MC_end_speed z [m/s]', 'MC_maxHeight [m]', 'Bound to MW check [True/False]']
            fileWriter = csv.writer(file)
            fileWriter.writerow(fileHeader)

    if writeData == True:
        # write all MC data into the file, adding onnto older data
        number_of_entries = len(MC_ToFs)
        with open(f'{fileName}.csv', 'a', newline='') as file:
            fileWriter = csv.writer(file)
            for i in range(len(MC_ToFs)):
                XGLO_new_row = ([XGLO_id, XGLO_origin[0], XGLO_origin[1], XGLO_ToF, XGLO_end_speed[0], XGLO_end_speed[1], XGLO_end_speed[2], XGLO_maxHeight, MC_end_coords[i][0], MC_end_coords[i][1], MC_ToFs[i], MC_end_speeds[i][0], MC_end_speeds[i][1], MC_end_speeds[i][2], MC_maxHeights[i], MC_isBound[i]])
                fileWriter.writerow(XGLO_new_row)


def readMCdata(fileName, XGLO_id):
    """
    Reads the data from one XGLO from this file, providing means to recreate
    the main trajectory, as well as a likely origin location,
    with errors on position, ToF, and ejection speed
    """
    # [med_origin, med_ToF, med_speed, maxHeight, MC_origins, MC_ToFs, MC_speeds, MC_maxHeights]
    # make arrays for storing stuff
    origin = []
    ToF = []
    speed = []
    maxHeight = []
    MC_origins = []
    MC_ToFs = []
    MC_speeds = []
    MC_maxHeights = []
    MC_isBound = []
    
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
                    if len(ToF) == 0:
                        origin.append([float(line[1]), float(line[2])])
                        ToF.append(float(line[3]))
                        speed.append([float(line[4]), float(line[5]), float(line[6])])
                        maxHeight.append(float(line[7]))
                    # these values differ per simulation, so save each occurrence for the XGLO
                    MC_origins.append([float(line[8]),float(line[9])])
                    MC_ToFs.append(float(line[10]))
                    MC_speeds.append([float(line[11]), float(line[12]), float(line[13])])
                    MC_maxHeights.append(float(line[14]))
                    MC_isBound.append(line[15])
                    
                else:
                    # incorrect XGLO; skip
                    pass
                    #print(line, 'n')
            i += 1
                
        MC_output = [origin, ToF, speed, maxHeight, MC_origins, MC_ToFs, MC_speeds, MC_maxHeights, MC_isBound]
        
    # check what rows are for the correct XGLO
    # if its not in thee, just print a text saying that
    if len(ToF) == 0:
        print(f'The file did not contain any MC data on XGLO {XGLO_id}, try again after running simulations.')
        MC_output = None
        
    return MC_output



# mow make function similar to traceback, but now purely for plotting and showing data,
# all stored in the csv file
# for a trajectory in the image, do the initial calculation, and then use stored data to add
# covariance rings of likely origin

def determineSigmaLevelKDE(x, y, gridsize=666, probs=(0.6827, 0.9545, 0.9973)):
    """
    Compute KDE-based sigma contours for 2D samples.
    Creates density grid, and then normalizes it and creates regions for specified probabilities
    between 0 and 1, i.e. the probability that a particle is within a specific region.
    """
    # format arrays
    x = np.asarray(x)
    y = np.asarray(y)

    # fit KDE to data
    values = np.vstack([x, y])
    kde = gaussian_kde(values)

    # get mean x and y positions, make grid with extension from this location
    xmean = np.mean(x)
    ymean = np.mean(y)
    x_offset = x.min() - x.max()
    y_offset = y.min() - y.max()
    offset = (x_offset**2 + y_offset**2)**0.5
    xmin = xmean - offset * 3
    xmax = xmean + offset * 3
    ymin = ymean - offset * 3
    ymax = ymean + offset * 3
    xx, yy = np.mgrid[xmin:xmax:complex(gridsize), ymin:ymax:complex(gridsize)]

    grid_coords = np.vstack([xx.ravel(), yy.ravel()])
    density = kde(grid_coords).reshape(xx.shape)

    # normalize density to integrate to 1
    dx = (xmax - xmin) / gridsize
    dy = (ymax - ymin) / gridsize
    density /= np.sum(density) * dx * dy

    # sort densities, descending order
    density_flat = density.ravel()
    idx = np.argsort(density_flat)[::-1]
    density_sorted = density_flat[idx]

    cumulative = np.cumsum(density_sorted) * dx * dy

    # find sigma thresholds
    levels = []
    for p in probs:
        level = density_sorted[np.searchsorted(cumulative, p)]
        levels.append(level)

    return xx, yy, density, levels


def drawTracedXGLO(XGLO_id, XGLO_id_sorted, MC_fileName, rv, rv_e, pm_l, pm_l_e, pm_b, pm_b_e, v_x, v_x_e, v_y, v_y_e, v_z, v_z_e, x, x_e, y, y_e, z, z_e, l, b, topOrBot=0):
    """
    Trace back the path of an XGLO from their current position to the Galactic plane,
    Using their speeds (*-1 for time reversal), returning the time-of-flight and trajectory.
    For errors, the plus and minus errors in position and speed is used, and simulated,
    creating a 1-sigma upper and lower trajectory error in 3 dimensionss
    x,y,z are inputted as pc,
    v_x,y,z as km/s,
    etc.
    the new topOrBot boolean gives adaptability for plots where things obstruct, plotting details
    on the bottom rather than on the top end
    """
    pc_to_m = 3.08567758128 * 10**16
    # check if the star has a known RV, for which the value and error would be nan
    if np.isnan(rv) == False:
        # if it does, do 3D traceback (x,y,z)
        print(f'XGLO {XGLO_id} has RV')
        ToF, trajectory, speeds, boundnessCheck = XGLO_Tracing_3D(v_x, v_y, v_z, x, y, z)

    # if it does not, do 2D traceback (long,lat)
    else:
        print(f'XGLO {XGLO_id} does not have RV')
        
        # one possibility; set error on RV to like 200, that way, with the MC method,
        # it can give a decent probable distribution
        
        # just for fun, see what happens in 3D space for stars without RVs
        ToF, trajectory, speeds, boundnessCheck = XGLO_Tracing_3D(v_x, v_y, v_z, x, y, z)

    # from the 3D velocity array, create a 1D absolute velocity array to use in plots,
    # color coding the nominal trajectory to speed,
    # visualising the highest and lowest velocity the XGLO has, and showing ejection velocity
    trajVelocity = (speeds[:,0]**2 + speeds[:,1]**2 + speeds[:,2]**2)**0.5

    # make an array for line width increase as elevation increases, create depth in XY figures
    #depthCoef = np.divide(trajectory[:,2], max(trajectory[:,2]))
    #
    
    # no matter dimensions (2D/3D), convert ToF from seconds to Myr
    ToF_Myr = ToF / (86700 * 365 * 1000000)
    
    # and get final speed, which would be first 'ejection' speed from the plane
    ejection_speed = (speeds[-1][0]**2 + speeds[-1][1]**2 + speeds[-1][2]**2)**0.5
    likely_origin = [trajectory[-1][0], trajectory[-1][1]]
    #print(ejection_speed)

    # and create one value thats rounded to x.xxx Myr to use in plots
    ToF_rounded = round(ToF_Myr, 3)
    #print(f'{XGLO_id} time-of-flight: {ToF_rounded} Myr\n')
    
    MC_output = readMCdata(MC_fileName, f'{XGLO_id}')
    # = [med_origin, med_ToF, med_speed, maxHeight, MC_origins, MC_ToFs, MC_speeds, MC_maxHeights, isBound]
    
    # only use data which isnt unbound / above 1 Gyr ToF
    MC_filterIndex = np.where(np.array(MC_output[5]) / (86700 * 365 * 1000000) < 1000)[0]
    #print(MC_filterIndex, len(MC_filterIndex))
    
    
    # and set number of bins
    binAmount = 42

    # apply the filter to data as well, get rid of extreme datapoint outliers,
    # better fit for distribution
    MC_ToFs = np.array(MC_output[5])[MC_filterIndex]
    MC_pos = np.array(MC_output[4])[MC_filterIndex]
    MC_vel = np.array(MC_output[6])[MC_filterIndex]
    N = len(MC_ToFs)
    
    # get range in Myr
    ToFs_range = (max(MC_ToFs) - min(MC_ToFs)) / (86700 * 365 * 1000000)
    
    # for the skewed normal distribution, fit this to the data, and draw this skewed function
    # over the histogram, after one can look at the right quartiles and determine the errors
    ae, loce, scalee = stats.lognorm.fit(MC_ToFs/(86700 * 365 * 1000000))

    skewedNorm_x = np.linspace(min(MC_ToFs/(86700 * 365 * 1000000)) - 0.1*ToFs_range, max(MC_ToFs/(86700 * 365 * 1000000)) + 0.1*ToFs_range, 100)
    skewedNorm_y = stats.lognorm.pdf(skewedNorm_x, ae, loce, scalee)
    # also, as the pdf has a total area of 1,
    # find a factor to normalise this to plot over the histogram,
    # which is either dividing the histogram to get a total area of 1, or
    # multiplying the pdf to get the same area as the histogram, which I'll pick
    normFactor = np.sum((np.histogram(MC_ToFs, bins=42)[1][1:] - np.histogram(MC_ToFs, bins=42)[1][:-1]) * np.histogram(MC_ToFs, bins=42)[0]/(86700 * 365 * 1000000))
    plt.plot(skewedNorm_x, skewedNorm_y * normFactor, c='r', linewidth=1, zorder=3)
    plt.fill_between(skewedNorm_x, skewedNorm_y * normFactor, color='r', alpha=0.2, zorder=3)
    
    # also now determine percentiles for 1 sigma CIs
    oneSigmaFraction = 0.6826894921
    twoSigmaFraction = 0.9544997361
    threeSigmaFraction = 0.9973002039
    sigmas = np.array([oneSigmaFraction, twoSigmaFraction, threeSigmaFraction])
    lowerErr = 0.5-(sigmas/2)
    upperErr = 0.5+(sigmas/2)
    skewNormErrors_1 = stats.lognorm.ppf([lowerErr[0], upperErr[0]], ae, loce, scalee)
    skewNormErrors_2 = stats.lognorm.ppf([lowerErr[1], upperErr[1]], ae, loce, scalee)
    skewNormErrors_3 = stats.lognorm.ppf([lowerErr[2], upperErr[2]], ae, loce, scalee)
    #print(skewNormErrors)
    # plot lower and upper errors
    # ["lightsalmon", "darkorange", "royalblue"]
    # 1-sigma
    plt.axvline(skewNormErrors_1[0], color='k', linestyle='dotted', linewidth=1, zorder=5)
    plt.axvline(skewNormErrors_1[1], color='k', linestyle='dotted', linewidth=1, zorder=5)
    # 2-sigma
    plt.axvline(skewNormErrors_2[0], color='k', linestyle='dotted', linewidth=1, zorder=5)
    plt.axvline(skewNormErrors_2[1], color='k', linestyle='dotted', linewidth=1, zorder=5)
    # 3-sigma
    plt.axvline(skewNormErrors_3[0], color='k', linestyle='dotted', linewidth=1, zorder=5)
    plt.axvline(skewNormErrors_3[1], color='k', linestyle='dotted', linewidth=1, zorder=5)
    
    # make histogram plot of Monte Carlo ToFs and a vline with predicted ToF
    # from calculated values (no error stuff)
    # and as ToF is saved in seconds, convert to Myr just for ease of reading
    plt.hist(MC_ToFs/(86700 * 365 * 1000000), bins=binAmount, color='darkturquoise')
    plt.hist(MC_ToFs/(86700 * 365 * 1000000), bins=binAmount, histtype='step', color='k')

    # add nominal ToF with text
    min_ylim, max_ylim = plt.ylim()
    min_xlim, max_xlim = plt.xlim()
    
    # make filled regions for 1, 2, and 3 sigma regions for clarity how large these regions are
    y_fill = np.linspace(min_ylim, max_ylim, 100)
    plt.fill_betweenx(y_fill, skewNormErrors_3[0], skewNormErrors_2[0], alpha=0.42, facecolor='lightsalmon', zorder=-1)
    plt.fill_betweenx(y_fill, skewNormErrors_2[0], skewNormErrors_1[0], alpha=0.42, facecolor='darkorange', zorder=-1)
    plt.fill_betweenx(y_fill, skewNormErrors_1[0], skewNormErrors_1[1], alpha=0.42, facecolor='royalblue', zorder=-1)
    plt.fill_betweenx(y_fill, skewNormErrors_1[1], skewNormErrors_2[1], alpha=0.42, facecolor='darkorange', zorder=-1)
    plt.fill_betweenx(y_fill, skewNormErrors_2[1], skewNormErrors_3[1], alpha=0.42, facecolor='lightsalmon', zorder=-1)
    plt.ylim(min_ylim, max_ylim)
    
    plt.axvline(ToF_Myr, color='k', linestyle='dashed', linewidth=1, zorder=5)
    plt.text(ToF_Myr+(0.042*(max_xlim-min_xlim)/2), max_ylim*0.86, f'ToF: {ToF_rounded} Myr')
    #plt.title(f'ToF MC, {XGLO_id}, {N} samples')
    plt.ylabel('simulation counts')
    plt.xlabel('ToF [Myr]')
    XGLO_write_id = XGLO_id.replace('*','')
    plt.savefig(f'Figures/traceBackXGLOs/IndividualTraceBacks/{XGLO_write_id}_ToF_MC.pdf', dpi=200)
    plt.show()
    
    # now with all this known, find the furthest datapoint, either current position or MC sample,
    # and adjust plotting limits accordingly, which can be either 10, 20, 25 or 30 kpc
    r_max = 0
    # check current position
    r_current = ((x**2 + y**2)**0.5)/1000
    if r_current > r_max:
        r_max = r_current
    # now check all MC samples, and check the largest one
    r_MCs = ((MC_pos[:,0]**2 + MC_pos[:,1]**2)**0.5)/(pc_to_m*1000)
    r_MC_max = max(r_MCs)
    if r_MC_max > r_max:
        r_max = r_MC_max
    
    # now compare this to 10, 20, 25 and 30 kpc, and determine the suitable plotting limit
    plotLimits = [3, 5, 7, 10, 15, 20, 30]
    plotLimit = plotLimits[0]
    for i in range(len(plotLimits)-1):
        if r_max > plotLimits[i]:
            plotLimit = plotLimits[i+1]
    
    # get all trajectory data and errors on them
    ToF_Myr, ToF_Myr_err, maxHeight, maxHeight_err, v_ej, v_ej_err, ej_angle, ej_angle_err, pos_ej_x, pos_ej_x_err, pos_ej_y, pos_ej_y_err, pos_ej_r, pos_ej_r_err, closestArmName, closestArmDist = determine_XGLO_traceBackData(XGLO_id, MC_fileName)
    
    # make an array for elevation above/below the plane,
    # for making trajectory line bigger at higher elevations
    z_size = np.array(0.01 + (np.divide(abs(trajectory[:,2]), max(abs(trajectory[:,2]))) * 3))
    
    # make circles at specific Galactocentric radii
    radii_C = [0.145, 3, 8, 19] # in kpc
    
    # now plot the orbit
    # axes are in kpc units
    fig = plt.figure()
    ax = fig.add_subplot(projection='3d', computed_zorder=False)
    # for now, make 3d plots, and add in title if there is RV or not
    if np.isnan(rv) == False:
        fig.suptitle(f'{XGLO_id} trajectory\nToF: {ToF_rounded} Myr, RV: Y')
    else:
        fig.suptitle(f'{XGLO_id} trajectory\nToF: {ToF_rounded} Myr, RV: N')
    # plot vline for current position and x-y projected trajectory
    ax.plot([x/1000,x/1000], [y/1000,y/1000], [z/1000,0], linestyle='--', linewidth=0.3, color='k', alpha=0.5, zorder=3)
    ax.plot(trajectory[:,0]/(pc_to_m*1000), trajectory[:,1]/(pc_to_m*1000), trajectory[:,2]*0, linewidth=0.3, color='k', alpha=0.5, zorder=3)
    
    # add MC origin locations, but becomes crowded, so remove
    #for i in range(len(MC_pos)):
    #    ax.scatter3D(MC_pos[i][0]/(pc_to_m*1000), MC_pos[i][1]/(pc_to_m*1000), np.zeros(len(MC_pos[i])), c='k', s=0.42, edgecolors='none', alpha=10/len(MC_pos), zorder=0)

    #"""
    # use ToF to esitmate the change in spiral arms
    ToF_arm_x = []
    ToF_arm_y = []
    for k in range(len(gal_arms_R2019)):
        arm_x, arm_y = getArmPositions(gal_arms_R2019[k], 1000, modelToUse='R2019')
        arm_z = np.zeros(len(arm_x))
        # add smei-transparent lines for where spiral arms are now
        #ax.plot(arm_x-8, arm_y, np.zeros(len(arm_x)), c='k', linewidth=0.4, zorder=5)#, alpha=0.1)
        # give arms circular speeds, to simulate how these moved back in time
        # DO NOT use / 1000 here, VALUES ARE ALREADY IN KPC, NOT PC LIKE STARS ARE
        R_kpc = (((((arm_x-8)))**2 + (arm_y)**2)**0.5)
        v_c = vcirc(MWPotential2014, R_kpc/8) * 220 / vcirc(MWPotential2014, 8/8)
        arm_theta = np.arctan2(arm_y, arm_x-8) - (np.pi/2)
        # go from km/s to m/s
        arm_v_x = v_c * np.cos(arm_theta) * 1000
        arm_v_y = v_c * np.sin(arm_theta) * 1000
        arm_v_z = np.zeros(len(arm_v_x))
        # use ToF in seconds, arm positions in meters, and v in m/s
        arm_ToF_pos, arm_ToF_vel = ReverseTime(np.array([(arm_x-8)*1000*pc_to_m, arm_y*1000*pc_to_m, arm_z]), np.array([arm_v_x, arm_v_y, arm_v_z]), ToF)
        # save arm data for later use in 2D figures
        ToF_arm_x.append(arm_ToF_pos[0])
        ToF_arm_y.append(arm_ToF_pos[1])

    #print(ToF_arm_x)
    #print(ToF_arm_y)

    for i in range(len(ToF_arm_x)):
        # plot, and correctly transform from meters to kpc
        # and an opaque traced back arm configuration,
        ax.plot(ToF_arm_x[i]/(pc_to_m*1000), ToF_arm_y[i]/(pc_to_m*1000), np.zeros(len(ToF_arm_y[i])), c='purple', linewidth=0.8, zorder=2, alpha=0.6)
    #"""

    # plot Galactic center, current location and trajectory
    # color code trajectory using total v values, visualising max and min speeds
    ax.scatter(0,0,0, s=10, c='k', label='Sgr A*', zorder=7)
    ax.scatter(trajectory[:,0]/(pc_to_m*1000), trajectory[:,1]/(pc_to_m*1000), trajectory[:,2]/(pc_to_m*1000), s=z_size+0.1, c='k', label='Traced trajectory', zorder=6)
    ax.scatter(trajectory[-1,0]/(pc_to_m*1000), trajectory[-1,1]/(pc_to_m*1000), trajectory[-1,2]/(pc_to_m*1000), marker='x', linewidths=0.6, s=20, c='g', label='Likely origin', zorder=9)
    ax.scatter(x/1000, y/1000, z/1000, s=10, c='b', label='Current location', zorder=10)
    
    # also add trajectory speeds, and test if scatterplot will be good enough, or if this will
    # lead to gaps inbetween points, but it shouldnt, as there are thousands of datapoints
    speedColor = ax.scatter(trajectory[:,0]/(pc_to_m*1000), trajectory[:,1]/(pc_to_m*1000), trajectory[:,2]/(pc_to_m*1000), c=trajVelocity/1000, cmap='plasma', s=z_size, edgecolors='none', zorder=8)
    fig.colorbar(speedColor, location='left', label=r'$v_{tot}$ [$km/s$]')
    
    # also add the positional error, gotten from parallax, and draw behind dot
    ax.plot([(x-x_e[0])/1000, (x+x_e[1])/1000], [(y-y_e[0])/1000, (y+y_e[1])/1000], [(z-z_e[0])/1000, (z+z_e[1])/1000], linewidth=1, color='k', zorder=8)
    
    # define x, y and z positions from MC data
    x_MC = MC_pos[:,0]/(pc_to_m*1000)
    y_MC = MC_pos[:,1]/(pc_to_m*1000)
    z_MC = np.zeros(len(MC_pos[:,1]))
    
    # calculate sigma regions for MC sims
    # maybe make number of grid points dependent on the max range it needs
    # so for datapoints further away use more nodes
    xx, yy, density, levels = determineSigmaLevelKDE(x_MC, y_MC)
    
    # use the contour 1 sigma levels to determine furthest grid points in r, and use those for errors
    #...
    
    
    # add contour plot of probability
    ax.contourf(xx, yy, density, levels=sorted(levels) + [density.max()], colors=["lightsalmon", "darkorange", "royalblue"], zdir='z', offset=0.0, alpha=0.42, zorder=0)
    ax.contour(xx, yy, density, levels=sorted(levels), colors=["k", "k", "k"], linewidths=0.2, zdir='z', offset=0.0, zorder=1)
    
    ax.set_xlabel('X [kpc]')
    ax.set_ylabel('Y [kpc]')
    ax.set_zlabel('Z [kpc]')
    
    # extra details; max altitude and escape velocity
    v_ej_text = r'$v_{eject}$'
    v_ej_min = '-' + str(round(v_ej_err[0],2))
    v_ej_plus = '+' + str(round(v_ej_err[1],2))
    if trajectory[0][2] > 0:
        ax.text(trajectory[-1,0]/(pc_to_m*1000), trajectory[-1,1]/(pc_to_m*1000), trajectory[-1,2]/(pc_to_m*1000)-0.25, f'  {v_ej_text}: {round(v_ej,2)} $_{{{v_ej_min}}}^{{{v_ej_plus}}}$ km/s', fontsize=8)
    else:
        ax.text(trajectory[-1,0]/(pc_to_m*1000), trajectory[-1,1]/(pc_to_m*1000), trajectory[-1,2]/(pc_to_m*1000)+0.25, f'  {v_ej_text}: {round(v_ej,2)} $_{{{v_ej_min}}}^{{{v_ej_plus}}}$ km/s', fontsize=8)
    
    max_alt_text = r'$Z_{GP, max}$'
    if trajectory[0][2] > 0:
        # initially above the plane
        array_max = max(abs(trajectory[:,2]))
    else:
        # initially below the plane
        array_max = -1 * max(abs(trajectory[:,2]))
    index_max_alt = np.where(trajectory[:,2] == array_max)[0][0]
    x_max, y_max, z_max = trajectory[index_max_alt,0], trajectory[index_max_alt,1], trajectory[index_max_alt,2]
    maxHeight_min = '-' + str(round(maxHeight_err[0]/1000,2))
    maxHeight_plus = '+' + str(round(maxHeight_err[1]/1000,2))
    ax.text(x_max/(pc_to_m*1000), y_max/(pc_to_m*1000), 1.2*z_max/(pc_to_m*1000), f'  {max_alt_text}: {round(maxHeight/1000,2)}  $_{{{maxHeight_min}}}^{{{maxHeight_plus}}}$ kpc', fontsize=8)
    
    r_ej_text = r'$R_{GC}$'
    r_ej_min = '-' + str(round(pos_ej_r_err[0],2))
    r_ej_plus = '+' + str(round(pos_ej_r_err[1],2))
    if trajectory[0][2] > 0:
        ax.text(trajectory[-1,0]/(pc_to_m*1000), trajectory[-1,1]/(pc_to_m*1000), trajectory[-1,2]/(pc_to_m*1000)-0.5, f'  {r_ej_text}: {round(np.median(pos_ej_r),2)} $_{{{r_ej_min}}}^{{{r_ej_plus}}}$ kpc', fontsize=8)
    else:
        ax.text(trajectory[-1,0]/(pc_to_m*1000), trajectory[-1,1]/(pc_to_m*1000), trajectory[-1,2]/(pc_to_m*1000)+0.5, f'  {r_ej_text}: {round(np.median(pos_ej_r),2)} $_{{{r_ej_min}}}^{{{r_ej_plus}}}$ kpc', fontsize=8)
    
    
    # regular full Galaxy limits
    # 14 in this for 20 in the XY plot, so a factor of 0.7 times the limits
    ax.set_xlim(-plotLimit*0.7,plotLimit*0.7)
    ax.set_ylim(-plotLimit*0.7,plotLimit*0.7)
    ax.set_zlim(-2,2)
    # for sol testing
    #ax.set_xlim(-8.1,-7.9)
    #ax.set_ylim(-1,0.4)
    #ax.set_zlim(-0.05,0.05)
    
    ax.view_init(20, -45)
    plt.tight_layout()
    ax.legend(fontsize=7)
    # as some XGLOs have a star in their name (*), remove this before saving,
    # as it is an unsupported character
    XGLO_write_id = XGLO_id.replace('*','')
    plt.savefig(f'Figures/traceBackXGLOs/IndividualTraceBacks/{XGLO_write_id}.pdf', dpi=500)
    plt.show()
    
    """
    # x-y plane with points where the MC trajectories reach z=0
    for i in range(len(MC_trajectories)):
        x = MC_trajectories[i][:,0]/(pc_to_m*1000)
        y = MC_trajectories[i][:,1]/(pc_to_m*1000)
        plt.scatter(x[-1], y[-1])
    plt.xlim(-x[-1]-2,x[-1]+2)
    plt.ylim(-y[-1]-2,y[-1]+2)
    plt.scatter(trajectory[-1,0]/(pc_to_m*1000), trajectory[-1,1]/(pc_to_m*1000), trajectory[-1,2]/(pc_to_m*1000), marker='x', c='g', label='Likely origin')
    plt.xlabel(r'X$_{GP}$ [kpc]')
    plt.ylabel(r'Y$_{GP}$ [kpc]')
    plt.savefig(f'Figures/traceBackXGLOs/IndividualTraceBacks/{XGLO_write_id}_zoomed_plane.png', dpi=100)
    plt.show()
    """
    
    # instead of a 3x1 spatial plot, make a single x-y plane plot, with Sgr A* as point,
    # and rings at solar orbit (~8 kpc), as well as added spiral arms reversed in time
    # leave ALS3 stars out of it, clouds up image
    
    #if np.isnan(rv) == False:
    #    #plt.title(f'{XGLO_id} trajectory\nToF: {ToF_rounded} Myr, RV: Y')
    #else:
    #    #plt.title(f'{XGLO_id} trajectory\nToF: {ToF_rounded} Myr, RV: N')

    # plot time reversed arms
    for i in range(len(ToF_arm_x)):
        plt.plot(ToF_arm_x[i]/(pc_to_m*1000), ToF_arm_y[i]/(pc_to_m*1000), c='purple', linewidth=0.8, zorder=2, alpha=0.6)
    
    # make circles
    for i in range(len(radii_C)):
        circ_x = np.sin(np.linspace(0, 2*np.pi,360)) * radii_C[i]
        circ_y = np.cos(np.linspace(0, 2*np.pi,360)) * radii_C[i]
        plt.plot(circ_x, circ_y, color='k', linewidth=1, linestyle='--')
        
    # plot contour of 1, 2, and 3 sigma regions
    plt.contourf(xx, yy, density, levels=sorted(levels) + [density.max()], colors=["lightsalmon", "darkorange", "royalblue"], alpha=0.42, zorder=0)
    plt.contour(xx, yy, density, levels=sorted(levels), colors=["k", "k", "k"], linewidths=0.2, zorder=1)
    #plt.scatter(x_MC, y_MC, s=2, c='k')
    
    # MC plane points, but with many samples it becomes crowded, so remove
    #plt.scatter(x_MC, y_MC, c='k', s=0.33, edgecolors='none', alpha=0.42)
    
    # XGLO trajectory and positions, like in the previous figure
    plt.scatter(trajectory[:,0]/(pc_to_m*1000), trajectory[:,1]/(pc_to_m*1000), s=z_size+0.1, c='k', label='Traced trajectory', zorder=6)
    plt.scatter(trajectory[-1,0]/(pc_to_m*1000), trajectory[-1,1]/(pc_to_m*1000), marker='x', linewidths=0.8, s=25, c='g', label='Likely origin', zorder=9)
    plt.scatter(x/1000, y/1000, s=20, c='cyan', edgecolor='k', linewidth=1, label='Current location', zorder=10)
    
    # nominal trajectory speeds
    #plt.scatter(trajectory[:,0]/(pc_to_m*1000), trajectory[:,1]/(pc_to_m*1000), c=trajVelocity/1000, cmap='plasma', s=z_size, edgecolors='none', zorder=8)
    #plt.colorbar(label=r'$v_{tot}$ [$km/s$]')
    
    # and current position error
    plt.plot([(x-x_e[0])/1000, (x+x_e[1])/1000], [(y-y_e[0])/1000, (y+y_e[1])/1000], linewidth=1, color='k', zorder=8)
    
    plt.scatter(0,0, c='k', zorder=10)
    
    plt.xticks(np.linspace(-50,50,21).astype(int), np.linspace(-50,50,21).astype(int))
    plt.yticks(np.linspace(-50,50,21).astype(int), np.linspace(-50,50,21).astype(int))
    
    # plot details on the top of the 2D figures (default)
    ToF_min = '-' + str(round(ToF_Myr_err[0],2))
    ToF_plus = '+' + str(round(ToF_Myr_err[1],2))
    v_ej_text = r'$v_{eject}$'
    v_ej_min = '-' + str(round(v_ej_err[0],2))
    v_ej_plus = '+' + str(round(v_ej_err[1],2))
    ej_text = r'$\alpha_{eject}$'
    ej_symbol = r'$^{\circ}$'
    ej_min = '-' + str(round(ej_angle_err[0],2))
    ej_plus = '+' + str(round(ej_angle_err[1],2))
    max_alt_text = r'$Z_{GP, max}$'
    index_max_alt = np.where(trajectory[:,2] == array_max)[0][0]
    x_max, y_max = trajectory[index_max_alt,0], trajectory[index_max_alt,1]
    maxHeight_min = '-' + str(round(maxHeight_err[0]/1000,2))
    maxHeight_plus = '+' + str(round(maxHeight_err[1]/1000,2))
    r_ej_text = r'$R_{GC}$'
    r_ej_min = '-' + str(round(pos_ej_r_err[0],2))
    r_ej_plus = '+' + str(round(pos_ej_r_err[1],2))
    
    if topOrBot == 0:
        plt.text(-plotLimit*0.95, plotLimit*0.88, f'ToF: {round(np.median(ToF_Myr),2)} $_{{{ToF_min}}}^{{{ToF_plus}}}$ Myr', fontsize=7, backgroundcolor='white')
        plt.text(-plotLimit*0.95, plotLimit*0.74, f'{v_ej_text}: {round(v_ej,2)} $_{{{v_ej_min}}}^{{{v_ej_plus}}}$ km/s', fontsize=7, backgroundcolor='white')
        plt.text(-plotLimit*0.95, plotLimit*0.60, f'{ej_text}: {round(ej_angle,2)} $_{{{ej_min}}}^{{{ej_plus}}}$ deg', fontsize=7, backgroundcolor='white')
        if trajectory[0][2] > 0:
            # initially above the plane
            array_max = max(abs(trajectory[:,2]))
        else:
            # initially below the plane
            array_max = -1 * max(abs(trajectory[:,2]))

        plt.text(plotLimit*0.95, plotLimit*0.74, f'{max_alt_text}: {round(maxHeight/1000,2)}  $_{{{maxHeight_min}}}^{{{maxHeight_plus}}}$ kpc', fontsize=7, backgroundcolor='white', horizontalalignment='right')
        
        # add title (optional, not for poster, but for thesis)
        plt.text(plotLimit*0.95, plotLimit*0.87, f'ID: {XGLO_id}', fontsize=9, backgroundcolor='white', horizontalalignment='right')
        
        # and r
        plt.text(plotLimit*0.95, plotLimit*0.60, f'{r_ej_text}: {round(np.median(pos_ej_r),2)} $_{{{r_ej_min}}}^{{{r_ej_plus}}}$ kpc', fontsize=7, backgroundcolor='white', horizontalalignment='right')
        
    # plot details on the bottom
    else:
        plt.text(-plotLimit*0.95, -plotLimit*0.60, f'ToF: {round(np.median(ToF_Myr),2)} $_{{{ToF_min}}}^{{{ToF_plus}}}$ Myr', fontsize=7, backgroundcolor='white')
        plt.text(-plotLimit*0.95, -plotLimit*0.74, f'{v_ej_text}: {round(v_ej,2)} $_{{{v_ej_min}}}^{{{v_ej_plus}}}$ km/s', fontsize=7, backgroundcolor='white')
        plt.text(-plotLimit*0.95, -plotLimit*0.88, f'{ej_text}: {round(ej_angle,2)} $_{{{ej_min}}}^{{{ej_plus}}}$ deg', fontsize=7, backgroundcolor='white')
        if trajectory[0][2] > 0:
            # initially above the plane
            array_max = max(abs(trajectory[:,2]))
        else:
            # initially below the plane
            array_max = -1 * max(abs(trajectory[:,2]))

        plt.text(plotLimit*0.95, -plotLimit*0.60, f'{max_alt_text}: {round(maxHeight/1000,2)}  $_{{{maxHeight_min}}}^{{{maxHeight_plus}}}$ kpc', fontsize=7, backgroundcolor='white', horizontalalignment='right')
        
        # add title (optional, not for poster, but for thesis)
        plt.text(plotLimit*0.95, -plotLimit*0.87, f'ID: {XGLO_id}', fontsize=9, backgroundcolor='white', horizontalalignment='right')
        
        # and r
        plt.text(plotLimit*0.95, -plotLimit*0.74, f'{r_ej_text}: {round(np.median(pos_ej_r),2)} $_{{{r_ej_min}}}^{{{r_ej_plus}}}$ kpc', fontsize=7, backgroundcolor='white', horizontalalignment='right')
        
    
    
    plt.xlim(-plotLimit,plotLimit)
    plt.ylim(-plotLimit,plotLimit)
    plt.xlabel(r'X$_{GP}$ [kpc]')
    plt.ylabel(r'Y$_{GP}$ [kpc]')
    plt.gca().set_aspect('equal')
    plt.minorticks_on()
    plt.grid()
    plt.tick_params(axis='both', which='both', bottom=False, top=False, left=False, right=False)
    plt.savefig(f'Figures/traceBackXGLOs/IndividualTraceBacks/{XGLO_write_id}_XY.pdf', dpi=300, bbox_inches='tight', pad_inches=0.01)
    plt.show()
    
    # determine the errors on ToF, ejection speed,
    # and quantify positional errors if possible with KDE
    # use absolute, as the lower error will be negative, but we want a positive value,
    # seeing as we will just do ToF - ToF_e_lower and ToF + ToF_e_upper
    ToF_err = np.abs(np.array(skewNormErrors_1) - ToF_Myr)

    # return all ToFs and trajectories for all XGLOs
    return ToF_Myr, ToF_err


def determine_XGLO_traceBackData(XGLO_id, MC_fileName):
    """
    Use Monte Carlo sampled data and nominal path to get the ToF, maximum achieved altitude,
    ejection velocity and origin position with their corresponding errors,
    making it ready to save in the already existing XGLO csv file
    It also converts these values to more manageable units, like Myr, km/s and pc
    """
    
    pc_to_m = 3.08567758128 * 10**16
    Myr_to_s = 86700 * 365 * 1000000
    
    MC_output = readMCdata(MC_fileName, f'{XGLO_id}')
    origin = np.array(MC_output[0])[0] / pc_to_m
    ToF = np.array(MC_output[1])[0] / Myr_to_s
    speed_ej = np.array(MC_output[2])[0] / 1000
    maxHeight = np.array(MC_output[3])[0] / pc_to_m
    MC_origins = np.array(MC_output[4]) / pc_to_m
    MC_ToFs = np.array(MC_output[5]) / Myr_to_s
    MC_speeds_ej = np.array(MC_output[6]) / 1000
    MC_maxHeights = np.array(MC_output[7]) / pc_to_m
    # = [origin, ToF, speed_ej, maxHeight, MC_origins, MC_ToFs, MC_speeds_ej, MC_maxHeights]
    #print(origin, ToF, speed_ej, maxHeight, MC_origins, MC_ToFs, MC_speeds_ej, MC_maxHeights)

    # for the skewed normal distribution, fit this to the data, and draw this skewed function
    # over the histogram, after one can look at the right quartiles and determine the errors
    ae, loce, scalee = stats.lognorm.fit(MC_ToFs)

    oneSigmaFraction = 0.6826894921
    lowerErr = 0.5-(oneSigmaFraction/2)
    upperErr = 0.5+(oneSigmaFraction/2)
    skewNormErrors_1 = stats.lognorm.ppf([lowerErr, upperErr], ae, loce, scalee)
    
    # determine the errors on ToF, ejection speed,
    # and quantify positional errors if possible with KDE
    # use absolute, as the lower error will be negative, but we want a positive value,
    # seeing as we will just do ToF - ToF_e_lower and ToF + ToF_e_upper
    # ToF_err = [ToF_err_min, ToF_err_plus]
    ToF_err = np.abs(np.array(skewNormErrors_1) - ToF)
    #print('ToF:', ToF, ToF_err, 'Myr')

    # read off maximum height from the MC file
    # use skewnorm here to get upper and lower errors instead of just a standard deviation
    # reuse a lot from ToF calculations, but replace the dataset the skewnorm fits to and stuff
    # maxHeight = MC_output[3]

    # gives warning because of negative values in maxheights, but still gives good results, so just ignore
    ae, loce, scalee = stats.lognorm.fit(MC_maxHeights)
    #print(ae, loce, scalee)
    maxHeight_skewNormErrors_1 = stats.lognorm.ppf([lowerErr, upperErr], ae, loce, scalee)
    maxHeight_err = np.abs(np.array(maxHeight_skewNormErrors_1) - maxHeight)
    #print('Max alt.:', maxHeight, maxHeight_err, 'pc')
    
    # get all end velocities, correct them for local galactic rotation, and then use that as
    # ejection velocity with skewnorm to get upper and lower errors on these
    # speed_ej = MC_output[2]
    # do for nominal value
    r_0 = 8000
    # and add rotational velocity back, as this is removed for peculiar velocities
    R_kpc = (((origin[0])**2 + (origin[1])**2)**0.5)/1000
    v_c = vcirc(MWPotential2014, R_kpc/8) * 220 / vcirc(MWPotential2014, 8/8)
    theta = np.arctan2(origin[1], origin[0]) - (np.pi/2)
    v_x_rot = v_c * np.cos(theta)
    v_y_rot = v_c * np.sin(theta)
    v_ej_x = speed_ej[0] - v_x_rot
    v_ej_y = speed_ej[1] - v_y_rot
    v_ej_z = speed_ej[2]
    v_ej = ((v_ej_x)**2 + (v_ej_y)**2 + (v_ej_z)**2)**0.5
    #print(speed_ej[0], speed_ej[1], speed_ej[2])
    #print(v_x_rot, v_y_rot)
    #print('v_ej, x, y, z:', v_ej_x, v_ej_y, v_ej_z)
    
    
    # angle of ejection from plane
    # directly up is pi/2 rad, i.e. 90 deg
    # no z component is 0 rad/deg
    ej_angle = np.degrees(np.arctan(v_ej_z/(((v_ej_x)**2 + (v_ej_y)**2)**0.5)))
    
    # test the calculations
    #print(v_ej_x, v_ej_y, v_ej_z, ej_angle)
    
    # loop through all values
    v_ejs = []
    ej_angles = []
    for i in range(len(MC_ToFs)):
        MC_R_kpc = (((MC_origins[i][0])**2 + (MC_origins[i][1])**2)**0.5)/1000
        MC_v_c = vcirc(MWPotential2014, MC_R_kpc/8) * 220 / vcirc(MWPotential2014, 8/8)
        MC_theta = np.arctan2(MC_origins[i][1], MC_origins[i][0]) - (np.pi/2)
        MC_v_x_rot = MC_v_c * np.cos(MC_theta)
        MC_v_y_rot = MC_v_c * np.sin(MC_theta)
        MC_v_ej_x = MC_speeds_ej[i][0] - MC_v_x_rot
        MC_v_ej_y = MC_speeds_ej[i][1] - MC_v_y_rot
        MC_v_ej_z = MC_speeds_ej[i][2]
        MC_v_ej = ((MC_v_ej_x)**2 + (MC_v_ej_y)**2 + (MC_v_ej_z)**2)**0.5
        v_ejs.append(MC_v_ej)
        
        MC_ej_angle = np.arctan(MC_v_ej_z/(((MC_v_ej_x)**2 + (MC_v_ej_y)**2)**0.5))
        ej_angles.append(np.degrees(MC_ej_angle))
    
    v_ejs = np.array(v_ejs)
    ae, loce, scalee = stats.lognorm.fit(v_ejs)
    v_ej_skewNormErrors_1 = stats.lognorm.ppf([lowerErr, upperErr], ae, loce, scalee)
    v_ej_err = np.abs(np.array(v_ej_skewNormErrors_1) - v_ej)
    #print('v_ej:', v_ej, v_ej_err, 'km/s')
    
    ej_angles = np.array(ej_angles)
    ae, loce, scalee = stats.lognorm.fit(ej_angles)
    ej_angles_skewNormErrors_1 = stats.lognorm.ppf([lowerErr, upperErr], ae, loce, scalee)
    ej_angle_err = np.abs(np.array(ej_angles_skewNormErrors_1) - ej_angle)
    
    # issue with this: for XGLOs without RV, the median angle is very different than the nominal one
    # due to a lot of MC samples having extreme initial conditions, skewing everything
    #print(ej_angles_skewNormErrors_1)
    #plt.hist(ej_angles, bins=90)
    #plt.show()
    
    # as the angle cannot be < -90 or > 90, if the error(s) exceed this, adjust so its -90 or 90
    #if ej_angles_skewNormErrors_1[0] < -90:
    #    ej_angles_skewNormErrors_1[0] = -90
    #if ej_angles_skewNormErrors_1[1] > 90:
    #    ej_angles_skewNormErrors_1[1] = 90
    
    
    # use the x and y axes to get an std for the region and use that as source
    # also here use skewnorm to get upper and lower errors
    # origin = MC_output[0]
    pos_ej_x = origin[0]
    all_x = MC_origins[:,0]
    ae, loce, scalee = stats.lognorm.fit(all_x)
    pos_x_skewNormErrors_1 = stats.lognorm.ppf([lowerErr, upperErr], ae, loce, scalee)
    pos_ej_x_err = np.abs(np.array(pos_x_skewNormErrors_1) - pos_ej_x)
    #print('x_ej:', pos_ej_x, pos_ej_x_err, 'pc')
    
    pos_ej_y = origin[1]
    all_y = MC_origins[:,1]
    ae, loce, scalee = stats.lognorm.fit(all_y)
    pos_y_skewNormErrors_1 = stats.lognorm.ppf([lowerErr, upperErr], ae, loce, scalee)
    pos_ej_y_err = np.abs(np.array(pos_y_skewNormErrors_1) - pos_ej_y)
    #print('y_ej:', pos_ej_y, pos_ej_y_err, 'pc')
    
    pos_ej_r = (pos_ej_x**2 + pos_ej_y**2)**0.5 / 1000
    all_r = (MC_origins[:,0]**2 + MC_origins[:,1]**2)**0.5 / 1000
    ae, loce, scalee = stats.lognorm.fit(all_r)
    pos_r_skewNormErrors_1 = stats.lognorm.ppf([lowerErr, upperErr], ae, loce, scalee)
    pos_ej_r_err = np.abs(np.array(pos_r_skewNormErrors_1) - pos_ej_r)
    
    # now with traced back positions known, use arm models to determine what spiral arm is closest
    # if it is within 3 kpc from the core, just say 'Within 3 kpc', and give the distance to the core
    # if the smallest distance to any arm is greater than 5 kpc, say 'Unknown', and give gal radius
    
    # get spiral arms in x and y
    """
    arm_pos_x = []
    arm_pos_y = []
    arm_name = []
    for k in range(len(gal_arms_R2019)):
        arm_name.append(gal_arms_R2019[k][0])
        arm_x, arm_y = getArmPositions(gal_arms_R2019[k], 1000, modelToUse='R2019')
        arm_z = np.zeros(len(arm_x))
        # add smei-transparent lines for where spiral arms are now
        #ax.plot(arm_x-8, arm_y, np.zeros(len(arm_x)), c='k', linewidth=0.4, zorder=5)#, alpha=0.1)
        # give arms circular speeds, to simulate how these moved back in time
        # DO NOT use / 1000 here, VALUES ARE ALREADY IN KPC, NOT PC LIKE STARS ARE
        R_kpc = (((((arm_x-8)))**2 + (arm_y)**2)**0.5)
        v_c = vcirc(MWPotential2014, R_kpc/8) * 220 / vcirc(MWPotential2014, 8/8)
        arm_theta = np.arctan2(arm_y, arm_x-8) - (np.pi/2)
        # go from km/s to m/s
        arm_v_x = v_c * np.cos(arm_theta) * 1000
        arm_v_y = v_c * np.sin(arm_theta) * 1000
        arm_v_z = np.zeros(len(arm_v_x))
        # use ToF in seconds, arm positions in meters, and v in m/s
        arm_ToF_pos, arm_ToF_vel = ReverseTime(np.array([(arm_x-8)*1000*pc_to_m, arm_y*1000*pc_to_m, arm_z]), np.array([arm_v_x, arm_v_y, arm_v_z]), np.array(MC_output[1])[0])
        # save arm data for later use in 2D figures
        arm_pos_x.append(arm_ToF_pos[0])
        arm_pos_y.append(arm_ToF_pos[1])
    
    # now go through each arm, and check which is closest
    minDist_kpc = 1000
    allMinDists = []
    for i in range(len(arm_pos_x)):
        for j in range(len(arm_pos_x[i])):
            # check each point in arm for minimal distance
            armDist = ((arm_pos_x[i][j]/(pc_to_m) - pos_ej_x)**2 + (arm_pos_y[i][j]/(pc_to_m) - pos_ej_y)**2)**0.5 / 1000
            if armDist < minDist_kpc:
                minDist_kpc = armDist
        # after each arm is done, save the minimum distance to that arm
        allMinDists.append(minDist_kpc)
    #"""
    # now go through this array, and select the closest arm, its name and the distance to that arm
    closestArmName = ['Milky Way']
    closestArmDist = [0]
    
    return ToF, ToF_err, maxHeight, maxHeight_err, v_ej, v_ej_err, ej_angle, ej_angle_err, pos_ej_x, pos_ej_x_err, pos_ej_y, pos_ej_y_err, pos_ej_r, pos_ej_r_err, closestArmName, closestArmDist


def store_XGLO_traceBackData(fileName, fileNameSuffix, extra_columns_header, extra_columns_values, directory=None):
    """
    Takes all arguments from determine_XGLO_traceBackData and stores these in the existing
    XGLO csv-file, pasting these in columns at the end of each XGLO respective row
    It copies the file, and stores all the extra data in the copy, which is now the complete file.
    Just like the input from the original file, which is a 1D array for header and a 2D array of data,
    with 1 subarray being 1 entire row of the original file
    """
    # first, read out the file
    headerArray, columnArray = readCSV(fileName)
    
    # merge headers
    newHeaderArray = newHeaderArray = np.concatenate([headerArray, extra_columns_header])

    # next, loop through the original data add onto each row the respective newly found data
    # edit the header, i.e. put all new header names to the right of existing ones (at the end)
    
    # merge the data (rows)
    # the returned columnArray is a column per subarray, so loop through and add accordingly
    
    # first make arrays out of all different values, i.e. one subarray per column data value type
    allNewData = []
    for i in range(len(extra_columns_header)):
        allNewData.append([])
        for j in range(len(extra_columns_values)):
            allNewData[i].append(extra_columns_values[j][i])
    #print(allNewData)
    
    
    
    #now that subarrays have been made, append to columns
    # i.e. add the new columns to the end of the 2D array with all columns
    newColumnData = np.concatenate([columnArray, allNewData])
    
    # create rows from these 'column' arrays
    row_amount = len(columnArray[0])
    newRows = []
    for index in range(row_amount):
        new_row = []
        # iterate through each column to make up a row
        for i in range(len(newColumnData)):
            new_row.append(newColumnData[i][index])
            #print(i,index)
        # save row into all rows
        newRows.append(new_row)

    # now that the new data rows have been made, create and write the file
    if directory == None:
        with open(f'{fileName}{fileNameSuffix}.csv', 'w', encoding='UTF8', newline='') as write:
            writer = csv.writer(write)
            writer.writerow(newHeaderArray)
            writer.writerows(newRows)
    else:
        with open(f'{directory}/{fileName}{fileNameSuffix}.csv', 'w', encoding='UTF8', newline='') as write:
            writer = csv.writer(write)
            writer.writerow(newHeaderArray)
            writer.writerows(newRows)
    
    # write a new file, which is a copy of the original, but now with the trace back details
    # (a new seperate file with a suffix)
    
    return


def ageEstimation(XGLO_id):
    """
    Gives an estimate and error on XGLO age to store in a file and use in analysis with ToF
    (Either through isochrone fitting or just using spectral type)
    """
    age = []
    age_err = []
    
    return age, age_err






#%%


MC_fileName = 'MC_TraceBackSamples'

# create empty file / reset all values / empty out file
#writeMCdetails(MC_fileName, '', [], 0.0, [], 0.0, [], [], [], [], [], True, False)

# add synth data and test writing and reading
#writeMCdetails(MC_fileName, 'V* EQ Pav', [4.1,1.9], 24.358, 500000, [[4,2],[3,2],[5,3],[3,3]], [24,25,23,23.5], [510000,520000,470000,487000], False)
MC_output = readMCdata(MC_fileName, 'V* EQ Pav')
#print(MC_output)
#print(f'Number of MC samples per XGLO: ~{len(MC_output[-1])}')

print('Determining amount of MC traceback samples, this may take a few minutes...')
totalMC_traces = []
for i in range(len(XGLO_GAIA)):
    MC_output = readMCdata(MC_fileName, f'{XGLO_SIMBAD[i]}')
    totalMC_traces.append(len(MC_output[-1]))

# and check which XGLOs lag in samples
for i in range(len(XGLO_GAIA)):
    MC_output = readMCdata(MC_fileName, f'{XGLO_SIMBAD[i]}')
    if len(MC_output[-1]) < np.percentile(totalMC_traces, 5):
        print(f'{XGLO_SIMBAD[i]} (ID {XGLO_IDs_sorted[i]}) has {np.median(totalMC_traces) - len(MC_output[-1])} less than the median of {np.median(totalMC_traces)} samples')

plt.hist(totalMC_traces, bins=20)
for i in [1,2,3,4,5,10,20,30,40,50]:
    print(f'Percentile {i}: {np.percentile(totalMC_traces, i)} samples')
    plt.vlines(np.percentile(totalMC_traces, i), ymin=0, ymax=90)
plt.xlabel('MC samples')
plt.show()

print(f'Median number of MC samples per XGLO: ~{np.median(totalMC_traces)}')

# try an XGLO that is not in there, should return nothing
#MC_output = readMCdata(MC_fileName, 'BD-80 32')
#print(MC_output)



#%%

"""
# test with sun
sol_N = 5
solTracebackValues = ['sol', 1, [0,0], 0, [0,0], 0, [0,0], (11.1)*1000, [10000,10000], (220+12.24)*1000, [50000,50000], (7.25)*1000, [14000,14000], -8000, [50,50], 0, [10,10], 20, [10,10], 0, 0, sol_N]


sol_ToF, sol_trajectory = traceBackXGLO(*solTracebackValues)
"""


#%%
# for XGLOs, use SIMBAD ids instead of the DR3 id, easier to distinguish between stars

# beofre doing any simulations, check is the current XGLO has a known RV
# if so, just proceed, if not, give RV massive errors, and then proceed
XGLO_RV_range = XGLO_PV_R[np.where(XGLO_PV_R != 0)[0]]

rv_massive_err = np.std(XGLO_RV_range)
for i in range(len(XGLO_RV)):
    if np.isnan(XGLO_RV[i]) == False:
        # has RV, so proceed
        pass
    else:
        # does not have RV, so add massive errors to RV
        # (ONLY change to data, after this, just calculate speeds)
        XGLO_PV_R_emin[i] = rv_massive_err
        XGLO_PV_R_eplus[i] = rv_massive_err

# calculate x y z speeds from RV, pm_l and pm_b, as well as known d, l and b
XGLO_v_x, XGLO_v_y, XGLO_v_z, XGLO_v_x_e, XGLO_v_y_e, XGLO_v_z_e = determineCartesianVelocities(XGLO_PV_R, XGLO_PV_L, XGLO_PV_B, XGLO_LONG, XGLO_LAT, [XGLO_PV_R_emin,XGLO_PV_R_eplus], [XGLO_PV_L_emin,XGLO_PV_L_eplus], [XGLO_PV_B_emin,XGLO_PV_B_eplus])



#%%

### --------------------------------------
# MAKE MONTE CARLO SIMULATION RUNS AND STORE FOR LATER USE
### --------------------------------------



# create array to store ToFs in
ToFs = []
trajectories = []

# for Monte Carlo method, set how many samples must be taken
# ~ 0.018 minutes per Myr for 1 sim

# for 1 sigma linear pdf
#simTimes = np.array([465, 233, 844, 151, 251, 532, 528, 518, 551, 634, 799, 592, 867, 594, 746, 1192])
#simRuns = np.array([10, 4, 19, 2, 5, 11, 11, 11, 12, 14, 18, 13, 19, 13, 16, 26])         # this is MC runs plus the one 'nominal' run
# 1 sigma gaussian pdf, will be slightly slower, initial values being larger, so higher ToFs
#simTimes = np.array([323, 568, 747, 326])
#simRuns = np.array([5, 8, 11, 5])
# gaussian pdf prior with dynamic timescale, ~50x faster hopefully
simTimes = np.array([342, 62, 587, 124, 718, 767, 492, 607, 635, 849, 574, 518, 687, 565, 815])
simRuns = np.array([154, 27, 266, 53, 345, 324, 213, 261, 287, 392, 266, 243, 325, 271, 380])
timeItTakesOneRun = np.median(simTimes/simRuns)
hoursToRun = 3  # in hours
numberOfSamplesInRun = int(round((hoursToRun*60)/timeItTakesOneRun))
MC_samples = numberOfSamplesInRun


# first, to get a median on amount of sims ran already, do a check (like done above)
totalMC_traces = []
for i in range(len(XGLO_GAIA)):
    MC_output = readMCdata(MC_fileName, f'{XGLO_SIMBAD[i]}')
    totalMC_traces.append(len(MC_output[-1]))


# then, run the sims

print(f'{hoursToRun} hours to run, running {numberOfSamplesInRun} sims for all XGLOs...\n')

# loop through all XGLOs
time_start = time.time()
for i in range(len(XGLO_GAIA)):
# 2 specific ones; the shortest one based on non-error ToF, and one from the core
#for i in [29, 68]:
    # trace back star

    # and with this change, remove the [i] parts in the following bits of velocity variables
    
    # DONT FORGET TO SUBTRACT x=8kpc, AS 0,0,0 IS SOL, NOT Sgr A*
    r_0 = 8000
    # and add rotational velocity back, as this is removed for peculiar velocities
    R_kpc = (((x_XGLO[i]-r_0)**2 + (y_XGLO[i])**2)**0.5)/1000
    v_c = vcirc(MWPotential2014, R_kpc/8) * 220 / vcirc(MWPotential2014, 8/8)
    XGLOs_theta = np.arctan2(y_XGLO[i], x_XGLO[i]-r_0) - (np.pi/2)
    v_x_rot = v_c * np.cos(XGLOs_theta)
    v_y_rot = v_c * np.sin(XGLOs_theta)
    
    # multiply by 1000, to go from the given km/s (both from csv and rotational model)
    # to the required m/s for simulations
    v_x = (XGLO_v_x[i] + v_x_rot) * 1000
    v_y = (XGLO_v_y[i] + v_y_rot) * 1000
    v_z = (XGLO_v_z[i]) * 1000
    
    # also do this for the errors, as this must also be transfomred from km/s to m/s
    v_x_e = [XGLO_v_x_e[0][i]*1000,XGLO_v_x_e[1][i]*1000]
    v_y_e = [XGLO_v_y_e[0][i]*1000,XGLO_v_y_e[1][i]*1000]
    v_z_e = [XGLO_v_z_e[0][i]*1000,XGLO_v_z_e[1][i]*1000]
    
    
    # also, if one XGLO is lagging behind in amount of samples, counteract this by
    # looking how many samples are missing up to the median amount, and add these to the next run
    # and also if its more than a certain amount, if its less than 5 or so, it doesnt matter that much
    currentSample = readMCdata(MC_fileName, f'{XGLO_SIMBAD[i]}')
    #print(len(currentSample[-1]), np.median(totalMC_traces))
    if MC_output != None:
        if len(currentSample[-1]) < np.percentile(totalMC_traces, 10) and (np.median(totalMC_traces) - len(currentSample[-1])) > 5:
            SamplesToTrace = int(MC_samples + (np.median(totalMC_traces) - len(currentSample[-1])))
        else:
            SamplesToTrace = MC_samples
    else:
        SamplesToTrace = MC_samples
    #print(f'{XGLO_SIMBAD[i]}', XGLO_RV[i], XGLO_RV_e[i], XGLO_PM_L[i], XGLO_PM_L_e[i], XGLO_PM_B[i], XGLO_PM_B_e[i], v_x, [XGLO_v_x_e[0][i],XGLO_v_x_e[1][i]], v_y, [XGLO_v_y_e[0][i],XGLO_v_y_e[1][i]], v_z, [XGLO_v_z_e[0][i],XGLO_v_z_e[1][i]], x_XGLO[i]-r_0, [x_XGLO_e[0][i],x_XGLO_e[1][i]], y_XGLO[i], [y_XGLO_e[0][i],y_XGLO_e[1][i]], z_XGLO[i], [z_XGLO_e[0][i],z_XGLO_e[1][i]], XGLO_LONG[i], XGLO_LAT[i], MC_samples)
    time_before = time.time()
    ToF, trajectory = traceBackXGLO(f'{XGLO_SIMBAD[i]}', XGLO_RV[i], XGLO_RV_e[i], XGLO_PM_L[i], XGLO_PM_L_e[i], XGLO_PM_B[i], XGLO_PM_B_e[i], v_x, v_x_e, v_y, v_y_e, v_z, v_z_e, x_XGLO[i]-r_0, [x_XGLO_e[0][i],x_XGLO_e[1][i]], y_XGLO[i], [y_XGLO_e[0][i],y_XGLO_e[1][i]], z_XGLO[i], [z_XGLO_e[0][i],z_XGLO_e[1][i]], XGLO_LONG[i], XGLO_LAT[i], SamplesToTrace)
    time_after = time.time()
    print(f'Elapsed time: ~{round((time_after-time_before)/60, 3)} minutes, {int(SamplesToTrace)} samples, progress: {i+1} out of {len(XGLO_GAIA)} XGLOs...\n')
    # add to array, so that we get an array of ToFs, corresponding to their id and all values
    ToFs.append(ToF)
    trajectories.append(trajectory)

time_end = time.time()
print(f'Total elapsed time: ~{round((time_end-time_start)/60, 3)} minutes / {round((time_end-time_start)/3600, 3)} hours')


#%%

### --------------------------------------
# DRAW NOMINAL TRAJECTORY AND KDE OF MC ORIGIN DISTRIBUTION
### --------------------------------------

#ToF, ToF_err = drawTracedXGLO(f'{XGLO_SIMBAD[i]}', MC_fileName, XGLO_RV[i], XGLO_RV_e[i], XGLO_PM_L[i], XGLO_PM_L_e[i], XGLO_PM_B[i], XGLO_PM_B_e[i], v_x, v_x_e, v_y, v_y_e, v_z, v_z_e, x_XGLO[i]-r_0, [x_XGLO_e[0][i],x_XGLO_e[1][i]], y_XGLO[i], [y_XGLO_e[0][i],y_XGLO_e[1][i]], z_XGLO[i], [z_XGLO_e[0][i],z_XGLO_e[1][i]], XGLO_LONG[i], XGLO_LAT[i])

time_start = time.time()
for i in range(len(XGLO_GAIA)):
# 2 specific ones; the shortest one based on non-error ToF, and one from the core
#for i in [29, 68]:
# and one specifically for paper publishing individual traceback figures
#for i in [9, 18, 22, 29]:
    # trace back star
    
    # and with this change, remove the [i] parts in the following bits of velocity variables
    
    # DONT FORGET TO SUBTRACT x=8kpc, AS 0,0,0 IS SOL, NOT Sgr A*
    r_0 = 8000
    # and add rotational velocity back, as this is removed for peculiar velocities
    R_kpc = (((x_XGLO[i]-r_0)**2 + (y_XGLO[i])**2)**0.5)/1000
    v_c = vcirc(MWPotential2014, R_kpc/8) * 220 / vcirc(MWPotential2014, 8/8)
    XGLOs_theta = np.arctan2(y_XGLO[i], x_XGLO[i]-r_0) - (np.pi/2)
    v_x_rot = v_c * np.cos(XGLOs_theta)
    v_y_rot = v_c * np.sin(XGLOs_theta)
    
    # multiply by 1000, to go from the given km/s (both from csv and rotational model)
    # to the required m/s for simulations
    v_x = (XGLO_v_x[i] + v_x_rot) * 1000
    v_y = (XGLO_v_y[i] + v_y_rot) * 1000
    v_z = (XGLO_v_z[i]) * 1000
    #print(v_x, v_y, v_z)
    # also do this for the errors, as this must also be transfomred from km/s to m/s
    v_x_e = [XGLO_v_x_e[0][i]*1000,XGLO_v_x_e[1][i]*1000]
    v_y_e = [XGLO_v_y_e[0][i]*1000,XGLO_v_y_e[1][i]*1000]
    v_z_e = [XGLO_v_z_e[0][i]*1000,XGLO_v_z_e[1][i]*1000]
    
    # extra details; max altitude and escape velocity
    # ALSO, for specified XGLOs where the trajectory, origin, current position and details obscure
    # eachother, make it so that for those, the details are drawn on the bottom instead of at the top
    textBottomList = [13, 18, 29, 33, 42]
    if i in textBottomList:
        topOrBotValue = 1
    else:
        topOrBotValue = 0
    #print(f'{XGLO_SIMBAD[i]}', XGLO_RV[i], XGLO_RV_e[i], XGLO_PM_L[i], XGLO_PM_L_e[i], XGLO_PM_B[i], XGLO_PM_B_e[i], v_x, [XGLO_v_x_e[0][i],XGLO_v_x_e[1][i]], v_y, [XGLO_v_y_e[0][i],XGLO_v_y_e[1][i]], v_z, [XGLO_v_z_e[0][i],XGLO_v_z_e[1][i]], x_XGLO[i]-r_0, [x_XGLO_e[0][i],x_XGLO_e[1][i]], y_XGLO[i], [y_XGLO_e[0][i],y_XGLO_e[1][i]], z_XGLO[i], [z_XGLO_e[0][i],z_XGLO_e[1][i]], XGLO_LONG[i], XGLO_LAT[i], MC_samples)
    time_before = time.time()
    ToF, ToF_err = drawTracedXGLO(f'{XGLO_SIMBAD[i]}', XGLO_IDs_sorted[i], MC_fileName, XGLO_RV[i], XGLO_RV_e[i], XGLO_PM_L[i], XGLO_PM_L_e[i], XGLO_PM_B[i], XGLO_PM_B_e[i], v_x, v_x_e, v_y, v_y_e, v_z, v_z_e, x_XGLO[i]-r_0, [x_XGLO_e[0][i],x_XGLO_e[1][i]], y_XGLO[i], [y_XGLO_e[0][i],y_XGLO_e[1][i]], z_XGLO[i], [z_XGLO_e[0][i],z_XGLO_e[1][i]], XGLO_LONG[i], XGLO_LAT[i], topOrBotValue)
    print(f'{XGLO_SIMBAD[i]} has a time-of-flight of:\n{round(ToF,3)} -{round(ToF_err[0],3)} +{round(ToF_err[1],3)} Myr')
    time_after = time.time()
    print(f'Elapsed time: ~{round((time_after-time_before)/60, 3)} minutes, progress: {i+1} out of {len(XGLO_GAIA)} XGLOs...\n')
    # add to array, so that we get an array of ToFs, corresponding to their id and all values
    #ToFs.append(ToF)
    #trajectories.append(trajectory)

time_end = time.time()
print(f'Total elapsed time: ~{round((time_end-time_start)/60, 3)} minutes / {round((time_end-time_start)/3600, 3)} hours')



#%%

def drawMultipleTracedXGLOs(XGLO_ids, MC_fileName, rv, rv_e, pm_l, pm_l_e, pm_b, pm_b_e, v_x, v_x_e, v_y, v_y_e, v_z, v_z_e, x, x_e, y, y_e, z, z_e, l, b, nCols):
    """
    The same-ish but simplified version of drawTracedXGLO, but now for all in mosaic form
    Trace back the path of an XGLO from their current position to the Galactic plane,
    Using their speeds (*-1 for time reversal), returning the time-of-flight and trajectory.
    For errors, the plus and minus errors in position and speed is used, and simulated,
    creating a 1-sigma upper and lower trajectory error in 3 dimensionss
    x,y,z are inputted as pc,
    v_x,y,z as km/s,
    etc.
    the new topOrBot boolean gives adaptability for plots where things obstruct, plotting details
    on the bottom rather than on the top end
    """
    pc_to_m = 3.08567758128 * 10**16

    for i in tqdm(range(len(XGLO_ids))):
        # get row and column info
        currentRow = int(i / nCols)
        currentCol = i % nCols
        #print(i, currentRow, currentCol)
        
        #"""
        XGLO_id = XGLO_ids[i]
        # check if the star has a known RV, for which the value and error would be nan
        if np.isnan(rv[i]) == False:
            # if it does, do 3D traceback (x,y,z)
            #print(f'XGLO {XGLO_id} has RV')
            ToF, trajectory, speeds, boundnessCheck = XGLO_Tracing_3D(v_x[i], v_y[i], v_z[i], x[i], y[i], z[i])
    
        # if it does not, do 2D traceback (long,lat)
        else:
            #print(f'XGLO {XGLO_id} does not have RV')
            
            # one possibility; set error on RV to like 200, that way, with the MC method,
            # it can give a decent probable distribution
            
            # just for fun, see what happens in 3D space for stars without RVs
            ToF, trajectory, speeds, boundnessCheck = XGLO_Tracing_3D(v_x[i], v_y[i], v_z[i], x[i], y[i], z[i])
    
        # from the 3D velocity array, create a 1D absolute velocity array to use in plots,
        # color coding the nominal trajectory to speed,
        # visualising the highest and lowest velocity the XGLO has, and showing ejection velocity
        trajVelocity = (speeds[:,0]**2 + speeds[:,1]**2 + speeds[:,2]**2)**0.5
    
        # make an array for line width increase as elevation increases, create depth in XY figures
        #depthCoef = np.divide(trajectory[:,2], max(trajectory[:,2]))
        #
        
        # no matter dimensions (2D/3D), convert ToF from seconds to Myr
        ToF_Myr = ToF / (86700 * 365 * 1000000)
        
        # and get final speed, which would be first 'ejection' speed from the plane
        ejection_speed = (speeds[-1][0]**2 + speeds[-1][1]**2 + speeds[-1][2]**2)**0.5
        likely_origin = [trajectory[-1][0], trajectory[-1][1]]
        #print(ejection_speed)
    
        # and create one value thats rounded to x.xxx Myr to use in plots
        ToF_rounded = round(ToF_Myr, 3)
        #print(f'{XGLO_id} time-of-flight: {ToF_rounded} Myr\n')
        
        MC_output = readMCdata(MC_fileName, f'{XGLO_id}')
        # = [med_origin, med_ToF, med_speed, maxHeight, MC_origins, MC_ToFs, MC_speeds, MC_maxHeights, isBound]
        
        # only use data which isnt unbound / above 1 Gyr ToF
        MC_filterIndex = np.where(np.array(MC_output[5]) / (86700 * 365 * 1000000) < 1000)[0]
        #print(MC_filterIndex, len(MC_filterIndex))
        
        
        # and set number of bins
        binAmount = 42

        # apply the filter to data as well, get rid of extreme datapoint outliers,
        # better fit for distribution
        MC_ToFs = np.array(MC_output[5])[MC_filterIndex]
        MC_pos = np.array(MC_output[4])[MC_filterIndex]
        MC_vel = np.array(MC_output[6])[MC_filterIndex]
        N = len(MC_ToFs)
        
        # get range in Myr
        ToFs_range = (max(MC_ToFs) - min(MC_ToFs)) / (86700 * 365 * 1000000)
        
        # now with all this known, find the furthest datapoint, either current position or MC sample,
        # and adjust plotting limits accordingly, which can be either 10, 20, 25 or 30 kpc
        r_max = 0
        # check current position
        r_current = ((x[i]**2 + y[i]**2)**0.5)/1000
        if r_current > r_max:
            r_max = r_current
        # now check all MC samples, and check the largest one
        r_MCs = ((MC_pos[:,0]**2 + MC_pos[:,1]**2)**0.5)/(pc_to_m*1000)
        r_MC_max = max(r_MCs)
        if r_MC_max > r_max:
            r_max = r_MC_max
        
        # now compare this to 10, 20, 25 and 30 kpc, and determine the suitable plotting limit
        plotLimits = [3, 5, 7, 10, 15, 20, 30]
        plotLimit = plotLimits[0]
        for j in range(len(plotLimits)-1):
            if r_max > plotLimits[j]:
                plotLimit = plotLimits[j+1]
        
        # get all trajectory data and errors on them
        ToF_Myr, ToF_Myr_err, maxHeight, maxHeight_err, v_ej, v_ej_err, ej_angle, ej_angle_err, pos_ej_x, pos_ej_x_err, pos_ej_y, pos_ej_y_err, pos_ej_r, pos_ej_r_err, closestArmName, closestArmDist = determine_XGLO_traceBackData(XGLO_id, MC_fileName)
        
        # make an array for elevation above/below the plane,
        # for making trajectory line bigger at higher elevations
        z_size = np.array(0.01 + (np.divide(abs(trajectory[:,2]), max(abs(trajectory[:,2]))) * 3))
        
        # make circles at specific Galactocentric radii
        radii_C = [0.145, 3, 8, 19] # in kpc

        # define x, y and z positions from MC data
        x_MC = MC_pos[:,0]/(pc_to_m*1000)
        y_MC = MC_pos[:,1]/(pc_to_m*1000)
        z_MC = np.zeros(len(MC_pos[:,1]))

        
        # calculate sigma regions for MC sims
        # maybe make number of grid points dependent on the max range it needs
        # so for datapoints further away use more nodes
        xx, yy, density, levels = determineSigmaLevelKDE(x_MC, y_MC)
        
        # now plot things per panel
        
        # make circles
        for j in range(len(radii_C)):
            circ_x = np.sin(np.linspace(0, 2*np.pi,360)) * radii_C[j]
            circ_y = np.cos(np.linspace(0, 2*np.pi,360)) * radii_C[j]
            plt.plot(circ_x, circ_y, color='k', linewidth=1, linestyle='--')
        
        #"""
        # use ToF to esitmate the change in spiral arms
        ToF_arm_x = []
        ToF_arm_y = []
        for k in range(len(gal_arms_R2019)):
            arm_x, arm_y = getArmPositions(gal_arms_R2019[k], 1000, modelToUse='R2019')
            arm_z = np.zeros(len(arm_x))
            # add smei-transparent lines for where spiral arms are now
            #ax.plot(arm_x-8, arm_y, np.zeros(len(arm_x)), c='k', linewidth=0.4, zorder=5)#, alpha=0.1)
            # give arms circular speeds, to simulate how these moved back in time
            # DO NOT use / 1000 here, VALUES ARE ALREADY IN KPC, NOT PC LIKE STARS ARE
            R_kpc = (((((arm_x-8)))**2 + (arm_y)**2)**0.5)
            v_c = vcirc(MWPotential2014, R_kpc/8) * 220 / vcirc(MWPotential2014, 8/8)
            arm_theta = np.arctan2(arm_y, arm_x-8) - (np.pi/2)
            # go from km/s to m/s
            arm_v_x = v_c * np.cos(arm_theta) * 1000
            arm_v_y = v_c * np.sin(arm_theta) * 1000
            arm_v_z = np.zeros(len(arm_v_x))
            # use ToF in seconds, arm positions in meters, and v in m/s
            arm_ToF_pos, arm_ToF_vel = ReverseTime(np.array([(arm_x-8)*1000*pc_to_m, arm_y*1000*pc_to_m, arm_z]), np.array([arm_v_x, arm_v_y, arm_v_z]), ToF)
            # save arm data for later use in 2D figures
            ToF_arm_x.append(arm_ToF_pos[0])
            ToF_arm_y.append(arm_ToF_pos[1])

        #print(ToF_arm_x)
        #print(ToF_arm_y)

        for j in range(len(ToF_arm_x)):
            # plot, and correctly transform from meters to kpc
            # and an opaque traced back arm configuration,
            plt.plot(ToF_arm_x[j]/(pc_to_m*1000), ToF_arm_y[j]/(pc_to_m*1000), c='purple', linewidth=0.8, zorder=2, alpha=0.6)
        #"""
            
        # plot contour of 1, 2, and 3 sigma regions
        plt.contourf(xx, yy, density, levels=sorted(levels) + [density.max()], colors=["lightsalmon", "darkorange", "royalblue"], alpha=0.42, zorder=0)
        plt.contour(xx, yy, density, levels=sorted(levels), colors=["k", "k", "k"], linewidths=0.2, zorder=1)
        #plt.scatter(x_MC, y_MC, s=2, c='k')
        
        # MC plane points, but with many samples it becomes crowded, so remove
        #plt.scatter(x_MC, y_MC, c='k', s=0.33, edgecolors='none', alpha=0.42)
        
        # XGLO trajectory and positions, like in the previous figure
        plt.scatter(trajectory[:,0]/(pc_to_m*1000), trajectory[:,1]/(pc_to_m*1000), s=1*z_size+0.1, c='k', label='Traced trajectory', zorder=6)
        plt.scatter(trajectory[-1,0]/(pc_to_m*1000), trajectory[-1,1]/(pc_to_m*1000), marker='x', linewidths=1, s=30, c='g', label='Likely origin', zorder=9)
        plt.scatter(x[i]/1000, y[i]/1000, s=15, c='b', label='Current location', zorder=10)
        
        # nominal trajectory speeds
        plt.scatter(trajectory[:,0]/(pc_to_m*1000), trajectory[:,1]/(pc_to_m*1000), c=trajVelocity/1000, cmap='plasma', s=z_size, edgecolors='none', zorder=8)
        #plt.colorbar(label=r'$v_{tot}$ [$km/s$]')
        
        # and current position error
        plt.plot([(x[i]-x_e[0][i])/1000, (x[i]+x_e[1][i])/1000], [(y[i]-y_e[0][i])/1000, (y[i]+y_e[1][i])/1000], linewidth=1, color='k', zorder=8)
        
        plt.scatter(0,0, c='k', s=15, edgecolor='none', zorder=10)
        
        plt.xticks(np.linspace(-50,50,21).astype(int), [])
        plt.yticks(np.linspace(-50,50,21).astype(int), [])
        
        plt.xlim(-plotLimit,plotLimit)
        plt.ylim(-plotLimit,plotLimit)
        #plt.xlabel(r'X$_{GP}$ [kpc]')
        #plt.ylabel(r'Y$_{GP}$ [kpc]')
        plt.gca().set_aspect('equal')
        XGLO_write_id = XGLO_ids[i].replace('*','')
        plt.text(0, plotLimit*0.85, f'{XGLO_write_id}', fontsize=14, backgroundcolor='white', horizontalalignment='center')
        
        #plt.minorticks_on()
        plt.grid()
        #plt.tight_layout()
        #plt.savefig(f'Figures/traceBackXGLOs/IndividualTraceBacks/{XGLO_write_id}_XY.png', dpi=300)
        
        # turn off ticks
        plt.tick_params(axis='both', which='both', bottom=False, top=False, left=False, right=False)
        # subplot space zero
        #plt.subplots_adjust(wspace=0.0, hspace=0.0)
        
        plt.tight_layout()
        plt.savefig(f'Figures/traceBackXGLOs/Mosaic/id_{i}_{XGLO_write_id}.pdf', dpi=500)
        plt.show()


#%%


# also make a function to create a massive figure,
# showing the XY 2D trajectories and origin regions for all XGLOs
# based on the previous cell, just combined into one massive figure, without any text, only XGLO ID
# or maybe just do this in photoshop


# prepare all values
v_x = []
v_y = []
v_z = []
v_x_e = []
v_y_e = []
v_z_e = []

for i in range(len(XGLO_GAIA)):
# 2 specific ones; the shortest one based on non-error ToF, and one from the core
#for i in [29, 68]:
    # trace back star
    
    # and with this change, remove the [i] parts in the following bits of velocity variables
    
    # DONT FORGET TO SUBTRACT x=8kpc, AS 0,0,0 IS SOL, NOT Sgr A*
    r_0 = 8000
    # and add rotational velocity back, as this is removed for peculiar velocities
    R_kpc = (((x_XGLO[i]-r_0)**2 + (y_XGLO[i])**2)**0.5)/1000
    v_c = vcirc(MWPotential2014, R_kpc/8) * 220 / vcirc(MWPotential2014, 8/8)
    XGLOs_theta = np.arctan2(y_XGLO[i], x_XGLO[i]-r_0) - (np.pi/2)
    v_x_rot = v_c * np.cos(XGLOs_theta)
    v_y_rot = v_c * np.sin(XGLOs_theta)
    
    # multiply by 1000, to go from the given km/s (both from csv and rotational model)
    # to the required m/s for simulations
    v_x.append((XGLO_v_x[i] + v_x_rot) * 1000)
    v_y.append((XGLO_v_y[i] + v_y_rot) * 1000)
    v_z.append((XGLO_v_z[i]) * 1000)
    #print(v_x, v_y, v_z)
    # also do this for the errors, as this must also be transfomred from km/s to m/s
    v_x_e.append([XGLO_v_x_e[0][i]*1000,XGLO_v_x_e[1][i]*1000])
    v_y_e.append([XGLO_v_y_e[0][i]*1000,XGLO_v_y_e[1][i]*1000])
    v_z_e.append([XGLO_v_z_e[0][i]*1000,XGLO_v_z_e[1][i]*1000])

# now, use everything to start plotting
columnsInMosaic = 9
#drawMultipleTracedXGLOs(XGLO_SIMBAD, MC_fileName, XGLO_RV, XGLO_RV_e, XGLO_PM_L, XGLO_PM_L_e, XGLO_PM_B, XGLO_PM_B_e, v_x, v_x_e, v_y, v_y_e, v_z, v_z_e, x_XGLO-r_0, [x_XGLO_e[0],x_XGLO_e[1]], y_XGLO, [y_XGLO_e[0],y_XGLO_e[1]], z_XGLO, [z_XGLO_e[0],z_XGLO_e[1]], XGLO_LONG, XGLO_LAT, columnsInMosaic)



#%%

def drawXGLO_Mosaic(XGLO_ids, XGLO_names, MC_fileName, rv, rv_e, pm_l, pm_l_e, pm_b, pm_b_e, v_x, v_x_e, v_y, v_y_e, v_z, v_z_e, x, x_e, y, y_e, z, z_e, l, b, nCols):
    """
    The same-ish but simplified version of drawTracedXGLO, but now for all in mosaic form
    Trace back the path of an XGLO from their current position to the Galactic plane,
    Using their speeds (*-1 for time reversal), returning the time-of-flight and trajectory.
    For errors, the plus and minus errors in position and speed is used, and simulated,
    creating a 1-sigma upper and lower trajectory error in 3 dimensionss
    x,y,z are inputted as pc,
    v_x,y,z as km/s,
    etc.
    the new topOrBot boolean gives adaptability for plots where things obstruct, plotting details
    on the bottom rather than on the top end
    """
    pc_to_m = 3.08567758128 * 10**16

    # setup subfigs
    fig, axs = plt.subplots(int(round(len(XGLO_ids))/nCols), nCols, figsize=(nCols, len(XGLO_ids)/nCols))
    fig.subplots_adjust(wspace=0, hspace=0)
    
    #axs[currentRow, currentCol].plot()
    
    #print(XGLO_ids, XGLO_names)
    
    for i in tqdm(range(len(XGLO_ids))):
        # get row and column info
        # ordered in number of XGLO id
        
        currentRow = int((XGLO_ids[i]-1) / nCols)
        currentCol = int((XGLO_ids[i]-1) % nCols)
        #print(i, currentRow, currentCol)
        
        #"""
        XGLO_id = XGLO_names[i]
        # check if the star has a known RV, for which the value and error would be nan
        if np.isnan(rv[i]) == False:
            # if it does, do 3D traceback (x,y,z)
            #print(f'XGLO {XGLO_id} has RV')
            ToF, trajectory, speeds, boundnessCheck = XGLO_Tracing_3D(v_x[i], v_y[i], v_z[i], x[i], y[i], z[i])
    
        # if it does not, do 2D traceback (long,lat)
        else:
            #print(f'XGLO {XGLO_id} does not have RV')
            
            # one possibility; set error on RV to like 200, that way, with the MC method,
            # it can give a decent probable distribution
            
            # just for fun, see what happens in 3D space for stars without RVs
            ToF, trajectory, speeds, boundnessCheck = XGLO_Tracing_3D(v_x[i], v_y[i], v_z[i], x[i], y[i], z[i])
        
        
        # from the 3D velocity array, create a 1D absolute velocity array to use in plots,
        # color coding the nominal trajectory to speed,
        # visualising the highest and lowest velocity the XGLO has, and showing ejection velocity
        trajVelocity = (speeds[:,0]**2 + speeds[:,1]**2 + speeds[:,2]**2)**0.5
    
        # make an array for line width increase as elevation increases, create depth in XY figures
        #depthCoef = np.divide(trajectory[:,2], max(trajectory[:,2]))
        #
        
        # no matter dimensions (2D/3D), convert ToF from seconds to Myr
        ToF_Myr = ToF / (86700 * 365 * 1000000)
        
        # and get final speed, which would be first 'ejection' speed from the plane
        ejection_speed = (speeds[-1][0]**2 + speeds[-1][1]**2 + speeds[-1][2]**2)**0.5
        likely_origin = [trajectory[-1][0], trajectory[-1][1]]
        #print(ejection_speed)
    
        # and create one value thats rounded to x.xxx Myr to use in plots
        ToF_rounded = round(ToF_Myr, 3)
        #print(f'{XGLO_id} time-of-flight: {ToF_rounded} Myr\n')
        
        MC_output = readMCdata(MC_fileName, f'{XGLO_id}')
        # = [med_origin, med_ToF, med_speed, maxHeight, MC_origins, MC_ToFs, MC_speeds, MC_maxHeights, isBound]
        
        # only use data which isnt unbound / above 1 Gyr ToF
        MC_filterIndex = np.where(np.array(MC_output[5]) / (86700 * 365 * 1000000) < 1000)[0]
        #print(MC_filterIndex, len(MC_filterIndex))
        
        
        # and set number of bins
        binAmount = 42

        # apply the filter to data as well, get rid of extreme datapoint outliers,
        # better fit for distribution
        MC_ToFs = np.array(MC_output[5])[MC_filterIndex]
        MC_pos = np.array(MC_output[4])[MC_filterIndex]
        MC_vel = np.array(MC_output[6])[MC_filterIndex]
        N = len(MC_ToFs)
        
        # get range in Myr
        ToFs_range = (max(MC_ToFs) - min(MC_ToFs)) / (86700 * 365 * 1000000)
        
        # now with all this known, find the furthest datapoint, either current position or MC sample,
        # and adjust plotting limits accordingly, which can be either 10, 20, 25 or 30 kpc
        r_max = 0
        # check current position
        r_current = ((x[i]**2 + y[i]**2)**0.5)/1000
        if r_current > r_max:
            r_max = r_current
        # now check all MC samples, and check the largest one
        r_MCs = ((MC_pos[:,0]**2 + MC_pos[:,1]**2)**0.5)/(pc_to_m*1000)
        r_MC_max = max(r_MCs)
        if r_MC_max > r_max:
            r_max = r_MC_max
        
        # now compare this to 10, 20, 25 and 30 kpc, and determine the suitable plotting limit
        plotLimits = [3, 5, 7, 10, 15, 20, 30]
        plotLimit = plotLimits[0]
        for j in range(len(plotLimits)-1):
            if r_max > plotLimits[j]:
                plotLimit = plotLimits[j+1]
        
        # get all trajectory data and errors on them
        ToF_Myr, ToF_Myr_err, maxHeight, maxHeight_err, v_ej, v_ej_err, ej_angle, ej_angle_err, pos_ej_x, pos_ej_x_err, pos_ej_y, pos_ej_y_err, pos_ej_r, pos_ej_r_err, closestArmName, closestArmDist = determine_XGLO_traceBackData(XGLO_id, MC_fileName)
        
        # make an array for elevation above/below the plane,
        # for making trajectory line bigger at higher elevations
        z_size = np.array(0.01 + (np.divide(abs(trajectory[:,2]), max(abs(trajectory[:,2]))) * 3))
        
        # make circles at specific Galactocentric radii
        radii_C = [0.145, 3, 8, 19] # in kpc

        # define x, y and z positions from MC data
        x_MC = MC_pos[:,0]/(pc_to_m*1000)
        y_MC = MC_pos[:,1]/(pc_to_m*1000)
        z_MC = np.zeros(len(MC_pos[:,1]))

        #"""
        
        # calculate sigma regions for MC sims
        # maybe make number of grid points dependent on the max range it needs
        # so for datapoints further away use more nodes
        xx, yy, density, levels = determineSigmaLevelKDE(x_MC, y_MC)
        
        # now plot things per panel
        
        # make circles
        for j in range(len(radii_C)):
            circ_x = np.sin(np.linspace(0, 2*np.pi,360)) * radii_C[j]
            circ_y = np.cos(np.linspace(0, 2*np.pi,360)) * radii_C[j]
            axs[currentRow, currentCol].plot(circ_x, circ_y, color='k', linewidth=0.1, linestyle='--')
        #"""

        # use ToF to esitmate the change in spiral arms
        ToF_arm_x = []
        ToF_arm_y = []
        for k in range(len(gal_arms_R2019)):
            arm_x, arm_y = getArmPositions(gal_arms_R2019[k], 1000, modelToUse='R2019')
            arm_z = np.zeros(len(arm_x))
            # add smei-transparent lines for where spiral arms are now
            #ax.plot(arm_x-8, arm_y, np.zeros(len(arm_x)), c='k', linewidth=0.4, zorder=5)#, alpha=0.1)
            # give arms circular speeds, to simulate how these moved back in time
            # DO NOT use / 1000 here, VALUES ARE ALREADY IN KPC, NOT PC LIKE STARS ARE
            R_kpc = (((((arm_x-8)))**2 + (arm_y)**2)**0.5)
            v_c = vcirc(MWPotential2014, R_kpc/8) * 220 / vcirc(MWPotential2014, 8/8)
            arm_theta = np.arctan2(arm_y, arm_x-8) - (np.pi/2)
            # go from km/s to m/s
            arm_v_x = v_c * np.cos(arm_theta) * 1000
            arm_v_y = v_c * np.sin(arm_theta) * 1000
            arm_v_z = np.zeros(len(arm_v_x))
            # use ToF in seconds, arm positions in meters, and v in m/s
            arm_ToF_pos, arm_ToF_vel = ReverseTime(np.array([(arm_x-8)*1000*pc_to_m, arm_y*1000*pc_to_m, arm_z]), np.array([arm_v_x, arm_v_y, arm_v_z]), ToF)
            # save arm data for later use in 2D figures
            ToF_arm_x.append(arm_ToF_pos[0])
            ToF_arm_y.append(arm_ToF_pos[1])

        #print(ToF_arm_x)
        #print(ToF_arm_y)

        for j in range(len(ToF_arm_x)):
            # plot, and correctly transform from meters to kpc
            # and an opaque traced back arm configuration,
            axs[currentRow, currentCol].plot(ToF_arm_x[j]/(pc_to_m*1000), ToF_arm_y[j]/(pc_to_m*1000), c='purple', linewidth=0.08, zorder=2, alpha=0.6)


        # plot contour of 1, 2, and 3 sigma regions
        axs[currentRow, currentCol].contourf(xx, yy, density, levels=sorted(levels) + [density.max()], colors=["lightsalmon", "darkorange", "royalblue"], alpha=0.42, zorder=0)
        axs[currentRow, currentCol].contour(xx, yy, density, levels=sorted(levels), colors=["k", "k", "k"], linewidths=0.025, zorder=1)
        #plt.scatter(x_MC, y_MC, s=2, c='k')
        
        # MC plane points, but with many samples it becomes crowded, so remove
        #plt.scatter(x_MC, y_MC, c='k', s=0.33, edgecolors='none', alpha=0.42)

        # XGLO trajectory and positions, like in the previous figure
        axs[currentRow, currentCol].scatter(trajectory[:,0]/(pc_to_m*1000), trajectory[:,1]/(pc_to_m*1000), s=0.25, edgecolor='none', c='k', label='Traced trajectory', zorder=6)
        axs[currentRow, currentCol].scatter(trajectory[-1,0]/(pc_to_m*1000), trajectory[-1,1]/(pc_to_m*1000), marker='x', linewidths=0.5, s=3.0, c='g', label='Likely origin', zorder=9)
        axs[currentRow, currentCol].scatter(x[i]/1000, y[i]/1000, s=2, c='cyan', edgecolor='k', linewidth=0.25, label='Current location', zorder=10)
        
        # nominal trajectory speeds
        #axs[currentRow, currentCol].scatter(trajectory[:,0]/(pc_to_m*1000), trajectory[:,1]/(pc_to_m*1000), c=trajVelocity/1000, cmap='plasma', s=z_size, edgecolors='none', zorder=8)
        #plt.colorbar(label=r'$v_{tot}$ [$km/s$]')
        
        # and current position error
        axs[currentRow, currentCol].plot([(x[i]-x_e[0][i])/1000, (x[i]+x_e[1][i])/1000], [(y[i]-y_e[0][i])/1000, (y[i]+y_e[1][i])/1000], linewidth=0.1, color='k', zorder=8)
        
        axs[currentRow, currentCol].scatter(0,0, c='k', s=2, edgecolor='none', zorder=10)
        
        axs[currentRow, currentCol].set_xticks(np.linspace(-50,50,21).astype(int), [])
        axs[currentRow, currentCol].set_yticks(np.linspace(-50,50,21).astype(int), [])
        axs[currentRow, currentCol].set_xticklabels([])
        axs[currentRow, currentCol].set_yticklabels([])
        
        axs[currentRow, currentCol].set_xlim(-plotLimit,plotLimit)
        axs[currentRow, currentCol].set_ylim(-plotLimit,plotLimit)
        #plt.xlabel(r'X$_{GP}$ [kpc]')
        #plt.ylabel(r'Y$_{GP}$ [kpc]')
        #axs[currentRow, currentCol].set_aspect('equal', adjustable='box')
        XGLO_write_id = XGLO_names[i].replace('*','')
        axs[currentRow, currentCol].text(0, plotLimit*0.85, f'{XGLO_names[i]}', fontsize=3, horizontalalignment='center')
        
        #plt.minorticks_on()
        axs[currentRow, currentCol].grid(linewidth=0.25)
        #plt.tight_layout()
        #plt.savefig(f'Figures/traceBackXGLOs/IndividualTraceBacks/{XGLO_write_id}_XY.png', dpi=300)
        
        # turn off ticks
        axs[currentRow, currentCol].tick_params(axis='both', which='both', bottom=False, top=False, left=False, right=False)
        # subplot space zero
        #plt.subplots_adjust(wspace=0.0, hspace=0.0)
        
        
    #plt.tight_layout()
    plt.savefig(f'Figures/traceBackXGLOs/XGLO_MOSAIC.png', dpi=500, bbox_inches='tight', pad_inches=0.01)
    plt.savefig(f'Figures/traceBackXGLOs/XGLO_MOSAIC.pdf', dpi=500, bbox_inches='tight', pad_inches=0.01)
    plt.show()

drawXGLO_Mosaic(XGLO_IDs_sorted, XGLO_SIMBAD, MC_fileName, XGLO_RV, XGLO_RV_e, XGLO_PM_L, XGLO_PM_L_e, XGLO_PM_B, XGLO_PM_B_e, v_x, v_x_e, v_y, v_y_e, v_z, v_z_e, x_XGLO-r_0, [x_XGLO_e[0],x_XGLO_e[1]], y_XGLO, [y_XGLO_e[0],y_XGLO_e[1]], z_XGLO, [z_XGLO_e[0],z_XGLO_e[1]], XGLO_LONG, XGLO_LAT, columnsInMosaic)



#%%
#%%
#%%

# after drawing and getting indicidual tracebacks and the mosaic, now do analytical stuff
# create histograms of ToFs and ejection velocities

ToF_values = []
ToF_errs = []
v_ej_3d = []
v_ejs = []
v_ejs_err = []
ej_angles = []
ej_angles_err = []
r_ej = []
r_ej_err = []
r_now = []

pc_to_m = 3.08567758128 * 10**16

for i in tqdm(range(len(XGLO_GAIA))):
    # read out the MC file per XGLO, and save data locally to plot in a sec
    ToF_Myr, ToF_Myr_err, maxHeight, maxHeight_err, v_ej, v_ej_err, ej_angle, ej_angle_err, pos_ej_x, pos_ej_x_err, pos_ej_y, pos_ej_y_err, pos_ej_r, pos_ej_r_err, closestArmName, closestArmDist = determine_XGLO_traceBackData(f'{XGLO_SIMBAD[i]}', MC_fileName)
    
    #print(ToF_Myr, ToF_Myr_err, maxHeight, maxHeight_err, v_ej, v_ej_err, pos_ej_x, pos_ej_x_err, pos_ej_y, pos_ej_y_err, pos_ej_r, pos_ej_r_err, '\n')
    
    # store values
    ToF_values.append(ToF_Myr)
    ToF_errs.append(ToF_Myr_err)
    
    # record and store all radial ejection origins
    r_ej.append(pos_ej_r)
    r_ej_err.append(pos_ej_r_err)
    
    # get current position too
    r_now.append(((x_XGLO[i]-8000)**2 + y_XGLO[i]**2)**0.5/(1000))
    
    v_ejs.append(v_ej)
    v_ejs_err.append(v_ej_err)
    
    ej_angles.append(ej_angle)
    ej_angles_err.append(ej_angle_err)
    

"""
    MC_output = readMCdata(MC_fileName, f'{XGLO_SIMBAD[i]}')
    # = [med_origin, med_ToF, med_speed, maxHeight, MC_origins, MC_ToFs, MC_speeds, MC_maxHeights, isBound]
    
    ToF_values.append(np.array(MC_output[1])[0]/(86700 * 365 * 1000000))
    
    # error on ToF
    ToF = np.array(MC_output[1])[0]
    MC_ToFs = np.array(MC_output[5])

    ae, loce, scalee = stats.skewnorm.fit(MC_ToFs)
    oneSigmaFraction = 0.6826894921
    lowerErr = 0.5-(oneSigmaFraction/2)
    upperErr = 0.5+(oneSigmaFraction/2)
    skewNormErrors_1 = stats.skewnorm.ppf([lowerErr, upperErr], ae, loce, scalee)
    
    # determine the errors on ToF, ejection speed,
    # and quantify positional errors if possible with KDE
    # use absolute, as the lower error will be negative, but we want a positive value,
    # seeing as we will just do ToF - ToF_e_lower and ToF + ToF_e_upper
    # ToF_err = [ToF_err_min, ToF_err_plus]
    ToF_err = np.abs(np.array(skewNormErrors_1) - ToF)
    ToF_errs.append(ToF_err / (86700 * 365 * 1000000))
    
    # record and store all radial ejection origins
    r_ej.append(MC_output[0][0])
    
    # TO DO:
    # correct for galactic rotation using speed in xyz and position, like i do in the 2D plot
    #...
    #...
    v_ej_3d.append(np.array(MC_output[2])[0] / 1000)

v_ej_3d = np.array(v_ej_3d)
v_ej = ((v_ej_3d[:,0])**2 + (v_ej_3d[:,1])**2 + (v_ej_3d[:,2])**2)**0.5

#"""



#print(r_now)
#print(np.linspace(0,10,11)[:-1])

#%%


# now make histograms of ToFs and ejection speeds and distances

plt.hist(ToF_values, bins=20, color='darkturquoise')
plt.hist(ToF_values, bins=20, histtype='step', color='k')
plt.ylabel('XGLO count')
plt.xlabel('ToF [Myr]')
plt.savefig('Figures/traceBackXGLOs/ToF_hist.pdf', dpi=200)
plt.show()

# from data saved in the csv, also recreate the velocity distribution currently
# to compare to ejection velocities

v_now = np.array((XGLO_v_x**2 + XGLO_v_y**2 + XGLO_v_z**2)**0.5)

plt.hist(v_now, bins=range(0,500,25), color='orange', label=r'v$_{now}$')
plt.hist(v_now, bins=range(0,500,25), histtype='step', color='gray')
plt.hist(v_ejs, bins=range(0,500,25), color='darkturquoise', label=r'v$_{eject}$', alpha=0.8)
plt.hist(v_ejs, bins=range(0,500,25), histtype='step', color='k', alpha=0.8)
plt.vlines(30, ymin=0, ymax=30, linestyle='dashed', linewidth=2, color='k', label='30 km/s runaway threshold')
plt.ylim(0,25)
plt.ylabel('XGLO count')
plt.xlabel(r'$v_{pec}$ [km/s]')
plt.legend()
plt.savefig('Figures/traceBackXGLOs/v_eject_hist.pdf', dpi=200)
plt.show()

plt.hist(r_now, bins=range(1,15), color='orange', label=r'r$_{now}$')
plt.hist(r_now, bins=range(1,15), histtype='step', color='gray')
plt.hist(r_ej, bins=range(1,15), color='darkturquoise', label=r'r$_{eject}$', alpha=0.8)
plt.hist(r_ej, bins=range(1,15), histtype='step', color='k', alpha=0.8)
plt.ylim(0,25)
plt.ylabel('XGLO count')
plt.xlabel(r'$r_{GC}$ [kpc]')
plt.legend()
plt.savefig('Figures/traceBackXGLOs/r_eject_hist.pdf', dpi=200)
plt.show()

# colormap ish thing to indicate which XGLOs have RV measurements and which dont
hasRV_subset = np.where(np.isnan(XGLO_RV) == False)
r_ej_color = ['orangered'] * len(XGLO_GAIA)
r_ej_color = np.array(r_ej_color)
r_ej_color[hasRV_subset] = 'lime'

plt.scatter([-20],[0],s=6, c='k', edgecolor='none', label='r$_{origin}$')
plt.scatter([-20],[0],s=15, c='white', edgecolor='k', linewidth=1, label='r$_{current}$')
plt.scatter(np.linspace(0, len(XGLO_GAIA), len(XGLO_GAIA)+1)[:-1], r_ej, s=6, c='k', edgecolor='none', zorder=6)
plt.errorbar(np.linspace(0, len(XGLO_GAIA), len(XGLO_GAIA)+1)[:-1], r_ej, yerr=[np.array(r_ej_err)[:,0], np.array(r_ej_err)[:,1]], c='k', fmt='o', markersize=0, capsize=0.5, capthick=0.5, elinewidth=0.5, zorder=3)
plt.scatter(np.linspace(0, len(XGLO_GAIA), len(XGLO_GAIA)+1)[:-1], r_now, s=15, c=r_ej_color, edgecolor='k', linewidth=1, zorder=7)
plt.hlines([2,3,8,20], xmin=-5, xmax=100, color='k', linewidth=1, linestyle='dashed')
for i in range(len(XGLO_GAIA)):
    plt.vlines(i, ymin=r_ej[i], ymax=r_now[i], color=r_ej_color[i], linewidth=2, alpha=0.5)
# also add names for stars close to the Galactic center
alignmentOptions = ['right', 'center', 'left']
centralStarsFound_int = 0
centralStarsFound = []
for i in range(len(XGLO_GAIA)):
    if r_ej[i] < 3:
        plt.text(i, r_ej[i] - 1.4, f'{XGLO_SIMBAD[i]}', fontsize=5, verticalalignment='bottom', horizontalalignment=alignmentOptions[centralStarsFound_int%len(alignmentOptions)])
        centralStarsFound_int += 1
        centralStarsFound.append(f'{XGLO_SIMBAD[i]}')
plt.xlim(-1,len(XGLO_GAIA)+1)
plt.ylim(-1,25)
plt.xlabel('XGLO ID')
plt.ylabel(r'$r_{GC}$ [kpc]')
plt.legend()
plt.savefig('Figures/traceBackXGLOs/r_eject_graph.pdf', dpi=200)
plt.show()

print(f'Found {centralStarsFound_int} stars that seem to originate from within 3 kpc from the Galactic center:\n{centralStarsFound}')


#%%

# handy to have made, but this figure ends up being way too convoluted, so just skip and dont use

#plt.title(f'All XGLO trajectories, 5-60 Myr')

# array for storing all origin positions (at ejection, not t=0)
allOrigins = []

# make circles
radii_C = [3,8,20]
for i in range(len(radii_C)):
    circ_x = np.sin(np.linspace(0, 2*np.pi,360)) * radii_C[i]
    circ_y = np.cos(np.linspace(0, 2*np.pi,360)) * radii_C[i]
    plt.plot(circ_x, circ_y, color='k', linewidth=1, linestyle='--')

for i in tqdm(range(len(XGLO_GAIA))):
    # calculate nominal trajectory
    r_0 = 8000
    # and add rotational velocity back, as this is removed for peculiar velocities
    R_kpc = (((x_XGLO[i]-r_0)**2 + (y_XGLO[i])**2)**0.5)/1000
    v_c = vcirc(MWPotential2014, R_kpc/8) * 220 / vcirc(MWPotential2014, 8/8)
    XGLOs_theta = np.arctan2(y_XGLO[i], x_XGLO[i]-r_0) - (np.pi/2)
    v_x_rot = v_c * np.cos(XGLOs_theta)
    v_y_rot = v_c * np.sin(XGLOs_theta)
    
    # multiply by 1000, to go from the given km/s (both from csv and rotational model)
    # to the required m/s for simulations
    v_x = (XGLO_v_x[i] + v_x_rot) * 1000
    v_y = (XGLO_v_y[i] + v_y_rot) * 1000
    v_z = (XGLO_v_z[i]) * 1000
    
    # also do this for the errors, as this must also be transfomred from km/s to m/s
    v_x_e = [XGLO_v_x_e[0][i]*1000,XGLO_v_x_e[1][i]*1000]
    v_y_e = [XGLO_v_y_e[0][i]*1000,XGLO_v_y_e[1][i]*1000]
    v_z_e = [XGLO_v_z_e[0][i]*1000,XGLO_v_z_e[1][i]*1000]
    
    ToF, trajectory, speeds, boundnessCheck = XGLO_Tracing_3D(v_x, v_y, v_z, x_XGLO[i]-r_0, y_XGLO[i], z_XGLO[i])
    # plot path
    plt.plot(trajectory[:,0]/(pc_to_m*1000), trajectory[:,1]/(pc_to_m*1000), linewidth=0.2, color='k', label='Traced trajectory', alpha=0.5, zorder=6)
    
    # plot origin as black dot
    plt.scatter(trajectory[:,0][-1]/(pc_to_m*1000), trajectory[:,1][-1]/(pc_to_m*1000), s=3, c='k', label='Traced trajectory', zorder=10)
    
    # store position
    allOrigins.append(np.array([trajectory[:,0][-1]/(pc_to_m*1000), trajectory[:,1][-1]/(pc_to_m*1000), trajectory[:,2][-1]/(pc_to_m*1000)]))
    
    # plot current position color coded to something
    plt.scatter((x_XGLO-8000)/1000, y_XGLO/1000, s=8, c=r_ej_color, edgecolor='k', linewidth=1, zorder=10)

# Sgr A*
plt.scatter(0,0, c='k')

# ticks
plt.xticks(np.linspace(-50,50,21).astype(int), np.linspace(-50,50,21).astype(int))
plt.yticks(np.linspace(-50,50,21).astype(int), np.linspace(-50,50,21).astype(int))

plt.xlim(-20,10)
plt.ylim(-15,15)
plt.xlabel(r'X$_{GP}$ [kpc]')
plt.ylabel(r'Y$_{GP}$ [kpc]')
plt.gca().set_aspect('equal')
plt.minorticks_on()
plt.grid()
plt.savefig(f'Figures/traceBackXGLOs/all_XGLOs_XY.pdf', dpi=300)
plt.show()

#%%

# now for each origin position, use the reverse time function to move these positions forward in time
# to give a view for all XGLOs and where in the arms they all came from
# use ToF[i] to re-reverse allOrigins[i]
# ToF_values * (86700 * 365 * 1000000) # [s]
origin_pos = []
origin_vel = []
for i in tqdm(range(len(allOrigins))):
    R_kpc = (((((allOrigins[i][0])))**2 + (allOrigins[i][1])**2)**0.5)
    v_c = vcirc(MWPotential2014, R_kpc/8) * 220 / vcirc(MWPotential2014, 8/8)
    origin_theta = np.arctan2(allOrigins[i][1], allOrigins[i][0]) - (np.pi/2)
    # go from km/s to m/s
    origin_v_x = v_c * np.cos(origin_theta) * 1000
    origin_v_y = v_c * np.sin(origin_theta) * 1000
    origin_v_z = 0
    origin_pos.append(np.array([(allOrigins[i][0])*1000*pc_to_m, allOrigins[i][1]*1000*pc_to_m, allOrigins[i][2]]))
    origin_vel.append(np.array([origin_v_x, origin_v_y, origin_v_z]))
    # and immediately reverse it back to their ejection position currently
    # i.e. where their ejection position is now, not at ejection
    # to get a good view of all ejections, if these were our local or distant arms, the core, etc.
    origin_pos[i], origin_vel[i] = ForwardTime(origin_pos[i], origin_vel[i], ToF_values[i]*(86700 * 365 * 1000000))

origin_pos = np.array(origin_pos)
origin_vel = np.array(origin_vel)


#%%

# plot of ToFs vs spectral type / mass estimate
# first, make a weighted list of all spectral types, i.e. O1-9, B1-9, etc.
SpecIDs = ['WR', 'O2-O5', 'O6-O9', 'OB', 'B', 'B0-B2', 'B3-B5', 'B6-B9', 'A', 'F-M', 'Other', 'Unknown']
#SpecIDs = ['W', 'O', 'OB', 'B', 'A', 'F', 'G', 'K', 'M', 'Other', 'Unknown']
SpecValues = []

# now loop through all stars, and look at the first index of the first string
# if it is a W, O or B, look at the second, otherwise, only use the first
# if it is not in the list above, print in terminal and skip
for i in range(len(XGLO_SPEC)):
    specString = XGLO_SPEC[i]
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

# create custom colormap for coloring dots to spectral type
specCmap = mpl.colors.ListedColormap(['#995599', '#313695', '#4575b4', '#74add1', '#abd9e9', '#acf3e8', '#83e1cc', '#7effcd', '#fee090', '#f46d43', '#a50013', '#888888'])


# show distribution of spectral types
#plt.title('XGLO Spectral Types')
plt.hist(SpecValues, bins=range(len(SpecIDs)+1),  color='darkturquoise')
plt.hist(SpecValues, bins=range(len(SpecIDs)+1), histtype='step', color='k')
plt.xticks(np.linspace(0.5,len(SpecIDs)-0.5,len(SpecIDs)), SpecIDs, fontsize=7)
plt.ylabel('XGLO count')
#plt.grid()
plt.savefig(f'Figures/traceBackXGLOs/SpectralTypes.pdf', dpi=100)
plt.show()


# for now, use these spectral types as a y axis
plt.scatter(ToF_values, SpecValues, c=SpecValues, cmap=specCmap)
plt.yticks(np.linspace(0,len(SpecIDs)-1,len(SpecIDs)), SpecIDs)
plt.ylabel('Spectral type')
plt.xlabel('ToF [Myr]')
plt.xlim(0,100)
plt.savefig(f'Figures/traceBackXGLOs/specType_over_ToF.pdf', dpi=100)
plt.show()

# and also, use the now known isochrone age estimates to set out spectral type over age
# so same as above, but iso age instead of ToF
plt.scatter(XGLO_true_age, SpecValues, c=SpecValues, cmap=specCmap)
plt.yticks(np.linspace(0,len(SpecIDs)-1,len(SpecIDs)), SpecIDs)
plt.ylabel('Spectral type')
plt.xlabel('Isochrone age [Myr]')
plt.xlim(0,100)
if XGLO_fileName == 'XGLOs_details_uncorrected':
    plt.savefig(f'Figures/traceBackXGLOs/specType_over_IsoAge_uncorrected.pdf', dpi=100)
else:
    plt.savefig(f'Figures/traceBackXGLOs/specType_over_IsoAge.pdf', dpi=100)
plt.show()

# and also, use the now known isochrone age estimates to set out spectral type over age
# so same as above, but iso age instead of ToF
plt.scatter(XGLO_true_age, SpecValues, c=SpecValues, cmap=specCmap)
plt.yticks(np.linspace(0,len(SpecIDs)-1,len(SpecIDs)), SpecIDs)
plt.ylabel('Spectral type')
plt.xlabel('Isochrone age [Myr]')
plt.xscale('log')
if XGLO_fileName == 'XGLOs_details_uncorrected':
    plt.savefig(f'Figures/traceBackXGLOs/specType_over_IsoAge_log_uncorrected.pdf', dpi=100)
else:
    plt.savefig(f'Figures/traceBackXGLOs/specType_over_IsoAge_log.pdf', dpi=100)
plt.show()



#%%

# now, set out the ages against eachother;
# use isochrone ages as y, ToFs as x, and color code dots to spectral type


"""
# also make it a possibility to only use BONNSAI results instead of my measurements
for i in range(len(XGLO_GAIA)):

    # if BONNSAI has a value for age, add this
    if np.isnan(XGLO_BONNSAI_age[i]) == False:
        XGLO_true_age.append(XGLO_BONNSAI_age[i])
        XGLO_true_age_emin.append(XGLO_BONNSAI_age_emin[i])
        XGLO_true_age_eplus.append(XGLO_BONNSAI_age_eplus[i])
    # otherwise, use own model, and add index to array for coloring later
    else:
        XGLO_true_age.append(XGLO_age[i])
        XGLO_true_age_emin.append(XGLO_age_emin[i])
        XGLO_true_age_eplus.append(XGLO_age_eplus[i])
        nonBONNSAI_indices.append(i)

    # always use own model
    XGLO_true_age.append(XGLO_age[i])
    XGLO_true_age_emin.append(XGLO_age_emin[i])
    XGLO_true_age_eplus.append(XGLO_age_eplus[i])
#"""


# make arrays for iso age = ToF visualisation
age_x = np.linspace(0.0001,10000,100000)
age_y_0 = np.linspace(0.0001,0.0001,100000)
age_y1 = np.linspace(0.0001,10000,100000)
age_y1_plus_10 = age_y1 + 10
age_y1_min_10 = age_y1 - 10
age_y1_plus_20 = age_y1 + 20
age_y1_min_20 = age_y1 - 20
age_y_lower_log = np.linspace(0.0001,0.0001,100000)
age_y_lower = np.linspace(-200,-200,100000)
age_y_upper = np.linspace(10000,10000,100000)

#plt.title('XGLO sochrone age vs ToF')
plt.errorbar(ToF_values, XGLO_true_age, xerr=[np.array(ToF_errs)[:,0], np.array(ToF_errs)[:,1]], yerr=[XGLO_true_age_emin, XGLO_true_age_eplus], c='k', fmt='o', markersize=0, capsize=0.25, capthick=0.25, elinewidth=0.25, zorder=3)
sc = plt.scatter(ToF_values, XGLO_true_age, s=15, c=SpecValues, cmap=specCmap, edgecolor='k', linewidth=1, zorder=7)
cbar = plt.colorbar(sc, ticks=np.linspace(0.5,len(SpecIDs)-1.5,len(SpecIDs)), pad=0.0)
cbar.ax.set_yticklabels(SpecIDs)
plt.plot(age_x, age_y1, linestyle='dashed', c='k')
# if iso age > ToF, this means the star is younger than that it has taken to reach its current location
# which is physically impossible, so make red
# (ejected before birth)
plt.fill_between(age_x, age_y1, age_y_lower_log, where=age_y1>age_y_lower_log, facecolor='r', alpha=0.2, zorder=-10)
plt.text(48,800, 'post-birth ejection', fontsize=8, zorder=10)

# and within 10 Myr around ejection at birth
plt.fill_between(age_x, age_y1_min_10, age_y1_plus_10, where=age_y1_plus_10>age_y1_min_10, facecolor='b', alpha=0.15, zorder=-8)
plt.fill_between(age_x, age_y1_min_20, age_y1_plus_20, where=age_y1_plus_20>age_y1_min_20, facecolor='b', alpha=0.15, zorder=-8)
#plt.fill_between(age_x, age_y1_min_10, age_y1_plus_10, where=age_y1_plus_10>age_y1_min_10, color='none',hatch='////',edgecolor='k', linewidth=0, alpha=0.2, zorder=-8)
#plt.fill_between(age_x, age_y1_min_20, age_y1_plus_20, where=age_y1_plus_20>age_y1_min_20, color='none',hatch='\\\\\\\\',edgecolor='k', linewidth=0, alpha=0.2, zorder=-8)

# if iso age >= ToF, the star was ejected at or after birth, so make green
plt.fill_between(age_x, age_y1, age_y_upper, where=age_y_upper>age_y1, interpolate=True, facecolor='g', alpha=0.2, zorder=-10)
plt.text(45,1, 'pre-birth ejection', fontsize=8, zorder=10)
plt.text(53,66, 'ejection at birth', fontsize=8, rotation=5, zorder=10)
plt.ylabel('Isochrone age [log10(t/Myr)]')
plt.xlabel('ToF [Myr]')
#plt.colorbar(ticks=SpecIDs, label='Spectral Type')
plt.xlim(0,70)
plt.ylim(0.5,2000)
plt.yscale('log')
plt.yticks([1, 10, 100, 1000], [0, 1, 2, 3])
if XGLO_fileName == 'XGLOs_details_uncorrected':
    plt.savefig(f'Figures/traceBackXGLOs/isoAge_over_ToF_log_uncorrected.pdf', dpi=200)
else:
    plt.savefig(f'Figures/traceBackXGLOs/isoAge_over_ToF_log.pdf', dpi=200)
plt.show()


#plt.title('XGLO sochrone age vs ToF')
plt.errorbar(ToF_values, XGLO_true_age, xerr=[np.array(ToF_errs)[:,0], np.array(ToF_errs)[:,1]], yerr=[XGLO_true_age_emin, XGLO_true_age_eplus], c='k', fmt='o', markersize=0, capsize=0.25, capthick=0.25, elinewidth=0.25, zorder=3)
sc = plt.scatter(ToF_values, XGLO_true_age, s=15, c=SpecValues, cmap=specCmap, edgecolor='k', linewidth=1, zorder=7)
cbar = plt.colorbar(sc, ticks=np.linspace(0.5,len(SpecIDs)-1.5,len(SpecIDs)), pad=0.0)
cbar.ax.set_yticklabels(SpecIDs)
plt.plot(age_x, age_y1, linestyle='dashed', c='k')
# if iso age > ToF, this means the star is younger than that it has taken to reach its current location
# which is physically impossible, so make red
# (ejected before birth)
plt.fill_between(age_x, age_y1, age_y_lower, where=age_y1>age_y_lower, facecolor='r', alpha=0.2, zorder=-10)
plt.text(48,170, 'post-birth ejection', fontsize=8, zorder=10)

plt.fill_between(age_x, age_y1_min_10, age_y1_plus_10, where=age_y1_plus_10>age_y1_min_10, facecolor='b', alpha=0.15, zorder=-8)
plt.fill_between(age_x, age_y1_min_20, age_y1_plus_20, where=age_y1_plus_20>age_y1_min_20, facecolor='b', alpha=0.15, zorder=-8)
#plt.fill_between(age_x, age_y1_min_10, age_y1_plus_10, where=age_y1_plus_10>age_y1_min_10, color='none',hatch='////',edgecolor='k', linewidth=0, alpha=0.2, zorder=-8)
#plt.fill_between(age_x, age_y1_min_20, age_y1_plus_20, where=age_y1_plus_20>age_y1_min_20, color='none',hatch='\\\\\\\\',edgecolor='k', linewidth=0, alpha=0.2, zorder=-8)

# if iso age >= ToF, the star was ejected at or after birth, so make green
plt.fill_between(age_x, age_y1, age_y_upper, where=age_y_upper>age_y1, interpolate=True, facecolor='g', alpha=0.2, zorder=-10)
plt.text(45,-10, 'pre-birth ejection', fontsize=8, zorder=10)
plt.text(53,59, 'ejection at birth', fontsize=8, rotation=12, zorder=10)
plt.ylabel('Isochrone age [Myr]')
plt.xlabel('ToF [Myr]')
#plt.colorbar(ticks=SpecIDs, label='Spectral Type')
plt.xlim(0,70)
plt.ylim(-20,230)
if XGLO_fileName == 'XGLOs_details_uncorrected':
    plt.savefig(f'Figures/traceBackXGLOs/isoAge_over_ToF_uncorrected.pdf', dpi=200)
else:
    plt.savefig(f'Figures/traceBackXGLOs/isoAge_over_ToF.pdf', dpi=200)
plt.show()


# same as figure above, but with axes having equal time lengths

#plt.title('XGLO sochrone age vs ToF')
plt.errorbar(ToF_values, XGLO_true_age, xerr=[np.array(ToF_errs)[:,0], np.array(ToF_errs)[:,1]], yerr=[XGLO_true_age_emin, XGLO_true_age_eplus], c='k', fmt='o', markersize=0, capsize=0.25, capthick=0.25, elinewidth=0.25, zorder=3)
sc = plt.scatter(ToF_values, XGLO_true_age, s=15, c=SpecValues, cmap=specCmap, edgecolor='k', linewidth=1, zorder=7)
cbar = plt.colorbar(sc, ticks=np.linspace(0.5,len(SpecIDs)-1.5,len(SpecIDs)), pad=0.0)
cbar.ax.set_yticklabels(SpecIDs)
plt.plot(age_x, age_y1, linestyle='dashed', c='k')
# if iso age > ToF, this means the star is younger than that it has taken to reach its current location
# which is physically impossible, so make red
# (ejected before birth)
plt.fill_between(age_x, age_y1, age_y_lower, where=age_y1>age_y_lower, facecolor='r', alpha=0.2, zorder=-10)
plt.text(15,65, 'post-birth ejection', fontsize=8, zorder=10)

plt.fill_between(age_x, age_y1_min_10, age_y1_plus_10, where=age_y1_plus_10>age_y1_min_10, facecolor='b', alpha=0.15, zorder=-8)
plt.fill_between(age_x, age_y1_min_20, age_y1_plus_20, where=age_y1_plus_20>age_y1_min_20, facecolor='b', alpha=0.15, zorder=-8)
#plt.fill_between(age_x, age_y1_min_10, age_y1_plus_10, where=age_y1_plus_10>age_y1_min_10, color='none',hatch='////',edgecolor='k', linewidth=0, alpha=0.2, zorder=-8)
#plt.fill_between(age_x, age_y1_min_20, age_y1_plus_20, where=age_y1_plus_20>age_y1_min_20, color='none',hatch='\\\\\\\\',edgecolor='k', linewidth=0, alpha=0.2, zorder=-8)

# if iso age >= ToF, the star was ejected at or after birth, so make green
plt.fill_between(age_x, age_y1, age_y_upper, where=age_y_upper>age_y1, interpolate=True, facecolor='g', alpha=0.2, zorder=-10)
plt.text(55,16, 'pre-birth ejection', fontsize=8, zorder=10)
plt.text(53,59, 'ejection at birth', fontsize=8, rotation=37, zorder=10)
plt.ylabel('Isochrone age [Myr]')
plt.xlabel('ToF [Myr]')
#plt.colorbar(ticks=SpecIDs, label='Spectral Type')
plt.xlim(0,80)
plt.ylim(0,80)
if XGLO_fileName == 'XGLOs_details_uncorrected':
    plt.savefig(f'Figures/traceBackXGLOs/isoAge_over_ToF_equalAxes_uncorrected.pdf', dpi=200)
else:
    plt.savefig(f'Figures/traceBackXGLOs/isoAge_over_ToF_equalAxes.pdf', dpi=200)
plt.show()

# also make a plot showing the discrepancy between the two ages for all XGLOs

# x is just XGLO id, and y is actual data
#age_x_diff = np.linspace(0, len(ToF_values), len(ToF_values)+1)[:-1]
age_x_diff = XGLO_IDs_sorted
age_y_diff = XGLO_true_age - ToF_values

# as we are looking at a subtraction to conform to a diagonal, and we have different upper and lower err
# use the xplus error and ymin for min error, and xmin and yplus for max error, this gives the right 
# error representation when looking at the original figure and diagonal corrected figure
age_y_diff_err_min = (XGLO_true_age_emin**2 + np.array(ToF_errs)[:,1]**2)**0.5
age_y_diff_err_plus = (XGLO_true_age_eplus**2 + np.array(ToF_errs)[:,0]**2)**0.5



#plt.title('XGLO sochrone age vs ToF')
plt.errorbar(age_x_diff, age_y_diff, yerr=[age_y_diff_err_min, age_y_diff_err_plus], c='k', fmt='o', markersize=0, capsize=0.25, capthick=0.25, elinewidth=0.25, zorder=3)
sc = plt.scatter(age_x_diff, age_y_diff, s=15, c=SpecValues, cmap=specCmap, edgecolor='k', linewidth=1, zorder=7)
cbar = plt.colorbar(sc, ticks=np.linspace(0.5,len(SpecIDs)-1.5,len(SpecIDs)), pad=0.0)
cbar.ax.set_yticklabels(SpecIDs)
plt.plot(age_x-10, age_y_0, linestyle='dashed', c='k')

# plot distribution of age differences
intervalMyr = 10
age_histo_bins = int((max(age_y_diff) - min(age_y_diff)) / intervalMyr)

plt.hist(age_y_diff, bins=age_histo_bins, orientation='horizontal', histtype='step', linewidth=1.25, color='k')
age_histo = np.histogram(age_y_diff, bins=age_histo_bins)
# and add 2 lines to make it extend to negative space
plt.plot([-10,0],[age_histo[1][-1],age_histo[1][-1]], linewidth=1.25, color='k')
plt.plot([-10,0],[age_histo[1][0],age_histo[1][0]], linewidth=1.25, color='k')

# if iso age > ToF, this means the star is younger than that it has taken to reach its current location
# which is physically impossible, so make red
# (ejected before birth)
plt.fill_between(age_x-10, age_y_0, age_y_lower, where=age_y_0>age_y_lower, facecolor='r', alpha=0.2, zorder=-10)
plt.text(20,130, 'post-birth ejection', fontsize=8, zorder=10)

plt.fill_between(age_x-10, age_y_0-10, age_y_0+10, where=age_y_0+10>age_y_0-10, facecolor='b', alpha=0.15, zorder=-8)
plt.fill_between(age_x-10, age_y_0-20, age_y_0+20, where=age_y_0+20>age_y_0-20, facecolor='b', alpha=0.15, zorder=-8)
#plt.fill_between(age_x-10, age_y_0-10, age_y_0+10, where=age_y_0+10>age_y_0-10, color='none',hatch='////',edgecolor='k', linewidth=0, alpha=0.2, zorder=-8)
#plt.fill_between(age_x-10, age_y_0-20, age_y_0+20, where=age_y_0+20>age_y_0-20, color='none',hatch='\\\\\\\\',edgecolor='k', linewidth=0, alpha=0.2, zorder=-8)

# if iso age >= ToF, the star was ejected at or after birth, so make green
plt.fill_between(age_x-10, age_y_0, age_y_upper, where=age_y_upper>age_y_0, interpolate=True, facecolor='g', alpha=0.2, zorder=-10)
plt.text(25,-55, 'pre-birth ejection', fontsize=8, zorder=10)
plt.text(16.5,9, 'ejection at birth', fontsize=8, zorder=10)
plt.ylabel('age - ToF [Myr]')
plt.xlabel('XGLO ID')
#plt.colorbar(ticks=SpecIDs, label='Spectral Type')
#plt.xlim(0,70)
plt.xlim(-0.5,len(ToF_values)+1)
plt.xticks([1,10,20,30,40,50,60,70,80,90],[1,10,20,30,40,50,60,70,80,90])
#plt.yscale('symlog')
plt.ylim(-65,230)
if XGLO_fileName == 'XGLOs_details_uncorrected':
    plt.savefig(f'Figures/traceBackXGLOs/ageDifference_uncorrected.pdf', dpi=200)
else:
    plt.savefig(f'Figures/traceBackXGLOs/ageDifference.pdf', dpi=200)
plt.show()

# get some data on how many stars are around age = ToF
if XGLO_fileName == 'XGLOs_details_uncorrected':
    print(f'For uncorrected photometry, {len(np.where(np.abs(age_y_diff) < 20)[0])/len(age_y_diff)}% of XGLOs lie within -20 Myr < age-ToF < 20 Myr')
else:
    print(f'For corrected photometry, {len(np.where(np.abs(age_y_diff) < 20)[0])/len(age_y_diff)}% of XGLOs lie within -20 Myr < age-ToF < 20 Myr')


# and make one where it only shows the stars which dont reach age = ToF within errors
# first make a selection of stars for which this is a thing,
# i.e. indices of stars where the 1 sigma uncertainty does not include 0
excl_lower = np.where(age_y_diff - age_y_diff_err_min > 0)[0]
excl_upper = np.where(age_y_diff + age_y_diff_err_plus < 0)[0]

# now combine and remove duplicates, and were left with indices where the errors do not include age-ToF=0
exclusion_idx = np.unique(np.concatenate([excl_lower, excl_upper]), 0)
print(f'Amount of XGLOs outside of age - ToF = 0 in 1 sigma uncertainty: {len(exclusion_idx)}; XGLOs {XGLO_IDs_sorted[exclusion_idx]}, i.e. {XGLO_SIMBAD[exclusion_idx]}')
# then use that in the plotting to only include those objects

#plt.title('XGLO sochrone age vs ToF')
plt.errorbar(np.array(ToF_values)[exclusion_idx], XGLO_true_age[exclusion_idx], xerr=[np.array(ToF_errs)[exclusion_idx][:,0], np.array(ToF_errs)[exclusion_idx][:,1]], yerr=[XGLO_true_age_emin[exclusion_idx], XGLO_true_age_eplus[exclusion_idx]], c='k', fmt='o', markersize=0, capsize=0.25, capthick=0.25, elinewidth=0.25, zorder=3)
sc = plt.scatter(np.array(ToF_values)[exclusion_idx], XGLO_true_age[exclusion_idx], s=15, c=np.array(SpecValues)[exclusion_idx], cmap=specCmap, vmin=min(SpecValues), vmax=max(SpecValues), edgecolor='k', linewidth=1, zorder=7)
cbar = plt.colorbar(sc, ticks=np.linspace(0.5,len(SpecIDs)-1.5,len(SpecIDs)), pad=0.0)
cbar.ax.set_yticklabels(SpecIDs)
plt.plot(age_x, age_y1, linestyle='dashed', c='k')
# if iso age > ToF, this means the star is younger than that it has taken to reach its current location
# which is physically impossible, so make red
# (ejected before birth)
plt.fill_between(age_x, age_y1, age_y_lower_log, where=age_y1>age_y_lower_log, facecolor='r', alpha=0.2, zorder=-10)
plt.text(48,800, 'post-birth ejection', fontsize=8, zorder=10)

# and within 10 Myr around ejection at birth
plt.fill_between(age_x, age_y1_min_10, age_y1_plus_10, where=age_y1_plus_10>age_y1_min_10, facecolor='b', alpha=0.15, zorder=-8)
plt.fill_between(age_x, age_y1_min_20, age_y1_plus_20, where=age_y1_plus_20>age_y1_min_20, facecolor='b', alpha=0.15, zorder=-8)
#plt.fill_between(age_x, age_y1_min_10, age_y1_plus_10, where=age_y1_plus_10>age_y1_min_10, color='none',hatch='////',edgecolor='k', linewidth=0, alpha=0.2, zorder=-8)
#plt.fill_between(age_x, age_y1_min_20, age_y1_plus_20, where=age_y1_plus_20>age_y1_min_20, color='none',hatch='\\\\\\\\',edgecolor='k', linewidth=0, alpha=0.2, zorder=-8)

# if iso age >= ToF, the star was ejected at or after birth, so make green
plt.fill_between(age_x, age_y1, age_y_upper, where=age_y_upper>age_y1, interpolate=True, facecolor='g', alpha=0.2, zorder=-10)
plt.text(45,1, 'pre-birth ejection', fontsize=8, zorder=10)
plt.text(53,66, 'ejection at birth', fontsize=8, rotation=5, zorder=10)
plt.ylabel('Isochrone age [log10(t/Myr)]')
plt.xlabel('ToF [Myr]')
#plt.colorbar(ticks=SpecIDs, label='Spectral Type')
plt.xlim(0,70)
plt.ylim(0.5,2000)
plt.yscale('log')
plt.yticks([1, 10, 100, 1000], [0, 1, 2, 3])
if XGLO_fileName == 'XGLOs_details_uncorrected':
    plt.savefig(f'Figures/traceBackXGLOs/isoAge_over_ToF_log_oddities_uncorrected.pdf', dpi=200)
else:
    plt.savefig(f'Figures/traceBackXGLOs/isoAge_over_ToF_log_oddities.pdf', dpi=200)
plt.show()


# and make one zoomed out' to see all XGLOs
#plt.title('XGLO sochrone age vs ToF')
plt.errorbar(age_x_diff, age_y_diff, yerr=[age_y_diff_err_min, age_y_diff_err_plus], c='k', fmt='o', markersize=0, capsize=0.25, capthick=0.25, elinewidth=0.25, zorder=3)
sc = plt.scatter(age_x_diff, age_y_diff, s=15, c=SpecValues, cmap=specCmap, edgecolor='k', linewidth=1, zorder=7)
cbar = plt.colorbar(sc, ticks=np.linspace(0.5,len(SpecIDs)-1.5,len(SpecIDs)), pad=0.0)
cbar.ax.set_yticklabels(SpecIDs)
plt.plot(age_x-10, age_y_0, linestyle='dashed', c='k')

plt.hist(age_y_diff, bins=age_histo_bins, orientation='horizontal', histtype='step', linewidth=1.25, color='k')
age_histo = np.histogram(age_y_diff, bins=age_histo_bins)
# and add 2 lines to make it extend to negative space
plt.plot([-10,0],[age_histo[1][-1],age_histo[1][-1]], linewidth=1.25, color='k')
plt.plot([-10,0],[age_histo[1][0],age_histo[1][0]], linewidth=1.25, color='k')

# if iso age > ToF, this means the star is younger than that it has taken to reach its current location
# which is physically impossible, so make red
# (ejected before birth)
plt.fill_between(age_x-10, age_y_0, age_y_lower, where=age_y_0>age_y_lower, facecolor='r', alpha=0.2, zorder=-10)
plt.text(20,90, 'post-birth ejection', fontsize=8, zorder=10)

plt.fill_between(age_x-10, age_y_0-10, age_y_0+10, where=age_y_0+10>age_y_0-10, facecolor='b', alpha=0.15, zorder=-8)
plt.fill_between(age_x-10, age_y_0-20, age_y_0+20, where=age_y_0+20>age_y_0-20, facecolor='b', alpha=0.15, zorder=-8)
#plt.fill_between(age_x-10, age_y_0-10, age_y_0+10, where=age_y_0+10>age_y_0-10, color='none',hatch='////',edgecolor='k', linewidth=0, alpha=0.2, zorder=-8)
#plt.fill_between(age_x-10, age_y_0-20, age_y_0+20, where=age_y_0+20>age_y_0-20, color='none',hatch='\\\\\\\\',edgecolor='k', linewidth=0, alpha=0.2, zorder=-8)

# if iso age >= ToF, the star was ejected at or after birth, so make green
plt.fill_between(age_x-10, age_y_0, age_y_upper, where=age_y_upper>age_y_0, interpolate=True, facecolor='g', alpha=0.2, zorder=-10)
plt.text(25,-55, 'pre-birth ejection', fontsize=8, zorder=10)
plt.text(16.5,9, 'ejection at birth', fontsize=8, zorder=10)
plt.ylabel('age - ToF [Myr]')
plt.xlabel('XGLO ID')
#plt.colorbar(ticks=SpecIDs, label='Spectral Type')
#plt.xlim(0,70)
plt.xlim(0,len(ToF_values)+1)
plt.xticks([1,10,20,30,40,50,60,70,80,90], [1,10,20,30,40,50,60,70,80,90])
plt.yscale('asinh')
plt.ylim(-100,10000)
if XGLO_fileName == 'XGLOs_details_uncorrected':
    plt.savefig(f'Figures/traceBackXGLOs/ageDifference_zoomOut_uncorrected.pdf', dpi=200)
else:
    plt.savefig(f'Figures/traceBackXGLOs/ageDifference_zoomOut.pdf', dpi=200)
plt.show()


# now use spectral types in the distance plot
plt.scatter([-20],[0],s=6, c='k', edgecolor='none', label='r$_{origin}$')
plt.scatter([-20],[0],s=15, c='white', edgecolor='k', linewidth=1, label='r$_{current}$')
plt.scatter(np.linspace(0, len(XGLO_GAIA), len(XGLO_GAIA)+1)[:-1], r_ej, s=6, c='k', edgecolor='none', zorder=6)
plt.errorbar(np.linspace(0, len(XGLO_GAIA), len(XGLO_GAIA)+1)[:-1], r_ej, yerr=[np.array(r_ej_err)[:,0], np.array(r_ej_err)[:,1]], c='k', fmt='o', markersize=0, capsize=0.5, capthick=0.5, elinewidth=0.5, zorder=3)
sc = plt.scatter(np.linspace(0, len(XGLO_GAIA), len(XGLO_GAIA)+1)[:-1], r_now, s=15, c=SpecValues, cmap=specCmap, edgecolor='k', linewidth=1, zorder=7)
cbar = plt.colorbar(sc, ticks=np.linspace(0.5,len(SpecIDs)-1.5,len(SpecIDs)), pad=0.0)
cbar.ax.set_yticklabels(SpecIDs)
plt.hlines([2,3,8,20], xmin=-5, xmax=100, color='k', linewidth=1, linestyle='dashed')
for i in range(len(XGLO_GAIA)):
    plt.vlines(i, ymin=r_ej[i], ymax=r_now[i], color='k', linewidth=2, alpha=0.5)
# also add names for stars close to the Galactic center
alignmentOptions = ['right', 'center', 'left']
centralStarsFound_int = 0
centralStarsFound = []
for i in range(len(XGLO_GAIA)):
    if r_ej[i] < 3:
        plt.text(i, r_ej[i] - 1.4, f'{XGLO_SIMBAD[i]}', fontsize=5, verticalalignment='bottom', horizontalalignment=alignmentOptions[centralStarsFound_int%len(alignmentOptions)])
        centralStarsFound_int += 1
        centralStarsFound.append(f'{XGLO_SIMBAD[i]}')
plt.xlim(-1,len(XGLO_GAIA)+1)
plt.ylim(-1,25)
plt.xlabel('XGLO ID')
plt.ylabel(r'$r_{GC}$ [kpc]')
plt.legend()
if XGLO_fileName == 'XGLOs_details_uncorrected':
    plt.savefig(f'Figures/traceBackXGLOs/r_eject_spec_graph_uncorrected.pdf', dpi=200)
else:
    plt.savefig(f'Figures/traceBackXGLOs/r_eject_spec_graph.pdf', dpi=200)
plt.show()

plt.errorbar(v_ejs, age_y_diff, xerr=[np.array(v_ejs_err)[:,0], np.array(v_ejs_err)[:,1]], yerr=[age_y_diff_err_min, age_y_diff_err_plus], c='k', fmt='o', markersize=0, capsize=0.25, capthick=0.25, elinewidth=0.25, zorder=3)
sc = plt.scatter(v_ejs, age_y_diff, s=15, c=SpecValues, cmap=specCmap, edgecolor='k', linewidth=1, zorder=7)
cbar = plt.colorbar(sc, ticks=np.linspace(0.5,len(SpecIDs)-1.5,len(SpecIDs)), pad=0.0)
cbar.ax.set_yticklabels(SpecIDs)
plt.ylim(-65,230)
plt.ylabel('age - ToF [Myr]')
plt.xlabel(r'$v_{ej}$ [km/s]')
#plt.legend()
if XGLO_fileName == 'XGLOs_details_uncorrected':
    plt.savefig(f'Figures/traceBackXGLOs/v_over_ageDiff_uncorrected.pdf', dpi=200)
else:
    plt.savefig(f'Figures/traceBackXGLOs/v_over_ageDiff.pdf', dpi=200)
plt.show()

#%%

# for data storing and further analysis, do seperate runs with the two correction methods
XGLO_NIR_age, XGLO_NIR_age_emin, XGLO_NIR_age_eplus = getCorrectAges('2MASS')
age_y_NIR_diff = XGLO_NIR_age - ToF_values
age_y_NIR_diff_err_min = (XGLO_NIR_age_emin**2 + np.array(ToF_errs)[:,1]**2)**0.5
age_y_NIR_diff_err_plus = (XGLO_NIR_age_eplus**2 + np.array(ToF_errs)[:,0]**2)**0.5

XGLO_dustmap_age, XGLO_dustmap_age_emin, XGLO_dustmap_age_eplus = getCorrectAges('sfdmap2')
age_y_dustmap_diff = XGLO_dustmap_age - ToF_values
age_y_dustmap_diff_err_min = (XGLO_dustmap_age_emin**2 + np.array(ToF_errs)[:,1]**2)**0.5
age_y_dustmap_diff_err_plus = (XGLO_dustmap_age_eplus**2 + np.array(ToF_errs)[:,0]**2)**0.5

# bins=500 like in ageDifferences
plt.hist(age_y_NIR_diff, bins=range(-100,500,10), label='NIR correction')
plt.hist(age_y_dustmap_diff, bins=range(-100,500,10), label='dustmap correction', alpha=0.6)
plt.legend()
plt.show()

plt.hist(age_y_NIR_diff, bins=range(-100,3000,10), label='NIR correction')
plt.hist(age_y_dustmap_diff, bins=range(-100,3000,10), label='dustmap correction', alpha=0.6)
plt.legend()
plt.xscale('symlog')
plt.show()

# and one plot like ageDifference showing both methods
plt.errorbar(age_x_diff, age_y_NIR_diff, yerr=[age_y_NIR_diff_err_min, age_y_NIR_diff_err_plus], c='k', fmt='o', markersize=0, capsize=0.25, capthick=0.25, elinewidth=0.25, zorder=3)
plt.errorbar(age_x_diff, age_y_dustmap_diff, yerr=[age_y_dustmap_diff_err_min, age_y_dustmap_diff_err_plus], c='k', fmt='o', markersize=0, capsize=0.25, capthick=0.25, elinewidth=0.25, zorder=3)
sc = plt.scatter(age_x_diff, age_y_NIR_diff, s=15, c=SpecValues, cmap=specCmap, edgecolor='tab:blue', linewidth=1, zorder=7)
sc = plt.scatter(age_x_diff, age_y_dustmap_diff, s=15, c=SpecValues, cmap=specCmap, edgecolor='tab:orange', linewidth=1, zorder=7)
cbar = plt.colorbar(sc, ticks=np.linspace(0.5,len(SpecIDs)-1.5,len(SpecIDs)), pad=0.0)
cbar.ax.set_yticklabels(SpecIDs)
plt.plot(age_x-10, age_y_0, linestyle='dashed', c='k')

# plot distribution of age differences
plt.hist(age_y_NIR_diff, bins=range(-100,500,10), orientation='horizontal', histtype='step', color='tab:blue', label='NIR correction')
age_histo = np.histogram(age_y_diff, bins=range(-100,500,10))
plt.plot([-10,0],[age_histo[1][-1],age_histo[1][-1]], linewidth=1, color='r')
plt.plot([-10,0],[age_histo[1][0],age_histo[1][0]], linewidth=1, color='r')

plt.hist(age_y_dustmap_diff, bins=range(-100,500,10), orientation='horizontal', histtype='step', color='tab:orange', label='dustmap correction')
age_histo = np.histogram(age_y_diff, bins=range(-100,500,10))
plt.plot([-10,0],[age_histo[1][-1],age_histo[1][-1]], linewidth=1, color='r')
plt.plot([-10,0],[age_histo[1][0],age_histo[1][0]], linewidth=1, color='r')

# if iso age > ToF, this means the star is younger than that it has taken to reach its current location
# which is physically impossible, so make red
# (ejected before birth)
plt.fill_between(age_x-10, age_y_0, age_y_lower, where=age_y_0>age_y_lower, facecolor='r', alpha=0.2, zorder=-10)
plt.text(20,130, 'post-birth ejection', fontsize=8, zorder=10)

plt.fill_between(age_x-10, age_y_0-10, age_y_0+10, where=age_y_0+10>age_y_0-10, facecolor='b', alpha=0.15, zorder=-8)
plt.fill_between(age_x-10, age_y_0-20, age_y_0+20, where=age_y_0+20>age_y_0-20, facecolor='b', alpha=0.15, zorder=-8)
#plt.fill_between(age_x-10, age_y_0-10, age_y_0+10, where=age_y_0+10>age_y_0-10, color='none',hatch='////',edgecolor='k', linewidth=0, alpha=0.2, zorder=-8)
#plt.fill_between(age_x-10, age_y_0-20, age_y_0+20, where=age_y_0+20>age_y_0-20, color='none',hatch='\\\\\\\\',edgecolor='k', linewidth=0, alpha=0.2, zorder=-8)

# if iso age >= ToF, the star was ejected at or after birth, so make green
plt.fill_between(age_x-10, age_y_0, age_y_upper, where=age_y_upper>age_y_0, interpolate=True, facecolor='g', alpha=0.2, zorder=-10)
plt.text(25,-55, 'pre-birth ejection', fontsize=8, zorder=10)
plt.text(11,12, 'ejection at birth', fontsize=8, zorder=10)
plt.ylabel('age - ToF [Myr]')
plt.xlabel('XGLO ID')
#plt.colorbar(ticks=SpecIDs, label='Spectral Type')
#plt.xlim(0,70)
plt.xlim(0,len(ToF_values)+1)
plt.xticks([1,10,20,30,40,50,60,70,80,90], [1,10,20,30,40,50,60,70,80,90])
#plt.yscale('symlog')
plt.legend(fontsize=8)
plt.ylim(-65,230)
plt.savefig(f'Figures/traceBackXGLOs/ageDifference_bothMethods.pdf', dpi=200)
plt.show()


# and one plot like ageDifference showing both methods
plt.errorbar(age_x_diff, age_y_NIR_diff, yerr=[age_y_NIR_diff_err_min, age_y_NIR_diff_err_plus], c='k', fmt='o', markersize=0, capsize=0.25, capthick=0.25, elinewidth=0.25, zorder=3)
plt.errorbar(age_x_diff, age_y_dustmap_diff, yerr=[age_y_dustmap_diff_err_min, age_y_dustmap_diff_err_plus], c='k', fmt='o', markersize=0, capsize=0.25, capthick=0.25, elinewidth=0.25, zorder=3)
sc = plt.scatter(age_x_diff, age_y_NIR_diff, s=15, c=SpecValues, cmap=specCmap, edgecolor='tab:blue', linewidth=1, zorder=7)
sc = plt.scatter(age_x_diff, age_y_dustmap_diff, s=15, c=SpecValues, cmap=specCmap, edgecolor='tab:orange', linewidth=1, zorder=7)
cbar = plt.colorbar(sc, ticks=np.linspace(0.5,len(SpecIDs)-1.5,len(SpecIDs)), pad=0.0)
cbar.ax.set_yticklabels(SpecIDs)
plt.plot(age_x-10, age_y_0, linestyle='dashed', c='k')

# plot distribution of age differences
plt.hist(age_y_NIR_diff, bins=range(-100,3000,10), orientation='horizontal', histtype='step', color='tab:blue', label='NIR correction')
age_histo = np.histogram(age_y_diff, bins=range(-100,3000,10))
plt.plot([-10,0],[age_histo[1][-1],age_histo[1][-1]], linewidth=1, color='r')
plt.plot([-10,0],[age_histo[1][0],age_histo[1][0]], linewidth=1, color='r')

plt.hist(age_y_dustmap_diff, bins=range(-100,3000,10), orientation='horizontal', histtype='step', color='tab:orange', label='dustmap correction')
age_histo = np.histogram(age_y_diff, bins=range(-100,3000,10))
plt.plot([-10,0],[age_histo[1][-1],age_histo[1][-1]], linewidth=1, color='r')
plt.plot([-10,0],[age_histo[1][0],age_histo[1][0]], linewidth=1, color='r')

# if iso age > ToF, this means the star is younger than that it has taken to reach its current location
# which is physically impossible, so make red
# (ejected before birth)
plt.fill_between(age_x-10, age_y_0, age_y_lower, where=age_y_0>age_y_lower, facecolor='r', alpha=0.2, zorder=-10)
plt.text(20,90, 'post-birth ejection', fontsize=8, zorder=10)

plt.fill_between(age_x-10, age_y_0-10, age_y_0+10, where=age_y_0+10>age_y_0-10, facecolor='b', alpha=0.15, zorder=-8)
plt.fill_between(age_x-10, age_y_0-20, age_y_0+20, where=age_y_0+20>age_y_0-20, facecolor='b', alpha=0.15, zorder=-8)
#plt.fill_between(age_x-10, age_y_0-10, age_y_0+10, where=age_y_0+10>age_y_0-10, color='none',hatch='////',edgecolor='k', linewidth=0, alpha=0.2, zorder=-8)
#plt.fill_between(age_x-10, age_y_0-20, age_y_0+20, where=age_y_0+20>age_y_0-20, color='none',hatch='\\\\\\\\',edgecolor='k', linewidth=0, alpha=0.2, zorder=-8)

# if iso age >= ToF, the star was ejected at or after birth, so make green
plt.fill_between(age_x-10, age_y_0, age_y_upper, where=age_y_upper>age_y_0, interpolate=True, facecolor='g', alpha=0.2, zorder=-10)
plt.text(25,-55, 'pre-birth ejection', fontsize=8, zorder=10)
plt.text(11,12, 'ejection at birth', fontsize=8, zorder=10)
plt.ylabel('age - ToF [Myr]')
plt.xlabel('XGLO ID')
#plt.colorbar(ticks=SpecIDs, label='Spectral Type')
#plt.xlim(0,70)
plt.xlim(0,len(ToF_values)+1)
plt.xticks([1,10,20,30,40,50,60,70,80,90], [1,10,20,30,40,50,60,70,80,90])
plt.yscale('asinh')
plt.legend(fontsize=8)
plt.ylim(-100,10000)
plt.savefig(f'Figures/traceBackXGLOs/ageDifference_bothMethods_log.pdf', dpi=200)
plt.show()


#%%

# also create statistics from age-ToF distributions
# also, use 100 Myr as a cutoff to limit the long post-birth ejection tail,
# get a more specific error around the main peak
ae_ageDiff, loce_ageDiff, scalee_ageDiff = stats.skewnorm.fit(age_y_diff[np.where(age_y_diff < 100)[0]])
oneSigmaFraction = 0.6826894921
twoSigmaFraction = 0.9544997361
threeSigmaFraction = 0.9973002039
sigmas = np.array([oneSigmaFraction, twoSigmaFraction, threeSigmaFraction])
lowerErr = 0.5-(sigmas[0]/2)
upperErr = 0.5+(sigmas[0]/2)
ageDiff_skewNormErrors = stats.skewnorm.ppf([lowerErr, upperErr], ae_ageDiff, loce_ageDiff, scalee_ageDiff)

# now determine age and uncertainty based on this fit
probAgeDiff = stats.skewnorm.median(ae_ageDiff, loce_ageDiff, scalee_ageDiff)
ageDiffErr = np.abs(np.array(ageDiff_skewNormErrors) - probAgeDiff)

print(f'age-ToF: {round(probAgeDiff,3)} +{round(ageDiffErr[1],3)} -{round(ageDiffErr[0],3)} Myr')
plt.hist(age_y_diff, bins=range(-70,190,5))
plt.text(40,8,f'age-ToF: {round(probAgeDiff,3)} +{round(ageDiffErr[1],3)} -{round(ageDiffErr[0],3)} Myr', fontsize=8)
plt.axvline(probAgeDiff, color='k', linestyle='dashed')
plt.axvline(-ageDiffErr[0], color='k', linestyle=':')
plt.axvline(ageDiffErr[1], color='k', linestyle=':')
plt.ylabel('age - ToF [Myr]')
plt.savefig(f'Figures/traceBackXGLOs/ageDifference_hist.pdf', dpi=200)
plt.show()

#%%

# colormap for age difference:
# under and over 0
ageCmap_under = mpl.colors.ListedColormap(['#ff8080', '#ff8080', '#ff8080', '#b647a7', '#9123b4'])(np.linspace(0,1,128))
ageCmap_over = mpl.colors.ListedColormap(['#236db4', '#4580ab', '#7fcc7f', '#7fcc7f', '#7fcc7f', '#7fcc7f', '#7fcc7f', '#7fcc7f', '#7fcc7f', '#7fcc7f'])(np.linspace(0,1,128))
# combine
colors = np.vstack((ageCmap_under, ageCmap_over))
# make map
ageCmap = mpl.colors.LinearSegmentedColormap.from_list('ageCmap', colors)
# add thing for if star is over max
ageCmap.set_over('k')
ageNorm = TwoSlopeNorm(vmin=-50, vcenter=0, vmax=100)


#%%

#plt.title(f'All XGLO ejection locations, t=0 Myr')

# make circles
radii_C = [3,8,20]
for i in range(len(radii_C)):
    circ_x = np.sin(np.linspace(0, 2*np.pi,360)) * radii_C[i]
    circ_y = np.cos(np.linspace(0, 2*np.pi,360)) * radii_C[i]
    plt.plot(circ_x, circ_y, color='k', linewidth=1, linestyle='--')

# use time to esitmate the change in spiral arms
ToF_arm_x = []
ToF_arm_y = []

arm_pos = []
arm_vel = []

for k in range(len(gal_arms_R2019)):
    arm_x, arm_y = getArmPositions(gal_arms_R2019[k], 1000, modelToUse='R2019')
    arm_z = np.zeros(len(arm_x))
    
    # add smei-transparent lines for where spiral arms are now
    #ax.plot(arm_x-8, arm_y, np.zeros(len(arm_x)), c='k', linewidth=0.4, zorder=5)#, alpha=0.1)
    # give arms circular speeds, to simulate how these moved back in time
    # DO NOT use / 1000 here, VALUES ARE ALREADY IN KPC, NOT PC LIKE STARS ARE
    R_kpc = (((((arm_x-8)))**2 + (arm_y)**2)**0.5)
    v_c = vcirc(MWPotential2014, R_kpc/8) * 220 / vcirc(MWPotential2014, 8/8)
    arm_theta = np.arctan2(arm_y, arm_x-8) - (np.pi/2)
    # go from km/s to m/s
    arm_v_x = v_c * np.cos(arm_theta) * 1000
    arm_v_y = v_c * np.sin(arm_theta) * 1000
    arm_v_z = np.zeros(len(arm_v_x))
    arm_pos.append(np.array([(arm_x-8)*1000*pc_to_m, arm_y*1000*pc_to_m, arm_z]))
    arm_vel.append(np.array([arm_v_x, arm_v_y, arm_v_z]))

for i in range(len(arm_pos)):
    # use ToF in seconds, arm positions in meters, and v in m/s
    arm_pos[i], arm_vel[i] = arm_pos[i], arm_vel[i]
    # save arm data for later use in 2D figures
    ToF_arm_x.append(arm_pos[i][0])
    ToF_arm_y.append(arm_pos[i][1])

for i in range(len(ToF_arm_x)):
    # plot, and correctly transform from meters to kpc
    # and an opaque traced back arm configuration,
    plt.plot(ToF_arm_x[i]/(pc_to_m*1000), ToF_arm_y[i]/(pc_to_m*1000), c='purple', linewidth=0.8, zorder=2)

# now plot all ejection origins
sc = plt.scatter(origin_pos[:,0]/(pc_to_m*1000), origin_pos[:,1]/(pc_to_m*1000), s=20, c=age_y_diff, cmap=ageCmap, norm=ageNorm, edgecolor='k', linewidth=0.4)
cb = plt.colorbar(label='age - ToF [Myr]', extend='max', pad=0)
cb.ax.set_yscale('linear')

# Sgr A*
plt.scatter(0,0, c='k')

# ticks
plt.xticks(np.linspace(-50,50,21).astype(int), np.linspace(-50,50,21).astype(int))
plt.yticks(np.linspace(-50,50,21).astype(int), np.linspace(-50,50,21).astype(int))

plt.xlim(-20,10)
plt.ylim(-15,15)
plt.xlabel(r'X$_{GP}$ [kpc]')
plt.ylabel(r'Y$_{GP}$ [kpc]')
plt.gca().set_aspect('equal')
plt.minorticks_on()
plt.grid()
if XGLO_fileName == 'XGLOs_details_uncorrected':
    plt.savefig(f'Figures/traceBackXGLOs/all_XGLO_origins_now_uncorrected.pdf',bbox_inches='tight', dpi=300)
else:
    plt.savefig(f'Figures/traceBackXGLOs/all_XGLO_origins_now.pdf',bbox_inches='tight', dpi=300)
plt.show()


#%%

# now that these ages have been compared, find out where the outliers are using the HRD
# get data and info to recreate HRD just like the previous script
# get G, G_RP and G_BP magnitudes
gaiaText = []
for i in range(len(XGLO_GAIA)):
    gaiaText.append(np.where(updatedNames == XGLO_GAIA[i])[0][0])
gaiaText = np.array(gaiaText)
#print(gaiaText)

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



# before plotting, correct Gaia photometry for reddening using AV

# get correction values from paper
k_G = 0.789
k_G_err = 0.05
k_GBP = 1.002
k_GBP_err = 0.007
k_GRP = 0.589
k_GRP_err = 0.004

# correct the photometric measurements and errors
A_G = k_G * XGLO_AV
A_G_err = ((k_G_err/k_G)**2 + (XGLO_AV_e/XGLO_AV)**2)**0.5 * A_G
A_GBP = k_GBP * XGLO_AV
A_GBP_err = ((k_GBP_err/k_G)**2 + (XGLO_AV_e/XGLO_AV)**2)**0.5 * A_G
A_GRP = k_GRP * XGLO_AV
A_GRP_err = ((k_GRP_err/k_G)**2 + (XGLO_AV_e/XGLO_AV)**2)**0.5 * A_G

# now with these determined, correct the measured photometric data with these extinctions
# reddening = observed - intrinsic  ==>  intrinsic = observed - reddening

# BP and RP is easy, just use the above formula;
GBP_corr = updatedGmag_BP[gaiaText] - A_GBP
GBP_corr_err = (updatedGmag_BP_err[gaiaText]**2 + A_GBP_err**2)**0.5
GRP_corr = updatedGmag_RP[gaiaText] - A_GRP
GRP_corr_err = (updatedGmag_RP_err[gaiaText]**2 + A_GRP_err**2)**0.5


# for G, as the extinction is in magnitudes, we can just subtract it linearly
# independant of apparent or absolute magnitude
G_ABS_corr = updatedGmag_ABS[gaiaText] - A_G
G_ABS_corr_err = (updatedGmag_ABS_err[gaiaText]**2 + A_G_err**2)**0.5

# now also redo color
Gcolor_corr = GBP_corr - GRP_corr
Gcolor_corr_err = (GBP_corr_err**2 + GRP_corr_err**2)**0.5




def changeExtinctionType(methodString):
    # if I choose the 2MASS method:
    if methodString == '2MASS':
        AVs = XGLO_AV
        sAVs = XGLO_AV_e
    
    # if I choose the dustmap extinction method:
    else:
        AVs = XGLO_AV_dustmap
        sAVs = XGLO_AV_dustmap_e
    return AVs, sAVs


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
    GBP_corr = updatedGmag_BP[gaiaText] - A_GBP
    GBP_corr_err = (updatedGmag_BP_err[gaiaText]**2 + A_GBP_err**2)**0.5
    GRP_corr = updatedGmag_RP[gaiaText] - A_GRP
    GRP_corr_err = (updatedGmag_RP_err[gaiaText]**2 + A_GRP_err**2)**0.5


    # for G, as the extinction is in magnitudes, we can just subtract it linearly
    # independant of apparent or absolute magnitude
    G_ABS_corr = updatedGmag_ABS[gaiaText] - A_G
    G_ABS_corr_err = (updatedGmag_ABS_err[gaiaText]**2 + A_G_err**2)**0.5

    # now also redo color
    Gcolor_corr = GBP_corr - GRP_corr
    Gcolor_corr_err = (GBP_corr_err**2 + GRP_corr_err**2)**0.5
    
    return G_ABS_corr, G_ABS_corr_err, Gcolor_corr, Gcolor_corr_err


AVs, sAVs = changeExtinctionType(chosenExtinctionMethod)
#AVs, sAVs = changeExtinctionType('2MASS')
G_ABS_corr, G_ABS_corr_err, Gcolor_corr, Gcolor_corr_err = getCorrectedMagnitudes(AVs, sAVs)

#%%

#"""
# choose which to plot - corrected or uncorrected
if XGLO_fileName == 'XGLOs_details_uncorrected':
    # uncorrected color-magnitude HRD
    chosen_color = Gcolor[gaiaText]
    chosen_G_ABS = updatedGmag_ABS[gaiaText]
    chosen_color_err = Gcolor_err[gaiaText]
    chosen_G_ABS_err = updatedGmag_ABS_err[gaiaText]
else:
    # corrected color-magnitude HRD
    # already sorted to only contain the 90 XGLOs
    AVs, sAVs = changeExtinctionType(chosenExtinctionMethod)
    G_ABS_corr, G_ABS_corr_err, Gcolor_corr, Gcolor_corr_err = getCorrectedMagnitudes(AVs, sAVs)
    chosen_color = Gcolor_corr
    chosen_G_ABS = G_ABS_corr
    chosen_color_err = Gcolor_corr_err
    chosen_G_ABS_err = G_ABS_corr_err
#"""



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


fig, ax = plt.subplots()
#plt.subplots_adjust(top=0.2)
# make gaia HRD, and plot found OB stars on top
#plt.title(f'XGLO HRD with age')
# make custom dots for legend use only
plt.scatter(-3,0, c='m', label='ALS III stars', s=5)
plt.scatter(-3,0, c='yellow', edgecolor='k', linewidth=0.1, label='XGLOs', s=5)
plt.plot([-3,-3], [0,0], c='r', label='Isochrones', linewidth=1, linestyle='--')
plt.xlim(-1.5,5.4)
plt.ylim(14,-9.1)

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
plt.scatter(chosen_color, chosen_G_ABS, edgecolor='k', linewidth=0.5, s=10, c=age_y_diff, cmap=ageCmap, norm=ageNorm, zorder=120)
cb = plt.colorbar(label='age difference [Myr]', extend='max', pad=0)
cb.ax.set_yscale('linear')
plt.errorbar(chosen_color, chosen_G_ABS, xerr=chosen_color_err, yerr=chosen_G_ABS_err, c='k', fmt='o', markersize=0, capsize=0.5, capthick=0.5, elinewidth=0.5, zorder=110)

#plt.scatter(Gcolor, updatedGmag_ABS, s=1, edgecolor='k', linewidth=0.1, c='k', cmap='plasma', vmin=0, vmax=6)
#plt.errorbar(topGcolor, topG, xerr=topGcolor_err, yerr=topG_err, c='k', fmt='o', markersize=0, capsize=0.5, capthick=0.5, elinewidth=0.5, zorder=50)
#plt.scatter(topGcolor, topG, c=np.array(AVs[gaiaText]), vmin=0, vmax=6, s=0.42, linewidth=0.001)
#for i in range(len(gaiaNames)):
#    plt.text(topGcolor[i], topG[i], f'   {distLabel} = {round(z_names[i]/1000, 3)}kpc, {errLabel} = {round(gaiaErr[i])}', c='w', fontsize=4)



# evo:
#"""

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
    if len(i) == 35:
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
                if float(cleanLine[23]) > 4:
                    PARSECdata.append(np.array(cleanLine, dtype=float))

    # now add that entire datafile to the full dataset array
    fullPARSECdataset.append(PARSECdata)
    
    # also get the mass of the current file and store that for later use
    fullPARSECdatasetMasses.append(float(i[24:-4]))
    #print(PARSECdata[0])
    #print(len(PARSECdata))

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




track_MGs = []
track_colors = []



main_sequence_mass = [1,2,3,4,5,6,7]
main_sequence_age_ZAMS = np.array([1.65, 1, 0.55, 0.2, -0.05, -0.25, -0.42]) + 6
main_sequence_age_TAMS = np.array([3.95, 2.95, 2.45, 2.12, 1.85, 1.7, 1.55]) + 6

# for plotting the HRD, both all and XGLO highlighted ones, get isochrones to plot for B type stars
# as well as evolutionary tracks, and also get solar radii as dotted lines in there
HRD_ISO_file = 'PARSEC_CMD_isochrone_data/test_logt_1Myr_to_5Gyr_variable_step.txt'
HRD_ISO_colors = ['#6a005f','#0900ff','#02ff00','#ff8a00','#ff0000','#930000']
HRD_iso_data = readOutCMDfile(HRD_ISO_file)

"""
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

#"""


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
        ISO_G[i].append(float(HRD_iso_data[i][j][28]))
        ISO_color[i].append(float(HRD_iso_data[i][j][29]) - float(HRD_iso_data[i][j][30]))



# isochrones:
#"""
for i in range(len(ISO_G)):
    # all isochrones above 10^8 yr have a weird datapoint at the end,
    # so just remove it
    #if ISO_log_age[i] > 8:
    #    ISO_color[i].pop(-1)
    #    ISO_G[i].pop(-1)
    colorValue = f'{int(np.round(9 * (i/len(ISO_G))))}'
    ageColor = colorValue + colorValue
    ax.plot(ISO_color[i], ISO_G[i], linewidth=0.8, c=f'r', linestyle='--', zorder=10)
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

#"""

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
if XGLO_fileName == 'XGLOs_details_uncorrected':
    plt.savefig(f'Figures/traceBackXGLOs/HRD_and_ageDifference_uncorrected.pdf', bbox_inches='tight', dpi=400)
else:
    plt.savefig(f'Figures/traceBackXGLOs/HRD_and_ageDifference.pdf', bbox_inches='tight', dpi=400)
plt.show()


#%%

# also make plots comparing age estimate to other things like luminosity and stuff

#chosen_color, chosen_G_ABS, xerr=chosen_color_err, yerr=chosen_G_ABS_err

# compare to (corrected) BP-RP color
plt.errorbar(XGLO_true_age, chosen_color, xerr=[XGLO_true_age_emin, XGLO_true_age_eplus], yerr=chosen_color_err, c='k', fmt='o', markersize=0, capsize=0.25, capthick=0.25, elinewidth=0.25, zorder=3)
sc = plt.scatter(XGLO_true_age, chosen_color, s=15, c=SpecValues, cmap=specCmap, edgecolor='k', linewidth=1, zorder=7)
cbar = plt.colorbar(sc, ticks=np.linspace(0.5,len(SpecIDs)-1.5,len(SpecIDs)), pad=0.0, label='Spectral Type')
cbar.ax.set_yticklabels(SpecIDs)
plt.ylim(-2,1)
plt.xlim(-10,300)
plt.xlabel('Isochrone age [log10(t/Myr)]')
plt.ylabel(r'G$_{BP}$ - G$_{RP}$ [mag]')
if XGLO_fileName == 'XGLOs_details_uncorrected':
    plt.savefig(f'Figures/traceBackXGLOs/age_color_comparison_uncorrected.pdf', bbox_inches='tight', dpi=400)
else:
    plt.savefig(f'Figures/traceBackXGLOs/age_color_comparison.pdf', bbox_inches='tight', dpi=400)
plt.show()


# compare to (corrected) abs mag G band
plt.errorbar(XGLO_true_age, chosen_G_ABS, xerr=[XGLO_true_age_emin, XGLO_true_age_eplus], yerr=chosen_G_ABS_err, c='k', fmt='o', markersize=0, capsize=0.25, capthick=0.25, elinewidth=0.25, zorder=3)
sc = plt.scatter(XGLO_true_age, chosen_G_ABS, s=15, c=SpecValues, cmap=specCmap, edgecolor='k', linewidth=1, zorder=7)
cbar = plt.colorbar(sc, ticks=np.linspace(0.5,len(SpecIDs)-1.5,len(SpecIDs)), pad=0.0, label='Spectral Type')
cbar.ax.set_yticklabels(SpecIDs)
plt.xlim(-10,300)
plt.ylim(2,-12)
plt.ylabel(r'M$_G$ [mag]')
plt.xlabel('Isochrone age [log10(t/Myr)]')
if XGLO_fileName == 'XGLOs_details_uncorrected':
    plt.savefig(f'Figures/traceBackXGLOs/age_absG_comparison_uncorrected.pdf', bbox_inches='tight', dpi=400)
else:
    plt.savefig(f'Figures/traceBackXGLOs/age_absG_comparison.pdf', bbox_inches='tight', dpi=400)
plt.show()

# compare to combined (corrected) abs mag G band and color
plt.errorbar(XGLO_true_age, chosen_G_ABS+chosen_color, xerr=[XGLO_true_age_emin, XGLO_true_age_eplus], yerr=((chosen_G_ABS_err)**2+(chosen_color_err)**2)**0.5, c='k', fmt='o', markersize=0, capsize=0.25, capthick=0.25, elinewidth=0.25, zorder=3)
sc = plt.scatter(XGLO_true_age, chosen_G_ABS+chosen_color, s=15, c=SpecValues, cmap=specCmap, edgecolor='k', linewidth=1, zorder=7)
cbar = plt.colorbar(sc, ticks=np.linspace(0.5,len(SpecIDs)-1.5,len(SpecIDs)), pad=0.0, label='Spectral Type')
cbar.ax.set_yticklabels(SpecIDs)
plt.xlim(-10,300)
plt.ylim(2,-12)
plt.ylabel(r'M$_G$ + G$_{BP}$ - G$_{RP}$ [mag]')
plt.xlabel('Isochrone age [log10(t/Myr)]')
if XGLO_fileName == 'XGLOs_details_uncorrected':
    plt.savefig(f'Figures/traceBackXGLOs/age_absG_comparison_uncorrected.pdf', bbox_inches='tight', dpi=400)
else:
    plt.savefig(f'Figures/traceBackXGLOs/age_absG_comparison.pdf', bbox_inches='tight', dpi=400)
plt.show()

# compare to spectral age
plt.errorbar(XGLO_true_age, SpecValues, xerr=[XGLO_true_age_emin, XGLO_true_age_eplus], c='k', fmt='o', markersize=0, capsize=0.25, capthick=0.25, elinewidth=0.25, zorder=3)
sc = plt.scatter(XGLO_true_age, SpecValues, s=15, c=SpecValues, cmap=specCmap, edgecolor='k', linewidth=1, zorder=7)
cbar = plt.colorbar(sc, ticks=np.linspace(0.5,len(SpecIDs)-1.5,len(SpecIDs)), pad=0.0)
cbar.ax.set_yticklabels(SpecIDs)
plt.xlim(-10,300)
#plt.ylim(2,-12)
plt.yticks([])
plt.ylabel('Spectral Type')
plt.xlabel('Isochrone age [log10(t/Myr)]')
if XGLO_fileName == 'XGLOs_details_uncorrected':
    plt.savefig(f'Figures/traceBackXGLOs/age_SpT_comparison_uncorrected.pdf', bbox_inches='tight', dpi=400)
else:
    plt.savefig(f'Figures/traceBackXGLOs/age_SpT_comparison.pdf', bbox_inches='tight', dpi=400)
plt.show()


#%%

# get an array of max ages from their masses to use in the following plots
# made from the mass-luminosity relation
m_nuc = np.linspace(1,100,100)
t_nuc = 10**4 * m_nuc**(-2.5) # is in Myr, normal formula is in yr, with 10^10

main_sequence_mass = [1,2,3,4,5,6,7]
main_sequence_age_ZAMS_graph = 10**np.array([1.65, 1, 0.55, 0.2, -0.05, -0.25, -0.42])
main_sequence_age_TAMS_graph = 10**np.array([3.95, 2.95, 2.45, 2.12, 1.85, 1.7, 1.55])

# and also add ms times from another paper, 
# https://doi.org/10.1093/mnras/stag1854
# Byrne, C. M., Stanway, E. R. \& Eldridge J. J. 2026, MNRAS, stag1854

# these are manually taken from Figure 12, bottom panel
# one can use the equation in A3, but this gives t_BGB, beginning of the gient branch, not t_MS
# this requires an extra correction from Hurley et al. (2000),
# Hurley J. R., Pols O. R. \& Tout C. A., 2000, MNRAS, 315, 543
# and for the purposes of current use this is more time inefficient than manually finding datapoints
ms_mass_BSE = [1, 2, 3, 4, 5, 6, 7, 10, 15, 20, 25, 30, 35, 40, 45, 50, 60, 70, 80, 90, 100]
ms_age_BSE = 10**(np.array([10, 9.31, 8.91, 8.65, 8.45, 8.30, 8.18, 7.80, 7.38, 7.10, 6.94, 6.83, 6.78, 6.75, 6.70, 6.66, 6.55, 6.50, 6.47, 6.44, 6.42]) - 6)

#plt.plot(main_sequence_age_ZAMS_graph, main_sequence_mass, color='k', linestyle='--')
#plt.plot(main_sequence_age_TAMS_graph, main_sequence_mass, color='k', linestyle=':')
#plt.plot(ms_age_BSE, ms_mass_BSE, color='g', linestyle='--')
#plt.plot(t_nuc, m_nuc, linestyle='dashed', color='r', linewidth=2)
#plt.xlim(-3,100)
#plt.ylim(-3,40)
#plt.ylabel(r'Mass [M$_{\odot}$]')
#plt.xlabel('Isochrone age [log10(t/Myr)]')
#plt.show()


# also add data for X_C = 0.5, and possibly 0.25 and 0.75, or another value, maybe log scale (0.1, 0.01, etc.)
# now do the same for MIST tracks, which ive finally found in GAIA bands
MIST_path = 'MIST_theory_tracks_vvcrit_0o4'

MIST_fileArray = os.listdir(f'{MIST_path}')
# filter so that it only returns the masses
MIST_massArray = [int(element[:4])/10 for element in MIST_fileArray]

MIST_mass = []
MIST_tracks_X_C = []
MIST_tracks_age = []

#X_C_values = [0.99, 0.75, 0.5, 0.1, 0.01, 0.001, 10**(-12)]
X_C_values = [0.99, 0.71335, 0.713, 0.7, 0.6, 0.3, 10**(-12)]

# loop over all files, only adding data from the correct masses
#print(MIST_massArray)
for X_C_value in range(len(X_C_values)):
    for i in range(len(MIST_fileArray)):
        MIST_mass.append([])
        MIST_tracks_X_C.append([])
        MIST_tracks_age.append([])
        with open(f'{MIST_path}/{MIST_fileArray[i]}', 'r') as file:
            for line in file:
                # convert one long line of strings into an array of space seperated elements
                dataLine = line.split(' ')
                # remove \n
                dataLine[-1] = dataLine[-1][:-1]
                # remove '' elements
                dataLine = list(filter(None, dataLine))
                
                #print(dataLine)
        
                # skip all lines that start with #, is header
                # the rest is data, so store G and color to plot in HRD
                if dataLine[0][0] != '#':
                    # and quit the current file and save mass, X_C and age when X_C (h1) reaches 10^-12
                    if float(dataLine[89]) <= X_C_values[X_C_value]:
                        # save initial mass from MIST_massArray rather than current mass from dataLine[1]
                        MIST_mass[X_C_value].append(float(MIST_massArray[i]))
                        MIST_tracks_X_C[X_C_value].append(float(dataLine[89]))
                        MIST_tracks_age[X_C_value].append(float(dataLine[0])/(10**6))
                        break
# now that magnitudes for a single mass track have been saved, add this entire thing to the main
# array, to keep the same array hierarchy as other tracks, easier to deal with later

# and the time when helium burning starts
MIST_mass_He = []
MIST_tracks_He = []
MIST_tracks_age_He = []

for i in range(len(MIST_fileArray)):
    with open(f'{MIST_path}/{MIST_fileArray[i]}', 'r') as file:
        #print(f'{MIST_fileArray[i]}')
        for line in file:
            # convert one long line of strings into an array of space seperated elements
            dataLine = line.split(' ')
            # remove \n
            dataLine[-1] = dataLine[-1][:-1]
            # remove '' elements
            dataLine = list(filter(None, dataLine))
            
            #print(dataLine)
    
            # skip all lines that start with #, is header
            # the rest is data, so store G and color to plot in HRD
            if dataLine[0][0] != '#':
                # and quit the current file and save mass, X_C and age when helium 4 is depleted (< 10^-12)
                if float(dataLine[92]) <= 10**(-12):
                    # save initial mass from MIST_massArray rather than current mass from dataLine[1]
                    MIST_mass_He.append(float(MIST_massArray[i]))
                    MIST_tracks_He.append(float(dataLine[92]))
                    MIST_tracks_age_He.append(float(dataLine[0])/(10**6))
                    #print('stop', dataLine[92], float(dataLine[0])/(10**6))
                    break
# now test

#print(MIST_tracks_age_He, len(MIST_tracks_age_He))

# IMPORTANT:
# I have saved the masses at which criteria meet, but this is ultimately not what we want,
# because the mass can decrease for heavy stars due to mass loss, so instead use the initial mass for the y axis

for i in range(len(X_C_values)):
    plt.plot(MIST_tracks_age[i], MIST_mass[i], label=f'X_C={X_C_values[i]}')

plt.plot(MIST_tracks_age_He, MIST_mass_He, label=f'Core helium depletion')

plt.plot(t_nuc, m_nuc, linestyle='dashed', color='k', linewidth=2, zorder=10)
plt.text(40,10, r'$\tau_{nuc.}$ $\simeq$ 10$^{10}$ $M^{-2.5}$ yr')

plt.plot(main_sequence_age_ZAMS_graph, main_sequence_mass, color='r', linestyle='--', zorder=10)
plt.text(2, 2, r'ZAMS$^{(a)}$', color='r')
plt.plot(main_sequence_age_TAMS_graph, main_sequence_mass, color='r', linestyle='--', zorder=10)
plt.text(65, 2.6, r'TAMS$^{(a)}$, X$_{C}=10^{-3}$', color='r', zorder=20)

plt.plot(ms_age_BSE, ms_mass_BSE, color='g', linestyle='--', zorder=10)
plt.text(5, 50, r't$_{MS}$$^{(b)}$, X$_{C}=10^{-12}$', color='g')

plt.xlim(1,1000)
plt.ylim(1.6,100)
plt.yscale('log')
plt.xscale('log')
plt.legend(fontsize=6)
plt.show()


#%%


# compare to mass estimate also from isochrone fitting
plt.errorbar(XGLO_true_age, XGLO_mass, xerr=[XGLO_true_age_emin, XGLO_true_age_eplus], yerr=[XGLO_mass_emin, XGLO_mass_eplus], c='k', fmt='o', markersize=0, capsize=0.25, capthick=0.25, elinewidth=0.25, zorder=3, alpha=0.3)
sc = plt.scatter(XGLO_true_age, XGLO_mass, s=15, c=SpecValues, cmap=specCmap, edgecolor='k', linewidth=1, zorder=7)
cbar = plt.colorbar(sc, ticks=np.linspace(0.5,len(SpecIDs)-1.5,len(SpecIDs)), pad=0.0)
cbar.ax.set_yticklabels(SpecIDs)
# add the t_nuc age line
plt.plot(t_nuc, m_nuc, linestyle='dashed', color='k', linewidth=2, zorder=10)
plt.text(40,10, r'$\tau_{nuc.}$ $\simeq$ 10$^{10}$ $M^{-2.5}$ yr', zorder=20)

plt.plot(main_sequence_age_ZAMS_graph, main_sequence_mass, color='r', linestyle='--', zorder=10)
plt.text(20, -1.3, r'ZAMS$^{(a)}$', color='r')
plt.plot(main_sequence_age_TAMS_graph, main_sequence_mass, color='r', linestyle='--', zorder=10)
plt.text(65, 1.6, r'TAMS$^{(a)}$, X$_{C}=10^{-3}$', color='r')

plt.plot(ms_age_BSE, ms_mass_BSE, color='g', linestyle='--', zorder=10)
plt.text(22, 18, r't$_{MS}$$^{(b)}$, X$_{C}=10^{-12}$', color='g')

for i in range(len(X_C_values)):
    plt.plot(MIST_tracks_age[i], MIST_mass[i], color='k', linestyle=':')

plt.plot(MIST_tracks_age_He, MIST_mass_He, color='purple')
plt.text(20, 13, 'Core helium depletion', color='purple', fontsize=7)

plt.xlim(-3,100)
plt.ylim(-3,40)
plt.ylabel(r'Mass [M$_{\odot}$]')
plt.xlabel('Isochrone age [log10(t/Myr)]')
if XGLO_fileName == 'XGLOs_details_uncorrected':
    plt.savefig(f'Figures/traceBackXGLOs/age_mass_comparison_uncorrected.pdf', bbox_inches='tight', dpi=400)
else:
    plt.savefig(f'Figures/traceBackXGLOs/age_mass_comparison.pdf', bbox_inches='tight', dpi=400)
plt.show()

# and in log scale
# add mass lines, 2.1 Msol, 8 Msol and 16 Msol
plt.hlines([2.1, 8, 16], xmin=0.01, xmax=1000, linestyle='--', linewidth=1, color='k')

plt.errorbar(XGLO_true_age, XGLO_mass, xerr=[XGLO_true_age_emin, XGLO_true_age_eplus], yerr=[XGLO_mass_emin, XGLO_mass_eplus], c='k', fmt='o', markersize=0, capsize=0.25, capthick=0.25, elinewidth=0.25, zorder=3, alpha=0.3)
sc = plt.scatter(XGLO_true_age, XGLO_mass, s=15, c=SpecValues, cmap=specCmap, edgecolor='k', linewidth=1, zorder=7)
cbar = plt.colorbar(sc, ticks=np.linspace(0.5,len(SpecIDs)-1.5,len(SpecIDs)), pad=0.0)
cbar.ax.set_yticklabels(SpecIDs)
# add the t_nuc age line
#plt.plot(t_nuc, m_nuc, linestyle='dashed', color='k', linewidth=2, zorder=10)
#plt.text(40,10, r'$\tau_{nuc.}$ $\simeq$ 10$^{10}$ $M^{-2.5}$ yr')

plt.plot(main_sequence_age_ZAMS_graph, main_sequence_mass, color='r', linestyle='--', zorder=10)
plt.text(2, 2, r'ZAMS$^{(a)}$', color='r')
plt.plot(main_sequence_age_TAMS_graph, main_sequence_mass, color='r', linestyle='--', zorder=10)
plt.text(100, 2.3, r'TAMS$^{(a)}$', color='r', zorder=20)

plt.plot(ms_age_BSE, ms_mass_BSE, color='g', linestyle='--', zorder=10)
plt.text(5, 50, r't$_{MS}$$^{(b)}$', color='g')

X_C_txt_x = [0.15, 0.11, 0.15, 0.32, 0.27, 1, 6]
X_C_txt_y = [1.8, 4, 10, 20, 50, 40, 40]
for i in range(len(X_C_values)):
    plt.plot(MIST_tracks_age[i], MIST_mass[i], color='k', linestyle=':')
    plt.text(X_C_txt_x[i], X_C_txt_y[i], rf'X$_{{C}}$ = {X_C_values[i]}', fontsize=8, zorder=20)

plt.plot(MIST_tracks_age_He, MIST_mass_He, color='purple')
plt.text(70, 7, 'Core helium depletion', color='purple', fontsize=7)

plt.xlim(0.1,1000)
plt.ylim(1.6,100)
plt.yscale('log')
plt.xscale('log')
plt.ylabel(r'Mass [M$_{\odot}$]')
plt.xlabel('Isochrone age [log10(t/Myr)]')
if XGLO_fileName == 'XGLOs_details_uncorrected':
    plt.savefig(f'Figures/traceBackXGLOs/age_mass_comparison_log_uncorrected.pdf', bbox_inches='tight', dpi=400)
else:
    plt.savefig(f'Figures/traceBackXGLOs/age_mass_comparison_log.pdf', bbox_inches='tight', dpi=400)
plt.show()

# text for caption could be something like
"""
The distribution of XGLO mass and age estimates from single star isochrone fitting.
Lines included are the theoretical nuclear timescale t_nuc (black line),
ZAMS and TAMS ages from Marques et al. (2008) (a) (red lines), t_MS age from Byrne et al. (2026) (b) (green line),
both at stellar metallicity, with the biggest difference being Marques et al. (2008) sets TAMS at X_C = 0.01 pm 0.0001,
and Byrne et al. (2026) sets t_MS at X_C = 10^-12, which creates a difference in terminal ages.
What can be seen is that more massive stars are closer to TAMS than less massive stars, with a higher decrease in X_C
and all are within ZAMS and t_MS, with some about to enter the Hertzsprung gap.
"""


#%%
#Isolated Neutron Stars Above Native Environments = INSANE
#%%

#%%


# also make a figure where extinction is set out against age-ToF, to see what over or undercorrecction may cause
plt.errorbar(age_y_diff, XGLO_AV, xerr=[age_y_diff_err_min, age_y_diff_err_plus], yerr=XGLO_AV_e, c='k', fmt='o', markersize=0, capsize=0.5, capthick=0.5, elinewidth=0.5)
sc = plt.scatter(age_y_diff, XGLO_AV, edgecolor='k', linewidth=0.5, s=10, c=SpecValues, cmap=specCmap, zorder=100)
cbar = plt.colorbar(sc, ticks=np.linspace(0.5,len(SpecIDs)-1.5,len(SpecIDs)), label='Spectral type', pad=0)
cbar.ax.set_yticklabels(SpecIDs)
plt.xlabel('age - ToF [Myr]')
plt.ylabel(r'$A_{V}$ [mag]')
plt.xlim(-70,100)
plt.ylim(-0.2,6.3)
plt.savefig('Figures/traceBackXGLOs/AV_over_ejAge.pdf', dpi=200)
plt.show()


#%%

# and a figure showing ejection speeds at their corresponding ejection radii
# also, for each r, at z=0, calculate the escape velocity
R_esc = np.linspace(0.01,70,7001)
v_esc = []
for i in range(len(R_esc)):
    # calculate the acceleration on a particle at the galactic plane
    a_plane = MW_PotentialAccel(np.array([R_esc[i]*(3.08567758128 * 10**19),0,0]), MWPotential2014, 8, 220)
    a_tot = (a_plane[0]**2 + a_plane[1]**2 + a_plane[2]**2)**0.5
    #v_esc.append((2)**0.5 * vcirc(MWPotential2014, R_esc[i]/8) * 220 / vcirc(MWPotential2014, 8/8))
    v_esc.append((np.abs(2*np.array(a_tot)*np.array(R_esc[i]*(3.08567758128 * 10**19))))**0.5/1000)

# also, make an exponential fitting the datapoints, findin a relation between R and ejection velocity
def stellarScaleHeight(z, S_0, H):
    return S_0 * np.exp(-z/H)

popt, pcov = curve_fit(stellarScaleHeight, r_ej, v_ejs)
perr = np.sqrt(np.diag(pcov))

plt.plot(R_esc, stellarScaleHeight(R_esc, *popt), label=f'{round(popt[0],2)} e^({round(popt[1],2)})')
plt.plot(R_esc, v_esc, color='k', linestyle='dashed', label='v$_{esc}$')
plt.errorbar(r_ej, v_ejs, xerr=[np.array(r_ej_err)[:,0], np.array(r_ej_err)[:,1]], yerr=[np.array(v_ejs_err)[:,0], np.array(v_ejs_err)[:,1]], c='k', fmt='o', markersize=0, capsize=0.5, capthick=0.5, elinewidth=0.5, zorder=3)
sc = plt.scatter(r_ej, v_ejs, s=15, c=SpecValues, cmap=specCmap, edgecolor='k', linewidth=1, zorder=7)
cbar = plt.colorbar(sc, ticks=np.linspace(0.5,len(SpecIDs)-1.5,len(SpecIDs)), pad=0.0)
cbar.ax.set_yticklabels(SpecIDs)
plt.ylabel('v$_{ej}$ [km/s]')
plt.xlabel(r'$r_{GC}$ [kpc]')
#plt.xscale('log')
#plt.yscale('log')
plt.xlim(0,16)
plt.ylim(0,500)
plt.legend()
plt.savefig('Figures/traceBackXGLOs/v_over_r.pdf', dpi=200)
plt.show()

#%%

#plt.title('XGLO Ejection Angles w.r.t. Galactic Plane')
plt.hist(ej_angles, bins=33, color='darkturquoise')
plt.hist(ej_angles, bins=33, histtype='step', color='k')
plt.xlabel(r'$\alpha_{ej, plane}$ [deg]')
plt.ylabel('XGLO count')
plt.savefig('Figures/traceBackXGLOs/eject_angles.pdf', dpi=200)
plt.show()

# and plots for ejection angles
plt.errorbar(ej_angles, r_ej, yerr=[np.array(r_ej_err)[:,0], np.array(r_ej_err)[:,1]], xerr=[np.array(ej_angles_err)[:,0], np.array(ej_angles_err)[:,1]], c='k', fmt='o', markersize=0, capsize=0.5, capthick=0.5, elinewidth=0.5, zorder=3)
plt.scatter(ej_angles, r_ej, s=15, c=age_y_diff, cmap=ageCmap, norm=ageNorm, edgecolor='k', linewidth=1, zorder=7)
plt.xlim(-92,92)
plt.ylim(-1,21)
plt.xlabel(r'$\alpha_{ej,\;plane}$ [deg]')
plt.ylabel(r'$r_{GC}$ [kpc]')
plt.savefig('Figures/traceBackXGLOs/r_eject_angles.pdf', dpi=200)
plt.show()

plt.errorbar(ej_angles, v_ejs, yerr=[np.array(v_ejs_err)[:,0], np.array(v_ejs_err)[:,1]], xerr=[np.array(ej_angles_err)[:,0], np.array(ej_angles_err)[:,1]], c='k', fmt='o', markersize=0, capsize=0.5, capthick=0.5, elinewidth=0.5, zorder=3)
plt.scatter(ej_angles, v_ejs, s=15, c=age_y_diff, cmap=ageCmap, norm=ageNorm, edgecolor='k', linewidth=1, zorder=7)
plt.xlim(-92,92)
plt.xlabel(r'$\alpha_{ej,\;plane}$ [deg]')
plt.ylabel(r'$v_{pec,ej}$ [km/s]')
plt.savefig('Figures/traceBackXGLOs/v_eject_angles.pdf', dpi=200)
plt.show()

# and in absolute values
plt.errorbar(np.abs(ej_angles), r_ej, yerr=[np.array(r_ej_err)[:,0], np.array(r_ej_err)[:,1]], xerr=[np.array(ej_angles_err)[:,0], np.array(ej_angles_err)[:,1]], c='k', fmt='o', markersize=0, capsize=0.5, capthick=0.5, elinewidth=0.5, zorder=3)
plt.scatter(np.abs(ej_angles), r_ej, s=15, c=age_y_diff, cmap=ageCmap, norm=ageNorm, edgecolor='k', linewidth=1, zorder=7)
plt.xlim(-2,92)
plt.ylim(-1,21)
plt.xlabel(r'$\alpha_{ej,\;plane}$ [deg]')
plt.ylabel(r'$r_{GC}$ [kpc]')
plt.savefig('Figures/traceBackXGLOs/r_eject_angles_ABS.pdf', dpi=200)
plt.show()

plt.errorbar(np.abs(ej_angles), v_ejs, yerr=[np.array(v_ejs_err)[:,0], np.array(v_ejs_err)[:,1]], xerr=[np.array(ej_angles_err)[:,0], np.array(ej_angles_err)[:,1]], c='k', fmt='o', markersize=0, capsize=0.5, capthick=0.5, elinewidth=0.5, zorder=3)
plt.scatter(np.abs(ej_angles), v_ejs, s=15, c=age_y_diff, cmap=ageCmap, norm=ageNorm, edgecolor='k', linewidth=1, zorder=7)
plt.xlim(-2,92)
plt.xlabel(r'$\alpha_{ej,\;plane}$ [deg]')
plt.ylabel(r'$v_{pec,ej}$ [km/s]')
plt.savefig('Figures/traceBackXGLOs/v_eject_angles_ABS.pdf', dpi=200)
plt.show()



#%%
#%%
#%%
#%%
#%%
#%%
#%%
#%%
#%%




# now for all XGLOs, create a single animation of the milky way and its rotation,
# and simulate the ejection of all XGLOs
# i.e. a movie starting back from ~100Myr ago, showing the solar location as well at the time,
# and the moving forward in time, and showing for eac XGLO their ejection
# and evolve their path over time, along with the rotation of the galaxy
# should look cool and awesome to have for the final presentation / EAS


# get the highest ToF, and add a few Myr, rounding to a whole tenfold
# (up to the next 10 or the one after maybe)
maxAge = (round(max(ToF_values) / 10) + 3) * 10
# and with this, determine how many frames the animation should be in total
framerate = 20 # [fps]
Myr_perSec = 2
frames_perMyr = framerate / Myr_perSec
trajTimestep = 1 / frames_perMyr # [Myr/frame]
amountOfFrames = int(maxAge * frames_perMyr)

timeStep = trajTimestep * (86700 * 365 * 1000000)

#print(amountOfFrames, frames_perMyr, trajTimestep)

# get all trajectories, and format then in a way each trajectory is sampled in Myr per frame
# i.e. for 10 fps, with 1 Myr per second, each trajectory should have 1 step/position per 0.1 Myr
# so total amount of steps would be ToF in Myr divided by trajTimestep

# get trajs
simTrajs = []
for i in tqdm(range(len(XGLO_GAIA))):
    # calculate nominal trajectory
    r_0 = 8000
    # and add rotational velocity back, as this is removed for peculiar velocities
    R_kpc = (((x_XGLO[i]-r_0)**2 + (y_XGLO[i])**2)**0.5)/1000
    v_c = vcirc(MWPotential2014, R_kpc/8) * 220 / vcirc(MWPotential2014, 8/8)
    XGLOs_theta = np.arctan2(y_XGLO[i], x_XGLO[i]-r_0) - (np.pi/2)
    v_x_rot = v_c * np.cos(XGLOs_theta)
    v_y_rot = v_c * np.sin(XGLOs_theta)
    
    # multiply by 1000, to go from the given km/s (both from csv and rotational model)
    # to the required m/s for simulations
    v_x = (XGLO_v_x[i] + v_x_rot) * 1000
    v_y = (XGLO_v_y[i] + v_y_rot) * 1000
    v_z = (XGLO_v_z[i]) * 1000
    
    # also do this for the errors, as this must also be transfomred from km/s to m/s
    v_x_e = [XGLO_v_x_e[0][i]*1000,XGLO_v_x_e[1][i]*1000]
    v_y_e = [XGLO_v_y_e[0][i]*1000,XGLO_v_y_e[1][i]*1000]
    v_z_e = [XGLO_v_z_e[0][i]*1000,XGLO_v_z_e[1][i]*1000]
    
    # calculate trajectory
    ToF, trajectory, speeds, boundnessCheck = XGLO_Tracing_3D(v_x, v_y, v_z, x_XGLO[i]-r_0, y_XGLO[i], z_XGLO[i])
    
    # now that the trajectory is known, use the ToF in Myr to determine in how many steps/indices
    # this trajectory should be drawn
    # convert ToF from s to Myr, and then find the amount of steps
    resampleSteps = int((ToF / (86700 * 365 * 1000000)) / trajTimestep)
    
    # resample the trajectory array
    resampledTraj = resamplePath(trajectory, resampleSteps)
    #print(f'from {len(trajectory)} to {len(resampledTraj)}, ToF {(ToF / (86700 * 365 * 1000000))} Myr')
    
    # after resampling, save trajectory in overarching array
    simTrajs.append(resampledTraj)


# make 1 animation of standard points, like an animation skeleton, to wrap the ESO image of the
# milky way onto, so that it can rotate along with the data
# this will be in 2D, after which we can rotate this to match the 3D plot (probably, test stuff)

#%%

# create 2D grid to use as skeleton for milky way image

r_grid = np.linspace(1,20,21)
phi_grid = np.linspace(0, 1.5*np.pi, 4)
grid_x = []
grid_y = []
grid_z = []
grid_pos = []
grid_vel = []

for i in range(len(phi_grid)):
    grid_x.append(np.sin(phi_grid[i]) * r_grid)
    grid_y.append(np.cos(phi_grid[i]) * r_grid)
    grid_z.append(np.cos(phi_grid[i]) * r_grid * 0)

grid_x = np.concatenate(grid_x)
grid_y = np.concatenate(grid_y)
grid_z = np.concatenate(grid_z)

# give appropriate circular velocities according to model
R_grid_kpc = ((np.array(grid_x)**2 + np.array(grid_y)**2)**0.5)
v_c = vcirc(MWPotential2014, R_grid_kpc/8) * 220 / vcirc(MWPotential2014, 8/8)
grid_theta = np.arctan2(grid_y, grid_x) - (np.pi/2)
# go from km/s to m/s
grid_v_x = v_c * np.cos(grid_theta) * 1000
grid_v_y = v_c * np.sin(grid_theta) * 1000
grid_v_z = grid_v_x * 0

grid_pos = (np.array([np.array(grid_x)*1000*pc_to_m, np.array(grid_y)*1000*pc_to_m, np.array(grid_z)]))
grid_vel = (np.array([grid_v_x, grid_v_y, grid_v_z]))

grid_pos = np.array(grid_pos)

plt.scatter((grid_pos)[0]/(1000*pc_to_m), (grid_pos)[1]/(1000*pc_to_m), c='purple', edgecolor='none', s=5, zorder=2)

radii_C = [3,8,20]
for i in range(len(radii_C)):
    circ_x = np.sin(np.linspace(0, 2*np.pi,360)) * radii_C[i]
    circ_y = np.cos(np.linspace(0, 2*np.pi,360)) * radii_C[i]
    circ_z = np.zeros(len(circ_x))
    plt.plot(circ_x, circ_y, color='k', linewidth=1, linestyle='--')
    
plt.text(20,20, f't: -{round(0, 3)} Myr', fontsize=8, backgroundcolor='white', horizontalalignment='right')
plt.xlim(-25,25)
plt.ylim(-25,25)
plt.gca().set_aspect('equal')
plt.grid()
plt.savefig(f'Figures/traceBackXGLOs/EjectionSim/2D skeleton/0000.pdf', dpi=200)
plt.show()

#print(grid_pos)

time = maxAge
frameNum = 0
while time > 0:
    
    # do a step
    time -= trajTimestep
    frameNum += 1
    grid_pos, grid_vel = ReverseTime(grid_pos, grid_vel, timeStep)

    grid_vel = grid_vel * -1

    plt.scatter((grid_pos)[0]/(1000*pc_to_m), (grid_pos)[1]/(1000*pc_to_m), c='purple', edgecolor='none', s=5, zorder=2)
    
    radii_C = [3,8,20]
    for i in range(len(radii_C)):
        circ_x = np.sin(np.linspace(0, 2*np.pi,360)) * radii_C[i]
        circ_y = np.cos(np.linspace(0, 2*np.pi,360)) * radii_C[i]
        circ_z = np.zeros(len(circ_x))
        plt.plot(circ_x, circ_y, color='k', linewidth=1, linestyle='--')
    
    plt.text(20,20, f't: -{round(maxAge - time, 3)} Myr', fontsize=8, backgroundcolor='white', horizontalalignment='right')
    plt.xlim(-25,25)
    plt.ylim(-25,25)
    plt.gca().set_aspect('equal')
    plt.grid()
    plt.savefig(f'Figures/traceBackXGLOs/EjectionSim/2D skeleton/{frameNum:04d}.png', dpi=200)
    plt.show()
    
    


#%%



# and also make two types of 3D modelled work, which shows the XGLOs and the sun, and ejection paths over time
# either ordered chronologically, or anti-chronologically (forward or backward in time)
# one is for anything above the plane, and one for anthing below the plane, which needs some alpha work
# as it cannot truly be seen through the disc, so it will look better


# begin at all current positions, and have trajectories of all XGLOs with the same timestep
# if they are not, resample so that they are
# and plot all current positions with white dots, a yellow odot for the sun (solar symbol) and yellow
# ejection trajectories to the plane, which is also now just the ESO image

# then for each timestep, go back in time and both rotate the plane the correct amount, and remove
# a value from all trajectory arrays, which makes all XGLOs take one step back in time, and take the
# new last index as current position (or first, depends on the structure of the traj array)

# when there is only 5 values left in the traj array, increase dot size, as if there is an explosion
# makes it visually easier to see when a star is ejected
# either this or post processing work, but this might work better or more effficiently

# when an array is empty, remove the subarray, so that we dont get index out of range errors


# when all that is done, keep going with rotation for a few Myr, so that when everything is reversed,
# i.e. moves forward in time, the animation begins with a few seconds of only rotatio
# before the first XGLO is ejected



def removeTrajElement(traj):
    """
    Takes a multidimensional array, and removes the first element of each.
    If this ends up being an empty subarray, it removes the entire subarray.
    """
    # remove first element from all arrays
    traj = [i[1:] for i in traj]
    # now if one subarray ends up being empty, remove that one entirely (no empty subarrays)
    # save all indices of empty subarrays
    emptyArrays = []
    for j in range(len(traj)):
        if len(traj[j]) == 0:
            emptyArrays.append(j)
            #print(emptyArrays)
    # now all empty subarrays are known, remove them at once (no pop issues)
    for i in reversed(emptyArrays):
        traj.pop(i)
    
    return traj


# establish the number for each frame to later use in sequencing
frameNum = 0

#"""
# first, make a rotation around Sgr A*, so that 3D paths can be visualised well
# do it for a fraction of total animation time, i.e. a fraction of the total amount of frames
rotationDuration = 10 # [s]
for frameIter in np.linspace(0,460, framerate*rotationDuration):

    fig = plt.figure(figsize=(8,6))
    ax = fig.add_subplot(111, projection='3d')
    # go through all trajectories, and plot a frame each x Myr
    # initial conditions
    # make circles
    radii_C = [3,8,20]
    for i in range(len(radii_C)):
        circ_x = np.sin(np.linspace(0, 2*np.pi,360)) * radii_C[i]
        circ_y = np.cos(np.linspace(0, 2*np.pi,360)) * radii_C[i]
        circ_z = np.zeros(len(circ_x))
        ax.plot(circ_x, circ_y, circ_z, color='k', linewidth=1, linestyle='--')
    
    # go through all XGLOs
    for i in range(len(simTrajs)):
        # plot path
        ax.plot(simTrajs[i][:,0]/(pc_to_m*1000), simTrajs[i][:,1]/(pc_to_m*1000), simTrajs[i][:,2]/(pc_to_m*1000), linewidth=1.5, color='navy', label='Traced trajectory', alpha=0.33, zorder=6)
        
        # plot current position color coded to something
        ax.scatter3D(simTrajs[i][:,0][0]/(pc_to_m*1000), simTrajs[i][:,1][0]/(pc_to_m*1000), simTrajs[i][:,2][0]/(pc_to_m*1000), s=5, c='yellow', edgecolor='k', linewidth=0.42, zorder=10)
    
    # Sgr A*
    ax.scatter3D(0,0,0, c='k', marker='*')
    
    # time
    # only plot when rotation is (almost) complete
    # gives starting clock before time runs back without corotating
    if frameIter > 420:
        ax.text(14,0,2, f't [Myr]: -{round(0.0, 3)}', color='k', fontsize=8, backgroundcolor='white', horizontalalignment='left')
    
    # use time to esitmate the change in spiral arms
    ToF_arm_x = []
    ToF_arm_y = []
    
    arm_pos = []
    arm_vel = []
    
    for k in range(len(gal_arms_R2019)):
        arm_x, arm_y = getArmPositions(gal_arms_R2019[k], 1000, modelToUse='R2019')
        arm_z = np.zeros(len(arm_x))
        
        # add smei-transparent lines for where spiral arms are now
        #ax.plot(arm_x-8, arm_y, np.zeros(len(arm_x)), c='k', linewidth=0.4, zorder=5)#, alpha=0.1)
        # give arms circular speeds, to simulate how these moved back in time
        # DO NOT use / 1000 here, VALUES ARE ALREADY IN KPC, NOT PC LIKE STARS ARE
        R_kpc = (((((arm_x-8)))**2 + (arm_y)**2)**0.5)
        v_c = vcirc(MWPotential2014, R_kpc/8) * 220 / vcirc(MWPotential2014, 8/8)
        arm_theta = np.arctan2(arm_y, arm_x-8) - (np.pi/2)
        # go from km/s to m/s
        arm_v_x = v_c * np.cos(arm_theta) * 1000
        arm_v_y = v_c * np.sin(arm_theta) * 1000
        arm_v_z = np.zeros(len(arm_v_x))
        arm_pos.append(np.array([(arm_x-8)*1000*pc_to_m, arm_y*1000*pc_to_m, arm_z]))
        arm_vel.append(np.array([arm_v_x, arm_v_y, arm_v_z]))
    
    for i in range(len(arm_pos)):
        # use ToF in seconds, arm positions in meters, and v in m/s
        arm_pos[i], arm_vel[i] = arm_pos[i], arm_vel[i]
        # save arm data for later use in 2D figures
        ToF_arm_x.append(arm_pos[i][0])
        ToF_arm_y.append(arm_pos[i][1])
    
    for i in range(len(ToF_arm_x)):
        # plot, and correctly transform from meters to kpc
        # and an opaque traced back arm configuration,
        ax.plot(ToF_arm_x[i]/(pc_to_m*1000), ToF_arm_y[i]/(pc_to_m*1000), np.zeros(len(ToF_arm_x[i])), c='purple', linewidth=0.8, zorder=2)
    
    # also do the arm thing for a point to show the position of the sun
    sol_pos = []
    sol_vel = []
    
    sol_x, sol_y, sol_z = -8, 0, 0
    
    R_sol_kpc = (((((sol_x)))**2 + (sol_y)**2)**0.5)
    v_c = vcirc(MWPotential2014, R_sol_kpc/8) * 220 / vcirc(MWPotential2014, 8/8)
    sol_theta = np.arctan2(sol_y, sol_x-8) - (np.pi/2)
    # go from km/s to m/s
    sol_v_x = v_c * np.cos(sol_theta) * 1000
    sol_v_y = v_c * np.sin(sol_theta) * 1000
    sol_v_z = 0
    sol_pos.append(np.array([(sol_x)*1000*pc_to_m, sol_y*1000*pc_to_m, sol_z]))
    sol_vel.append(np.array([sol_v_x, sol_v_y, sol_v_z]))
    
    # make sol symbol
    ax.scatter3D(sol_pos[0][0]/(pc_to_m*1000), sol_pos[0][1]/(pc_to_m*1000), sol_pos[0][2]/(pc_to_m*1000), s=20, c='k', marker='$\u2609$', linewidths=0.5, edgecolor='k', zorder=5)
    
    # ticks
    #plt.xticks(np.linspace(-50,50,21).astype(int), np.linspace(-50,50,21).astype(int))
    #plt.yticks(np.linspace(-50,50,21).astype(int), np.linspace(-50,50,21).astype(int))
    
    ax.set_title('XGLOs in Time', color='k')
    ax.axes.set_xlim3d(-15, 15)
    ax.axes.set_ylim3d(-15, 15)
    ax.axes.set_zlim3d(-2, 2)
    # make background black/white
    fig.set_facecolor('white')
    ax.set_facecolor('white')
    ax.tick_params(axis="both", colors="white")
    ax.axis('off')
    ax.grid(False)
    ax.xaxis.set_pane_color((0.0, 0.0, 0.0, 0.0))
    ax.yaxis.set_pane_color((0.0, 0.0, 0.0, 0.0))
    ax.zaxis.set_pane_color((0.0, 0.0, 0.0, 0.0))
    if frameIter > 420 or frameIter < 60:
        ax.view_init(20, -90)
    else:
        ax.view_init(20, -90-(frameIter-60))
    plt.savefig(f'Figures/traceBackXGLOs/EjectionSim/3D models/all/{frameNum:04d}.png', dpi=200)
    plt.show()

    # and update frame number after each frams
    frameNum += 1

#"""

print(frameNum)

# now that we have current structures and trajectories, go back in time and save each frame

# actual time animation frames, happening after rotation

#print(simTrajs)
time = maxAge
while time > 0:
    
    fig = plt.figure(figsize=(8,6))
    ax = fig.add_subplot(111, projection='3d')
    # remove element at index = 0 i.e. current position
    # this makes all arrays shift back in time
    if len(simTrajs) > 0:
        simTrajs = removeTrajElement(simTrajs)
    # show each iteration
    #print(simTrajs)
    
    # now make one frame each removal
    # make circles
    radii_C = [3,8,20]
    for i in range(len(radii_C)):
        circ_x = np.sin(np.linspace(0, 2*np.pi,360)) * radii_C[i]
        circ_y = np.cos(np.linspace(0, 2*np.pi,360)) * radii_C[i]
        circ_z = np.zeros(len(circ_x))
        ax.plot(circ_x, circ_y, circ_z, color='k', linewidth=1, linestyle='--')
        
    # go through all XGLOs
    for i in range(len(simTrajs)):
        # plot path
        ax.plot(simTrajs[i][:,0]/(pc_to_m*1000), simTrajs[i][:,1]/(pc_to_m*1000), simTrajs[i][:,2]/(pc_to_m*1000), linewidth=1.5, color='navy', label='Traced trajectory', alpha=0.33, zorder=6)

        # plot current position color coded to something
        # and if theres only 1 element/position left in the array,
        # make it a large white dot to show moment of ejection
        
        # maybe do other things as well, kind of animation things for ejection moments
        # like a white dot not just the last position,
        # but also one that grows in positive time at ejection point and fades (alpha)
        
        if len(simTrajs[i][:,0]) == 1:
            ax.scatter3D(simTrajs[i][:,0][0]/(pc_to_m*1000), simTrajs[i][:,1][0]/(pc_to_m*1000), simTrajs[i][:,2][0]/(pc_to_m*1000), s=10, c='k', edgecolor='k', linewidth=0.42, zorder=10)
        # do ejection fade out things
        # this fadeout should last 0.5 seconds
        if len(simTrajs[i][:,0]) < int(framerate/2) and len(simTrajs[i][:,0]) > 1:
            # actual position
            ax.scatter3D(simTrajs[i][:,0][0]/(pc_to_m*1000), simTrajs[i][:,1][0]/(pc_to_m*1000), simTrajs[i][:,2][0]/(pc_to_m*1000), s=5, c='yellow', edgecolor='k', linewidth=0.42, zorder=10)
            # ejection fadeout
            ax.scatter3D(simTrajs[i][:,0][-1]/(pc_to_m*1000), simTrajs[i][:,1][-1]/(pc_to_m*1000), simTrajs[i][:,2][-1]/(pc_to_m*1000), s=10*len(simTrajs[i][:,0]), c='k', edgecolor='none', zorder=8, alpha=1-(len(simTrajs[i][:,0])/int(framerate/2)))
        # otherwise, just do normal things
        else:
            ax.scatter3D(simTrajs[i][:,0][0]/(pc_to_m*1000), simTrajs[i][:,1][0]/(pc_to_m*1000), simTrajs[i][:,2][0]/(pc_to_m*1000), s=5, c='yellow', edgecolor='k', linewidth=0.42, zorder=10)


    # Sgr A*
    ax.scatter3D(0,0,0, c='k', marker='*')
    
    # calculate how far back in time everything is now in sec for arm reversal
    timeInReverse = (maxAge - time)*(86700 * 365 * 1000000)
    
    # time
    ax.text(14,0,2, f't [Myr]: -{round(maxAge - time, 3)}', color='k', fontsize=8, backgroundcolor='white', horizontalalignment='left')

    
    # use time to esitmate the change in spiral arms
    ToF_arm_x = []
    ToF_arm_y = []
    
    for i in range(len(arm_pos)):
        # use ToF in seconds, arm positions in meters, and v in m/s
        # now because i stored the positions and speeds of the arms, and iterate and write over them,
        # i can use the timestep interval instead of the total time in the past to update positions,
        # which makes it much faster
        #print(arm_pos[i],'\n')
        arm_pos[i], arm_vel[i] = ReverseTime(arm_pos[i], arm_vel[i], timeStep)
        
        # and due to the nature of ReverseTime() which first makes v negative,
        # which means we keep going around in circles this way, negate this by making negative here
        # because i keep calling the function, it goes from negative to positive alternatingly
        # and keeps going between the original and first update of positions
        # now with an additional *-1 here, we cancel the reversal,
        # making sure it keeps going back in time
        arm_vel[i] = arm_vel[i] * -1
        
        # save arm data for later use in 2D figures
        ToF_arm_x.append(arm_pos[i][0])
        ToF_arm_y.append(arm_pos[i][1])
    
    #print(ToF_arm_x)
    #print(ToF_arm_y)
    
    for i in range(len(ToF_arm_x)):
        # plot, and correctly transform from meters to kpc
        # and an opaque traced back arm configuration,
        ax.plot(ToF_arm_x[i]/(pc_to_m*1000), ToF_arm_y[i]/(pc_to_m*1000), np.zeros(len(ToF_arm_y[i])), c='purple', linewidth=0.8, zorder=2)
        
    # now do time stuff for the sun
    #print(sol_pos)
    sol_pos[0], sol_vel[0] = ReverseTime(sol_pos[0], sol_vel[0], timeStep)
    sol_vel[0] = sol_vel[0] * -1
    ax.scatter3D(sol_pos[0][0]/(pc_to_m*1000), sol_pos[0][1]/(pc_to_m*1000), sol_pos[0][2]/(pc_to_m*1000), s=20, c='k', marker='$\u2609$', linewidths=0.5, edgecolor='k', zorder=5)

    # ticks
    #plt.xticks(np.linspace(-50,50,21).astype(int), np.linspace(-50,50,21).astype(int))
    #plt.yticks(np.linspace(-50,50,21).astype(int), np.linspace(-50,50,21).astype(int))

    ax.set_xlabel(r'X$_{GP}$ [kpc]')
    ax.set_ylabel(r'Y$_{GP}$ [kpc]')
    ax.set_zlabel(r'Z$_{GP}$ [kpc]')
    ax.set_title('XGLOs in Time', color='k')
    ax.axes.set_xlim3d(-15, 15)
    ax.axes.set_ylim3d(-15, 15)
    ax.axes.set_zlim3d(-2, 2)
    # make entire thing black (optional but recommended)
    fig.set_facecolor('white')
    ax.set_facecolor('white')
    ax.tick_params(axis="both", colors="white")
    ax.axis('off')
    ax.grid(False)
    ax.xaxis.set_pane_color((0.0, 0.0, 0.0, 0.0))
    ax.yaxis.set_pane_color((0.0, 0.0, 0.0, 0.0))
    ax.zaxis.set_pane_color((0.0, 0.0, 0.0, 0.0))
    ax.view_init(20, -90)
    plt.savefig(f'Figures/traceBackXGLOs/EjectionSim/3D models/all/{frameNum:04d}.png', dpi=200)
    plt.show()
    
    # subtract time to end up at 100 Myr ago
    time -= trajTimestep
    frameNum += 1
    



print(frameNum)


#%%

#%%

#%%

#%%

#%%


# script to save ToFs and errors to a csv file, as well as ejection velocity and error,
# and make it so that it can be added as columns to the already existing XGLO csv file
# if the column already exists, only update values

### --------------------------------------
# DETERMINE TRAJECTORY PROPERTIES AND STORE IN CSV FILE
# (same as main csv file, add values as columns)
# to check if this has alreadty been done, check how many columns are in the file
# if its the original, add the columns, if its og+new, rewrite the columns
# (ToF, v_ej, origin, and errors)
### --------------------------------------

XGLO_newHeader = []
XGLO_newData = []
ej_pos_x = []
ej_pos_y = []
ej_pos_x_err = []
ej_pos_y_err = []
#"""
for i in tqdm(range(len(XGLO_GAIA))):
    # calculate kinematic values and errors
    ToF, ToF_err, maxHeight, maxHeight_err, v_ej, v_ej_err, ej_angles, ej_angles_err, pos_ej_x, pos_ej_x_err, pos_ej_y, pos_ej_y_err, pos_r_ej, pos_r_ej_err, closestArmName, closestArmDist = determine_XGLO_traceBackData(f'{XGLO_SIMBAD[i]}', MC_fileName)
    ej_pos_x.append(pos_ej_x)
    ej_pos_y.append(pos_ej_y)
    ej_pos_x_err.append(pos_ej_x_err)
    ej_pos_y_err.append(pos_ej_y_err)
    # and age stuff
    #age, age_err = ageEstimation(f'{XGLO_SIMBAD[i]}')
    # store new values in a temp array for row creation
    # also do not forget to split up errors, wich now still are [err_min, err_plus] arrays
    #XGLO_newData.append([ToF, ToF_err[0], ToF_err[1], maxHeight, maxHeight_err[0], maxHeight_err[1], v_ej, v_ej_err[0], v_ej_err[1], pos_ej_x, pos_ej_x_err[0], pos_ej_x_err[1], pos_ej_y, pos_ej_y_err[0], pos_ej_y_err[1], pos_r_ej, pos_r_ej_err[0], pos_r_ej_err[1]])
    # only include r, not x and y positions
    XGLO_newData.append([ToF, ToF_err[0], ToF_err[1], age_y_NIR_diff[i], age_y_NIR_diff_err_min[i], age_y_NIR_diff_err_plus[i], age_y_dustmap_diff[i], age_y_dustmap_diff_err_min[i], age_y_dustmap_diff_err_plus[i], maxHeight, maxHeight_err[0], maxHeight_err[1], v_ej, v_ej_err[0], v_ej_err[1], ej_angles, ej_angles_err[0], ej_angles_err[1], pos_r_ej, pos_r_ej_err[0], pos_r_ej_err[1]])
    #print(XGLO_newData[i])
    
    
# and make header for extra variables
XGLO_newHeader = ['ToF [Myr]', 'ToF, lower error [Myr]', 'ToF, upper error [Myr]', 'age-ToF, NIR correction [Myr]', 'age-ToF lower error, NIR correction [Myr]', 'age-ToF upper error, NIR correction [Myr]', 'age-ToF, dustmap correction [Myr]', 'age-ToF lower error, dustmap correction [Myr]', 'age-ToF upper error, dustmap correction [Myr]', 'Max. height [pc]', 'Max. height, lower error [pc]', 'Max. height, upper error [pc]', 'Ejection velocity [km/s]', 'Ejection velocity, lower error [km/s]', 'Ejection velocity, upper error [km/s]', 'Ejection angle [deg]', 'Ejection angle, lower error [deg]', 'Ejection angle, upper error [deg]', 'Galactocentric ejection radius [kpc]', 'Galactocentric ejection radius, lower error [kpc]', 'Galactocentric ejection radius, upper error [kpc]']




#%%

# and store all new rows in XGLO file
XGLO_fileNameSuffix = '_additions'
store_XGLO_traceBackData(XGLO_fileName, XGLO_fileNameSuffix, XGLO_newHeader, XGLO_newData)

# and also store it in a seperate folder for further research
# (direcory 'NewResearch')
store_XGLO_traceBackData(XGLO_fileName, '', XGLO_newHeader, XGLO_newData, directory='NewResearch')
#"""

#%%


plt.errorbar(XGLO_dustmap_age, XGLO_AV_dustmap, xerr=[XGLO_dustmap_age_emin, XGLO_dustmap_age_eplus], yerr=XGLO_AV_dustmap_e, c='k', fmt='o', markersize=0, capsize=0.25, capthick=0.25, elinewidth=0.25, zorder=3)
plt.scatter(XGLO_dustmap_age, XGLO_AV_dustmap, s=15, c=SpecValues, cmap=specCmap, edgecolor='r', linewidth=1, zorder=7)

plt.errorbar(XGLO_age, XGLO_AV, xerr=[XGLO_age_emin, XGLO_age_eplus], yerr=XGLO_AV_e, c='k', fmt='o', markersize=0, capsize=0.25, capthick=0.25, elinewidth=0.25, zorder=3)
sc = plt.scatter(XGLO_age, XGLO_AV, s=15, c=SpecValues, cmap=specCmap, edgecolor='k', linewidth=1, zorder=7)
cbar = plt.colorbar(sc, ticks=np.linspace(0.5,len(SpecIDs)-1.5,len(SpecIDs)), pad=0.0)
cbar.ax.set_yticklabels(SpecIDs)

plt.ylabel(r'A$_{V}$ [mag]')
plt.xlabel(r'$\tau_{evo}$ [Myr]')
#plt.xlim(-10,200)
plt.ylim(0.005,70)
plt.yscale('log')
plt.xscale('log')
plt.savefig(f'Figures/traceBackXGLOs/Av_age_comparison.pdf', dpi=200)
plt.show()


plt.scatter((XGLO_dustmap_age_emin**2 + XGLO_dustmap_age_eplus**2)**0.5, XGLO_AV_dustmap_e, s=15, c=SpecValues, cmap=specCmap, edgecolor='r', linewidth=1, zorder=7)

sc = plt.scatter((XGLO_age_emin**2 + XGLO_age_eplus**2)**0.5, XGLO_AV_e, s=15, c=SpecValues, cmap=specCmap, edgecolor='k', linewidth=1, zorder=7)
cbar = plt.colorbar(sc, ticks=np.linspace(0.5,len(SpecIDs)-1.5,len(SpecIDs)), pad=0.0)
cbar.ax.set_yticklabels(SpecIDs)

plt.ylabel(r'$\delta$ A$_{V}$ [mag]')
plt.xlabel(r'$\delta$ $\tau_{evo}$ [Myr]')
#plt.xlim(-10,200)
#plt.ylim(-65,230)
#plt.yscale('log')
#plt.xscale('log')
plt.savefig(f'Figures/traceBackXGLOs/Av_age_error_comparison.pdf', dpi=200)
plt.show()

#%%

plt.errorbar(XGLO_AV, XGLO_AV_dustmap, xerr=XGLO_AV_e, yerr=XGLO_AV_dustmap_e, c='k', fmt='o', markersize=0, capsize=0.25, capthick=0.25, elinewidth=0.25, zorder=3)
sc = plt.scatter(XGLO_AV, XGLO_AV_dustmap, s=15, c=SpecValues, cmap=specCmap, edgecolor='k', linewidth=1, zorder=7)
cbar = plt.colorbar(sc, ticks=np.linspace(0.5,len(SpecIDs)-1.5,len(SpecIDs)), pad=0.0)
cbar.ax.set_yticklabels(SpecIDs)

plt.xlabel('NIR')
plt.ylabel('dustmap')
plt.show()


#%%

#print(XGLO_IDs_sorted)

######
## DONT FORGET TO CHANGE THE INDICES HERE, AS THE INITIAL FILE ORDER CHANGED AND STUFF WAS ADDED
######


# after everything, or independent of any simulations, only reading the file,
# create multiple text files with in them latex table like code, automated and copy-pastable


def createLateX_Tabulars(fileName):
    headerArray, columnArray = readCSV(fileName)
    #print(headerArray)
    

    # open/create txt file
    txtWriter = open(f"{fileName}_texTtables.txt", "w")
    
    inbetweenLine_str = '\noalign{\vskip 1pt}'
    
    # write data - Table 1
    #XGLO_IDs_sorted (1 - 90)
    # instead of len(columnArray[0]), use the XGLO IDs
    for i in range(len(columnArray[0])):
        print(f'XGLO ID {i+1}, at index {np.where(XGLO_IDs_sorted == i+1)[0][0]}')
        ID_idx = np.where(XGLO_IDs_sorted == i+1)[0][0]
        # add extra blank row at halfway, split data into two tables
        if i == 45:
            txtWriter.write('\n')
        # data line
        # check if a spec type exists, and split quality flag off, dont need it now
        if columnArray[46][ID_idx].split(' ')[0] == '':
            specTypeWrite = 'n/a'
        else:
            specTypeWrite = columnArray[46][ID_idx].split(' ')[0]
        #rowString = f'{i+1} & {round(float(columnArray[4][ID_idx]),3)} & {round(float(columnArray[5][ID_idx]),3)} & {round(float(columnArray[6][ID_idx]),3)} & {round(x_XGLO[ID_idx]/1000 - 8.2,3)} & {round(y_XGLO[ID_idx]/1000,3)} & {round(z_XGLO[ID_idx]/1000,3)} & {round(float(topG[ID_idx]),3)} & {round(float(topGcolor[ID_idx]),3)} & {round(float(columnArray[32][ID_idx]),3)} & {specTypeWrite} \\\\'
        #rowString = fr'{i+1} & {round(float(columnArray[5][ID_idx]),3)} & {round(float(columnArray[6][ID_idx]),3)} & {round(float(columnArray[7][ID_idx]),3)}${{\pm{round(float(columnArray[8][ID_idx]),3)}}}$ & {round(x_XGLO[ID_idx]/1000 - 8.2,2)}$^{{+{np.abs(round(float(x_XGLO_e[1][ID_idx])/1000,2))}}}_{{-{np.abs(round(float(x_XGLO_e[0][ID_idx])/1000,2))}}}$ & {round(y_XGLO[ID_idx]/1000,2)}$^{{+{np.abs(round(float(y_XGLO_e[1][ID_idx])/1000,2))}}}_{{-{np.abs(round(float(y_XGLO_e[0][ID_idx])/1000,2))}}}$ & {round(z_XGLO[ID_idx]/1000,2)}$^{{+{np.abs(round(float(z_XGLO_e[1][ID_idx])/1000,2))}}}_{{-{np.abs(round(float(z_XGLO_e[0][ID_idx])/1000,2))}}}$ & {round(float(topG[ID_idx]),2)}${{\pm{round(float(topG_err[ID_idx]),2)}}}$ & {round(float(topGcolor[ID_idx]),2)}${{\pm{round(float(topGcolor_err[ID_idx]),2)}}}$ & {round(float(columnArray[42][ID_idx]),2)}${{\pm{round(float(columnArray[43][ID_idx]),2)}}}$ & {round(float(columnArray[44][ID_idx]),2)}${{\pm{round(float(columnArray[45][ID_idx]),2)}}}$ & {specTypeWrite} \\'
        # with JHK mags added
        rowString = fr'{i+1} & {round(float(columnArray[5][ID_idx]),3)} & {round(float(columnArray[6][ID_idx]),3)} & {round(float(columnArray[7][ID_idx]),3)}${{\pm{round(float(columnArray[8][ID_idx]),3)}}}$ & {round(x_XGLO[ID_idx]/1000 - 8.2,2)}$^{{+{np.abs(round(float(x_XGLO_e[1][ID_idx])/1000,2))}}}_{{-{np.abs(round(float(x_XGLO_e[0][ID_idx])/1000,2))}}}$ & {round(y_XGLO[ID_idx]/1000,2)}$^{{+{np.abs(round(float(y_XGLO_e[1][ID_idx])/1000,2))}}}_{{-{np.abs(round(float(y_XGLO_e[0][ID_idx])/1000,2))}}}$ & {round(z_XGLO[ID_idx]/1000,2)}$^{{+{np.abs(round(float(z_XGLO_e[1][ID_idx])/1000,2))}}}_{{-{np.abs(round(float(z_XGLO_e[0][ID_idx])/1000,2))}}}$ & {round(float(topG[ID_idx]),2)}${{\pm{round(float(topG_err[ID_idx]),2)}}}$ & {round(float(topGcolor[ID_idx]),2)}${{\pm{round(float(topGcolor_err[ID_idx]),2)}}}$ & {round(float(columnArray[18][ID_idx]),2)}${{\pm{round(float(columnArray[19][ID_idx]),2)}}}$ & {round(float(columnArray[20][ID_idx]),2)}${{\pm{round(float(columnArray[21][ID_idx]),2)}}}$ & {round(float(columnArray[22][ID_idx]),2)}${{\pm{round(float(columnArray[23][ID_idx]),2)}}}$ & {round(float(columnArray[42][ID_idx]),2)}${{\pm{round(float(columnArray[43][ID_idx]),2)}}}$ & {round(float(columnArray[44][ID_idx]),2)}${{\pm{round(float(columnArray[45][ID_idx]),2)}}}$ & {specTypeWrite} \\'
        # {round(float(columnArray[4][ID_idx]),3)}$^{{+{round(float(columnArray[4][ID_idx]),3)}}}_{{-{round(float(columnArray[4][ID_idx]),3)}}}$
        txtWriter.write(rowString)
        txtWriter.write('\n')
        # \hline line after each entry, formatting stuff
        txtWriter.write('replaceWithLine')
        txtWriter.write('\n')

    # create empty rows between list data
    txtWriter.write('\n\n\n\n\n\n\n\n')
    
    """
    # Table 2
    for i in range(len(columnArray[0])):
        if i == 45:
            txtWriter.write('\n')
        ID_idx = np.where(XGLO_IDs_sorted == i+1)[0][0]
        # make not available rvs n/a
        # measured
        if columnArray[28][ID_idx] == 'nan':
            rvWrite = 'n/a'
        else:
            rvWrite = fr'{round(float(columnArray[28][ID_idx]),3)}${{\pm{round(float(columnArray[29][ID_idx]),3)}}}$'
        # peculiar
        if columnArray[28][ID_idx] == 'nan':
            rvPecWrite = 'n/a'
        else:
            rvPecWrite = fr'{round(float(columnArray[36][ID_idx]),3)}$^{{+{round(float(columnArray[38][ID_idx]),3)}}}_{{-{round(float(columnArray[37][ID_idx]),3)}}}$'
            
        rowString = fr'{i+1} & {round(float(columnArray[24][ID_idx]),3)}${{\pm{round(float(columnArray[25][ID_idx]),3)}}}$ & {round(float(columnArray[26][ID_idx]),3)}${{\pm{round(float(columnArray[27][ID_idx]),3)}}}$ & {rvWrite} & {round(float(columnArray[39][ID_idx]),3)}$^{{+{round(float(columnArray[41][ID_idx]),3)}}}_{{-{round(float(columnArray[40][ID_idx]),3)}}}$ & {round(float(columnArray[30][ID_idx]),3)}$^{{+{round(float(columnArray[32][ID_idx]),3)}}}_{{-{round(float(columnArray[31][ID_idx]),3)}}}$ & {round(float(columnArray[33][ID_idx]),3)}$^{{+{round(float(columnArray[35][ID_idx]),3)}}}_{{-{round(float(columnArray[34][ID_idx]),3)}}}$ & {rvPecWrite} \\'
        txtWriter.write(rowString)
        txtWriter.write('\n')
        txtWriter.write('replaceWithLine')
        txtWriter.write('\n')

    txtWriter.write('\n\n\n\n\n\n\n\n')
    #"""
    
    # Table 2 (alt. version, 2 XGLOs per row, 1-45, 46-90)
    for i in range(int(len(columnArray[0])/2)):
        # get ids for the left and right column
        ID_idx_L = np.where(XGLO_IDs_sorted == i+1)[0][0]
        ID_idx_R = np.where(XGLO_IDs_sorted == i+1+int(len(columnArray[0])/2))[0][0]
        print(ID_idx_L, ID_idx_R)
        # make not available rvs n/a
        # measured
        if columnArray[28][ID_idx_L] == 'nan':
            rvWrite_L = 'n/a'
        else:
            rvWrite_L = fr'{round(float(columnArray[28][ID_idx_L]),3)}${{\pm{round(float(columnArray[29][ID_idx_L]),3)}}}$'
        if columnArray[28][ID_idx_R] == 'nan':
            rvWrite_R = 'n/a'
        else:
            rvWrite_R = fr'{round(float(columnArray[28][ID_idx_R]),3)}${{\pm{round(float(columnArray[29][ID_idx_R]),3)}}}$'

        rowString = fr'{i+1} & {round(float(columnArray[24][ID_idx_L]),3)}${{\pm{round(float(columnArray[25][ID_idx_L]),3)}}}$ & {round(float(columnArray[26][ID_idx_L]),3)}${{\pm{round(float(columnArray[27][ID_idx_L]),3)}}}$ & {rvWrite_L} & {round(float(columnArray[39][ID_idx_L]),3)}$^{{+{round(float(columnArray[41][ID_idx_L]),3)}}}_{{-{round(float(columnArray[40][ID_idx_L]),3)}}}$ & {i+1+int(len(columnArray[0])/2)} & {round(float(columnArray[24][ID_idx_R]),3)}${{\pm{round(float(columnArray[25][ID_idx_R]),3)}}}$ & {round(float(columnArray[26][ID_idx_R]),3)}${{\pm{round(float(columnArray[27][ID_idx_R]),3)}}}$ & {rvWrite_R} & {round(float(columnArray[39][ID_idx_R]),3)}$^{{+{round(float(columnArray[41][ID_idx_R]),3)}}}_{{-{round(float(columnArray[40][ID_idx_R]),3)}}}$ \\'
        txtWriter.write(rowString)
        txtWriter.write('\n')
        txtWriter.write('replaceWithLine')
        txtWriter.write('\n')

    txtWriter.write('\n\n\n\n\n\n\n\n')

    # Table 3
    for i in range(len(columnArray[0])):
        if i == 45:
            txtWriter.write('\n')
        ID_idx = np.where(XGLO_IDs_sorted == i+1)[0][0]
        
        # test to see if the right column is being used
        #print(columnArray[35][ID_idx])
        
        #plt.hist(np.deg2rad(np.array(columnArray[51]).astype(float)))
        #plt.show()
        ej_v_z = (float(columnArray[75][ID_idx]) * np.sin(np.deg2rad(float(columnArray[78][ID_idx]))))
        ej_v_z_err = [(float(columnArray[76][ID_idx]) * np.sin(np.deg2rad(float(columnArray[78][ID_idx])))), (float(columnArray[77][ID_idx]) * np.sin(np.deg2rad(float(columnArray[78][ID_idx]))))]
        
        #rowString = fr'{i+1} & {round(ej_pos_x[ID_idx]/1000,2)}$^{{+{round(float(ej_pos_x_err[ID_idx][1])/1000,2)}}}_{{-{round(float(ej_pos_x_err[ID_idx][0])/1000,2)}}}$ & {round(ej_pos_y[ID_idx]/1000,2)}$^{{+{round(float(ej_pos_y_err[ID_idx][1])/1000,2)}}}_{{-{round(float(ej_pos_y_err[ID_idx][0])/1000,2)}}}$ & {round(float((columnArray[72][ID_idx]))/1000,2)}$^{{+{round(float(columnArray[74][ID_idx])/1000,2)}}}_{{-{round(float(columnArray[73][ID_idx])/1000,2)}}}$ & {round(float(columnArray[81][ID_idx]),2)}$^{{+{round(float(columnArray[83][ID_idx]),2)}}}_{{-{round(float(columnArray[82][ID_idx]),2)}}}$ & {round(float(columnArray[63][ID_idx]),1)}$^{{+{round(float(columnArray[65][ID_idx]),1)}}}_{{-{round(float(columnArray[64][ID_idx]),1)}}}$ & {round(float(columnArray[48][ID_idx]),1)}$^{{+{round(float(columnArray[50][ID_idx]),1)}}}_{{-{round(float(columnArray[49][ID_idx]),1)}}}$ & {round(float(columnArray[75][ID_idx]),3)}$^{{+{round(float(columnArray[77][ID_idx]),3)}}}_{{-{round(float(columnArray[76][ID_idx]),3)}}}$ & {round(ej_v_z,3)}$^{{+{round(np.abs(float(ej_v_z_err[1])),3)}}}_{{-{round(np.abs(float(ej_v_z_err[0])),3)}}}$ & {round(float(columnArray[78][ID_idx]),2)}$^{{+{round(float(columnArray[80][ID_idx]),2)}}}_{{-{round(float(columnArray[79][ID_idx]),2)}}}$ \\'
        
        # now with mass added as well alongside evo age
        #rowString = fr'{i+1} & {round(ej_pos_x[ID_idx]/1000,2)}$^{{+{round(float(ej_pos_x_err[ID_idx][1])/1000,2)}}}_{{-{round(float(ej_pos_x_err[ID_idx][0])/1000,2)}}}$ & {round(ej_pos_y[ID_idx]/1000,2)}$^{{+{round(float(ej_pos_y_err[ID_idx][1])/1000,2)}}}_{{-{round(float(ej_pos_y_err[ID_idx][0])/1000,2)}}}$ & {round(float((columnArray[72][ID_idx]))/1000,2)}$^{{+{round(float(columnArray[74][ID_idx])/1000,2)}}}_{{-{round(float(columnArray[73][ID_idx])/1000,2)}}}$ & {round(float(columnArray[81][ID_idx]),2)}$^{{+{round(float(columnArray[83][ID_idx]),2)}}}_{{-{round(float(columnArray[82][ID_idx]),2)}}}$ & {round(float(columnArray[63][ID_idx]),1)}$^{{+{round(float(columnArray[65][ID_idx]),1)}}}_{{-{round(float(columnArray[64][ID_idx]),1)}}}$ & {round(float(columnArray[48][ID_idx]),1)}$^{{+{round(float(columnArray[50][ID_idx]),1)}}}_{{-{round(float(columnArray[49][ID_idx]),1)}}}$ & {round(float(columnArray[54][ID_idx]),1)}$^{{+{round(float(columnArray[56][ID_idx]),1)}}}_{{-{round(float(columnArray[55][ID_idx]),1)}}}$ & {round(float(columnArray[75][ID_idx]),3)}$^{{+{round(float(columnArray[77][ID_idx]),3)}}}_{{-{round(float(columnArray[76][ID_idx]),3)}}}$ & {round(ej_v_z,3)}$^{{+{round(np.abs(float(ej_v_z_err[1])),3)}}}_{{-{round(np.abs(float(ej_v_z_err[0])),3)}}}$ & {round(float(columnArray[78][ID_idx]),2)}$^{{+{round(float(columnArray[80][ID_idx]),2)}}}_{{-{round(float(columnArray[79][ID_idx]),2)}}}$ \\'
        
        # and now with corrected Mg and BP-RP, added before ages,
        # as well as age-ToF after those respective columns for ease of reading data
        rowString = fr'{i+1} & {round(ej_pos_x[ID_idx]/1000,2)}$^{{+{round(float(ej_pos_x_err[ID_idx][1])/1000,2)}}}_{{-{round(float(ej_pos_x_err[ID_idx][0])/1000,2)}}}$ & {round(ej_pos_y[ID_idx]/1000,2)}$^{{+{round(float(ej_pos_y_err[ID_idx][1])/1000,2)}}}_{{-{round(float(ej_pos_y_err[ID_idx][0])/1000,2)}}}$ & {round(float((columnArray[72][ID_idx]))/1000,2)}$^{{+{round(float(columnArray[74][ID_idx])/1000,2)}}}_{{-{round(float(columnArray[73][ID_idx])/1000,2)}}}$ & {round(float(columnArray[81][ID_idx]),2)}$^{{+{round(float(columnArray[83][ID_idx]),2)}}}_{{-{round(float(columnArray[82][ID_idx]),2)}}}$ & {round(float(chosen_G_ABS[ID_idx]),3)}${{\pm{round(float(chosen_G_ABS_err[ID_idx]),3)}}}$ & {round(float(chosen_color[ID_idx]),3)}${{\pm{round(float(chosen_color_err[ID_idx]),3)}}}$ & {round(float(columnArray[63][ID_idx]),1)}$^{{+{round(float(columnArray[65][ID_idx]),1)}}}_{{-{round(float(columnArray[64][ID_idx]),1)}}}$ & {round(float(columnArray[48][ID_idx]),1)}$^{{+{round(float(columnArray[50][ID_idx]),1)}}}_{{-{round(float(columnArray[49][ID_idx]),1)}}}$ & {round(float(age_y_diff[ID_idx]),1)}$^{{+{round(float(age_y_diff_err_plus[ID_idx]),1)}}}_{{-{round(float(age_y_diff_err_min[ID_idx]),1)}}}$ & {round(float(columnArray[54][ID_idx]),1)}$^{{+{round(float(columnArray[56][ID_idx]),1)}}}_{{-{round(float(columnArray[55][ID_idx]),1)}}}$ & {round(float(columnArray[75][ID_idx]),3)}$^{{+{round(float(columnArray[77][ID_idx]),3)}}}_{{-{round(float(columnArray[76][ID_idx]),3)}}}$ & {round(ej_v_z,3)}$^{{+{round(np.abs(float(ej_v_z_err[1])),3)}}}_{{-{round(np.abs(float(ej_v_z_err[0])),3)}}}$ & {round(float(columnArray[78][ID_idx]),2)}$^{{+{round(float(columnArray[80][ID_idx]),2)}}}_{{-{round(float(columnArray[79][ID_idx]),2)}}}$ \\'
        
        txtWriter.write(rowString)
        txtWriter.write('\n')
        txtWriter.write('replaceWithLine')
        txtWriter.write('\n')

    txtWriter.close()

    return


if XGLO_fileName == 'XGLOs_details_uncorrected':
    writeToTables_fileName = 'XGLOs_details_uncorrected_additions'
else:
    writeToTables_fileName = 'XGLOs_details_additions'

#writeToTables_fileName = 'XGLOs_details_additions'
createLateX_Tabulars(writeToTables_fileName)

















#%%














































#%%



# OLD, DO NOT USE
def computeForces(positions, position_errs_min, position_errs_plus):
    """
    Computes the force in x, y and z direction for a Galactic object, with positions given
    All inputs are formatted as [x, y, z] arrays,
    With position [0,0,0] being the Sun
    """
    # from x and y, get R
    Rs = (positions[0]**2 + positions[1]**2)**0.5
    
    # compute forces
    currentPotential = evaluatePotentials(MWPotential2014,Rs[i],1)*conversion.force_in_2piGmsolpc2(240,8.34)
    F_R = gp_POT.Rforce(R=Rs, z=positions[2])
    F_z = gp_POT.zforce(R=Rs, z=positions[2])
    
    # convert F_R onto x and y components
    # first find theta
    # theta = -180d at x=0, y<0, increases counter-clockwise
    # and alter x to correct for sun-to-core distance
    theta = np.arctan2(positions[1], positions[0]-8.34)
    
    # then use it to determine x and y components
    F_x = F_R * np.cos(theta)
    F_y = F_R * np.sin(theta)
    
    F = [F_x, F_y, F_z]
    
    return F




#%%







print('end of file')










