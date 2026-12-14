import site
import sys

sys.path.append('/home/jovyan')
site.addsitedir('/home/jovyan') 

import illustris_python as il
import illustris_sam as ilsam
import scipy.spatial as spt
import numpy as np
from astropy.cosmology import FlatLambdaCDM
import astropy.units as u
import astropy.constants as const
import os

# Constants in CGS units
gamma = 5.0 / 3.0
k_B = const.k_B.cgs.value         # Boltzmann constant [erg/K]
m_p = const.m_p.cgs.value         # Proton mass [g]
X_H = 0.76                        # Hydrogen mass fraction
#####################################

def compute_mu_custom(Ye):

    return 4.0 / (1.0 + 3.0 * X_H + 4.0 * X_H * Ye)

def temp(InternalEnergy, ElectronAbundance):

    u = np.asarray(InternalEnergy)
    Ye = np.asarray(ElectronAbundance)

    mu = compute_mu_custom(Ye)

    # Convert u to erg/g: (km/s)^2 = 1e10 (cm/s)^2
    u_cgs = u * 1e10

    T = (gamma - 1.0) * mu * m_p * u_cgs / k_B
    return T

def delta_time_from_scale_factors(a1, a2, cosmo):

    z1 = (1.0 / a1) - 1
    z2 = (1.0 / a2) - 1

    t1 = cosmo.age(z1)
    t2 = cosmo.age(z2)

    return abs((t2 - t1).to(u.Gyr).value)*1e9


def periodicfix(pos, center, boxsize):

    d = pos - center
    d = (d + boxsize / 2) % boxsize - boxsize / 2  
    pos_corrected = center + d
    return pos_corrected, center

#basepath
bp = '/home/jovyan/SimulationData/L35n2160TNG/output/'

boxsize = 35000

subhalo = int(sys.argv[1])
snap    = int(sys.argv[2])
outdir  = sys.argv[3]

os.makedirs(outdir, exist_ok=True)

#load header
header = il.groupcat.loadHeader(bp, snap)

#load current scale factor

a2 = header["Time"][()]
hh = header['HubbleParam'][()]
Omega0 = header['Omega0'][()]
OmegaLambda = header['OmegaLambda'][()]
Omega = Omega0+OmegaLambda
OmegaR = 0
cosmoTNG = FlatLambdaCDM(H0=hh*100, Om0=Omega0)

center=il.groupcat.loadSingle(bp,snap,subhaloID=subhalo)["SubhaloPos"]

## Size Windows ##

size = np.array([(il.groupcat.loadSingle(bp,snap,subhaloID=subhalo)["SubhaloHalfmassRadType"][4])*a2*7.5*1000/hh])
twosize = 2*size

np.savetxt(os.path.join(outdir, f"shalo{subhalo}_size.dat"), size)
np.savetxt(os.path.join(outdir, f"shalo{subhalo}_twosize.dat"), twosize)

#################
#size *= 200.0
size = 2e6#float(size)
Tthreshold = 75000

## OLDSTARS ###

fields = ["Coordinates","GFM_StellarFormationTime","GFM_InitialMass","GFM_Metallicity"]

#load stars
stars= il.snapshot.loadSubhalo(bp,snap,subhalo,4,fields)
#ignore all wind particles
if (stars["count"]!=0):
    starindex = np.where(stars["GFM_StellarFormationTime"] > 0)

#star positions in proper pc, centered on position of halo
if (stars["count"]!=0):
    fix = periodicfix(stars["Coordinates"][starindex],center,boxsize)
    starpos = (fix[0])*1000*a2
    centerpc = (fix[1])*1000*a2

    x = (starpos[:,0]-centerpc[0])/hh
    y = (starpos[:,1]-centerpc[1])/hh
    z = (starpos[:,2]-centerpc[2])/hh
else:
    x = []
    y = []
    z = [] 

# Keep only particles inside radius "size"
#r = np.sqrt(x**2 + y**2 + z**2)

#inside = r <= size
inside = (
    (np.abs(x) <= size) &
    (np.abs(y) <= size) &
    (np.abs(z) <= size))

x = x[inside]
y = y[inside]
z = z[inside]

stars["GFM_StellarFormationTime"] = stars["GFM_StellarFormationTime"][starindex][inside]
stars["GFM_InitialMass"] = stars["GFM_InitialMass"][starindex][inside]
stars["GFM_Metallicity"] = stars["GFM_Metallicity"][starindex][inside]

# Coordinates of the filtered stars

loc = np.column_stack((x, y, z))
k = min(32, len(loc))

#smoothing length 

if len(loc) > 0:
    tree = spt.cKDTree(loc)
    h = tree.query(loc, k=k)[0][:, -1]
else:
    h = np.array([])


M = np.array((stars["GFM_InitialMass"]))*1e10/hh
Z = stars["GFM_Metallicity"]
t = delta_time_from_scale_factors(stars["GFM_StellarFormationTime"],a2,cosmoTNG)

#only consider stars older than 10Myr for bruzual charlot spectra

Old = t > 1e7

xb = x[Old]
yb = y[Old]
zb = z[Old]
hb = h[Old]
Mb = M[Old]
Zb = Z[Old]
tb = t[Old]

#create 2D-array and write into data file
np.savez_compressed(
    os.path.join(outdir, f"shalo{subhalo}_stars.npz"),
    x=xb.astype(np.float32),
    y=yb.astype(np.float32),
    z=zb.astype(np.float32),
    h=hb.astype(np.float32),
    mass=Mb.astype(np.float32),
    metallicity=Zb.astype(np.float32),
    age=tb.astype(np.float32),)
#######################################~~~~YOUNGSTARS~~~~~~~###################################

# Only consider stars younger than 10 Myr
young = t <= 1e7

xm = x[young]
ym = y[young]
zm = z[young]
hm = h[young]
Mm = M[young]
Zm = Z[young]
tm = t[young]

# Assume constant SFR over the last 10 Myr
SFRm = Mm / 1e7

# MAPPINGS-III parameters
logC = np.full(len(SFRm), 5.0, dtype=np.float32)
pISM = np.full(len(SFRm), 1.38e-12, dtype=np.float32)
fPDR = np.full(len(SFRm), 0.2, dtype=np.float32)

np.savez_compressed(
    os.path.join(outdir, f"shalo{subhalo}_mappings.npz"),
    x=xm.astype(np.float32),
    y=ym.astype(np.float32),
    z=zm.astype(np.float32),
    h=hm.astype(np.float32),
    sfr=SFRm.astype(np.float32),
    metallicity=Zm.astype(np.float32),
    logC=logC,
    pISM=pISM,
    fPDR=fPDR,)

######~~~~~~~~~GAS (VORONOI)~~~~~~~~~~~####################################


fields = [ "Coordinates", "Density","GFM_Metallicity","InternalEnergy",  "ElectronAbundance", "StarFormationRate"]

gas = il.snapshot.loadSubhalo(bp, snap, subhalo, 0, fields=fields)

if gas["count"] > 0:

    # Coordinates (proper pc)
    fix = periodicfix(gas["Coordinates"], center, boxsize)
    gaspos = fix[0] * 1000 * a2
    centerpc = fix[1] * 1000 * a2

    xg = (gaspos[:,0] - centerpc[0]) / hh
    yg = (gaspos[:,1] - centerpc[1]) / hh
    zg = (gaspos[:,2] - centerpc[2]) / hh

    # Keep only gas cells inside the aperture
    #rg = np.sqrt(xg**2 + yg**2 + zg**2)
    #inside = rg <= size
    inside = (
        (np.abs(xg) <= size) &
        (np.abs(yg) <= size) &
        (np.abs(zg) <= size)
    )
    xg = xg[inside]
    yg = yg[inside]
    zg = zg[inside]

    density = gas["Density"][inside]
    Zg = gas["GFM_Metallicity"][inside]
    u = gas["InternalEnergy"][inside]
    Ye = gas["ElectronAbundance"][inside]
    SFRg = gas["StarFormationRate"][inside]

    # Density (Msun / pc^3)
    rhog = density * (1e10 * hh) / (1000 * a2)**3

    # Temperature
    T = temp(u, Ye)

    # Remove dust from hot non-star-forming gas
    mask = (T > Tthreshold) & (SFRg == 0)
    Zg[mask] = 0

else:

    xg = np.array([])
    yg = np.array([])
    zg = np.array([])
    rhog = np.array([])
    Zg = np.array([])

# Number of gas cells
numcells = len(xg)

# Save compressed
np.savez_compressed(
    os.path.join(outdir, f"shalo{subhalo}_gas.npz"),
    x=xg.astype(np.float32),
    y=yg.astype(np.float32),
    z=zg.astype(np.float32),
    density=rhog.astype(np.float32),
    metallicity=Zg.astype(np.float32),)
np.savez_compressed(
    os.path.join(outdir, f"shalo{subhalo}_numcells.npz"),
    numcells=np.array([numcells],dtype=np.int32),)