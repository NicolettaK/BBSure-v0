"""
Hits-weighted analysis mask for SO SAT.

    w(n) = apodize_C2(hits > 0, apo_deg) * hits(n)

with hits normalized to max 1 and set to 0 below --hmin (the rotation
to galactic coordinates interpolates and leaves tiny values at the
edges). The hits map must be in GALACTIC coordinates, like PySM:
data/masks/norm_nHits_SA_35FOV_G_nside128.fits is the SO map (equatorial,
COORDSYS=C) rotated with healpy.Rotator(coord=['C', 'G']). The
weight is ~ the inverse noise variance of the hits-scaled noise of
generate_maps.py (--hits-noise), so the spectra are inverse-variance
weighted inside the footprint.

Usage: python scripts/make_mask.py [--hits <hits map>] [--apo 7] [--hmin 1e-3]
           [--out-dir <dir> | --out <file>]

  --hits     hits map (any path); default
             $BBSURE_DATA/masks/norm_nHits_SA_35FOV_G_nside128.fits
  --out-dir  directory of the mask, named mask_hits_C2_<apo>deg.fits.gz at
             nside 64 and mask_hits_C2_<apo>deg_nside<N>.fits.gz otherwise
             (default $BBSURE_DATA/masks: the mask of the repository is
             overwritten)
  --out      full path of the mask (instead of --out-dir)
"""
import argparse
import os

import healpy as hp
import numpy as np
import pymaster as nmt

from bbsure.paths import DATA_DIR


def make_mask(hits, apo=7.0, hmin=1e-3):
    """Hits-weighted mask from a hits map (array): C2 apodization of the
    footprint (hits / max >= hmin) times the normalized hits."""
    hits = hits / hits.max()
    hits[hits < hmin] = 0.
    apod = nmt.mask_apodization((hits > 0).astype(float), apo, apotype='C2')
    return apod * hits


def mask_name(apo, nside):
    suffix = '' if nside == 64 else f'_nside{nside}'
    return f'mask_hits_C2_{apo:g}deg{suffix}.fits.gz'


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument('--hits', default=os.path.join(
        DATA_DIR, 'masks', 'norm_nHits_SA_35FOV_G_nside128.fits'),
        help='hits map in galactic coordinates')
    p.add_argument('--apo', type=float, default=7.0,
                   help='C2 apodization scale [deg]')
    p.add_argument('--hmin', type=float, default=1e-3,
                   help='normalized hits below this are set to 0')
    out = p.add_mutually_exclusive_group()
    out.add_argument('--out-dir', default=os.path.join(DATA_DIR, 'masks'),
                     help='directory of the mask (standard name)')
    out.add_argument('--out', default=None, help='full path of the mask')
    args = p.parse_args()

    w = make_mask(hp.read_map(args.hits), args.apo, args.hmin)
    fout = args.out or os.path.join(args.out_dir,
                                    mask_name(args.apo, hp.get_nside(w)))
    os.makedirs(os.path.dirname(os.path.abspath(fout)), exist_ok=True)
    hp.write_map(fout, w, overwrite=True, dtype=np.float32)
    fsky_w2 = np.mean(w**2)**2 / np.mean(w**4)
    print(f"written {fout}")
    print(f"  <w> = {np.mean(w):.4f}, fsky (<w^2>^2/<w^4>) = {fsky_w2:.4f}, "
          f"footprint fraction = {np.mean(w > 0):.4f}")


if __name__ == '__main__':
    main()
