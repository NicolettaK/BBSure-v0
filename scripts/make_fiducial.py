"""
Fiducial spectra for the Hamimeche-Lewis likelihood: the mean of the
covariance sims. Two ways to get it:

  --fg-params <yml>    from the parameters of the sims: the BBPower model
                       (CMB with tensor-to-scalar ratio --r, A_lens = 1, plus
                       power-law dust and synchrotron, no moments) evaluated
                       at the foreground parameters of the Gaussian sims.
                       Exact only if the sims follow that model.
  --from-sims <list>   from the sims themselves: the mean over the sims of
                       their cross-split coadded spectra (coadded as
                       BBPowerSummarizer does for the data). <list> is the
                       cells_all_sims.txt written by run_spectra.sh
                       --cov-maps. Works for any sims (e.g. foregrounds with
                       spatially varying SEDs, r != 0).

Writes <out> (sacc, same tracers and bandpowers as the spectra in --cells).

Usage: python scripts/make_fiducial.py --cells <spectra dir> --out <fits>
           (--fg-params configs/fg_params_d1s1_hits_n128.yml
            --base-config configs/base_config_tree.yml [--r 0]
            | --from-sims <spectra dir of the sims>/cells_all_sims.txt)
"""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import sacc
import yaml

from bbsure.config import build_config, free_param_names, iter_param_entries
from bbsure.models import Model
from bbsure.paths import load_yaml


def fiducial_from_params(fg_params, base_config, cells, out, r=0.,
                         fiducial_in=None):
    """BBPower model without moments at the parameters of the sims
    (BBCompSep predicted_spectra)."""
    fg = yaml.safe_load(open(fg_params))
    cfg = build_config(load_yaml(base_config), Model(frozenset(), r_free=False),
                       'predicted_spectra')
    cs = cfg['BBCompSep']
    cs['predict_at_minimum'] = False
    cs['predict_to_sacc'] = True
    fixed = {'r_tensor': r, 'beta_d': fg['beta_d'], 'temp_d': fg['T_d'],
             'amp_d_bb': fg['A_d_BB'], 'alpha_d_bb': fg['alpha_d'],
             'beta_s': fg['beta_s'], 'amp_s_bb': fg['A_s_BB'],
             'alpha_s_bb': fg['alpha_s'], 'epsilon_ds': 0.}
    entries = iter_param_entries(cs)
    for k, v in fixed.items():
        entries[k][1:] = ['fixed', [float(v)]]
    assert free_param_names(cs) == [], free_param_names(cs)

    tmp = tempfile.mkdtemp()
    cfg_path = os.path.join(tmp, 'config.yml')
    yaml.safe_dump(cfg, open(cfg_path, 'w'), sort_keys=False)
    cmd = [sys.executable, '-m', 'bbpower', 'BBCompSep',
           f"--cells_coadded={cells}/cells_coadded.fits",
           f"--cells_noise={cells}/cells_noise.fits",
           f"--cells_fiducial={fiducial_in or cells + '/cells_coadded.fits'}",
           f"--cells_coadded_cov={cells}/cells_coadded.fits",
           f"--output_dir={tmp}", f"--config_copy={tmp}/cc.yml",
           f"--config={cfg_path}"]
    subprocess.run(cmd, check=True)
    shutil.copy(os.path.join(tmp, 'cells_model.fits'), out)
    shutil.rmtree(tmp)


def split_indices(sim, cl_type, t1, t2):
    """Indices of the spectrum cl_type of tracers t1 x t2 in a sacc of split
    spectra (stored as t1 x t2, or as t2 x t1 with the polarizations
    swapped: cl_eb of t1 x t2 = cl_be of t2 x t1)."""
    ind = sim.indices(cl_type, (t1, t2))
    if len(ind) == 0:
        ind = sim.indices('cl_' + cl_type[4:2:-1], (t2, t1))
    return ind


def fiducial_from_sims(sims_list, cells, out):
    """Mean over the sims of their cross-split coadded spectra, in the format
    of cells/cells_coadded.fits."""
    files = [f.strip() for f in open(sims_list) if f.strip()]
    template = sacc.Sacc.load_fits(f'{cells}/cells_coadded.fits')
    first = sacc.Sacc.load_fits(files[0])
    nsplits = len({t.split('_split')[1] for t in first.tracers})
    pairs = [(s1, s2) for s1 in range(1, nsplits + 1)
             for s2 in range(1, nsplits + 1) if s1 != s2]

    # for every spectrum of the template: its indices in the template and,
    # for each pair of different splits, its indices in the sims (the same
    # in every sim, all made by the same BBPowerSpecter run)
    blocks = []
    for cl_type in template.get_data_types():
        for t1, t2 in template.get_tracer_combinations(cl_type):
            ind = template.indices(cl_type, (t1, t2))
            sim_ind = [split_indices(first, cl_type, f'{t1}_split{s1}',
                                     f'{t2}_split{s2}') for s1, s2 in pairs]
            blocks.append((ind, np.array(sim_ind)))

    mean = np.zeros(len(template.mean))
    for f in files:
        spectra = sacc.Sacc.load_fits(f).mean
        for ind, sim_ind in blocks:
            mean[ind] += spectra[sim_ind].mean(axis=0)
    mean /= len(files)

    for i, d in enumerate(template.data):
        d.value = mean[i]
    template.save_fits(out, overwrite=True)
    print(f"mean of {len(files)} sims ({nsplits} splits, cross-split coadd)")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument('--cells', required=True,
                    help='directory with cells_coadded.fits and '
                         'cells_noise.fits (tracers and bandpowers)')
    ap.add_argument('--out', required=True)
    how = ap.add_mutually_exclusive_group(required=True)
    how.add_argument('--fg-params', help='foreground parameters of the sims')
    how.add_argument('--from-sims', help='cells_all_sims.txt of the sims')
    ap.add_argument('--base-config',
                    help='BBPower config of the model (with --fg-params)')
    ap.add_argument('--r', type=float, default=0.,
                    help='r of the CMB of the sims (with --fg-params)')
    ap.add_argument('--fiducial-in', default=None,
                    help='any fiducial sacc with the same tracers, needed by '
                         'BBCompSep to start (with --fg-params; default: '
                         'cells_coadded.fits)')
    args = ap.parse_args()
    cells = os.path.abspath(args.cells)

    if args.fg_params:
        if not args.base_config:
            ap.error('--fg-params needs --base-config')
        fiducial_from_params(args.fg_params, args.base_config, cells,
                             args.out, args.r, args.fiducial_in)
    else:
        fiducial_from_sims(args.from_sims, cells, args.out)
    print(f"written {args.out}")


if __name__ == '__main__':
    main()
