# Support functions for quantum classification
# Author: Jacob Cybulski, jacob[at]enquanted.com
# Aims: Provide support for QNN classifier
# Date: 2024-2026

import os
import numpy as np
import math
import matplotlib.pyplot as plt

# Exponential Moving Target used to smooth the lines 
def smooth_movtarg(scalars, weight):  # Weight between 0 and 1
    last = scalars[0]  # First value in the plot (first timestep)
    smoothed = list()
    for point in scalars:
        smoothed_val = last * weight + (1 - weight) * point  # Calculate smoothed value
        smoothed.append(smoothed_val)                        # Save it
        last = smoothed_val                                  # Anchor the last smoothed value        
    return smoothed

### Plot and compare various performance plots
#   If log_interv is a number, it applies to all curves
#   If it is a list, each number applies to its curve
def multi_perform_plot(pvals, rcParams=(8, 4), yscale='linear', 
                  backplot=False, smooth_weight=0.9, save_plot=None,
                  title='Performance vs iteration', meas_type='Cost', 
                  meas_min=True, labels=[], back_color='linen',
                  line_styles=None, line_cols=None, col_cycle_rep=5,
                  xlim=None, ylim=None, log_interv=1):
    
    if len(pvals) == 0: # Empty list of curves
        return
    if type(log_interv) is int:
        log_int_list = [log_interv]*len(pvals)
    elif type(log_interv) is list:
        log_int_list = log_interv
    else:
        print('*** log_interv must be an interger or a list')
        return
    if type(back_color) == str:
        back_color = [back_color] * len(pvals)

    prop_cycle = plt.rcParams['axes.prop_cycle']
    default_cols = prop_cycle.by_key()['color']
    if line_cols is None: line_cols = default_cols*col_cycle_rep
    if line_styles is None: line_styles = ['solid']*len(line_cols)

    iter = max([len(p) for p in pvals])*max(log_int_list)
    plt.rcParams["figure.figsize"] = rcParams
    plt.title(f'{title} '+('with smoothing ' if smooth_weight>0 else ' ')+
              f'(iter# {iter})')
    plt.xlabel(f'Iteration')
    plt.ylabel(meas_type)
    if xlim is not None: plt.xlim(xlim)
    if ylim is not None: plt.ylim(ylim)
    plt.yscale(yscale)
    for i in range(len(pvals)):
        if backplot:
            plt.plot([x*log_int_list[i] for x in range(len(pvals[i]))], pvals[i], color=back_color[i])
    for i in range(len(pvals)):
        if meas_min:
            lim = 'min'
            sel_val = np.round(min(pvals[i]), 3)
            sel_x = np.argmin(pvals[i])
        else:
            lim = 'max'
            sel_val = np.round(max(pvals[i]), 3)
            sel_x = np.argmax(pvals[i])
        smooth_vals = smooth_movtarg(pvals[i], smooth_weight)
        sel_lab = labels[i] if labels else f'{i}'
        plt.plot([x*log_int_list[i] for x in range(len(pvals[i]))], smooth_vals, 
                 linestyle=line_styles[i], color=line_cols[i],
                 label=f'{sel_lab}  ({lim} {meas_type}={sel_val} @ iter# {sel_x*log_int_list[i]})')
    plt.legend(loc='best', ncol=1)
    if save_plot is not None:
        plt.savefig(save_plot, format='eps')
    plt.show()
