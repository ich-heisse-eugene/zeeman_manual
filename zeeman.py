#!/usr/local/bin/python3.11
#
# Programme aimed on measurements of zeeman shift in stellar polarized spectra
# by means of the center of gravity method and gaussian fitting of line's profile
# Author: Eugene Semenko. Last modification: 04 Oct 2024
# Bug fixes: Dec 2026

from sys import exit
import os
import re
import numpy as np
from astropy.io import fits
from scipy import interpolate, integrate
from scipy.optimize import leastsq
from scipy.stats import shapiro, norm
import argparse
from datetime import datetime
from matplotlib import pyplot as plt
import matplotlib as mpl
from matplotlib.widgets import Button, Slider, Cursor

fontsize = 10
mpl.rcParams['xtick.labelsize'] = fontsize
mpl.rcParams['ytick.labelsize'] = fontsize
mpl.rcParams['font.family'] = 'sans-serif'
# mpl.rcParams['font.serif'] = ['Palatino, Latin Modern Roman']
mpl.rcParams['font.sans-serif'] = ['Tahoma', 'DejaVu Sans', 'Lucida Grande', 'Verdana']

glande = 1.23
c = 299792.458 # speed of light in km/s
const1 = 9.34 * 10**(-13)
const2 = -4.67 * 10**(-13)
FAIL = -99999999	# marker of a failed measurement in the .res file

# Output data: only lines confirmed with "Write results" end up here
Be_gs = np.array([])
Be_cog = np.array([])
fld_factor = np.array([])
v_stockes = np.array([])
bs_v = np.array([])
bs_fl = np.array([])
bs_fld = np.array([])
v_ref = np.array([])
written_lines = []	# centres of written lines, to catch duplicates

SPEC = None	# the spectrum, read once in the main block

# General functions
def interpol_spec(w, r, wl, d):
	tck = interpolate.splrep(w, r, s=0)
	ri = interpolate.splev(wl, tck, der=d)
	return ri

def contin_def(w, r1):
	k = (r1[-1] - r1[0]) / (w[-1] - w[0])
	b = r1[0] - k * w[0]
	return k * w + b, w, r1

# p[3] is the FWHM: exp(-4 ln2 (x-x0)^2 / FWHM^2)
gauss = lambda p, x: p[0] - p[1] * np.exp(-(4.*np.log(2.) * (x - p[2])**2)/ p[3]**2)

errfunc = lambda p, x, y: y - gauss(p, x)

def pair_names(fname):
	""" <root>_1.fits / <root>_2.fits (also .fit, .fts, .gz) -> (file_1, file_2, root) """
	m = re.search(r'_([12])(\.f(?:its?|ts)(?:\.gz)?)$', fname, flags=re.IGNORECASE)
	if m is None:
		exit(f"Input file must be named <root>_1.fits or <root>_2.fits, got: {fname}")
	root, ext = fname[:m.start()], m.group(2)
	return root + '_1' + ext, root + '_2' + ext, root

def read_polar_fits(fname):
	try:
		with fits.open(fname) as hdu:
			hdr = hdu[0].header
			data = np.asarray(hdu[0].data, dtype=float)
	except Exception as e:
		exit(f"Error: cannot read {fname}: {e}")
	npix = hdr['NAXIS1']
	cdelt = hdr['CDELT1'] if 'CDELT1' in hdr else hdr['CD1_1']
	# FITS pixels are counted from 1, numpy from 0
	wl = hdr['CRVAL1'] + (np.arange(npix) + 1 - hdr['CRPIX1']) * cdelt
	if hdr['NAXIS'] == 3:
		r = data[0, 0, :]
	elif hdr['NAXIS'] == 1:
		r = data
	else:
		r = data[0]
	return wl, r, cdelt

def sigma_clip(x, nsig=3., niter=5):
	""" Iterative nsig clipping of finite values; returns a new array. """
	x = x[np.isfinite(x)]
	for _ in range(niter):
		if len(x) < 4:
			break
		keep = np.abs(x - np.mean(x)) <= nsig * np.std(x, ddof=1)
		if keep.all():
			break
		x = x[keep]
	return x

def wls(x, y, w):
	""" Weighted least squares y = a + b*x. Returns a, b, sigma_a, sigma_b (formal). """
	S, Sx, Sy = np.sum(w), np.sum(w*x), np.sum(w*y)
	Sxx, Sxy = np.sum(w*x*x), np.sum(w*x*y)
	det = S*Sxx - Sx**2
	a = (Sxx*Sy - Sx*Sxy) / det
	b = (S*Sxy - Sx*Sy) / det
	return a, b, np.sqrt(Sxx / det), np.sqrt(S / det)

def corr_length(r, maxlag=500):
	""" Integrated autocorrelation length (pixels) of residuals r. """
	r = r - r.mean()
	maxlag = min(maxlag, len(r) // 4)
	var = np.dot(r, r)
	tau = 1.
	for k in range(1, maxlag):
		rho = np.dot(r[:-k], r[k:]) / var
		if rho <= 0:
			break
		tau += 2 * rho
	return tau

def block_bootstrap(x, y, w, L, nboot=1000, seed=0):
	""" Moving-block bootstrap of the slope (keeps correlated neighbours together). """
	rng = np.random.default_rng(seed)
	n = len(x)
	nblk = int(np.ceil(n / L))
	offs = np.arange(L)
	b = np.empty(nboot)
	for k in range(nboot):
		idx = ((rng.integers(0, n, nblk)[:, None] + offs) % n).ravel()[:n]
		b[k] = wls(x[idx], y[idx], w[idx])[1]
	return np.std(b, ddof=1)

def regress(x, y):
	""" V/I = a + <Bz> * x. No per-pixel errors exist here, so the error comes from
	the residual scatter; a block bootstrap guards against correlated pixels and
	the larger of the two errors is quoted. """
	w = np.ones_like(x)
	N = len(x)
	a, b, sigma_a, sigma_b = wls(x, y, w)
	res = y - a - b*x
	rms = np.sqrt(np.sum(res**2) / (N - 2))
	sigma_a *= rms
	sigma_b_ls = sigma_b * rms
	tau = corr_length(res)
	L = max(5, int(np.ceil(5 * tau)))
	sigma_b_boot = block_bootstrap(x, y, w, L)
	return a, b, sigma_a, max(sigma_b_ls, sigma_b_boot), sigma_b_ls, sigma_b_boot, rms, tau, L

def hist_bins(n, nmax):
	return nmax if n >= 30 else max(1, int(np.ceil(np.log2(n))) + 1)	# Sturges

def bisectors(wl, par, r1, r2, v0, v0r1, v0r2):
	# each wing keeps its own wavelengths (the centres of I, r1 and r2 differ)
	lw_i, li = wl[wl <= v0], par[wl <= v0]
	rw_i, ri = wl[wl >= v0], par[wl >= v0]
	lw_1, l1 = wl[wl <= v0r1], r1[wl <= v0r1]
	rw_1, rr1 = wl[wl >= v0r1], r1[wl >= v0r1]
	lw_2, l2 = wl[wl <= v0r2], r2[wl <= v0r2]
	rw_2, rr2 = wl[wl >= v0r2], r2[wl >= v0r2]
	none = (None, None, None, None, None)
	if min(len(li), len(ri), len(l1), len(rr1), len(l2), len(rr2)) < 4:	# cubic spline needs 4 points
		return none
	flux_bs = np.linspace(np.max([np.min(li), np.min(ri)]), np.min([np.max(li), np.max(ri)]), len(li) + len(ri))
	try:
		left_wing_wi = interpol_spec(np.flip(li), np.flip(lw_i), flux_bs, 0)
		right_wing_wi = interpol_spec(ri, rw_i, flux_bs, 0)
		left_wing_wr1 = interpol_spec(np.flip(l1), np.flip(lw_1), flux_bs, 0)
		right_wing_wr1 = interpol_spec(rr1, rw_1, flux_bs, 0)
		left_wing_wr2 = interpol_spec(np.flip(l2), np.flip(lw_2), flux_bs, 0)
		right_wing_wr2 = interpol_spec(rr2, rw_2, flux_bs, 0)
	except Exception:
		# wings that are not monotonic (noise, blends) cannot be inverted
		return none
	bs_i = (left_wing_wi + right_wing_wi) / 2.
	bs_r1 = (left_wing_wr1 + right_wing_wr1) / 2.
	bs_r2 = (left_wing_wr2 + right_wing_wr2) / 2.
	return (c * (bs_i - v0))/v0, flux_bs, bs_r1, bs_r2, bs_i


# Define classes
class ZSpec(object):
	def __init__(self, fname):
		f1name, f2name, _ = pair_names(fname)
		wl1, r1, cdelt1 = read_polar_fits(f1name)
		wl2, r2, cdelt2 = read_polar_fits(f2name)
		# Below are the class attributes
		self.wli = np.arange(max(wl1[0],wl2[0]), min(wl1[-1],wl2[-1]), cdelt1)
		self.ri1 = interpol_spec(wl1, r1, self.wli, 0)
		self.ri2 = interpol_spec(wl2, r2, self.wli, 0)
		self.istockes = (self.ri1 + self.ri2) / 2.0
		self.vstockes = (self.ri1 - self.ri2) / (self.ri1 + self.ri2)

	def analyse(self):
		global report_fh
		global argsbs
		mpl.rcParams['text.usetex'] = True
		# Work on copies: pressing "Analyse" again must not clip the data again
		Be_cog_a = sigma_clip(Be_cog)
		Be_gs_a = sigma_clip(Be_gs)
		nl_cog = len(Be_cog_a)
		nl_gauss = len(Be_gs_a)
		if nl_cog < 3 or nl_gauss < 3:
			print(f"Analysis needs at least 3 written lines (have {nl_cog} COG, {nl_gauss} Gauss)")
			return
		mean_be_cog = np.mean(Be_cog_a)
		sigma_be_cog = np.std(Be_cog_a, ddof=1)
		mean_be_gauss = np.mean(Be_gs_a)
		sigma_be_gauss = np.std(Be_gs_a, ddof=1)
		nlines = np.max((nl_cog, nl_gauss))
		cog_d, cog_pval = shapiro(Be_cog_a)
		gauss_d, gauss_pval = shapiro(Be_gs_a)
		report = []
		report.append("===========================")
		report.append("Classic positional methods:")
		report.append("---------------------------------------------------------")
		report.append(f"Be(COG)   = {mean_be_cog:.0f} ± {sigma_be_cog/np.sqrt(nl_cog):.0f} G (± {sigma_be_cog:.0f} G), {nl_cog} lines")
		report.append(f"Be(Gauss)  = {mean_be_gauss:.0f} ± {sigma_be_gauss/np.sqrt(nl_gauss):.0f} G (± {sigma_be_gauss:.0f} G), {nl_gauss} lines")
		report.append("---------------------------------------------------------")
		report.append("Shapiro-Wilk normality test:")
		report.append(f"COG: D = {cog_d:.4f}, p-value = {cog_pval:.4f}")
		report.append(f"Gaussian fit: D = {gauss_d:.4f}, p-value = {gauss_pval:.4f}")
		report.append("============================")
		# Regression
		a, b, sigma_a, sigma_b, sigma_b_ls, sigma_b_boot, rms, tau, L = regress(fld_factor, v_stockes)
		N = len(fld_factor)
		report.append("======================")
		report.append("Regressional analysis:")
		report.append(f"<Bz> = {b:.0f} ± {sigma_b:.0f} G  (LSQ ± {sigma_b_ls:.0f}, block bootstrap ± {sigma_b_boot:.0f}, "
			f"corr. length {tau:.1f} px, block {L} px)")
		report.append(f"N = {N} points, rms of V/I residuals = {rms:.2e} (S/N ≈ {1./rms:.0f})")
		report.append("======================")
		with open(report_fh, 'w') as fp:
			fp.write("\n".join(report) + "\n")
		print("\n".join(report))
		# Visualization. Classic
		nbins = hist_bins(nlines, 10)
		fig_c = plt.figure(figsize=(8, 3), layout='constrained')
		ax_c = fig_c.add_subplot(1,2,1)
		nn, bins, _ = ax_c.hist(Be_cog_a, nbins, color='#75bbfd', density=True, histtype='bar', align='mid', alpha=0.7)
		pdf1 = norm.pdf(bins, mean_be_cog, sigma_be_cog)
		ax_c.plot(bins, pdf1, 'k--', linewidth=2)
		ax_c.set_xlabel(r"$B_\mathrm{z}$(COG) (G)",  fontsize=fontsize)
		ax_c.set_ylabel(r"Frequency", fontsize=fontsize)
		ax1_c = fig_c.add_subplot(1,2,2)
		nn, bins, _ = ax1_c.hist(Be_gs_a, nbins, color='#ff796c', density=True, histtype='bar', align='mid', alpha=0.7)
		pdf1 = norm.pdf(bins, mean_be_gauss, sigma_be_gauss)
		ax1_c.plot(bins, pdf1, 'k--', linewidth=2)
		ax1_c.set_xlabel(r"$B_\mathrm{z}$(gaussian) (G)",  fontsize=fontsize)
		ax1_c.set_ylabel(r"Frequency", fontsize=fontsize)
		fig_c.savefig(report_fh+".positional.distrib.pdf", dpi=250)
		# Visualization.Regression
		fig_r = plt.figure(figsize=(15,6), layout='constrained')
		ax1_r = fig_r.add_subplot(2,1,1)
		ax1_r.tick_params(axis='both', direction='in')
		ax1_r.xaxis.set_ticks_position('both')
		ax1_r.yaxis.set_ticks_position('both')
		ax2_r = fig_r.add_subplot(2,1,2)
		ax2_r.tick_params(axis='both', direction='in')
		ax2_r.xaxis.set_ticks_position('both')
		ax2_r.yaxis.set_ticks_position('both')
		ax1_r.set_title(rf"$\langle B_z\rangle =\, {b:.0f}\,\pm\,{sigma_b:.0f}$ (G), $N = {N}$")
		ax1_r.set_xlabel(r'$-4.67\cdot10^{-13} g_{eff} \lambda^2 \frac{1}{I} \frac{\mathrm{d}I}{\mathrm{d}\lambda}$')
		ax1_r.set_ylabel(r'$V/I$')
		ax1_r.plot(fld_factor, v_stockes, marker='s', ms=0.8, color='#5cac2d', ls='')
		ax1_r.errorbar(fld_factor, v_stockes, yerr=rms, ecolor='#96ae8d', elinewidth=0.8, fmt="none", markeredgewidth=0)
		ax1_r.plot(fld_factor, b * fld_factor + a, color='#0504aa', lw=1, ls='-')
		ax2_r.set_xlabel(r"$\lambda\, (\mathrm{\AA})$")
		ax2_r.set_ylabel(r"$I,\, V/I\cdot5+1.05$")
		ax2_r.plot(self.wli, self.istockes, ls='-', color='#be0119', lw=0.8)
		ax2_r.plot(self.wli, self.vstockes*5 + 1.05, ls='-', color='#5cac2d', lw=0.8)
		# draw histograms
		mu_vsub = np.mean(v_stockes)
		sigma_vsub = np.std(v_stockes, ddof=1)
		mu_mfield = np.mean(fld_factor)
		sigma_mfield = np.std(fld_factor, ddof=1)
		fig_r.savefig(report_fh+".regression.pdf", dpi=350)
		fig2_r = plt.figure(figsize=(12,4), layout='constrained')
		ax21_r = fig2_r.add_subplot(1,2,1)
		ax22_r = fig2_r.add_subplot(1,2,2)
		nsub = hist_bins(len(v_stockes), 15)
		ax21_r.set_xlabel(r'$V/I$')
		nn, bins, _ = ax21_r.hist(v_stockes, bins=nsub, density=True, histtype='bar', align='mid', color='#39ad48', alpha=0.7)
		pdf1 = norm.pdf(bins, mu_vsub, sigma_vsub)
		ax21_r.plot(bins, pdf1, 'r--', linewidth=2)
		ax22_r.set_xlabel(r'$-4.67\cdot10^{-13} g_{eff} \lambda^2 \frac{1}{I} \frac{\mathrm{d}I}{\mathrm{d}\lambda}$')
		nn, bins, _ = ax22_r.hist(fld_factor, bins=nsub, density=True, histtype='bar', align='mid', color='#39ad48', alpha=0.7)
		pdf2 = norm.pdf(bins, mu_mfield, sigma_mfield)
		ax22_r.plot(bins, pdf2, 'r--', linewidth=2)
		fig2_r.savefig(report_fh+".regression.distrib.pdf", dpi=250)
		# Visualization. Bisectors
		if argsbs and len(bs_fld) > 0:
			idx_filter = np.where((bs_fld >= (np.mean(bs_fld) - 5*sigma_be_gauss)) & (bs_fld <= (np.mean(bs_fld) + 5*sigma_be_gauss)))
			bs_v_a = bs_v[idx_filter]
			bs_fl_a = bs_fl[idx_filter]
			bs_fld_a = bs_fld[idx_filter]
			v_ref_a = v_ref[idx_filter]
			fig_b = plt.figure(figsize=(10,6), layout='constrained')
			ax1_b = fig_b.add_subplot(2,1,1)
			ax2_b = fig_b.add_subplot(2,1,2)
			ax1_b.set_title(rf"Longitudinal field derived from bisectors")
			ax1_b.set_xlabel(r'Velocity, km\,s$^{-1}$')
			ax1_b.set_ylabel(r'$\langle B_{l} \rangle$, G')
			ax2_b.set_xlabel(r'Relative flux')
			ax2_b.set_ylabel(r'$\langle B_{l} \rangle$, G')
			ax1_b.plot(bs_v_a, bs_fld_a, 'b.', ms=2.8)
			ax2_b.plot(bs_fl_a, bs_fld_a, 'r.', ms=2.8)
			with open(report_fh+".bs", 'w') as fp:
				fp.write("# ======================\n")
				fp.write("# Bisectors:\n")
				fp.write("# V(km/s)      Flux      Bz      lam0(A):\n")
				fp.write("# ======================\n")
				for i in range(len(bs_fld_a)):
					fp.write(f"{bs_v_a[i]:.2f}\t{bs_fl_a[i]:.2f}\t{bs_fld_a[i]:.0f}\t{v_ref_a[i]:.4f}\n")
			fig_b.savefig(report_fh+".bissectors.pdf", dpi=350)
		plt.show()


class ZLine(object):
	""" One selected line. Measurements are kept here and only go into the
	global result arrays when the line is written ("Write results"). """
	def __init__(self):
		self.wl = None
		self.r1 = None
		self.r2 = None
		self.vss = None
		self.iss = None
		self.ok = False
		self.res = None

	def close(self):
		pass

	def change_range(self, wl0, width):
		self.wl = None
		self.ok = False
		idx = np.where((SPEC.wli >= wl0) & (SPEC.wli <= wl0+width))[0]
		if len(idx) < 5:
			return
		wl_t = SPEC.wli[idx]
		r1_t = SPEC.ri1[idx]
		r2_t = SPEC.ri2[idx]
		iss_t = (r1_t + r2_t) / 2.
		icent = np.argmin(iss_t)
		if icent < 2 or icent > len(iss_t) - 3:
			print("Line minimum is at the edge of the selection: shift or widen it")
			return
		ileft = np.argmax(iss_t[:icent])
		iright = icent + 1 + np.argmax(iss_t[icent+1:-1]) + 1	# as before: the last pixel is not used
		if iright - ileft < 5:
			return
		self.wl = wl_t[ileft: iright]
		self.r1 = r1_t[ileft: iright]
		self.r2 = r2_t[ileft: iright]
		self.iss = iss_t[ileft: iright]
		self.vss = (self.r1 - self.r2) / (self.r1 + self.r2)

	def measure_line(self):
		global argsbs
		self.ok = False
		if self.wl is None:
			print("No valid line in the selection")
			return False
		self.cont1, self.nwl1, nr1 = contin_def(self.wl, self.r1)
		self.cont2, self.nwl2, nr2 = contin_def(self.wl, self.r2)
		cont, wlc, nrc = contin_def(self.wl, self.iss)
		print(f"Line spans from {self.wl[0]:.4f} to {self.wl[-1]:.4f}")
		# Measure shift by COG method
		self.cent1 = FAIL; self.cent2 = FAIL; self.becog = FAIL
		try:
			int11 = integrate.simpson(self.nwl1 * (self.cont1 - nr1), x=self.nwl1)
			int12 = integrate.simpson(self.cont1 - nr1, x=self.nwl1)
			int21 = integrate.simpson(self.nwl2 * (self.cont2 - nr2), x=self.nwl2)
			int22 = integrate.simpson(self.cont2 - nr2, x=self.nwl2)
			if int12 != 0 and int22 != 0 and np.all(np.isfinite([int11, int12, int21, int22])):
				self.cent1 = int11 / int12
				self.cent2 = int21 / int22
				self.becog = (self.cent1 - self.cent2) / (const1 * ((self.cent1+self.cent2)/2.)**2 * glande)
				print(f"Center-of-gravity: centers at {self.cent1:9.4f} Å         and {self.cent2:9.4f} Å,         Be = {self.becog:.0f} G")
		except Exception as e:
			print(f"COG failed: {e}")
		cog_ok = self.becog != FAIL
		# Gaussian fit. Initial parameters: continuum, depth, centre, FWHM
		cent_guess = (self.cent1 + self.cent2) / 2. if cog_ok else self.wl[np.argmin(self.iss)]
		fwhm0 = 0.4 * (self.wl[-1] - self.wl[0])
		p00 = np.array([max(cont), max(cont) - min(self.iss), cent_guess, fwhm0])
		p1 = np.array([max(self.cont1), max(self.cont1) - min(self.r1), self.cent1 if cog_ok else cent_guess, fwhm0])
		p2 = np.array([max(self.cont2), max(self.cont2) - min(self.r2), self.cent2 if cog_ok else cent_guess, fwhm0])
		# I parameter
		self.gcent0 = FAIL; self.depth0 = FAIL
		try:
			opt0, ier0 = leastsq(errfunc, p00, args=(self.wl, self.iss), maxfev=10000)
			if ier0 in (1, 2, 3, 4):
				self.gcent0 = opt0[2]
				self.depth0 = opt0[1]
				print(f"Line is centered @ {self.gcent0:.4f} Å")
		except Exception as e:
			print(f"Cannot fit I parameter: {e}")
		# RCP and LCP
		self.gcent1 = FAIL; self.gcent2 = FAIL; self.begauss = FAIL
		fwhm1 = FAIL; fwhm2 = FAIL
		try:
			opt1, pcov1, infodict1, errmsg1, ier1 = leastsq(errfunc, p1, args=(self.wl, self.r1), maxfev=10000, full_output=True)
			opt2, pcov2, infodict2, errmsg2, ier2 = leastsq(errfunc, p2, args=(self.wl, self.r2), maxfev=10000, full_output=True)
		except Exception as e:
			print(f"Gauss fit failed: {e}")
			pcov1 = pcov2 = None; ier1 = ier2 = 0
		if pcov1 is not None and pcov2 is not None and ier1 in (1, 2, 3, 4) and ier2 in (1, 2, 3, 4):
			s_sq1 = (errfunc(opt1, self.wl, self.r1)**2).sum()/(len(self.r1)-len(p1))
			s_sq2 = (errfunc(opt2, self.wl, self.r2)**2).sum()/(len(self.r2)-len(p2))
			errors1 = np.sqrt(np.abs(np.diag(pcov1 * s_sq1)))
			errors2 = np.sqrt(np.abs(np.diag(pcov2 * s_sq2)))
			self.fit_wl = np.linspace(self.wl[0], self.wl[-1], len(self.wl)*10)
			self.func1 = gauss(opt1, self.fit_wl)
			self.func2 = gauss(opt2, self.fit_wl)
			self.gcent1 = opt1[2]; self.gcent2 = opt2[2]
			fwhm1 = abs(opt1[3]); fwhm2 = abs(opt2[3])
			self.begauss = (self.gcent1 - self.gcent2) / (const1 * ((self.gcent1+self.gcent2)/2.)**2 * glande)
			flag = "" if (errors1[2] <= 0.05 and errors2[2] <= 0.05) else " (BIG UNCERTAINTY!)"
			print("Gauss fit:         centers at %.4f (±%.4f) and %.4f (±%.4f), Be = %.0f G%s" %(self.gcent1, errors1[2], self.gcent2, errors2[2], self.begauss, flag))
		else:
			print("Gauss fit did not converge")
		gauss_ok = self.begauss != FAIL
		self.shift_cog = (self.cent1 - self.cent2) if cog_ok else FAIL
		self.shift_g = (self.gcent1 - self.gcent2) if gauss_ok else FAIL
		self.res = np.vstack((self.cent1, self.cent2, self.shift_cog, int(self.becog), self.gcent1, self.gcent2, self.shift_g, int(self.begauss), fwhm1, fwhm2, self.gcent0, self.depth0, glande))
		# Contribution to the regression
		tck = interpolate.splrep(self.wl, self.iss, s=0)
		iss_der = interpolate.splev(self.wl, tck, der=1)
		self.fld_loc = const2 * glande * self.wl**2 * (1./self.iss) * iss_der
		self.vss_loc = self.vss.copy()
		# Analysis of bisectors
		self.bs_res = None
		if argsbs and gauss_ok and self.gcent0 != FAIL:
			if np.min([self.iss[0], self.iss[-1]])/np.max([self.iss[0], self.iss[-1]]) >= 0.7 and \
			   np.min(self.iss)/np.min([self.iss[0], self.iss[-1]]) <= 0.9:
				bs, bs_flux, bs1_w, bs2_w, bs_w = bisectors(self.wl, self.iss, self.r1, self.r2, self.gcent0, self.gcent1, self.gcent2)
				if bs is not None:
					be_bs = (bs1_w - bs2_w) / (const1 * self.gcent0**2 * glande)
					idx_sort = np.argsort(bs)
					self.bs_res = (be_bs[idx_sort], bs_flux[idx_sort], bs[idx_sort], np.repeat(self.gcent0, len(bs)))
					print(f"Bisectors: line {self.gcent0:.3f} has {len(bs)} points")
					output_line = "line_"+str(f"{self.gcent0:.1f}.dat")
					output_bs = "bs_"+str(f"{self.gcent0:.1f}.dat")
					np.savetxt("bisectors" + os.path.sep + output_line, np.vstack((self.wl, self.iss, self.r1, self.r2)).transpose(), fmt="%.4f", header="wl  I  r1  r2")
					np.savetxt("bisectors" + os.path.sep + output_bs, np.vstack((bs, bs_flux, bs1_w, bs2_w, bs_w)).transpose(), fmt="%.4f", header="V(km/s)  Flux   lbs_r1, lbs_r2, lbs_i")
				else:
					print("Bisectors: the line wings cannot be inverted (noise or blend)")
		self.ok = cog_ok or gauss_ok
		return self.ok

	def commit(self):
		""" Add this line's measurements to the global results. """
		global Be_gs, Be_cog, fld_factor, v_stockes, bs_v, bs_fl, bs_fld, v_ref
		Be_cog = np.append(Be_cog, self.becog if self.becog != FAIL else np.nan)
		Be_gs = np.append(Be_gs, self.begauss if self.begauss != FAIL else np.nan)
		fld_factor = np.append(fld_factor, self.fld_loc)
		v_stockes = np.append(v_stockes, self.vss_loc)
		if self.bs_res is not None:
			bs_fld = np.append(bs_fld, self.bs_res[0])
			bs_fl = np.append(bs_fl, self.bs_res[1])
			bs_v = np.append(bs_v, self.bs_res[2])
			v_ref = np.append(v_ref, self.bs_res[3])


class Graphics(object):
	def __init__(self, wl, r1, r2):	# Initialize graphics using Matplotlib
		global mask
		self.wli = wl
		self.ri1 = r1
		self.ri2 = r2
		self.wl_msk = np.array([])
		self.dwl_msk = np.array([])
		self.band = None
		self.band_msk = None
		self.line = None
		self.cid1 = None
		self.fig1 = plt.figure(figsize=(15,6))
		self.ax1 = self.fig1.add_subplot(1,1,1)
		self.ax1.tick_params(axis='both', direction='in')
		self.ax1.xaxis.set_ticks_position('both')
		self.ax1.yaxis.set_ticks_position('both')
		self.lc = 0
		plt.subplots_adjust(bottom=0.35)
		self.ax1.set_xlabel('Wavelength (Å)')
		self.ax1.set_ylabel('Residual intensity')
		if mask == "":
			# Widgets
			# Button "Select line"
			axis_line = self.fig1.add_axes([0.04, 0.025, 0.1, 0.04])
			self.button_line = Button(axis_line, 'Select line', color='#d8dcd6', hovercolor='0.975')
			self.button_line.on_clicked(self.lineselect)
			# Button "Measure line"
			axis_measure = self.fig1.add_axes([0.15, 0.025, 0.1, 0.04])
			self.button_measure = Button(axis_measure, 'Measure line', color='#d8dcd6', hovercolor='0.975')
			self.button_measure.on_clicked(self.measure_line)
			# Button "Write result"
			axis_writeout = self.fig1.add_axes([0.26, 0.025, 0.1, 0.04])
			self.button_writeout = Button(axis_writeout, 'Write results', color='#a6c875', hovercolor='0.975')
			self.button_writeout.on_clicked(self.write_line)
			# Button "Dump line"
			axis_dumpline = self.fig1.add_axes([0.37, 0.025, 0.1, 0.04])
			self.button_dumpline = Button(axis_dumpline, 'Dump line', color='#d8dcd6', hovercolor='0.975')
			self.button_dumpline.on_clicked(self.dump_line)
		# Button "Save mask"
		axis_savemask = self.fig1.add_axes([0.48, 0.025, 0.1, 0.04])
		if mask == "":
			name = 'Save mask'
		else:
			name = 'Measure by mask'
		self.button_savemask = Button(axis_savemask, name, color='#d8dcd6', hovercolor='0.975')
		if mask == "":
			self.button_savemask.on_clicked(self.save_mask)
		else:
			self.button_savemask.on_clicked(self.measure_mask)
		# Button "Analyse"
		axis_analyse = self.fig1.add_axes([0.59, 0.025, 0.1, 0.04])
		self.button_analyse = Button(axis_analyse, 'Analyse results', color='#75bbfd', hovercolor='0.975')
		self.button_analyse.on_clicked(self.analyse)
		# Button "Reset plot"
		axis_reset = self.fig1.add_axes([0.74, 0.025, 0.1, 0.04])
		self.button_reset = Button(axis_reset, 'Reset plot', color='#fdaa48', hovercolor='0.975')
		self.button_reset.on_clicked(self.reset)
		# Button "Exit"
		axis_exit = self.fig1.add_axes([0.85, 0.025, 0.1, 0.04])
		self.button_exit = Button(axis_exit, 'Exit app.', color='#ff474c', hovercolor='0.975')
		self.button_exit.on_clicked(self.exit)
		# draw initial plot
		self.draw_spectrum()
		if mask != "":
			self.readin_mask(mask)
		# keep a reference, otherwise the cursor can be garbage-collected
		self.cursor = Cursor(self.ax1, useblit=True, color='#e50000', linewidth=0.5)
		# Controls
		if mask != "":
			# Slider "Shift mask"
			axis_shiftmask = self.fig1.add_axes([0.15, 0.10, 0.65, 0.03])
			self.slider_shiftmask = Slider(axis_shiftmask, 'Shift mask [km/s]', -150, 150, valinit=0)
			self.slider_shiftmask.on_changed(self.shiftmask)
		else:
			# Slider "line width"
			axis_width = self.fig1.add_axes([0.15, 0.1, 0.65, 0.03])
			self.slider_width = Slider(axis_width, 'Selection Width', 0.5, 22.0, valinit=1.4)
			self.slider_width.on_changed(self.change_range)
			# Slider "line center"
			axis_shift = self.fig1.add_axes([0.15, 0.20, 0.65, 0.03])
			self.slider_shift = Slider(axis_shift, 'Selection shift', -6., 6., valinit=0.)
			self.slider_shift.on_changed(self.change_range)
		plt.show()

	def redraw(self):
		# plt.draw() redraws the *current* figure, which after "Analyse" is
		# an analysis figure; always redraw the main window explicitly
		self.fig1.canvas.draw_idle()

	def mark(self, artist):
		# every mark is explicitly clipped to the spectrum axes
		artist.set_clip_on(True)
		artist.set_clip_path(self.ax1.patch)
		return artist

	def draw_spectrum(self):
		self.ax1.plot(self.wli, self.ri1, linestyle='-', lw=1.1, marker='.', ms=1.2, color='#fc5a50')
		self.ax1.plot(self.wli, self.ri2, linestyle='-', lw=1, marker='.', ms=1.2, color='#069af3')
		self.ax1.set_xlim([self.wli[0]-1., self.wli[-1]+1.])
		self.ax1.set_xlabel('Wavelength (Å)')
		self.ax1.set_ylabel('Residual intensity')

	def lineselect(self, event):
		if self.cid1 is not None:	# "Select line" pressed twice
			self.fig1.canvas.mpl_disconnect(self.cid1)
		print("Mark center of measured line")
		self.cid1 = self.fig1.canvas.mpl_connect('button_press_event', self.selected)

	def selected(self, event):
		# ignore clicks outside the spectrum (buttons, sliders) and other buttons
		if event.button != 1 or event.inaxes is not self.ax1 or event.xdata is None:
			return
		self.fig1.canvas.mpl_disconnect(self.cid1)
		self.cid1 = None
		yc = self.ax1.get_ylim()
		self.lc = event.xdata
		# the previous selection band is removed, not left on the plot
		if self.band is not None:
			self.band.remove()
			self.band = None
		self.line = ZLine()
		self.slider_shift.eventson = False
		self.slider_shift.reset()
		self.slider_shift.eventson = True
		width = self.slider_width.val
		center = self.lc
		self.band = self.mark(self.ax1.bar(center, width=width, height=max(self.ri1), color='#929591', alpha=0.3, align='center')[0])
		self.ax1.set_ylim(yc[0], yc[1])
		self.redraw()
		self.line.change_range(center-width/2., width)

	def change_range(self, event):
		if self.band is None or self.line is None:	# no line selected yet
			return
		width = self.slider_width.val
		center = self.lc + self.slider_shift.val
		self.band.set_width(width)
		self.band.set_x(center-width/2.)
		self.redraw()
		self.line.change_range(center-width/2., width)

	def measure_line(self, event):
		if self.line is None:
			print("Select a line first")
			return
		if self.line.measure_line() and hasattr(self.line, 'func1') and self.line.begauss != FAIL:
			self.mark(self.ax1.plot(self.line.fit_wl, self.line.func1, ls='-', color='#8f1402', lw=1)[0])
			self.mark(self.ax1.plot(self.line.fit_wl, self.line.func2, ls='-', color='#010fcc', lw=1)[0])
			mingfit = min(min(self.line.func1), min(self.line.func2))
			self.mark(self.ax1.plot([self.line.gcent1, self.line.gcent1], [mingfit-0.03, mingfit-0.01], ls='-', color='#8f1402', lw=0.7)[0])
			self.mark(self.ax1.plot([self.line.gcent2, self.line.gcent2], [mingfit-0.03, mingfit-0.01], ls='-', color='#010fcc', lw=0.7)[0])
			self.redraw()

	def analyse(self, event):
		SPEC.analyse()

	def measure_mask(self, event):
		for ln in range(len(self.wl_msk)):
			self.line = ZLine()
			self.line.change_range(self.wl_msk[ln]-self.dwl_msk[ln], 2 * self.dwl_msk[ln])
			self.measure_line(None)
			self.write_line(None)
		self.line = None
		print("Measuring using the mask has completed.")

	def readin_mask(self, file_mask):
		self.wl_msk, self.dwl_msk = np.loadtxt(file_mask, unpack=True, usecols=(0,1), delimiter=';', comments='#', ndmin=2)
		self.wl0_msk = self.wl_msk.copy()
		self.draw_mask()

	def draw_mask(self):
		self.band_msk = self.ax1.bar(self.wl_msk, width=self.dwl_msk*2., height=max(self.ri1), color='orange', alpha=0.3, align='center')
		for p in self.band_msk:
			self.mark(p)
		self.redraw()

	def shiftmask(self, event):
		yc = self.ax1.get_ylim()
		self.wl_msk = self.wl0_msk * np.sqrt((1. + self.slider_shiftmask.val/c)/(1. - self.slider_shiftmask.val/c))
		for i in range(len(self.wl_msk)):
			self.band_msk[i].set_x(self.wl_msk[i]-self.dwl_msk[i])
		self.ax1.set_ylim(yc[0], yc[1])
		self.redraw()

	def reset(self, event):
		global mask
		self.ax1.clear()
		self.band = None
		self.line = None
		self.draw_spectrum()
		if mask == "":
			self.slider_width.reset()
			self.slider_shift.reset()
		else:
			self.draw_mask()	# clear() removed the mask bands
			self.slider_shiftmask.reset()
		self.redraw()

	def write_line(self, event):
		global fh, mask
		if self.line is None or not self.line.ok or self.line.res is None:
			print("...skipped")
			return
		ctr = self.line.gcent0 if self.line.gcent0 != FAIL else np.mean(self.line.wl)
		if any(abs(ctr - w) < 0.05 for w in written_lines):
			print(f"...skipped: the line at {ctr:.3f} Å has already been written")
			return
		np.savetxt(fh, self.line.res.transpose(), fmt='%10.4f')
		fh.flush()
		self.line.commit()
		written_lines.append(ctr)
		self.line.close()
		print("...saved")
		if self.line.begauss != FAIL:
			x_s = (self.line.gcent1 + self.line.gcent2)/2
			y_s = min(min(self.line.func1), min(self.line.func2)) - 0.06
		else:
			x_s, y_s = ctr, min(self.line.iss) - 0.06
		self.mark(self.ax1.text(x_s, y_s, 'S', ha='center', clip_on=True))
		if mask == "":	# in mask mode the mask already holds this line
			self.wl_msk = np.append(self.wl_msk, np.mean(self.line.wl))
			self.dwl_msk = np.append(self.dwl_msk, np.mean(self.line.wl)-self.line.wl[0])
		self.redraw()

	def save_mask(self, event):
		global mask_fh
		output = np.zeros(self.wl_msk.size, dtype=[('wave', float), ('width', float), ('id', 'U32'), ('lande', float)])
		output['wave'] = self.wl_msk
		output['width'] = self.dwl_msk
		output['id'] = np.repeat('NoID', len(self.wl_msk))
		output['lande'] = glande * np.ones(len(self.wl_msk))
		try:
			np.savetxt(mask_fh, output, header='Wl0  ;  dWl  ;   ID   ;  g_lande', fmt="%.4f; %.4f; %s; %.2f")
			print(f"Mask {mask_fh} saved.")
		except Exception as e:
			print(f"Cannot save mask {mask_fh}: {e}")

	def dump_line(self, event):
		# Make text dump of lines
		if self.line is None or self.line.wl is None:
			print("Select a line first")
			return
		outname = str(int(np.mean(self.line.wl)))
		np.savetxt(outname+'_1.line', np.vstack((self.line.wl, self.line.r1)).transpose(), fmt='%10.4f', delimiter='\t')
		np.savetxt(outname+'_2.line', np.vstack((self.line.wl, self.line.r2)).transpose(), fmt='%10.4f', delimiter='\t')

	def exit(self, event):
		self.ax1.set_xlim([self.wli[0]-1., self.wli[-1]+1.])
		self.ax1.set_ylim([0, 1.1])
		self.fig1.savefig(report_fh+".visual.pdf", dpi=350)
		fh.close()
		exit(0)


# Main block
if __name__ == "__main__":
	parser = argparse.ArgumentParser()
	parser.add_argument("spec", help="Input spectrum: <root>_1.fits or <root>_2.fits", type=str)
	parser.add_argument("--usemask", help="Use mask of lines", type=str, default="")
	parser.add_argument("--bs", help="Measure bisectors of the line", action="store_true")
	args = parser.parse_args()

	mask = args.usemask
	argsbs = args.bs

	_, _, root = pair_names(args.spec)
	SPEC = ZSpec(args.spec)
	fh = open(root + '.res', 'a')
	mask_fh = root + '.mask'
	report_fh = root + '.report'
	curtime = (datetime.now()).isoformat()
	fh.write('# ---- '+curtime+' ---- \n')
	fh.write('# λ1_cog    λ2_cog Δλ_cog  Be_cog   λ1_gauss    λ2_gauss Δλ_gauss  Be_gauss  FWHM1   FWHM2  λ0  r0  g_lande\n')
	if argsbs:
		os.makedirs("bisectors", exist_ok=True)
	cnv = Graphics(SPEC.wli, SPEC.ri1, SPEC.ri2)
	fh.close()
	exit(0)
