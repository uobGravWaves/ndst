"""
nph_ndst.py
Python port of nph_ndst.m: 1, 2, 3 and 4-D Stockwell Transform, developed by
Neil Hindley, University of Bath, 2017 (see Hindley et al., AMT, 2016, for the
effect of c; reference not re-checked for this port).

Port: 2026/11/23 [Claude], first draft, from MatlabFunctions/Personal/STransform/nph_ndst.m
(file dated 2023/04/22). The algorithm is copied step by step, including its quirks
(listed under DIFFERENCES / QUIRKS below), so that results can be compared with MATLAB.

USAGE (same argument order as MATLAB)
    ST = nph_ndst(IN, scales, point_spacing, c, *options)

  IN            : N-D numpy array (1-4 non-singleton dimensions). Singleton dimensions
                  are squeezed out, as in MATLAB. 1-D input is treated as a 1 x n row.
  scales        : one of
                  - scalar M          -> "guided Fourier mode": only the M strongest FFT
                                         components are analysed (not for 1-D)
                  - N x M numpy array -> exact scale combinations (one per column). For
                                         1-D, a plain 1-D numpy array of M scales is
                                         treated as 1 x M, as a MATLAB row vector would be.
                  - list of N arrays  -> MATLAB cell {1xM1, 1xM2, ...}: every combination
                                         of the per-dimension scales is analysed.
                  NOTE: a Python list is always treated as a MATLAB cell, so for 1-D
                  numeric scales pass a numpy array (np.arange(1, 31)), not a list.
  point_spacing : length-N, physical spacing of points in each dimension
  c             : length-N, Gaussian window scaling parameter
  options       : strings 'full', 'nozeromean', 'noboost', and the pairs
                  'maxwavelengths', [..], 'minwavelengths', [..] (abs values, physical
                  units; only used by the scalar and N x M scale formats).

OUTPUT: a dict with the same field names as the MATLAB struct, e.g. ST['A'], ST['F1'].
  ST['C'], ST['A'], ST['R'], ST['F1'..'FN'], ST['HA'], ST['HR'] have the shape of the
  squeezed input (1 x n for 1-D), single precision (float32 / complex64) as in MATLAB.
  ST['ST'] (if 'full', always for 1-D): [sz..., nScales] (1-D: nScales x n).
  ST['freqs']: N x M array (scalar / N x M scale formats) or list of N arrays (cell format).
  ST['scales'], ST['IN'], ST['point_spacing'], ST['c'], ST['allgws'],
  ST['BoostFactor'] (if boosting), ST['AmplitudeBoosting'], ST['GuidedFourierMode'],
  ST['Options'] (list of the option strings only; MATLAB's cell also holds [] gaps).

MATLAB vs PYTHON notes for the reader
  - Indices here are 0-based (scale_inds etc.), MATLAB's are 1-based.
  - Anything that depends on MATLAB *linear* indexing (which half of the spectrum the
    Hilbert mask keeps, the order of tied FFT amplitudes in guided mode, the order of
    scale combinations from ndgrid) uses order='F' (column-major) flattening, so the
    choices match MATLAB exactly. Array axes are in the same order as MATLAB dims.
  - Single-precision steps are done in single, as in MATLAB (scipy.fft keeps float32;
    numpy.fft would silently upcast to double).

DIFFERENCES / QUIRKS (behaviour copied from MATLAB unless stated)
  - FFTs of real input are made exactly conjugate-symmetric (average of F(k) and
    conj(F(-k))). MATLAB R2024b's fftn output is exactly symmetric (checked) and the
    Hilbert mask relies on exact ties to pair coefficients; scipy's is only
    symmetric to round-off.
  - Like MATLAB, at least 3 arguments must follow IN (MATLAB lines 171-173 index
    varargin{1:3} unconditionally); defaults are only used when some of those are
    option strings.
  - Amplitude boosting is ON by default for 1-D too (the header says off; code says on).
  - For 1-D, ST['ST'] is the CONJUGATE transpose of the full spectrum (MATLAB uses ').
  - The 4-D 'full' memory warning does not pause for a key press here.
  - In guided (scalar) mode the mean is removed twice (round-off level effect).
"""

import warnings

import numpy as np
import scipy.fft


def nph_ndst(IN, *varargin):

    IN = np.squeeze(np.asarray(IN))
    if not np.issubdtype(IN.dtype, np.inexact):
        IN = IN.astype(np.float64)

    ###########################################################################
    ## Determine if 1D 2D 3D input
    ###########################################################################
    sz = np.array([s for s in IN.shape if s != 1], dtype=int)   # non-singleton sizes
    Type = len(sz)

    # 1-D: make it a 1 x n row, as MATLAB does
    if Type == 1:
        IN = IN.reshape(1, sz[0])
    osz = IN.shape   # original corrected size in

    ###########################################################################
    ## VARARGIN
    ###########################################################################
    # Split varargin into numeric inputs and string option flags, keeping MATLAB's
    # positions (a cell assigned at position v has empty [] gaps before it).
    Inputs = [None] * len(varargin)
    Options = [None] * len(varargin)
    for v, Arg in enumerate(varargin):
        if isinstance(Arg, str):
            Options[v] = Arg
        else:
            Inputs[v] = Arg
    while Inputs and Inputs[-1] is None:      # MATLAB length(inputs) = last numeric position
        Inputs.pop()
    OptionStrings = [o for o in Options if o is not None]
    OptionsLower = [o.lower() for o in OptionStrings]

    # Default SCALES (just positive freqs for the last dimension)
    default_scales = [np.arange(-15, 16) if i < Type - 1 else np.arange(1, 16) for i in range(Type)]
    default_point_spacing = np.ones(Type)
    default_c = 0.25 * np.ones(Type)

    if len(varargin) < 3:
        # MATLAB: scales = varargin{1}; point_spacing = varargin{2}; c = varargin{3};
        raise ValueError('nph_ndst needs at least 3 arguments after IN (as the MATLAB version).')

    if len(Inputs) == 0:
        scales, point_spacing, c = default_scales, default_point_spacing, default_c
    elif len(Inputs) == 1:
        scales, point_spacing, c = Inputs[0], default_point_spacing, default_c
    elif len(Inputs) == 2:
        scales, point_spacing, c = Inputs[0], Inputs[1], default_c
    else:
        scales, point_spacing, c = Inputs[0], Inputs[1], Inputs[2]

    point_spacing = np.asarray(point_spacing, dtype=float).ravel()
    c = np.asarray(c, dtype=float).ravel()

    # FULL 2-D, 4-D, 6-D, 8-D S-TRANSFORM OBJECT (always for 1-D)
    fullflag = 1 if ('full' in OptionsLower or Type == 1) else 0
    # ZERO MEAN
    zeromeanflag = 0 if 'nozeromean' in OptionsLower else 1
    # HILBERT BOOSTING (on by default, including 1-D)
    boostflag = 0 if 'noboost' in OptionsLower else 1

    # MIN AND MAX WAVELENGTHS (abs values, physical units)
    maxwavelengthsflag = 0
    minwavelengthsflag = 0
    for iv, Arg in enumerate(varargin):
        if isinstance(Arg, str) and Arg.lower() == 'maxwavelengths' and not maxwavelengthsflag:
            maxwavelengthsflag = 1
            maxwavelengths = np.abs(np.asarray(varargin[iv + 1], dtype=float)).ravel()
        if isinstance(Arg, str) and Arg.lower() == 'minwavelengths' and not minwavelengthsflag:
            minwavelengthsflag = 1
            minwavelengths = np.abs(np.asarray(varargin[iv + 1], dtype=float)).ravel()

    ## PARSE INPUT SIZES AND SCALES ===========================================
    scalesformat = 'unknown'
    if isinstance(scales, (list, tuple)):
        if len(scales) == Type:
            scalesformat = 'cell'
    else:
        scales = np.asarray(scales, dtype=float)
        if scales.size == 1:
            scalesformat = 'scalar'
        else:
            scales = np.atleast_2d(scales)     # 1-D numpy array -> 1 x M row
            if scales.shape[0] == Type:
                scalesformat = 'vector'

    if scalesformat == 'scalar':
        guidedfourierflag = 1
        if Type == 1:
            raise ValueError('Error: Scalar scale input (guided fourier mode) not currently supported for 1-D. '
                             'Please enter scales manually as 1:N, where N less than the length of the input data.')
    elif scalesformat in ('vector', 'cell'):
        guidedfourierflag = 0
    else:
        raise ValueError('Error: Expected scales to be a scalar, or a %d-by-N array or a list of %d arrays.' % (Type, Type))

    if c.size != Type:
        raise ValueError('Error: For %d-D input data, c must be a 1x%d vector.' % (Type, Type))

    # WARNING FOR 3DST AND 4DST full output
    if fullflag and scalesformat == 'cell' and Type in (3, 4) and len(Inputs) > 0:
        Mb = IN.nbytes / 1024 / 1024
        if IN.dtype == np.float64:
            Mb = Mb / 2
        Mb = Mb * np.prod([np.size(s) for s in Inputs[0]])
        warnings.warn('Outputing a full %d-D S-transform object at single precision. This might require up to %g Mb of memory.'
                      % (2 * Type, Mb))

    # PARSE AND SORT CELL RANGES OF SCALES: ascending, integer (fix), unique, no zeros
    if scalesformat == 'cell':
        NewScales = []
        for t in range(Type):
            s = np.sort(np.asarray(scales[t], dtype=float).ravel())
            s = np.unique(np.trunc(s))        # trunc = MATLAB fix(); of a sorted vector stays sorted, so this = unique(...,'stable')
            NewScales.append(s[s != 0])
        scales = NewScales

    ## GENERATE SCALES FOR GUIDED FOURIER MODE, IF ENABLED ====================
    if scalesformat == 'scalar':
        nfreqs = int(scales.item())

        if zeromeanflag:
            IN = IN - np.mean(IN)

        F = hermitian_fftn(IN)
        # MATLAB linear (column-major) order
        ab = np.abs(F).ravel(order='F')
        im = np.imag(F).ravel(order='F')

        # sort by absolute spectral power, descending; ties keep linear-index order as in MATLAB
        ib = np.argsort(-ab, kind='stable')
        im = im[ib]

        # exclude the components with imag parts == 0 (DC etc.)
        ib = ib[im != 0]
        if ib.size % 2 != 0:
            raise ValueError('Odd number of complex FFT coefficients; cannot pair them.')
        ibr1 = ib[0::2]    # MATLAB ibr(1,:): first member of each (conjugate) pair

        sz = np.array(F.shape)

        # integer-scale coordinate of each FFT element (Nyquist gets 0, as in MATLAB)
        vvec = [fft_scale_vector(sz[n]) for n in range(Type)]

        # what were the scales that related to these locations?
        ii = np.unravel_index(ibr1, F.shape, order='F')

        scales = [None] * Type
        wavelengths = [None] * Type
        goodinds = np.ones(ibr1.size, dtype=bool)
        with np.errstate(divide='ignore'):
            for n in range(Type):
                scales[n] = vvec[n][ii[n]].astype(float)
                goodinds = goodinds & (scales[n] != 0)                 # remove zero scales
                physical_dim = point_spacing[n] * sz[n]
                wavelengths[n] = physical_dim / scales[n]
                if minwavelengthsflag:
                    goodinds = goodinds & (np.abs(wavelengths[n]) >= np.abs(minwavelengths[n]))
                if maxwavelengthsflag:
                    goodinds = goodinds & (np.abs(wavelengths[n]) <= np.abs(maxwavelengths[n]))

        for n in range(Type):
            scales[n] = scales[n][goodinds]
            wavelengths[n] = wavelengths[n][goodinds]

        # if the user has asked for more freqs than there are available, limit it
        if nfreqs > scales[0].size:
            warnings.warn('Too many frequencies requested. Limiting to %d.' % scales[0].size)
            nfreqs = scales[0].size

        # Finally, select the top NFREQS: Type x nfreqs arrays
        scales = np.vstack([s[:nfreqs] for s in scales])
        wavelengths = np.vstack([w[:nfreqs] for w in wavelengths])

    elif scalesformat == 'vector':
        # Exact scale combinations given; apply zero-scale and min/max wavelength cutoffs
        with np.errstate(divide='ignore'):
            wavelengths = (sz[:, None] / scales) * point_spacing[:, None]
        goodinds = np.ones(scales.shape[1], dtype=bool)
        for n in range(Type):
            goodinds[scales[n, :] == 0] = False
            if minwavelengthsflag:
                goodinds[~(np.abs(wavelengths[n, :]) >= np.abs(minwavelengths[n]))] = False
            if maxwavelengthsflag:
                goodinds[~(np.abs(wavelengths[n, :]) <= np.abs(maxwavelengths[n]))] = False
        scales = scales[:, goodinds]
        wavelengths = wavelengths[:, goodinds]

    ## ASSEMBLE ALL SCALES INTO A MATRIX ======================================
    # scale_inds: Type x totalnumscales, 0-based indices into each dimension's scale list
    if scalesformat in ('scalar', 'vector'):
        totalnumscales = scales.shape[1]
        scale_inds = np.tile(np.arange(totalnumscales), (Type, 1))
        allscales = scales
    else:
        numscales = np.array([s.size for s in scales])
        totalnumscales = int(np.prod(numscales))
        # MATLAB ndgrid then S(:): first index varies fastest (column-major)
        Grids = np.meshgrid(*[np.arange(m) for m in numscales], indexing='ij')
        scale_inds = np.vstack([g.ravel(order='F') for g in Grids])
        allscales = np.vstack([scales[t][scale_inds[t, :]] for t in range(Type)])

    ###########################################################################
    ## INITIALISE OUTPUTS
    ###########################################################################
    ST = {}
    ST['IN'] = IN.copy()          # copy: MATLAB structs hold values, not views
    ST['scales'] = scales
    ST['point_spacing'] = point_spacing
    ST['c'] = c

    if scalesformat in ('scalar', 'vector'):
        physical_lengths = (sz * point_spacing)[:, None]          # Type x 1, broadcasts over scales
        ST['freqs'] = allscales / physical_lengths
    else:
        ST['freqs'] = [scales[t] / (sz[t] * point_spacing[t]) for t in range(Type)]

    ST['AmplitudeBoosting'] = boostflag
    ST['GuidedFourierMode'] = guidedfourierflag
    if OptionStrings:
        ST['Options'] = OptionStrings

    if fullflag:
        if scalesformat in ('scalar', 'vector'):
            ST['ST'] = np.zeros(tuple(sz) + (totalnumscales,), dtype=np.complex64)
        else:
            ST['ST'] = np.zeros(tuple(sz) + tuple(numscales), dtype=np.complex64)

    ST['C'] = np.zeros(osz, dtype=np.complex64)
    for t in range(Type):
        ST['F%d' % (t + 1)] = np.zeros(osz, dtype=np.float32)

    ###########################################################################
    ## COMPUTING THE NDST
    ###########################################################################
    if zeromeanflag:
        IN = IN - np.mean(IN)

    ## STEP 1: FFTN (in the input precision, then single, as MATLAB single(fftn(IN)))
    F = hermitian_fftn(IN)
    if np.all(F.imag == 0):
        F = F.real            # MATLAB stores an all-real FFT result as real
    F = F.astype(np.complex64 if np.iscomplexobj(F) else np.float32)

    ## STEP 3: HILBERT MASK
    FM = F * nph_hilbertmask(F).astype(np.float32)

    ## STEP 4: ASSEMBLE GAUSSIAN WINDOWS (double precision, one row per scale)
    GW = []
    for i in range(Type):
        x = fft_scale_vector(sz[i]).astype(float)
        if scalesformat in ('scalar', 'vector'):
            s = scales[i, :]
        else:
            s = scales[i]
        s = s[:, None]                  # (nScales, 1) against x (n,) -> (nScales, n)
        gvecA = np.exp((-2 * np.pi ** 2) * (c[i] / s) ** 2 * (x - s) ** 2)   # normal window
        gvecB = np.exp((-2 * np.pi ** 2) * (c[i] / s) ** 2 * (x + s) ** 2)   # mirror-image window
        GW.append((gvecA, gvecB))

    ## Gaussian window store, to find what freqs we computed
    gws = np.zeros(osz)

    ## STEP 5: APPLY THE GAUSSIAN WINDOWS AND IFFTN
    for isc in range(totalnumscales):
        inds = scale_inds[:, isc]

        # N-D Gaussian for this scale combination: outer products of the 1-D windows
        Apart = GW[0][0][inds[0], :]
        Bpart = GW[0][1][inds[0], :]
        for n in range(1, Type):
            Apart = np.multiply.outer(Apart, GW[n][0][inds[n], :])
            Bpart = np.multiply.outer(Bpart, GW[n][1][inds[n], :])
        gw = (Apart + Bpart).reshape(osz)

        gwloc = gw > gws
        gws[gwloc] = gw[gwloc]

        # the voice: single precision as in MATLAB (single .* double -> single)
        FM_voice = scipy.fft.ifftn(FM * gw.astype(np.float32), workers=-1)

        # collapsed "rapide" spectrum: keep the largest voice at each location
        loc = np.abs(FM_voice) > np.abs(ST['C'])
        ST['C'][loc] = FM_voice[loc]
        for t in range(Type):
            if scalesformat in ('scalar', 'vector'):
                ST['F%d' % (t + 1)][loc] = ST['freqs'][t, inds[t]]
            else:
                ST['F%d' % (t + 1)][loc] = ST['freqs'][t][inds[t]]

        if fullflag:
            if scalesformat in ('scalar', 'vector'):
                ST['ST'][..., isc] = FM_voice.reshape(tuple(sz))
            else:
                ST['ST'][(Ellipsis,) + tuple(inds)] = FM_voice.reshape(tuple(sz))

    ## Flip things for 1D case (MATLAB ' is the CONJUGATE transpose)
    if Type == 1:
        ST['ST'] = np.conj(ST['ST'].T)

    ## GET ABS AND REAL PARTS
    ST['A'] = np.abs(ST['C'])
    ST['R'] = np.real(ST['C'])

    ## (ST-FILTERED) HILBERT AMPLITUDE
    gws = gws / np.max(gws)
    gws[gws < 0] = 0
    gws[np.imag(F) == 0] = 1          # keep zero-frequency coefficients as the input
    H = scipy.fft.ifftn(FM * gws.astype(np.float32), workers=-1)
    ST['HA'] = np.abs(H)
    ST['HR'] = np.real(H)
    ST['allgws'] = gws

    ## HILBERT BOOSTING
    if boostflag:
        C_orig = ST['C'].copy()

        # complex "Hilbert" spectrum of instantaneous amplitudes, input precision
        F = hermitian_fftn(IN)
        if np.all(F.imag == 0):
            F = F.real
        H_in = scipy.fft.ifftn(F * nph_hilbertmask(F), workers=-1)

        # same mean abs value
        hmean = np.nanmean(np.abs(H_in))
        stmean = np.nanmean(np.abs(ST['C']).astype(np.float64)).astype(np.float32)
        ST['C'] = ST['C'] * np.float32(np.float32(hmean) / stmean)

        # covary the two to get covarying amplitude between them
        cv = np.sqrt(ST['C'] * np.conj(H_in).astype(np.complex64))
        with np.errstate(divide='ignore', invalid='ignore'):
            ST['C'] = ST['C'] * (np.abs(cv) / np.abs(ST['C']))
            ST['A'] = np.abs(ST['C'])
            ST['R'] = np.real(ST['C'])
            ST['BoostFactor'] = np.abs(ST['C']) / np.abs(C_orig)

    return ST


###############################################################################
## SUPPORTING FUNCTIONS
###############################################################################

def nph_hilbertmask(F):
    """Mask (same shape as F) that turns a spectrum into its analytic-signal spectrum:
    coefficients with zero imaginary part -> 1; of each pair with equal |imag| (i.e. a
    complex-conjugate pair, found by sorting), the one with the lower MATLAB linear
    index -> 2 and the other -> 0. Double precision output."""

    if not np.iscomplexobj(F):
        F = hermitian_fftn(F)   # MATLAB: if isreal(F), F = fftn(F)

    Fi = np.imag(F).ravel(order='F')        # MATLAB linear index order
    m = np.full(Fi.shape, np.nan)
    m[Fi == 0] = 1

    a = np.abs(Fi)
    ib = np.argsort(a, kind='stable')       # ascending, ties keep linear-index order
    ib = ib[a[ib] != 0]
    if ib.size % 2 != 0:
        raise ValueError('Hilbert mask: odd number of non-zero imaginary coefficients.')
    m[ib[0::2]] = 2
    m[ib[1::2]] = 0

    return m.reshape(F.shape, order='F')


def hermitian_fftn(X):
    """fftn of X over all axes. For real X, the result is made exactly conjugate-symmetric,
    F(-k) == conj(F(k)) bit for bit, as MATLAB's fftn gives (averaging changes values only
    at round-off level). Precision follows X (float32 -> complex64)."""
    F = scipy.fft.fftn(X, workers=-1)
    if np.iscomplexobj(X):
        return F
    # F(-k mod n) along every axis: flip, then shift by one
    Fneg = np.roll(np.flip(F), 1, axis=tuple(range(F.ndim)))
    return (F + np.conj(Fneg)) * F.real.dtype.type(0.5)


def fft_scale_vector(n):
    """Integer scale of each FFT element along an axis of length n, as in nph_ndst.m:
    ifftshift([0 -N:N]) for even n (so the Nyquist element is 0), ifftshift(-N:N) for odd n."""
    if n % 2 == 0:
        N = n // 2 - 1
        x = np.concatenate(([0], np.arange(-N, N + 1)))
    else:
        N = (n - 1) // 2
        x = np.arange(-N, N + 1)
    return np.fft.ifftshift(x)
