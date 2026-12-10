"""
N-D Stockwell transform (any N >= 1): a corrected Python version of N. P. Hindley's
MATLAB nph_ndst.m (University of Bath, 2017; file dated 2023/04/22). The transform is
described by Hindley et al. (2016, AMT 9, 2545-2565,
https://doi.org/10.5194/amt-9-2545-2016; 2-D, and the role of c, Sect. 2.2-2.3) and
Wright et al. (2017, ACP 17, 8553-8575, https://doi.org/10.5194/acp-17-8553-2017;
3-D generalised to N dimensions, Sect. 4). The Hilbert
mask v2, the HA/HR outputs, Hilbert boosting and guided Fourier mode are later
developments in nph_ndst.m and are not described in either paper.

The function, its arguments and its outputs are documented in ndst.ndst.

History:
  2026/11/23 [Claude] nph_ndst.py: faithful port of nph_ndst.m (file dated
             2023/04/22), MATLAB quirks kept (now tests/nph_ndst.py).
  2026/11/24 [Claude] nph_ndst_v2.py: fixes below (agreed with C. J. Wright, options
             A1 B1 C1 D1 E1 F1).
  2026/11/28 [Claude] renamed nph_ndst_v2 -> ndst (file and function;
             N. P. Hindley agreed A1, C1, D1 on 2026-11-27).
  2026/11/28 [Claude] moved to src/ndst/_core.py; PEP 8 names (outputs
             bit-identical, output keys unchanged); first argument IN -> data.

CHANGES FROM nph_ndst.m / nph_ndst.py
  A1 Hilbert mask by index geometry. Each FFT coefficient k is paired with -k (mod n
     in every dimension) by position: of each pair the one with the lower MATLAB
     (column-major) linear index gets 2, its partner 0, and self-paired coefficients
     (zero frequency and Nyquist combinations) get 1. This keeps the half-space
     "last-dimension wavenumber > 0" (ties broken on earlier dimensions),
     consistently for every pair. The original found pairs by sorting |imag(F)| of
     the single-precision spectrum; when two different pairs had exactly the same
     |imag|, the sort interleaved them and some pairs kept the wrong half (phase
     conjugated, amplitudes changed by up to a few %), and a genuine pair whose
     imaginary part rounded to 0 got 1,1 instead of 2,0. Consequences, all from the
     same index rule:
       - st['allgws'] is set to 1 at the self-paired coefficients (was: wherever
         imag(F) == 0).
       - A real-valued spectrum (symmetric input) no longer needs the special case in
         which the mask was built from fftn(spectrum) (nph_ndst.m lines 1218-1220).
       - Guided Fourier mode (scalar scales) picks the strongest pairs from the
         lower-index member of each pair, instead of taking every other element of
         the |F|-sorted list. Identical except when different pairs have exactly
         equal |F| (the old code could then pick the same pair twice and miss
         another) or a genuine pair has real coefficients (the old code excluded it).
  B1 Precision unchanged: FFT in the input precision, spectrum and voices in single,
     as MATLAB.
  C1 1-D st['ST'] is the plain transpose (nScales x n) of the voices. nph_ndst.m used
     ', the conjugating transpose, so its 1-D ST.ST had the opposite phase sign to
     st['freqs'] and to the 2-D/3-D output. NOTE for gwanalyse_limb ports: its line
     446 (FullST = ST.ST') and line 523 (co-spectrum ST.ST .* conj(PairST.ST)) were
     written against the conjugated output.
  D1 Amplitude boosting stays ON by default for 1-D (the nph_ndst.m header says off
     for 1-D, but its code turns it on; the code's behaviour is kept and documented
     here).
  E1 scales, point_spacing and c are optional: defaults apply when they are omitted.
     nph_ndst.m read the first three arguments unconditionally (lines 171-173), so it
     failed with fewer than three.
  G  Any number of dimensions (nph_ndst.m: 1-4; it has hard-coded cases per
     dimension). The Python code was already dimension-generic apart from the 'full'
     memory warning, which now applies to every N >= 3. 5-D checked against known
     answers and an independent brute-force implementation (no MATLAB reference
     exists above 4-D).

MATLAB -> PYTHON NAMES (for line-by-line comparison with nph_ndst.m)
  IN -> data, type -> n_dims, inputs -> inputs, options -> option_strings,
  ST -> st, F -> spec, FM -> spec_masked, gaussian vectors -> windows (a_part,
  b_part, gvec_a, gvec_b), the voice -> voice, H -> hilb, H_in -> h_in,
  C_orig -> c_orig. Lower-case MATLAB names (sz, osz, fullflag, boostflag,
  scalesformat, ...) are unchanged. Output keys keep the MATLAB field names.

MATLAB vs PYTHON notes for the reader
  - Indices here are 0-based (scale_inds etc.), MATLAB's are 1-based.
  - Anything that depends on MATLAB *linear* indexing (which half of the spectrum the
    Hilbert mask keeps, the order of tied FFT amplitudes in guided mode, the order of
    scale combinations from ndgrid) uses order='F' (column-major) flattening, so the
    choices match MATLAB exactly. Array axes are in the same order as MATLAB dims.
  - Single-precision steps are done in single, as in MATLAB (scipy.fft keeps float32;
    numpy.fft would silently upcast to double).

OTHER NOTES
  - FFTs of real input are made exactly conjugate-symmetric (average of F(k) and
    conj(F(-k))), as MATLAB R2024b's fftn output is (checked); scipy's is only
    symmetric to round-off. With the index-based mask this no longer affects which
    coefficients are kept; it keeps the values closest to MATLAB's.
  - The 'full' memory warning (N >= 3, cell scales) does not pause for a key press.
  - Cost grows quickly with N: each scale combination needs one N-D inverse FFT, and
    cell scales give prod(len(scales[d])) combinations; 'full' stores all of them.
  - In guided (scalar) mode the mean is removed twice (round-off level effect, as
    MATLAB).
"""

import warnings

import numpy as np
import scipy.fft


def ndst(data, *varargin):
    """N-D Stockwell transform. Same argument order as MATLAB nph_ndst.m:

        st = ndst(data)
        st = ndst(data, scales, point_spacing, c, *options)

    data          : N-D numpy array (N >= 1 non-singleton dimensions). Singleton
                    dimensions are squeezed out, as in MATLAB. 1-D input is treated as
                    a 1 x n row. Integer input is converted to float64.
    scales        : one of
                    - scalar M          -> "guided Fourier mode": only the M strongest
                                           FFT components are analysed (not for 1-D)
                    - N x M numpy array -> exact scale combinations (one per column).
                                           For 1-D, a plain 1-D numpy array of M
                                           scales is treated as 1 x M, as a MATLAB row
                                           vector would be.
                    - list of N arrays  -> MATLAB cell {1xM1, 1xM2, ...}: every
                                           combination of the per-dimension scales is
                                           analysed.
                    NOTE: a Python list is always treated as a MATLAB cell, so for 1-D
                    numeric scales pass a numpy array (np.arange(1, 31)), not a list.
                    Default: [-15..15, ..., -15..15, 1..15] in cell format (positive
                    scales only in the last dimension).
    point_spacing : length-N, physical spacing of points in each dimension. Default
                    ones.
    c             : length-N, Gaussian window scaling parameter. Default 0.25 each.
    options       : strings (case-insensitive) 'full', 'nozeromean', 'noboost', and
                    the pairs 'maxwavelengths', [..], 'minwavelengths', [..] (length N,
                    abs values, physical units; only used by the scalar and N x M
                    scale formats), and 'zeroscales', [..] (length N, true where a
                    zero scale is allowed; scalar and N x M formats only; see below).
                    Option strings may come anywhere after data; the
                    numeric arguments are taken in order (scales, point_spacing, c).

    Returns a dict with the same field names as the MATLAB struct. N = number of
    non-singleton dimensions, sz = their sizes, M = number of scale combinations.
      st['C']           complex64, sz (1 x n for 1-D): voice with the largest |.| at
                        each point
      st['A'], st['R']  float32, sz: abs and real part of C (after boosting, if on)
      st['F1'..'FN']    float32, sz: frequency (cycles per unit of point_spacing) of
                        that voice, one field per dimension
      st['HA'], st['HR'] float32, sz: abs and real part of the ST-filtered Hilbert
                        transform
      st['ST']          complex64, if 'full' (always for 1-D): [sz..., M] for scalar /
                        N x M scales, [sz..., M1, ..., MN] for cell scales; 1-D: M x n
      st['freqs']       N x M array (scalar / N x M scales) or list of N arrays (cell
                        scales)
      st['scales']      the scales actually used (after zero / min / max wavelength
                        removal)
      st['allgws']      float64, sz: normalised maximum Gaussian window over all scales
                        (the spectral filter used for HA/HR); 1 at the self-paired
                        coefficients
      st['BoostFactor'] float32, sz: |C boosted| / |C unboosted| (only if boosting)
      st['IN']          input after squeezing (before mean removal, except in guided
                        mode, where the mean has already been removed once, as in
                        MATLAB); st['point_spacing'], st['c']
      st['AmplitudeBoosting'], st['GuidedFourierMode'] 0/1 flags
      st['Options']     list of the option strings (only if any were given)

    'zeroscales' (not in nph_ndst.m; off by default): ndst normally drops every
    combination with a zero scale in any dimension, so a wave whose wavevector lies
    along an axis (e.g. zero meridional wavenumber) cannot be found. With
    'zeroscales', mask, a zero scale is kept in the dimensions where mask is true
    (the "group", e.g. the horizontal ones), unless the combination is zero in every
    one of them. Its window along that dimension is a Gaussian on 0 as wide as that
    of a scale of the same physical wavenumber as the combination's other group
    members, |k_group| = sqrt(sum (scale / (size * spacing))^2) over the group: so an
    axis-aligned packet is localised across its axis as a diagonal one would be (the
    plain scale-dependent width has no meaning at scale 0). Nyquist elements (scale 0
    in the numbering) never count as zero scales.

    Changes from nph_ndst.m and notes on the port: see the module docstring
    (ndst._core) and docs/validation.md.
    """

    data = np.squeeze(np.asarray(data))
    if not np.issubdtype(data.dtype, np.inexact):
        data = data.astype(np.float64)

    ###########################################################################
    ## Determine if 1D 2D 3D input
    ###########################################################################
    sz = np.array([s for s in data.shape if s != 1], dtype=int)  # non-singleton sizes
    n_dims = len(sz)

    # 1-D: make it a 1 x n row, as MATLAB does
    if n_dims == 1:
        data = data.reshape(1, sz[0])
    osz = data.shape  # original corrected size in

    ###########################################################################
    ## VARARGIN
    ###########################################################################
    # Split varargin into numeric inputs (in order) and string option flags. E1: the
    # values following 'maxwavelengths' / 'minwavelengths' are not numeric inputs, and
    # gaps left by option strings are closed up. (nph_ndst.m kept MATLAB cell
    # positions, so e.g. nph_ndst(IN, scales, 'maxwavelengths', X) took X as c.)
    inputs = []
    option_strings = []
    for v, arg in enumerate(varargin):
        if isinstance(arg, str):
            option_strings.append(arg)
        elif (
            v > 0
            and isinstance(varargin[v - 1], str)
            and varargin[v - 1].lower()
            in ('maxwavelengths', 'minwavelengths', 'zeroscales')
        ):
            continue
        else:
            inputs.append(arg)
    options_lower = [o.lower() for o in option_strings]

    # Default SCALES (just positive freqs for the last dimension)
    default_scales = [
        np.arange(-15, 16) if i < n_dims - 1 else np.arange(1, 16)
        for i in range(n_dims)
    ]
    default_point_spacing = np.ones(n_dims)
    default_c = 0.25 * np.ones(n_dims)

    # E1: missing numeric arguments take the defaults
    if len(inputs) == 0:
        scales, point_spacing, c = default_scales, default_point_spacing, default_c
    elif len(inputs) == 1:
        scales, point_spacing, c = inputs[0], default_point_spacing, default_c
    elif len(inputs) == 2:
        scales, point_spacing, c = inputs[0], inputs[1], default_c
    else:
        scales, point_spacing, c = inputs[0], inputs[1], inputs[2]

    point_spacing = np.asarray(point_spacing, dtype=float).ravel()
    c = np.asarray(c, dtype=float).ravel()

    # FULL 2-D, 4-D, 6-D, 8-D S-TRANSFORM OBJECT (always for 1-D)
    fullflag = 1 if ('full' in options_lower or n_dims == 1) else 0
    # ZERO MEAN
    zeromeanflag = 0 if 'nozeromean' in options_lower else 1
    # HILBERT BOOSTING (on by default, including 1-D)
    boostflag = 0 if 'noboost' in options_lower else 1

    # MIN AND MAX WAVELENGTHS (abs values, physical units)
    maxwavelengthsflag = 0
    minwavelengthsflag = 0
    for iv, arg in enumerate(varargin):
        is_str = isinstance(arg, str)
        if is_str and arg.lower() == 'maxwavelengths' and not maxwavelengthsflag:
            maxwavelengthsflag = 1
            maxwavelengths = np.abs(np.asarray(varargin[iv + 1], dtype=float)).ravel()
        if is_str and arg.lower() == 'minwavelengths' and not minwavelengthsflag:
            minwavelengthsflag = 1
            minwavelengths = np.abs(np.asarray(varargin[iv + 1], dtype=float)).ravel()
    zero_dims = None
    for iv, arg in enumerate(varargin):
        if isinstance(arg, str) and arg.lower() == 'zeroscales':
            zero_dims = np.asarray(varargin[iv + 1], dtype=bool).ravel()
            break
    if zero_dims is not None and zero_dims.size != n_dims:
        raise ValueError(
            "Error: For %d-D input data, 'zeroscales' must have %d values."
            % (n_dims, n_dims)
        )
    if zero_dims is not None and not zero_dims.any():
        zero_dims = None

    ## PARSE INPUT SIZES AND SCALES ===========================================
    scalesformat = 'unknown'
    if isinstance(scales, (list, tuple)):
        if len(scales) == n_dims:
            scalesformat = 'cell'
    else:
        scales = np.asarray(scales, dtype=float)
        if scales.size == 1:
            scalesformat = 'scalar'
        else:
            scales = np.atleast_2d(scales)  # 1-D numpy array -> 1 x M row
            if scales.shape[0] == n_dims:
                scalesformat = 'vector'

    if scalesformat == 'scalar':
        guidedfourierflag = 1
        if n_dims == 1:
            raise ValueError(
                'Error: Scalar scale input (guided fourier mode) not currently '
                'supported for 1-D. Please enter scales manually as 1:N, where N less '
                'than the length of the input data.'
            )
    elif scalesformat in ('vector', 'cell'):
        guidedfourierflag = 0
    else:
        raise ValueError(
            'Error: Expected scales to be a scalar, or a %d-by-N array or a list of '
            '%d arrays.' % (n_dims, n_dims)
        )

    if zero_dims is not None and scalesformat == 'cell':
        raise ValueError(
            "Error: 'zeroscales' needs scalar (guided) or N x M scales, not a list."
        )

    if c.size != n_dims:
        raise ValueError(
            'Error: For %d-D input data, c must be a 1x%d vector.' % (n_dims, n_dims)
        )

    # WARNING FOR full output, 3-D AND HIGHER (G)
    if fullflag and scalesformat == 'cell' and n_dims >= 3 and len(inputs) > 0:
        mb = data.nbytes / 1024 / 1024
        if data.dtype == np.float64:
            mb = mb / 2
        mb = mb * np.prod([np.size(s) for s in inputs[0]])
        warnings.warn(
            'Outputing a full %d-D S-transform object at single precision. This '
            'might require up to %g Mb of memory.' % (2 * n_dims, mb)
        )

    # PARSE AND SORT CELL RANGES OF SCALES: ascending, integer (fix), unique, no zeros
    if scalesformat == 'cell':
        new_scales = []
        for t in range(n_dims):
            s = np.sort(np.asarray(scales[t], dtype=float).ravel())
            # trunc = MATLAB fix(); of a sorted vector stays sorted, so this =
            # unique(...,'stable')
            s = np.unique(np.trunc(s))
            new_scales.append(s[s != 0])
        scales = new_scales

    ## GENERATE SCALES FOR GUIDED FOURIER MODE, IF ENABLED ====================
    if scalesformat == 'scalar':
        nfreqs = int(scales.item())

        if zeromeanflag:
            data = data - np.mean(data)

        scales, wavelengths = _guided_scales(
            data,
            nfreqs,
            point_spacing,
            minwavelengths if minwavelengthsflag else None,
            maxwavelengths if maxwavelengthsflag else None,
            zero_dims,
        )

    elif scalesformat == 'vector':
        # Exact scale combinations given; apply zero-scale and min/max wavelength
        # cutoffs
        with np.errstate(divide='ignore'):
            wavelengths = (sz[:, None] / scales) * point_spacing[:, None]
        goodinds = np.ones(scales.shape[1], dtype=bool)
        for n in range(n_dims):
            if zero_dims is None or not zero_dims[n]:
                goodinds[scales[n, :] == 0] = False
            if minwavelengthsflag:
                too_short = ~(np.abs(wavelengths[n, :]) >= np.abs(minwavelengths[n]))
                goodinds[too_short] = False
            if maxwavelengthsflag:
                too_long = ~(np.abs(wavelengths[n, :]) <= np.abs(maxwavelengths[n]))
                if zero_dims is not None and zero_dims[n]:
                    too_long &= scales[n, :] != 0  # infinite: not too long
                goodinds[too_long] = False
        if zero_dims is not None:  # not zero in every dimension of the group
            goodinds &= np.any(scales[zero_dims, :] != 0, axis=0)
        scales = scales[:, goodinds]
        wavelengths = wavelengths[:, goodinds]

    ## ASSEMBLE ALL SCALES INTO A MATRIX ======================================
    # scale_inds: n_dims x totalnumscales, 0-based indices into each dimension's scale
    # list
    if scalesformat in ('scalar', 'vector'):
        totalnumscales = scales.shape[1]
        scale_inds = np.tile(np.arange(totalnumscales), (n_dims, 1))
        allscales = scales
    else:
        numscales = np.array([s.size for s in scales])
        totalnumscales = int(np.prod(numscales))
        # MATLAB ndgrid then S(:): first index varies fastest (column-major)
        grids = np.meshgrid(*[np.arange(m) for m in numscales], indexing='ij')
        scale_inds = np.vstack([g.ravel(order='F') for g in grids])
        allscales = np.vstack([scales[t][scale_inds[t, :]] for t in range(n_dims)])

    ###########################################################################
    ## INITIALISE OUTPUTS
    ###########################################################################
    st = {}
    st['IN'] = data.copy()  # copy: MATLAB structs hold values, not views
    st['scales'] = scales
    st['point_spacing'] = point_spacing
    st['c'] = c

    if scalesformat in ('scalar', 'vector'):
        # n_dims x 1, broadcasts over scales
        physical_lengths = (sz * point_spacing)[:, None]
        st['freqs'] = allscales / physical_lengths
    else:
        st['freqs'] = [scales[t] / (sz[t] * point_spacing[t]) for t in range(n_dims)]

    st['AmplitudeBoosting'] = boostflag
    st['GuidedFourierMode'] = guidedfourierflag
    if option_strings:
        st['Options'] = option_strings

    if fullflag:
        if scalesformat in ('scalar', 'vector'):
            st['ST'] = np.zeros(tuple(sz) + (totalnumscales,), dtype=np.complex64)
        else:
            st['ST'] = np.zeros(tuple(sz) + tuple(numscales), dtype=np.complex64)

    st['C'] = np.zeros(osz, dtype=np.complex64)
    for t in range(n_dims):
        st['F%d' % (t + 1)] = np.zeros(osz, dtype=np.float32)

    ###########################################################################
    ## COMPUTING THE NDST
    ###########################################################################
    if zeromeanflag:
        data = data - np.mean(data)

    ## STEP 1: FFTN (in the input precision, then single, as MATLAB single(fftn(IN)))
    spec = hermitian_fftn(data).astype(np.complex64)

    ## STEP 3: HILBERT MASK (A1: by index geometry, independent of the values of F)
    mask = nph_hilbertmask(spec.shape)
    spec_masked = spec * mask.astype(np.float32)

    ## STEP 4: ASSEMBLE GAUSSIAN WINDOWS (double precision, one row per scale)
    windows = []
    for i in range(n_dims):
        x = fft_scale_vector(sz[i]).astype(float)
        if scalesformat in ('scalar', 'vector'):
            s = scales[i, :]
        else:
            s = scales[i]
        s = s[:, None]  # (nScales, 1) against x (n,) -> (nScales, n)
        # normal window, and its mirror image
        with np.errstate(divide='ignore', invalid='ignore'):
            gvec_a = np.exp((-2 * np.pi**2) * (c[i] / s) ** 2 * (x - s) ** 2)
            gvec_b = np.exp((-2 * np.pi**2) * (c[i] / s) ** 2 * (x + s) ** 2)
        if zero_dims is not None and zero_dims[i]:
            zero = scales[i, :] == 0
            if np.any(zero):
                gvec_a, gvec_b = gvec_a.copy(), gvec_b.copy()
                g = _zero_scale_window(scales[:, zero], zero_dims, sz, point_spacing,
                                       i, c[i])
                gvec_a[zero, :] = g
                gvec_b[zero, :] = g
        windows.append((gvec_a, gvec_b))

    ## Gaussian window store, to find what freqs we computed
    gws = np.zeros(osz)

    ## STEP 5: APPLY THE GAUSSIAN WINDOWS AND IFFTN
    for isc in range(totalnumscales):
        inds = scale_inds[:, isc]

        # N-D Gaussian for this scale combination: outer products of the 1-D windows
        a_part = windows[0][0][inds[0], :]
        b_part = windows[0][1][inds[0], :]
        for n in range(1, n_dims):
            a_part = np.multiply.outer(a_part, windows[n][0][inds[n], :])
            b_part = np.multiply.outer(b_part, windows[n][1][inds[n], :])
        gw = (a_part + b_part).reshape(osz)

        gwloc = gw > gws
        gws[gwloc] = gw[gwloc]

        # the voice: single precision as in MATLAB (single .* double -> single)
        voice = scipy.fft.ifftn(spec_masked * gw.astype(np.float32), workers=-1)

        # collapsed "rapide" spectrum: keep the largest voice at each location
        loc = np.abs(voice) > np.abs(st['C'])
        st['C'][loc] = voice[loc]
        for t in range(n_dims):
            if scalesformat in ('scalar', 'vector'):
                st['F%d' % (t + 1)][loc] = st['freqs'][t, inds[t]]
            else:
                st['F%d' % (t + 1)][loc] = st['freqs'][t][inds[t]]

        if fullflag:
            if scalesformat in ('scalar', 'vector'):
                st['ST'][..., isc] = voice.reshape(tuple(sz))
            else:
                st['ST'][(Ellipsis,) + tuple(inds)] = voice.reshape(tuple(sz))

    ## Flip things for 1D case: n x M -> M x n. C1: plain transpose (nph_ndst.m used
    ## the conjugating transpose ', which flipped the sign of the phase)
    if n_dims == 1:
        st['ST'] = st['ST'].T.copy()

    ## GET ABS AND REAL PARTS
    st['A'] = np.abs(st['C'])
    st['R'] = np.real(st['C'])

    ## (ST-FILTERED) HILBERT AMPLITUDE
    gws = gws / np.max(gws)
    gws[gws < 0] = 0
    # keep self-paired (zero-frequency, Nyquist) coefficients as the input (A1)
    gws[mask == 1] = 1
    hilb = scipy.fft.ifftn(spec_masked * gws.astype(np.float32), workers=-1)
    st['HA'] = np.abs(hilb)
    st['HR'] = np.real(hilb)
    st['allgws'] = gws

    ## HILBERT BOOSTING
    if boostflag:
        c_orig = st['C'].copy()

        # complex "Hilbert" spectrum of instantaneous amplitudes, input precision
        spec = hermitian_fftn(data)
        h_in = scipy.fft.ifftn(spec * mask, workers=-1)

        # same mean abs value
        hmean = np.nanmean(np.abs(h_in))
        stmean = np.nanmean(np.abs(st['C']).astype(np.float64)).astype(np.float32)
        st['C'] = st['C'] * np.float32(np.float32(hmean) / stmean)

        # covary the two to get covarying amplitude between them
        cv = np.sqrt(st['C'] * np.conj(h_in).astype(np.complex64))
        with np.errstate(divide='ignore', invalid='ignore'):
            st['C'] = st['C'] * (np.abs(cv) / np.abs(st['C']))
            st['A'] = np.abs(st['C'])
            st['R'] = np.real(st['C'])
            st['BoostFactor'] = np.abs(st['C']) / np.abs(c_orig)

    return st


def guided_fourier_scales(
    data,
    nfreqs=None,
    point_spacing=None,
    min_wavelengths=None,
    max_wavelengths=None,
    zero_mean=True,
    zero_scales=None,
):
    """The scale combinations guided Fourier mode analyses, strongest first.

    The selection step of ``ndst(data, M, ...)`` on its own, so that the voices can be
    chosen once and then passed to ``ndst`` as an N x M ``scales`` array (all at once,
    or in batches of columns).

    data            : N-D numpy array, N >= 2 non-singleton dimensions (singleton
                      dimensions are squeezed out; integer input becomes float64).
    nfreqs          : number of combinations wanted, M. None: every candidate. More
                      than there are: all of them, with a warning.
    point_spacing   : length-N physical spacing of the points. Default ones. Only used
                      for the wavelength limits and the returned wavelengths.
    min_wavelengths, max_wavelengths : length-N limits (abs values, physical units), or
                      None. As the 'minwavelengths' / 'maxwavelengths' options of ndst.
    zero_mean       : remove the mean of data first (ndst's default; False matches
                      'nozeromean').
    zero_scales     : length-N booleans or None: as ndst's 'zeroscales' option
                      (zero scales kept in those dimensions, unless zero in all of
                      them; Nyquist elements still dropped).

    Returns (scales, wavelengths), both float64 N x M arrays, one combination per
    column. A scale is the number of wave cycles across the whole dimension;
    wavelengths = size * point_spacing / scale (signed). One member of each conjugate
    pair (k, -k) of the FFT of data is a candidate (the one with the lower column-major
    linear index, as nph_hilbertmask); they are ordered by absolute FFT amplitude,
    descending, ties in linear-index order; combinations with a zero scale in any
    dimension (which includes the Nyquist element) or outside the wavelength limits are
    dropped before the first M are taken.

    ``ndst(data, scales, ...)`` with these scales analyses the same voices as
    ``ndst(data, M, ...)``; outputs agree to round-off, not bit for bit (guided mode
    removes the mean twice).
    """
    data = np.squeeze(np.asarray(data))
    if not np.issubdtype(data.dtype, np.inexact):
        data = data.astype(np.float64)
    n_dims = data.ndim
    if n_dims < 2:
        raise ValueError(
            'Error: guided Fourier mode needs at least 2 non-singleton dimensions.'
        )
    if point_spacing is None:
        point_spacing = np.ones(n_dims)
    point_spacing = np.asarray(point_spacing, dtype=float).ravel()
    limits = []
    for name, value in (
        ('point_spacing', point_spacing),
        ('min_wavelengths', min_wavelengths),
        ('max_wavelengths', max_wavelengths),
    ):
        if value is not None:
            value = np.abs(np.asarray(value, dtype=float)).ravel()
            if value.size != n_dims:
                raise ValueError(
                    'Error: For %d-D input data, %s must have %d values.'
                    % (n_dims, name, n_dims)
                )
        limits.append(value)
    if nfreqs is not None:
        nfreqs = int(nfreqs)
    zero_dims = None
    if zero_scales is not None:
        zero_dims = np.asarray(zero_scales, dtype=bool).ravel()
        if zero_dims.size != n_dims:
            raise ValueError(
                'Error: For %d-D input data, zero_scales must have %d values.'
                % (n_dims, n_dims)
            )
        if not zero_dims.any():
            zero_dims = None
    if zero_mean:
        data = data - np.mean(data)
    return _guided_scales(data, nfreqs, point_spacing, limits[1], limits[2],
                          zero_dims)


###############################################################################
## SUPPORTING FUNCTIONS
###############################################################################


def _guided_scales(data, nfreqs, point_spacing, minwavelengths, maxwavelengths,
                   zero_dims=None):
    """Guided Fourier mode's choice of scales for data (already squeezed, floating
    point, mean removed if wanted). nfreqs None: every candidate. Wavelength limits:
    length-N abs values or None. Returns (scales, wavelengths), N x M float64."""
    n_dims = data.ndim

    spec = hermitian_fftn(data)
    # A1: one candidate per conjugate pair, the member with the lower MATLAB linear
    # index (= the member the old sort put first when |F(k)| == |F(-k)| exactly);
    # self-paired coefficients (zero frequency, Nyquist) are not candidates.
    ab = np.abs(spec).ravel(order='F')  # MATLAB linear (column-major) order
    cand = np.flatnonzero(nph_hilbertmask(spec.shape).ravel(order='F') == 2)
    # sort by absolute spectral power, descending; ties keep linear-index order
    # (stable)
    ibr1 = cand[np.argsort(-ab[cand], kind='stable')]

    sz = np.array(spec.shape)

    # integer-scale coordinate of each FFT element (Nyquist gets 0, as in MATLAB)
    vvec = [fft_scale_vector(sz[n]) for n in range(n_dims)]

    # what were the scales that related to these locations?
    ii = np.unravel_index(ibr1, spec.shape, order='F')

    scales = [None] * n_dims
    wavelengths = [None] * n_dims
    goodinds = np.ones(ibr1.size, dtype=bool)
    with np.errstate(divide='ignore'):
        for n in range(n_dims):
            scales[n] = vvec[n][ii[n]].astype(float)
            allow_zero = zero_dims is not None and zero_dims[n]
            if allow_zero:  # true zeros only: not the Nyquist element
                if sz[n] % 2 == 0:
                    goodinds = goodinds & (ii[n] != sz[n] // 2)
            else:
                goodinds = goodinds & (scales[n] != 0)  # remove zero scales
            physical_dim = point_spacing[n] * sz[n]
            wavelengths[n] = physical_dim / scales[n]
            if minwavelengths is not None:
                goodinds = goodinds & (
                    np.abs(wavelengths[n]) >= np.abs(minwavelengths[n])
                )
            if maxwavelengths is not None:
                goodinds = goodinds & (
                    (np.abs(wavelengths[n]) <= np.abs(maxwavelengths[n]))
                    | (allow_zero & (scales[n] == 0))
                )
        if zero_dims is not None:  # not zero in every dimension of the group
            group = [scales[n] != 0 for n in range(n_dims) if zero_dims[n]]
            goodinds = goodinds & np.any(group, axis=0)

    for n in range(n_dims):
        scales[n] = scales[n][goodinds]
        wavelengths[n] = wavelengths[n][goodinds]

    # if the user has asked for more freqs than there are available, limit it
    if nfreqs is None:
        nfreqs = scales[0].size
    elif nfreqs > scales[0].size:
        warnings.warn(
            'Too many frequencies requested. Limiting to %d.' % scales[0].size
        )
        nfreqs = scales[0].size

    # Finally, select the top NFREQS: n_dims x nfreqs arrays
    scales = np.vstack([s[:nfreqs] for s in scales])
    wavelengths = np.vstack([w[:nfreqs] for w in wavelengths])
    return scales, wavelengths


def _zero_scale_window(scales, zero_dims, sz, point_spacing, i, c):
    """Windows (one row per column of scales, all zero in dimension i) for a zero
    scale in dimension i: a Gaussian on 0 as wide as the window of a scale of
    physical wavenumber |k_group| (over the zero_dims group) would be."""
    group = np.flatnonzero(zero_dims)
    k = scales[group, :] / (sz[group] * point_spacing[group])[:, None]
    s_eff = np.sqrt(np.sum(k**2, axis=0)) * sz[i] * point_spacing[i]
    x = fft_scale_vector(sz[i]).astype(float)
    if sz[i] % 2 == 0:
        x[sz[i] // 2] = sz[i] // 2  # the Nyquist element is not at 0
    return np.exp((-2 * np.pi**2) * (c / s_eff[:, None]) ** 2 * x**2)


def nph_hilbertmask(shape):
    """Analytic-signal mask for an unshifted FFT array of the given shape (A1), by
    index geometry only: coefficient k is paired with -k (mod n along every axis); of
    each pair the one with the lower MATLAB (column-major) linear index gets 2 and the
    other 0; self-paired coefficients (every index 0 or n/2) get 1. Float64 array of
    the given shape. nph_ndst.m's version found the pairs by sorting |imag(F)| instead
    (see CHANGES, A1)."""
    # MATLAB linear index of k
    lin = np.arange(int(np.prod(shape))).reshape(shape, order='F')
    # linear index of -k: flip each axis (i -> n-1-i), then shift by one (-> n-i mod n)
    lin_neg = np.roll(np.flip(lin), 1, axis=tuple(range(len(shape))))
    m = np.zeros(shape)
    m[lin < lin_neg] = 2
    m[lin == lin_neg] = 1
    return m


def hermitian_fftn(x):
    """fftn of x over all axes. For real x, the result is made exactly
    conjugate-symmetric, F(-k) == conj(F(k)) bit for bit, as MATLAB's fftn gives
    (averaging changes values only at round-off level). Precision follows x (float32
    -> complex64)."""
    spec = scipy.fft.fftn(x, workers=-1)
    if np.iscomplexobj(x):
        return spec
    # F(-k mod n) along every axis: flip, then shift by one
    spec_neg = np.roll(np.flip(spec), 1, axis=tuple(range(spec.ndim)))
    return (spec + np.conj(spec_neg)) * spec.real.dtype.type(0.5)


def fft_scale_vector(n):
    """Integer scale of each FFT element along an axis of length n, as in nph_ndst.m:
    ifftshift([0 -N:N]) for even n (so the Nyquist element is 0), ifftshift(-N:N) for
    odd n."""
    if n % 2 == 0:
        half = n // 2 - 1
        x = np.concatenate(([0], np.arange(-half, half + 1)))
    else:
        half = (n - 1) // 2
        x = np.arange(-half, half + 1)
    return np.fft.ifftshift(x)
