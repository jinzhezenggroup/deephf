"""Single-device DF-UKS GGA grid contractions for SCF and Z-vector response.

Keep the GPU4PySCF grid, sparse AO masks, functional derivatives, density
conventions and DF J/K driver. Only the grid contractions are specialized.
"""

from contextlib import contextmanager
from functools import cache

from .capabilities import DeePHFCapabilityError


def _require_xc_stream():
    """Keep GPU4PySCF 1.8's stream-less GDFTscale_ao ordered with CuPy."""
    import cupy as cp

    if cp.cuda.get_current_stream().ptr != cp.cuda.Stream.null.ptr:
        raise DeePHFCapabilityError("accelerated UKS XC requires the default CUDA stream")


def _spin_ao_products(ao, weighted, xp):
    """Build both A @ W_spin.T blocks, keeping the grid reduction in FP64.

    Small AO blocks leave too few output tiles to occupy the GPU. Split a
    full 4096-point block into 16 independent products and sum their partial
    matrices. Limit this workspace to 16 MiB and avoid padding tail blocks.
    """
    m, points = ao.shape
    packed = weighted.reshape(2 * m, points)
    if points == 4096 and m <= 256:
        left = ao.reshape(m, 16, -1).transpose(1, 0, 2)
        right = packed.reshape(2 * m, 16, -1).transpose(1, 2, 0)
        product = (left @ right).sum(axis=0).reshape(m, 2, m).transpose(1, 0, 2)
    else:
        product = (packed @ ao.T).reshape(2, m, m).swapaxes(1, 2)
    return xp.ascontiguousarray(product)


def _scf_density(ni, grids, dms):
    """Use GPU4PySCF's density evaluators for both SCF guesses and tagged MOs."""
    import cupy as cp
    from gpu4pyscf.dft import numint

    opt = ni.gdftopt
    mol = opt._sorted_mol
    coeff = getattr(dms, "mo_coeff", None)
    mo_occ = getattr(dms, "mo_occ", None)
    use_mo = coeff is not None and mo_occ is not None
    if not use_mo:
        density = cp.ascontiguousarray(opt.sort_orbitals(cp.asarray(dms), axis=[1, 2]))
    else:
        coeff = cp.asarray(coeff)
        mo_occ = cp.asarray(mo_occ)
        if (coeff.ndim != 3 or mo_occ.ndim != 2 or coeff.shape[:2] != (2, mol.nao)
                or mo_occ.shape != (2, coeff.shape[2]) or coeff.dtype != cp.float64
                or mo_occ.dtype.kind not in "biuf"):
            raise DeePHFCapabilityError("scf_xc requires real float64 UKS MO factors")
        mo_occ = cp.asarray(mo_occ, dtype=cp.float64)
        coeff = opt.sort_orbitals(coeff, axis=[1])
        occupied = [cp.ascontiguousarray(c[:, o > 0]) * cp.sqrt(o[o > 0])
                    for c, o in zip(coeff, mo_occ, strict=True)]
    rho = cp.empty((2, 4, grids.size))
    start = 0
    for ao, idx, weights, _ in ni.block_loop(
        mol, grids, deriv=1, max_memory=None, strict_grid_order=True
    ):
        stop = start + weights.size
        if not idx.size:
            rho[:, :, start:stop] = 0
        elif not use_mo:
            for spin, dm in enumerate(numint.take_last2d(density, idx)):
                rho[spin, :, start:stop] = numint.eval_rho(mol, ao, dm, xctype="GGA", hermi=1)
        else:
            for spin, c in enumerate(occupied):
                if not c.shape[1]:
                    rho[spin, :, start:stop] = 0
                    continue
                # A slice of the full-grid rho is strided. The native helper
                # treats an output buffer as packed, so assign its return value.
                rho[spin, :, start:stop] = numint._eval_rho2(ao, c[idx], "GGA")
        start = stop
    if start != grids.size:
        raise DeePHFCapabilityError("incomplete SCF XC density grid")
    return rho


def scf_nr_uks(ni, mol, grids, xc_code, dms, relativity=0, hermi=1,
               max_memory=2000, verbose=None):
    """Single-density analogue of GPU4PySCF nr_uks for real collinear GGAs."""
    import cupy as cp
    from gpu4pyscf.dft import numint

    _require_xc_stream()
    if (hermi != 1 or relativity != 0 or ni._xc_type(xc_code) != "GGA"
            or numint.num_devices != 1 or getattr(dms, "shape", None) != (2, mol.nao, mol.nao)
            or dms.dtype != cp.float64):
        raise DeePHFCapabilityError("scf_xc requires one real float64 UKS GGA density on one GPU")
    opt = getattr(ni, "gdftopt", None)
    if opt is None or (mol is not opt.mol and mol is not opt._sorted_mol):
        ni.build(mol, grids.coords)
        opt = ni.gdftopt
    rho = _scf_density(ni, grids, dms)
    weights = cp.asarray(grids.weights)
    nelec = rho[:, 0].dot(weights).get()
    exc, vxc = ni.eval_xc_eff(xc_code, rho, deriv=1, xctype="GGA", spin=1)[:2]
    energy = cp.einsum("ijg,g,jg->j", rho[:, None, 0], weights, exc[None, :]).get()[0]
    # The final transpose sum supplies the other GGA derivative term and
    # doubles the symmetric scalar term. Halve only the latter.
    wv = vxc * weights
    wv[:, 0] *= 0.5
    potential = cp.zeros((2, mol.nao, mol.nao))
    start = 0
    for ao, idx, weight, _ in ni.block_loop(
        opt._sorted_mol, grids, deriv=1, max_memory=None, strict_grid_order=True
    ):
        stop = start + weight.size
        if idx.size:
            scaled = cp.empty((2, idx.size, weight.size))
            for spin in range(2):
                numint._scale_ao(ao, wv[spin, :, start:stop], out=scaled[spin])
            block = _spin_ao_products(ao[0], scaled, cp)
            numint.add_sparse(potential, block, idx)
        start = stop
    if start != grids.size:
        raise DeePHFCapabilityError("incomplete SCF XC potential grid")
    potential = opt.unsort_orbitals(potential, axis=[1, 2])
    return nelec, energy, potential + potential.swapaxes(1, 2)


@contextmanager
def scf_xc_context(mf):
    """Scope the optimized builder to this SCF object, even if SCF raises."""
    from types import MethodType
    from gpu4pyscf.dft import numint

    _require_xc_stream()
    ni = mf._numint
    if (type(ni) is not numint.NumInt or numint.num_devices != 1
            or ni._xc_type(mf.xc) != "GGA" or mf.do_nlc()):
        raise DeePHFCapabilityError("scf_xc requires a single-GPU DF-UKS GGA without NLC")
    previous = vars(ni).get("nr_uks")
    ni.nr_uks = MethodType(scf_nr_uks, ni)
    try:
        yield
    finally:
        if previous is None:
            del ni.nr_uks
        else:
            ni.nr_uks = previous


def _project(ao, coeff, nalpha):
    """Project both spin channels together, returning packed (4, nocc, ngrids) blocks."""
    import cupy as cp
    from gpu4pyscf.dft import numint

    # The AO values and derivatives are identical for the two spin channels.
    # _contract_rho_gga reads raw pointers, so split views must be repacked.
    both = numint.contract("nig,io->nog", ao, coeff)
    return cp.ascontiguousarray(both[:, :nalpha]), cp.ascontiguousarray(both[:, nalpha:])


def _response_weights(ni, grids, npoints, xp):
    """Follow the same packed order as GPU4PySCF's cache_xc_kernel."""
    if npoints == grids.size:
        return xp.asarray(grids.weights)
    # A completely screened AO block contributes no points to the cached
    # kernel. Reuse the backend's block order, including a possible tail.
    blocks = [weights for _, mask, weights, _ in ni.block_loop(
        ni.gdftopt._sorted_mol, grids, deriv=0, max_memory=None
    ) if mask.size]
    if sum(w.size for w in blocks) != npoints or not blocks:
        raise DeePHFCapabilityError("UKS XC grid and response kernel sizes differ")
    return xp.concatenate(blocks)


@cache
def _gga_kernel():
    """Compile lazily so importing the solver never requires CuPy or CUDA."""
    import cupy as cp

    # One point per thread. Keep the eight variations in registers instead
    # of materializing 64 products per point and then reducing that array.
    return cp.RawKernel(r"""
    extern "C" __global__ void gga_response(
        const double *rho, const double *fxc, double *w,
        long long start, long long n, long long grids)
    {
        long long g = (long long)blockIdx.x * blockDim.x + threadIdx.x;
        if (g >= n) return;
        double r[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) r[j] = 2.0 * rho[j*n + g];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            double x = 0.0;
            #pragma unroll
            for (int j = 0; j < 8; ++j)
                x += r[j] * fxc[(i*8 + j)*grids + start + g];
            w[i*n + g] = (i%4 == 0 ? 0.5 : 1.0) * x;
        }
    }
    """, "gga_response")


def _gga_weights(rho, weighted_fxc, start):
    """Apply the spin-coupled GGA kernel on a contiguous interval of the grid.

    Each spin has a scalar and three spatial derivatives. Double the input
    for the symmetric density variation, then halve just the output scalars
    because the two transpose contributions each contain the scalar term.
    """
    import cupy as cp

    n = rho.shape[-1]
    grids = weighted_fxc.shape[-1]
    if (rho.shape != (2, 4, n) or weighted_fxc.shape != (2, 4, 2, 4, grids)
            or rho.dtype != cp.float64 or weighted_fxc.dtype != cp.float64
            or not rho.flags.c_contiguous or not weighted_fxc.flags.c_contiguous
            or n <= 0 or start < 0 or start + n > grids):
        raise DeePHFCapabilityError("invalid packed UKS GGA response block")
    weights = cp.empty_like(rho)
    _gga_kernel()(((n + 63) // 64,), (64,),
                  (rho, weighted_fxc, weights, cp.int64(start), cp.int64(n), cp.int64(grids)))
    return weights


class UKSXCResponse:
    """One immutable reference and grid, with optional per-block occupied projections."""

    def __init__(self, hessian, *, direct_xc, cache_occ):
        import cupy as cp
        from gpu4pyscf.df.hessian import uks
        from gpu4pyscf.dft import numint

        _require_xc_stream()
        mf = hessian.base
        if (type(hessian) is not uks.Hessian or type(mf._numint) is not numint.NumInt
                or numint.num_devices != 1 or mf.do_nlc()
                or mf._numint._xc_type(mf.xc) != "GGA"
                or mf.mo_coeff.dtype != cp.float64 or getattr(mf, "only_dfj", False)):
            raise DeePHFCapabilityError(
                "direct_xc and cache_occ require single-GPU, real float64 "
                "DF-UKS GGA without nonlocal correlation"
            )
        self.direct = direct_xc
        self.projections = {} if cache_occ else None
        self.ni = mf._numint
        self.grids = mf.grids if mf.cphf_grids is None else mf.cphf_grids
        if self.grids.coords is None:
            self.grids.build(mol=mf.mol, with_non0tab=False, sort_grids=True)
        fxc = self.ni.cache_xc_kernel(
            mf.mol, self.grids, mf.xc, mf.mo_coeff, mf.mo_occ, 1
        )[2]
        # Fixed throughout the solve. Leave the integrator's kernel untouched.
        weights = _response_weights(self.ni, self.grids, fxc.shape[-1], cp)
        self.weighted_fxc = cp.ascontiguousarray(fxc * weights)
        self.opt = self.ni.gdftopt
        self.coeff = self.opt.sort_orbitals(mf.mo_coeff, axis=[1])
        alpha, beta = (c[:, o > 0] for c, o in zip(self.coeff, mf.mo_occ))
        self.nalpha, self.nbeta = alpha.shape[1], beta.shape[1]
        self.occ = cp.concatenate((alpha, beta), axis=1)
        if cache_occ:
            from .gpu_uks_jk import _allocatable_gpu_mem

            size = 4 * self.occ.itemsize * self.weighted_fxc.shape[-1] * self.occ.shape[1]
            if size > _allocatable_gpu_mem() // 4:
                raise DeePHFCapabilityError(
                    f"UKS XC occupied cache needs {size} bytes. Disable cache_occ."
                )
        self.rsh = self.ni.rsh_and_hybrid_coeff(mf.xc, mf.mol.spin)
        self.hybrid = self.ni.libxc.is_hybrid_xc(mf.xc)

    def _occupied(self, start, ao, mask):
        # The same ordered block loop is replayed for each right-hand side.
        # The AO buffer itself is overwritten at the next yield.
        if self.projections is not None and start in self.projections:
            return self.projections[start]
        values = _project(ao, self.occ[mask], self.nalpha)
        if self.projections is not None:
            self.projections[start] = values
        return values

    def apply(self, dms):
        """Return C.T @ delta_Vxc @ Cocc, including the final occupied blocks."""
        import cupy as cp
        from gpu4pyscf.dft import numint

        _require_xc_stream()
        # The native GGA contraction reads delta using the occupied block's
        # dimensions. Reject short spin buffers before any raw pointer calls.
        mo1 = getattr(dms, "mo1", None)
        shape = (2, 1, self.coeff.shape[1], self.nalpha)
        if mo1 is None or getattr(mo1, "shape", None) != shape or mo1.dtype != cp.float64:
            raise DeePHFCapabilityError(f"UKS XC response expects a float64 perturbation of shape {shape}")
        # gen_vind pads beta to the alpha occupation count. Only the actual
        # occupied columns participate, even if the padding is nonzero.
        trial = self.opt.sort_orbitals(mo1[:, 0], axis=[1])
        packed = cp.concatenate((trial[0, :, :self.nalpha], trial[1, :, :self.nbeta]), axis=1)
        nao, nocc = self.occ.shape
        result = cp.zeros((nao, nocc) if self.direct else (2, nao, nao))
        start = 0
        for ao, mask, weights, _ in self.ni.block_loop(
            self.opt._sorted_mol, self.grids, nao, deriv=1, max_memory=None
        ):
            stop = start + weights.size
            if not mask.size:
                continue
            occupied = self._occupied(start, ao, mask)
            delta = _project(ao, packed[mask], self.nalpha)
            rho = cp.empty((2, 4, weights.size))
            for spin, p in enumerate(occupied):
                if p.shape[1]:
                    numint._contract_rho_gga(p, delta[spin], rho=rho[spin])
                else:
                    rho[spin].fill(0)
            w = _gga_weights(rho, self.weighted_fxc, start)
            parts = []
            for spin, p in enumerate(occupied):
                if not p.shape[1]:
                    continue
                scaled = numint._scale_ao(ao, w[spin])
                if self.direct:
                    # (A W.T + W A.T) O = A (W.T O) + W (A.T O).
                    weighted = numint._scale_ao(p, w[spin])
                    block = numint.contract("ig,og->io", ao[0], weighted)
                    numint.contract("ig,og->io", scaled, p[0], beta=1., out=block)
                    parts.append(block)
                else:
                    numint.add_sparse(result[spin], ao[0].dot(scaled.T), mask)
            if self.direct:
                result[mask] += cp.concatenate(parts, axis=1)
            start = stop
        if start != self.weighted_fxc.shape[-1]:
            raise DeePHFCapabilityError("UKS XC grid and response kernel sizes differ")

        blocks = []
        for spin, columns in enumerate((slice(None, self.nalpha), slice(self.nalpha, None))):
            if self.direct:
                action = result[:, columns]
            else:
                v = result[spin]
                action = (v + v.T) @ self.occ[:, columns]
            blocks.append((self.coeff[spin].T @ action).reshape(1, -1))
        return cp.concatenate(blocks, axis=1)

    def effective_potential(self, hessian, mol, dms, mo_coeff, mo_occ, hermi=1):
        """Use the native DF kernels and range separation for the non-XC terms."""
        if hermi != 1:
            raise DeePHFCapabilityError("UKS XC response requires symmetric densities")
        value = self.apply(dms)
        args = mol, dms, mo_coeff, mo_occ
        omega, alpha, hyb = self.rsh
        need_k = bool(self.hybrid and hyb != 0)
        j, k = hessian.get_jk_mo(*args, hermi=1, with_k=need_k)
        if self.hybrid:
            exchange = hyb * k if need_k else None
            if omega > 1e-10 and alpha != hyb:
                _, long_range = hessian.get_jk_mo(*args, hermi=1, with_j=False, omega=omega)
                lr_term = (alpha - hyb) * long_range
                exchange = lr_term if exchange is None else exchange + lr_term
            if exchange is not None:
                j = j - exchange
        return value + j


@contextmanager
def uks_xc_response(hessian, options):
    """Install the action on the private Hessian only, releasing it before H1."""
    from functools import partial

    response = UKSXCResponse(
        hessian, direct_xc=options.get("direct_xc", False),
        cache_occ=options.get("cache_occ", False),
    )
    # GPU4PySCF's gen_vind resolves this method on each invocation. Never
    # replace a class method or modify the SCF object's shared NumInt.
    previous = vars(hessian).get("get_veff_resp_mo")
    hessian.get_veff_resp_mo = partial(response.effective_potential, hessian)
    try:
        yield
    finally:
        if previous is None:
            del hessian.get_veff_resp_mo
        else:
            hessian.get_veff_resp_mo = previous
        if response.projections is not None:
            response.projections.clear()
        response.weighted_fxc = None
