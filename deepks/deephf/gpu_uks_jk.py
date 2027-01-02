"""DF J/K response factors and nuclear contractions for GPU adjoint gradients."""

from contextlib import contextmanager

from .capabilities import DeePHFCapabilityError


def _allocatable_gpu_mem() -> int:
    """Return the lesser of free device memory and remaining CuPy pool headroom."""
    import cupy as cp
    from gpu4pyscf.lib.cupy_helper import get_avail_mem

    avail = int(get_avail_mem())
    get_pool = getattr(cp, "get_default_memory_pool", None)
    if callable(get_pool):
        pool = get_pool()
        limit = int(pool.get_limit())
        if limit > 0:
            avail = min(avail, max(0, limit - int(pool.used_bytes())))
    return avail


def _vo_factors(fitting, orbitals, omega, exchange, features, k_diag):
    """Accumulate one exchange range and, for the full range, store B[ai,L].

    Only same-spin exchange contributes to the diagonal. For a unit rotation
    i -> a the two halves of the symmetric density give (aa|ii) + (ai|ai).
    The transition charges of both spins instead share one Coulomb metric.
    """
    import cupy as cp
    from gpu4pyscf.lib.cupy_helper import contract

    with fitting.range_coulomb(omega) as df:
        if df._cderi is None:
            df.build(omega=omega)
        # Allow room for the occupied, virtual and VO projections of a block.
        width = df.get_blksize(extra=3 * df.nao**2, mem_fraction=0.2)
        start = 0
        for b, _ in df.loop(blksize=width):
            stop = start + len(b)
            offset = 0
            for occupied, virtual in orbitals:
                end = offset + virtual.shape[1] * occupied.shape[1]
                bo = contract("Lpq,qi->piL", b, occupied)
                ai = contract("piL,pa->aiL", bo, virtual)
                if features is not None:
                    features[offset:end, start:stop] = ai.reshape(-1, len(b))
                if exchange:
                    bv = contract("Lpq,qa->paL", b, virtual)
                    aa = cp.einsum("paL,pa->aL", bv, virtual)
                    ii = cp.einsum("piL,pi->iL", bo, occupied)
                    diag = aa @ ii.T + cp.einsum("aiL,aiL->ai", ai, ai)
                    k_diag[offset:end] += exchange * diag.ravel()
                offset = end
            start = stop
        if features is not None and start != features.shape[1]:
            raise DeePHFCapabilityError("incomplete DF preconditioner factors")


def _df_preconditioner(hessian, diagonal):
    """Return the fixed right map P^-1 D for a real single-device DF-UKS solve.

    D is also the original left residual scaling denominator. P approximates
    the VO Hessian with a diagonal H and the coupled DF Coulomb action 2 B B.T.
    Use Woodbury in the retained auxiliary space, never a dense VO Hessian.
    This approximation only selects Krylov directions, not the physical action.
    """
    import cupy as cp
    import cupyx
    from cupyx.scipy.linalg import solve_triangular
    from gpu4pyscf.__config__ import num_devices
    from gpu4pyscf.df.hessian import uks

    mf = hessian.base
    if (type(hessian) is not uks.Hessian or num_devices != 1 or mf.mo_coeff.dtype != cp.float64
            or getattr(mf, "only_dfj", False)):
        raise DeePHFCapabilityError("df_precond requires a single-GPU real float64 DF-UKS reference")
    if not bool(cp.all(diagonal > 0)):
        raise DeePHFCapabilityError("df_precond requires positive shifted gaps. Disable it for inverted gaps.")

    df = mf.with_df
    if df._cderi is None:
        df.build()
    rank = df._cderi[0].shape[0]
    size = diagonal.itemsize * rank * (diagonal.size + 2 * rank)
    if not rank or size > _allocatable_gpu_mem() // 4:
        raise DeePHFCapabilityError(
            f"DF preconditioner needs {size} bytes at rank {rank}. Disable df_precond."
        )
    orbitals = [(c[:, o > 0], c[:, ~(o > 0)]) for c, o in zip(mf.mo_coeff, mf.mo_occ)]
    if sum(v.shape[1] * o.shape[1] for o, v in orbitals) != diagonal.size:
        raise DeePHFCapabilityError("inconsistent DF preconditioner dimensions")
    omega, alpha, hybrid = mf._numint.rsh_and_hybrid_coeff(mf.xc, spin=mf.mol.spin)
    factors = cp.empty((diagonal.size, rank))
    exchange = cp.zeros_like(diagonal)
    _vo_factors(df, orbitals, None, hybrid, factors, exchange)
    if omega and alpha != hybrid:
        _vo_factors(df, orbitals, omega, alpha - hybrid, None, exchange)

    # Retain at least a quarter of each gap in H: the exchange diagonal can
    # exceed a small gap. This safeguard leaves D and the exact operator intact.
    root = cp.sqrt(cp.maximum(diagonal - exchange, 0.25 * diagonal))
    factors /= root[:, None]
    gram = factors.T @ factors
    gram[cp.diag_indices(rank)] += 0.5
    with cupyx.errstate(linalg="raise"):
        chol = cp.linalg.cholesky(gram)

    def right(x):
        y = (diagonal * x) / root
        u = solve_triangular(chol, factors.T @ y, lower=True, check_finite=False)
        v = solve_triangular(chol, u, trans="T", lower=True, check_finite=False)
        return (y - factors @ v) / root

    return right


class UKSJKResponse:
    """Reuse B O and O.T B O as the trial orbitals change in GMRES.

    B is one block of metric-whitened three-centre integrals and O is the
    reference occupied coefficient matrix. GPU4PySCF owns B, its screening
    and the two distinct fitting metrics for range-separated functionals.
    """

    def __init__(self, hessian):
        import cupy as cp
        from gpu4pyscf.__config__ import num_devices
        from gpu4pyscf.df.hessian import uks

        mf = hessian.base
        if (type(hessian) is not uks.Hessian or num_devices != 1
                or mf.mo_coeff.dtype != cp.float64 or getattr(mf, "only_dfj", False)):
            raise DeePHFCapabilityError("cache_jk requires a single-GPU real float64 DF-UKS reference")
        self.fitting = mf.with_df
        self.nocc = tuple(map(int, mf.mol.nelec))
        self.occupied = None
        self.blocks = {}

    def _range_width(self, df, omega, occupied, with_k):
        """Validate cache memory and choose a block width for one Coulomb range."""
        if df._cderi is None:
            df.build(omega=omega)
        rank = df._cderi[0].shape[0]
        spins, nao, width = occupied.shape
        size = occupied.itemsize * rank * spins * width * (nao + (width if with_k else 0))
        # Keep room for the other range, the transient AO block and the
        # response workspaces. Never silently change the fitting threshold.
        if size > _allocatable_gpu_mem() // 4:
            raise DeePHFCapabilityError(
                f"DF occupied cache needs {size} bytes for omega={omega}. "
                "Disable cache_jk to use the streaming GPU4PySCF response."
            )
        return df.get_blksize(mem_fraction=0.2)

    @staticmethod
    def _accumulate_k(b, bo, oo, occupied, trial, j, k):
        import cupy as cp
        from gpu4pyscf.lib.cupy_helper import contract

        bx = contract("Lpq,sqi->spiL", b, trial)
        ox = contract("spiL,spj->sjiL", bx, occupied)
        # Both halves of K[X O.T + O X.T] O are required.
        contract("spiL,sjiL->spj", bx, oo, beta=1, out=k)
        contract("spiL,sjiL->spj", bo, ox, beta=1, out=k)
        if j is not None:
            charge = cp.einsum("siiL->L", ox)
            contract("spiL,L->spi", bo, charge, beta=1, out=j)

    def apply(self, mol, dms, mo_coeff, mo_occ, hermi=1, with_j=True, with_k=True, omega=None):
        """Project the symmetric trial density response onto all MO-by-occupied rows."""
        import cupy as cp
        from gpu4pyscf.lib.cupy_helper import contract

        trial, occupied = dms.mo1, dms.occ_coeff
        shape = (2, mol.nao, self.nocc[0])
        if (hermi != 1 or trial.shape != (2, 1, *shape[1:]) or occupied.shape != shape
                or trial.dtype != cp.float64 or occupied.dtype != cp.float64 or mol is not self.fitting.mol):
            raise DeePHFCapabilityError("cache_jk requires one symmetric float64 UKS perturbation")
        if self.occupied is not occupied:
            # gen_vind closes over one padded O. A new closure must not
            # inherit factors from another choice of occupied orbitals.
            self.blocks.clear()
            self.occupied = occupied

        j = cp.zeros_like(occupied) if with_j else None
        k = cp.zeros_like(occupied) if with_k else None
        with self.fitting.range_coulomb(omega) as df:
            key = (omega, with_k)
            cached = self.blocks.get(key)
            if cached is None:
                width = self._range_width(df, omega, occupied, with_k)
                built = []
                for b, _ in df.loop(blksize=width):
                    # df.loop reuses b's buffer. Only retain independent
                    # contractions, never views of the decompressed AO tensor.
                    bo = contract("Lpq,sqj->spjL", b, occupied)
                    oo = contract("spjL,spi->sijL", bo, occupied) if with_k else None
                    built.append((bo, oo))
                    if with_k:
                        self._accumulate_k(b, bo, oo, occupied, trial[:, 0], j, k)
                self.blocks[key] = (width, built)
                blocks = built
            else:
                width, blocks = cached
                if with_k:
                    for (b, _), (bo, oo) in zip(df.loop(blksize=width), blocks, strict=True):
                        self._accumulate_k(b, bo, oo, occupied, trial[:, 0], j, k)
            if with_j and not with_k:
                # Pure GGAs need only O.T B X's spin-summed trace.
                for bo, _ in blocks:
                    charge = contract("spiL,spi->L", bo, trial[:, 0])
                    contract("spiL,L->spi", bo, charge, beta=1, out=j)

        def project(value):
            full = contract("spi,spq->sqi", value, mo_coeff)
            # The backend pads beta occupied columns to alpha width. Return
            # only the physical columns and retain OO for the final Pulay term.
            return cp.concatenate([m[:, :n].ravel() for m, n in zip(full, self.nocc)])[None, :]

        return (2 * project(j) if with_j else None, project(k) if with_k else None)


@contextmanager
def uks_jk_response(hessian):
    """Bind the DF action to this Hessian only and release the factors before H1."""
    response = UKSJKResponse(hessian)
    previous = vars(hessian).get("get_jk_mo")
    hessian.get_jk_mo = response.apply
    try:
        yield
    finally:
        if previous is None:
            del hessian.get_jk_mo
        else:
            hessian.get_jk_mo = previous
        response.blocks.clear()


def _range_gradient(reference, evaluate):
    """Build one native derivative plan for each physical Coulomb range."""
    from gpu4pyscf.df.int3c2e_bdiv import Int3c2eOpt
    from gpu4pyscf.gto.mole import SortedMole

    fitting = reference.with_df
    mol, auxmol = fitting.mol, fitting.auxmol
    if auxmol is None:
        from pyscf.df.addons import make_auxmol

        auxmol = make_auxmol(mol, fitting.auxbasis)

    def one(omega, j_factor, k_factor):
        with mol.with_range_coulomb(omega), auxmol.with_range_coulomb(omega):
            sorted_mol = SortedMole.from_mol(mol, decontract=True)
            opt = Int3c2eOpt(sorted_mol, auxmol).build()
        return evaluate(opt, j_factor, k_factor)

    if not hasattr(reference, "xc"):
        return one(0, 1, 1)
    ni = reference._numint
    omega, alpha, hybrid = ni.rsh_and_hybrid_coeff(reference.xc, spin=mol.spin)
    result = one(0, 1, hybrid)
    if omega != 0 and ni.libxc.is_hybrid_xc(reference.xc):
        result += one(omega, 0, alpha - hybrid)
    return result


def _df_jk_zvector_contraction(reference, dm_plus, dm_minus, scale, *, restricted):
    """Polarize the quadratic native DF gradients without resetting SCF fitting."""
    from gpu4pyscf.df.grad import rhf, uhf

    kernel = rhf._jk_energy_per_atom if restricted else uhf._jk_energy_per_atom

    def polarize(opt, j_factor, k_factor):
        kwargs = dict(j_factor=j_factor, k_factor=k_factor, hermi=1, auxbasis_response=True)
        return (kernel(opt, dm_plus, **kwargs) - kernel(opt, dm_minus, **kwargs)) / (2 * scale)

    return _range_gradient(reference, polarize)


def _direct_jk_contraction(reference, occupied, virtual_z, dm0, transition):
    """Contract the bilinear DF-UKS H1 terms using native density-pair gradients.

    For symmetric D = O O.T, the exchange bilinear form only sees the
    symmetric part of T = (Cvir Z) O.T. Pass T's exact one-sided factors
    rather than doubling their rank. Only Coulomb couples opposite spins.
    """
    import cupy as cp
    from gpu4pyscf.__config__ import num_devices
    from gpu4pyscf.df.grad.tdrhf import _jk_energies_per_atom
    from gpu4pyscf.lib.cupy_helper import tag_array

    if num_devices != 1 or occupied.dtype != cp.float64 or occupied.ndim != 3:
        raise DeePHFCapabilityError("direct_jk requires single-GPU real float64 DF-UKS")
    charge = transition.sum(axis=0)
    coulomb = [(dm0.sum(axis=0), 0.5 * (charge + charge.T))]
    exchange = [
        (tag_array(d, factor_l=o, factor_r=o), tag_array(t, factor_l=x, factor_r=o))
        for d, t, o, x in zip(dm0, transition, occupied, virtual_z, strict=True)
    ]

    def bilinear(opt, j_factor, k_factor):
        # The backend density-pair API uses 1/2 for the energy and a
        # further 1/2 for restricted exchange. Undo both conventions here.
        value = _jk_energies_per_atom(opt, coulomb, j_factor=[2 * j_factor], sum_results=True)
        if k_factor:
            value += _jk_energies_per_atom(
                opt, exchange, k_factor=[4 * k_factor] * 2, sum_results=True
            )
        return value

    return _range_gradient(reference, bilinear)
