"""Apply the GenerativeQC density-fitted J/K operator to a DeePHF adjoint."""

from contextlib import ExitStack, contextmanager

import numpy as np
import torch
from pyscf import gto

from .hf import _shells
from ..df_spin.integrals import auxiliary_molecule
from ..df_spin.orbitals import DFOrbitalResponse


class _FockResponse(DFOrbitalResponse):
    """Replace contracted MO factors with native J/K on each trial AO density."""

    def __init__(self, reference, device, plan):
        self.plan = plan
        self._hcore1_cache = None
        self._overlap_motion_cache = None
        self._use_device_eval = (
            torch.device(device).type == "cuda" and hasattr(plan, "evaluate_device")
        )
        super().__init__(reference, device, prepare_factors=False)

    @property
    def supports_native_derivatives(self):
        """Return whether the CUDA Fock plan can evaluate native DF nuclear derivatives."""
        return (
            self.device.type == "cuda"
            and getattr(self.plan.spec, "derivative_order", 0) == 1
        )

    def overlap_motion(self):
        if self._overlap_motion_cache is None:
            self._overlap_motion_cache = super().overlap_motion()
        return self._overlap_motion_cache

    def _hcore1(self):
        if self._hcore1_cache is None:
            mol = self.reference.mol
            hcore_grad = self.reference.nuc_grad_method().hcore_generator(mol)
            self._hcore1_cache = np.stack([hcore_grad(a) for a in range(mol.natm)])
        return self._hcore1_cache

    def _induced(self, flat):
        # X is a virtual-by-occupied rotation. The symmetrized AO perturbation
        # has occupation weight two for RHF, one for each UHF spin block.
        changes = []
        for x, gap, v, o in zip(flat.split(self.sizes), self.gaps, self.virtual, self.occupied):
            vo = v @ x.reshape_as(gap) @ o.T
            changes.append(self.weight * (vo + vo.T))
        if self._use_device_eval:
            trial = (
                changes[0].contiguous()
                if self.restricted
                else torch.stack(changes).contiguous()
            )
            try:
                coulomb, exchange = self.plan.evaluate_device(trial)
            except NotImplementedError:
                self._use_device_eval = False
            else:
                exch_blocks = exchange.reshape(len(changes), *changes[0].shape)
                return [coulomb - k / self.weight for k in exch_blocks]
        host_changes = [c.cpu().numpy() for c in changes]
        result = self.plan.evaluate(
            host_changes[0] if self.restricted else np.stack(host_changes)
        )
        exchange = np.asarray(result.exchange).reshape(len(host_changes), *host_changes[0].shape)
        return [self.tensor(result.coulomb - k / self.weight) for k in exchange]

    def action(self, flat):
        fields = self._induced(flat)
        vo = [v.T @ p @ o for v, p, o in zip(self.virtual, fields, self.occupied)]
        return self.diagonal * flat + torch.cat([block.flatten() for block in vo])

    def occupied_potential(self, dual):
        # The overlap gauge contracts one half of the symmetrized AO response.
        return [0.5 * o.T @ p @ o for o, p in zip(self.occupied, self._induced(dual))]

    def hf_gradient(self):
        """Compute the complete DF-HF nuclear gradient via the prepared CUDA FockPlan."""
        mol = self.reference.mol
        dm = np.asarray(self.reference.make_rdm1(), dtype=np.float64)
        g2 = np.asarray(self.plan.evaluate(dm, derivative=True).gradient).reshape(mol.natm, 3)
        dm_total = dm if self.restricted else dm.sum(axis=0)
        g1 = np.einsum("axij,ij->ax", self._hcore1(), dm_total)
        # Energy-weighted density W = sum_s w_s C_occ,s diag(eps_occ,s) C_occ,s^T.
        weighted = sum(
            self.weight * ((o * eps) @ o.T)
            for o, eps in zip(self.occupied, self.energies)
        )
        pulay = -torch.einsum("xij,ij->x", self.overlap_motion(), weighted).reshape(mol.natm, 3)
        grad_nuc = self.reference.nuc_grad_method().grad_nuc(mol)
        return grad_nuc + g1 + g2 + pulay.cpu().numpy()

    def fock_derivative(self, probe):
        """Contract dF/dR with a symmetric probe via exact polarization on the CUDA FockPlan."""
        mol = self.reference.mol
        probe_arr = np.asarray(probe, dtype=np.float64)
        dm = np.asarray(self.reference.make_rdm1(), dtype=np.float64)
        q = probe_arr.reshape(dm.shape)
        # Defensively symmetrize before rescaling so tiny numerical asymmetry
        # cannot be amplified past GenerativeQC's 1e-10 density-symmetry guard.
        q = 0.5 * (q + np.swapaxes(q, -1, -2))
        qnorm = float(np.max(np.abs(q)))
        if qnorm == 0.0:
            return np.zeros((mol.natm, 3), dtype=np.float64)
        dnorm = float(np.max(np.abs(dm))) or 1.0
        scaled_q = (q / qnorm) * dnorm
        g_plus = np.asarray(
            self.plan.evaluate(dm + scaled_q, derivative=True).gradient
        ).reshape(mol.natm, 3)
        g_minus = np.asarray(
            self.plan.evaluate(dm - scaled_q, derivative=True).gradient
        ).reshape(mol.natm, 3)
        q_total = q if self.restricted else q.sum(axis=0)
        one = np.einsum("axij,ij->ax", self._hcore1(), q_total)
        return one + (g_plus - g_minus) * (0.5 * qnorm / dnorm)


@contextmanager
def generativeqc_response(reference, device):
    """Own one native Fock plan throughout GMRES, with PySCF nuclear integrals."""
    device = torch.device(device)
    mol = reference.mol
    aux = auxiliary_molecule(reference)
    if mol.cart or mol.has_ecp() or mol.pseudo or mol.omega or np.any(mol.atom_charges() == 0):
        raise ValueError("native GenerativeQC response requires spherical all-electron molecular bases")
    if np.any(mol._atm[:, gto.NUC_MOD_OF] != gto.NUC_POINT):
        raise ValueError("native GenerativeQC response requires point nuclei")
    orbital_l = max(mol.bas_angular(i) for i in range(mol.nbas))
    auxiliary_l = max(aux.bas_angular(i) for i in range(aux.nbas))
    if max(orbital_l, auxiliary_l) > 3:
        raise ValueError(
            f"GenerativeQC FockPlan supports shells through f (l=3), but this calculation "
            f"has orbital l_max={orbital_l} and auxiliary l_max={auxiliary_l}. "
            "Use backend='zvector' (--backend zvector) with the same SCF engine and bases."
        )
    from generativeqc.fock import FockBuildSpec, FockPlan
    from generativeqc_compiler.dft import NativeAO

    atoms = list(zip(mol.atom_charges().tolist(), mol.atom_coords()))
    kwargs = dict(representation="spherical", charge=mol.charge, multiplicity=abs(mol.spin) + 1)
    spin_name = "restricted" if reference.mo_occ.ndim == 1 else "unrestricted"
    with ExitStack() as stack:
        orbital = stack.enter_context(NativeAO(atoms, basis=_shells(mol), **kwargs))
        fitting = stack.enter_context(NativeAO(atoms, basis=_shells(aux), **kwargs))
        ordinal = (
            torch.cuda.current_device()
            if device.type == "cuda" and device.index is None
            else device.index
        )
        effective_device = (
            torch.device("cuda", ordinal or 0) if device.type == "cuda" else device
        )

        def _open_plan(deriv_order):
            spec = FockBuildSpec.hf(
                spin_name,
                coulomb="density_fitted",
                exchange="density_fitted",
                derivative_order=deriv_order,
            )
            return FockPlan(
                orbital, spec, auxiliary=fitting, device=effective_device.type,
                device_id=ordinal or 0, screening_tolerance=0.0,
            )

        # On CUDA, prefer derivative_order=1 so the prepared plan accelerates
        # HF nuclear gradients and Z-vector DF Fock derivatives; fall back to
        # derivative_order=0 if an older library or tight VRAM rejects it.
        if effective_device.type == "cuda":
            try:
                plan = stack.enter_context(_open_plan(1))
            except (NotImplementedError, MemoryError):
                plan = stack.enter_context(_open_plan(0))
        else:
            plan = stack.enter_context(_open_plan(0))
        if plan.diagnostics["auxiliary_rank"] != aux.nao:
            raise ValueError("GenerativeQC response and PySCF require the same full-rank fitting metric")
        yield _FockResponse(reference, effective_device, plan)
