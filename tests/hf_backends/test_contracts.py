"""CPU checks of the public HF state, solver configuration and warm-start contracts."""

from contextlib import nullcontext
import json
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
from pyscf import dft, gto, scf

from deepks.deephf import HFState, build_hf_state, build_reference, workflow
from deepks.deephf.backends import hf


@pytest.mark.parametrize("family,charge,spin", [("rhf", 0, 0), ("uhf", 1, -1)])
def test_public_hf_state_preserves_spin_counts(family, charge, spin):
    mol = gto.M(atom="O 0 0 0; H .94 0 0; H -.23 .85 .13", charge=charge, spin=spin,
                basis="sto-3g", verbose=0)
    ref = (scf.RHF(mol) if family == "rhf" else scf.UHF(mol)).run(conv_tol=1e-13)
    state = build_hf_state(mol, family)
    assert isinstance(state, HFState)
    state.validate(mol, family == "rhf", ref.get_ovlp())
    np.testing.assert_allclose(state.energy, ref.e_tot, atol=1e-9, rtol=0)
    np.testing.assert_allclose(state.density, ref.make_rdm1(), atol=2e-7, rtol=0)
    if spin < 0:
        # The native warm-state ABI puts the majority (beta here) block first.
        native = hf._spin_order(state.density, spin)
        np.testing.assert_array_equal(native[0], state.density[1])
        np.testing.assert_array_equal(hf._spin_order(native, spin), state.density)


@pytest.mark.parametrize("density,error", [
    ([[2., 0.1], [0., 0.]], "not symmetric"),
    ([[1., 0.], [0., 1.]], "not an occupied projector"),
    ([[1., 0.], [0., 0.]], "spin counts"),
    ([[np.nan, 0.], [0., 0.]], "invalid external HF"),
])
def test_invalid_density(density, error):
    mol = gto.M(atom="H 0 0 0; H 0 0 1", basis="sto-3g", verbose=0)
    # Identity overlap isolates each invariant in an orthonormal test basis.
    with pytest.raises(ValueError, match=error):
        HFState(0., np.asarray(density)).validate(mol, True, np.eye(2))


@pytest.mark.parametrize("factory", [scf.ROHF, dft.RKS], ids=["rohf", "rks"])
@pytest.mark.parametrize("density_fit", [False, True], ids=["exact", "df"])
def test_transport_and_warm_start_reject_other_methods(factory, density_fit):
    mol = gto.M(atom="H 0 0 0; H 0 0 0.77", basis="sto-3g", verbose=0)
    ref = factory(mol)
    if density_fit:
        ref = ref.density_fit()
    ref.kernel()
    state = HFState(ref.e_tot, ref.make_rdm1())
    with pytest.raises(TypeError, match="RHF or UHF"):
        state.response_reference(ref)
    with pytest.raises(ValueError, match="converged molecular HF reference"):
        build_hf_state(mol, "rhf", density_fit=density_fit, initial_reference=ref)


def test_seed_and_density_guess_are_mutually_exclusive():
    mol = gto.M(atom="H 0 0 0; H 0 0 .77", verbose=0)
    ref = scf.RHF(mol).run()
    with pytest.raises(ValueError, match="only one of dm0 and initial_reference"):
        build_reference(mol, "rhf", scf_backend="pyscf", dm0=ref.make_rdm1(), initial_reference=ref)


@pytest.mark.parametrize("family,fit,override,expected", [
    ("rhf", False, None, 1e-10), ("uhf", False, None, 1e-10),
    ("rhf", True, None, 1e-8), ("uhf", True, None, 5e-8),
    ("uhf", True, 2e-9, 2e-9), ("rhf", False, 3e-9, 3e-9),
])
def test_gpu_adapter_passes_gradient_tolerance(monkeypatch, family, fit, override, expected):
    mol = gto.M(atom="H 0 0 0; H 0 0 .77", verbose=0)
    # Exercise the adapter boundary with a NumPy-returning driver on a CPU.
    driver = (scf.RHF(mol) if family == "rhf" else scf.UHF(mol)).run()
    gpu = SimpleNamespace(with_df=SimpleNamespace(auxbasis="weigend") if fit else None,
                          e_tot=driver.e_tot, make_rdm1=driver.make_rdm1, converged=True)

    def kernel(dm0):
        assert gpu.conv_tol_grad == expected

    gpu.kernel = kernel
    monkeypatch.setitem(sys.modules, "gpu4pyscf", ModuleType("gpu4pyscf"))
    monkeypatch.setattr(hf, "require_cuda_device", lambda: None)
    source = driver.density_fit(auxbasis="weigend") if fit else driver
    monkeypatch.setattr(type(source), "to_gpu", lambda self: gpu)
    args = {} if override is None else {"conv_tol_grad": override}
    state = build_hf_state(mol, family, density_fit=fit, auxbasis="weigend" if fit else None,
                           scf_backend="gpu4pyscf", scf_args=args)
    np.testing.assert_array_equal(state.density, driver.make_rdm1())


def test_incompatible_generativeqc_batch_reports_warm_state_abi(monkeypatch):
    mol = gto.M(atom="H 0 0 0; H 0 0 .77", verbose=0)
    ref = scf.RHF(mol).run()
    native = ModuleType("generativeqc._native")
    native.HfWarmState, native.ABI_VERSION, native.check = object, 1, None
    monkeypatch.setitem(sys.modules, "generativeqc._native", native)
    calc = SimpleNamespace(prepare_batch=lambda *a, **kw: nullcontext(object()))
    with pytest.raises(RuntimeError, match="HF warm-state ABI") as error:
        hf._seeded_generativeqc(calc, mol, ref)
    assert isinstance(error.value.__cause__, AttributeError)


def test_cli_records_resolved_automatic_fitting_basis(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "h2.xyz").write_text("2\n\nH 0 0 0\nH .77 0 0\n")
    [(directory, _)] = workflow.main(["h2.xyz"], reference="rhf", density_fit=True,
                                    energy_only=True, dump_dir="output")
    payload = json.loads((tmp_path / directory / workflow.INFERENCE_PROVENANCE_FILENAME).read_text())
    mol = gto.M(atom="H 0 0 0; H .77 0 0", basis="sto-3g", verbose=0)
    expected = scf.RHF(mol).density_fit().run().with_df.auxmol.basis
    assert payload["scf_backend"] == "pyscf"
    assert payload["scf_device"] == "cpu"
    assert payload["density_fit"] is True
    assert payload["auxbasis"] == expected


@pytest.mark.parametrize("family,charge,spin", [("rhf", 0, 0), ("uhf", 1, -1)])
def test_df_fock_derivative_cderi_reuse_matches_aux_e2_fallback(
    monkeypatch, family, charge, spin
):
    from deepks.deephf.df_spin.integrals import DFFockDerivative

    mol = gto.M(
        atom="O 0 0 0; H .94 0 0; H -.23 .85 .13",
        charge=charge,
        spin=spin,
        basis="def2-svp",
        verbose=0,
    )
    ref = (scf.RHF(mol) if family == "rhf" else scf.UHF(mol)).density_fit()
    ref.conv_tol = 1e-12
    ref.kernel()
    rng = np.random.default_rng(17)
    nspin = 1 if family == "rhf" else 2
    probe = rng.normal(scale=0.05, size=(nspin, mol.nao, mol.nao))
    probe = 0.5 * (probe + np.swapaxes(probe, -1, -2))

    fast = DFFockDerivative(ref)
    assert fast._cderi is not None
    fast_out = fast.contract(probe)

    # Non-Cholesky (orthogonally rotated, e.g. eigendecomposed) _cderi preserves
    # all ERIs but must be rejected cleanly by the lower-Cholesky check.
    orig_blocks = [np.asarray(blk).copy() for blk in ref.with_df.loop()]
    neg_blocks = [-blk for blk in orig_blocks]
    monkeypatch.setattr(ref.with_df, "loop", lambda *a, **kw: iter(neg_blocks))
    rot_deriv = DFFockDerivative(ref)
    assert rot_deriv._cderi is None
    np.testing.assert_allclose(rot_deriv.contract(probe), fast_out, atol=1e-12, rtol=0)

    # Unpacked s1 _cderi layout must also work cleanly without misinterpreting tril.
    from pyscf import lib as pyscf_lib

    s1_blocks = [pyscf_lib.unpack_tril(blk).reshape(len(blk), -1) for blk in orig_blocks]
    monkeypatch.setattr(ref.with_df, "loop", lambda *a, **kw: iter(s1_blocks))
    s1_deriv = DFFockDerivative(ref)
    assert s1_deriv._cderi is not None
    np.testing.assert_allclose(s1_deriv.contract(probe), fast_out, atol=1e-12, rtol=0)

    monkeypatch.setattr(
        DFFockDerivative, "_load_full_rank_cderi", staticmethod(lambda *a: None)
    )
    fallback = DFFockDerivative(ref)
    assert fallback._cderi is None
    fallback_out = fallback.contract(probe)

    np.testing.assert_allclose(fast_out, fallback_out, atol=1e-12, rtol=0)


@pytest.mark.parametrize("family,charge,spin", [("rhf", 0, 0), ("uhf", 1, -1)])
def test_fock_response_native_derivatives_and_device_eval_dispatch(
    family, charge, spin
):
    import torch
    from deepks.deephf.backends.generativeqc_response import _FockResponse
    from deepks.deephf.df_spin.integrals import DFFockDerivative
    from deepks.deephf.df_spin.method import _hf_gradient
    from deepks.deephf.df_spin.orbitals import DFOrbitalResponse

    mol = gto.M(
        atom="O 0 0 0; H .94 0 0; H -.23 .85 .13",
        charge=charge,
        spin=spin,
        basis="sto-3g",
        verbose=0,
    )
    ref = (scf.RHF(mol) if family == "rhf" else scf.UHF(mol)).density_fit(auxbasis="def2-svp")
    ref.conv_tol = 1e-12
    ref.kernel()

    grad_drv = ref.nuc_grad_method()
    grad_drv.auxbasis_response = True
    aoslices = mol.aoslice_by_atom()
    device_calls = []
    host_calls = []

    class _MockPlan:
        spec = SimpleNamespace(derivative_order=1)

        def __init__(self, *, allow_device=True):
            self.allow_device = allow_device

        def evaluate(self, density, *, derivative=False):
            dm_in = np.asarray(density, dtype=np.float64)
            if derivative:
                vhf = grad_drv.get_veff(mol, dm_in)
                g2 = np.array(vhf.aux, dtype=np.float64, copy=True)
                for atom_idx, (_, _, p0, p1) in enumerate(aoslices):
                    if family == "rhf":
                        g2[atom_idx] += np.einsum("xij,ij->x", vhf[:, p0:p1], dm_in[p0:p1]) * 2.0
                    else:
                        g2[atom_idx] += np.einsum("sxij,sij->x", vhf[:, :, p0:p1], dm_in[:, p0:p1]) * 2.0
                return SimpleNamespace(gradient=g2.ravel())
            host_calls.append(dm_in.shape)
            j, k = ref.with_df.get_jk(dm_in, hermi=1)
            j_tot = np.asarray(j) if family == "rhf" else np.asarray(j).sum(axis=0)
            return SimpleNamespace(coulomb=j_tot, exchange=np.asarray(k))

        def evaluate_device(self, density):
            device_calls.append(tuple(density.shape))
            if not self.allow_device:
                raise NotImplementedError("device eval unavailable")
            dm_np = density.detach().cpu().numpy()
            j, k = ref.with_df.get_jk(dm_np, hermi=1)
            j_tot = np.asarray(j) if family == "rhf" else np.asarray(j).sum(axis=0)
            return torch.as_tensor(j_tot), torch.as_tensor(np.asarray(k))

    # Build on CPU tensors, then pretend device.type == "cuda" to exercise the
    # zero-copy evaluate_device and native derivative dispatch paths on CPU CI.
    resp = _FockResponse(ref, torch.device("cpu"), _MockPlan(allow_device=True))
    _ = resp.overlap_motion()
    resp.device = SimpleNamespace(type="cuda")
    resp._use_device_eval = True
    assert resp.supports_native_derivatives is True

    flat = torch.ones(sum(resp.sizes), dtype=torch.float64) * 0.01
    ref_action = DFOrbitalResponse(ref, "cpu").action(flat)
    np.testing.assert_allclose(resp.action(flat).numpy(), ref_action.numpy(), atol=1e-11, rtol=0)
    assert len(device_calls) == 1 and len(host_calls) == 0

    # Verify NotImplementedError from evaluate_device latches cleanly to host fallback.
    fallback_resp = _FockResponse(ref, torch.device("cpu"), _MockPlan(allow_device=False))
    fallback_resp._use_device_eval = True
    np.testing.assert_allclose(
        fallback_resp.action(flat).numpy(), ref_action.numpy(), atol=1e-11, rtol=0
    )
    np.testing.assert_allclose(
        fallback_resp.action(flat).numpy(), ref_action.numpy(), atol=1e-11, rtol=0
    )
    assert len(device_calls) == 2  # Only tried once, then latched off!
    assert len(host_calls) == 2

    np.testing.assert_allclose(resp.hf_gradient(), _hf_gradient(ref), atol=1e-11, rtol=0)

    rng = np.random.default_rng(23)
    nspin = 1 if family == "rhf" else 2
    probe = rng.normal(scale=0.02, size=(nspin, mol.nao, mol.nao))
    probe = 0.5 * (probe + np.swapaxes(probe, -1, -2))
    np.testing.assert_allclose(
        resp.fock_derivative(probe),
        DFFockDerivative(ref).contract(probe),
        atol=1e-11,
        rtol=0,
    )
    np.testing.assert_array_equal(
        resp.fock_derivative(np.zeros_like(probe)), np.zeros((mol.natm, 3))
    )
