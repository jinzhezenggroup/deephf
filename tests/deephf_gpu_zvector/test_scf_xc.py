"""Parity and lifetime of the optional SCF-only DF-UKS grid contraction."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from pyscf import gto

from deepks.deephf import gpu_df_ks, gpu_uks_xc
from deepks.deephf.capabilities import DeePHFCapabilityError


@pytest.mark.parametrize("m,points", [(7, 4096), (11, 73), (3, 1)])
def test_spin_ao_products(m, points):
    rng = np.random.default_rng(72)
    ao = rng.standard_normal((m, points))
    weighted = rng.standard_normal((2, m, points))
    actual = gpu_uks_xc._spin_ao_products(ao, weighted, np)
    assert actual.flags.c_contiguous
    np.testing.assert_allclose(actual, np.stack([ao @ b.T for b in weighted]),
                               atol=1e-11, rtol=1e-12)


@pytest.mark.parametrize("value", [None, 0, 1, "false", np.bool_(True)])
def test_scf_xc_requires_bool(value):
    with pytest.raises(ValueError, match="scf_xc"):
        gpu_df_ks.build_gpu_df_ks_reference(SimpleNamespace(spin=1), scf_xc=value)


def test_workflow_build_gpu_df_ks_forwards_and_validates_scf_xc(monkeypatch):
    from deepks.deephf import workflow

    seen = {}

    def fake_build(mol, **kwargs):
        seen["mol"] = mol
        seen.update(kwargs)
        return "built"

    mol = SimpleNamespace(spin=1)
    monkeypatch.setattr(workflow, "build_gpu_df_ks_reference", fake_build)
    assert workflow._build_gpu_df_ks(
        mol, "uks", auxbasis=None, scf_args={"scf_xc": True}, dft_args=None,
        dm0=None, initial_reference=None, verbose=0,
    ) == "built"
    assert seen["scf_xc"] is True and seen["unrestricted"] is True

    with pytest.raises(ValueError, match="unsupported GPU DF-KS controls"):
        workflow._build_gpu_df_ks(
            mol, "uks", auxbasis=None, scf_args={"bogus": True}, dft_args=None,
            dm0=None, initial_reference=None, verbose=0,
        )

    monkeypatch.setattr(workflow, "build_gpu_df_ks_reference", gpu_df_ks.build_gpu_df_ks_reference)
    with pytest.raises(DeePHFCapabilityError, match="scf_xc requires a DF-UKS"):
        workflow._build_gpu_df_ks(
            SimpleNamespace(spin=0), "rks", auxbasis=None, scf_args={"scf_xc": True},
            dft_args=None, dm0=None, initial_reference=None, verbose=0,
        )
    with pytest.raises(ValueError, match="scf_xc must be a bool"):
        workflow._build_gpu_df_ks(
            mol, "uks", auxbasis=None, scf_args={"scf_xc": 1}, dft_args=None,
            dm0=None, initial_reference=None, verbose=0,
        )


def test_scf_xc_density_mo_occ_and_gdftopt_and_stream_guards(monkeypatch):
    import sys

    stream_ptr = [0]

    class FakeArray(np.ndarray):
        def get(self):
            return np.asarray(self)

    def wrap(x, dtype=None):
        return np.asarray(x, dtype=dtype).view(FakeArray)

    def fake_sqrt(x):
        if not isinstance(x, FakeArray):
            raise TypeError("expected device array")
        assert x.dtype == np.float64
        return wrap(np.sqrt(np.asarray(x)))

    class FakeCupy:
        float64 = np.float64
        cuda = SimpleNamespace(
            get_current_stream=lambda: SimpleNamespace(ptr=stream_ptr[0]),
            Stream=SimpleNamespace(null=SimpleNamespace(ptr=0)),
        )
        asarray = staticmethod(wrap)
        ascontiguousarray = staticmethod(lambda x: np.ascontiguousarray(x).view(FakeArray))
        sqrt = staticmethod(fake_sqrt)
        empty = staticmethod(lambda shape, **kw: np.empty(shape, **kw).view(FakeArray))
        zeros = staticmethod(lambda shape, **kw: np.zeros(shape, **kw).view(FakeArray))
        einsum = staticmethod(lambda *a, **kw: wrap(np.einsum(*a, **kw)))

    eval_calls = []

    class FakeNumInt:
        num_devices = 1

        @staticmethod
        def take_last2d(arr, idx):
            return arr[:, idx][:, :, idx]

        @staticmethod
        def eval_rho(mol, ao, dm, **kwargs):
            eval_calls.append("dm")
            return np.ones((4, ao.shape[-1]))

        @staticmethod
        def _eval_rho2(ao, c, xctype):
            eval_calls.append(("mo", c.shape))
            c0 = np.einsum("ig,io->og", ao[0], np.asarray(c))
            out = np.zeros((4, ao.shape[-1]))
            out[0] = np.einsum("og,og->g", c0, c0)
            for k in range(1, 4):
                ck = np.einsum("ig,io->og", ao[k], np.asarray(c))
                out[k] = 2.0 * np.einsum("og,og->g", c0, ck)
            return out

        @staticmethod
        def _scale_ao(ao, wv, out=None):
            res = np.einsum("nig,ng->ig", ao, wv)
            if out is not None:
                out[...] = res
                return out
            return res

        @staticmethod
        def add_sparse(pot, block, idx):
            for s in range(2):
                pot[s][np.ix_(idx, idx)] += block[s]

    monkeypatch.setitem(sys.modules, "cupy", FakeCupy)
    monkeypatch.setitem(sys.modules, "gpu4pyscf.dft", SimpleNamespace(numint=FakeNumInt))

    mol = SimpleNamespace(nao=2)
    other_mol = SimpleNamespace(nao=2)
    opt = SimpleNamespace(
        mol=mol, _sorted_mol=mol,
        sort_orbitals=lambda x, axis=None: x,
        unsort_orbitals=lambda x, axis=None: x,
    )
    grids = SimpleNamespace(size=2, coords=np.zeros((2, 3)), weights=np.ones(2))

    def block_loop(_mol, _grids, **kwargs):
        yield np.ones((4, 2, 2)), np.array([0, 1]), grids.weights, None

    ni = SimpleNamespace(
        gdftopt=opt,
        block_loop=block_loop,
        _xc_type=lambda xc: "GGA",
        eval_xc_eff=lambda *a, **kw: (np.ones(2), np.ones((2, 4, 2))),
        build=lambda m, c: setattr(ni, "gdftopt", SimpleNamespace(
            mol=m, _sorted_mol=m,
            sort_orbitals=opt.sort_orbitals, unsort_orbitals=opt.unsort_orbitals,
        )),
    )

    class Tagged(np.ndarray):
        pass

    # Tagged density with host NumPy non-unit mo_occ converts to device and scales correctly.
    dm_tagged = np.eye(2)[None].repeat(2, axis=0).view(Tagged)
    dm_tagged.mo_coeff = wrap(np.eye(2)[None].repeat(2, axis=0))
    dm_tagged.mo_occ = np.array([[0.5, 0.0], [0.25, 0.0]])  # plain host ndarray
    rho_scaled = np.asarray(gpu_uks_xc._scf_density(ni, grids, dm_tagged))
    assert eval_calls == [("mo", (2, 1)), ("mo", (2, 1))]
    np.testing.assert_allclose(rho_scaled[0, 0], 0.5, rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(rho_scaled[1, 0], 0.25, rtol=1e-14, atol=1e-14)

    # Boolean occupations are accepted and converted to float64.
    eval_calls.clear()
    dm_bool = np.eye(2)[None].repeat(2, axis=0).view(Tagged)
    dm_bool.mo_coeff = wrap(np.eye(2)[None].repeat(2, axis=0))
    dm_bool.mo_occ = np.array([[True, False], [False, True]])
    rho_bool = np.asarray(gpu_uks_xc._scf_density(ni, grids, dm_bool))
    assert eval_calls == [("mo", (2, 1)), ("mo", (2, 1))]
    np.testing.assert_allclose(rho_bool[:, 0], 1.0, rtol=1e-14, atol=1e-14)

    # Missing mo_occ falls back to AO density path instead of crashing.
    eval_calls.clear()
    dm_no_occ = np.eye(2)[None].repeat(2, axis=0).view(Tagged)
    dm_no_occ.mo_coeff = wrap(np.eye(2)[None].repeat(2, axis=0))
    gpu_uks_xc._scf_density(ni, grids, dm_no_occ)
    assert eval_calls == ["dm", "dm"]

    # Non-float64 mo_coeff or mismatched spin/orbital shapes are rejected.
    for bad_coeff, bad_occ in (
        (np.eye(2, dtype=np.float32)[None].repeat(2, axis=0), np.array([[1.0, 0.0], [1.0, 0.0]])),
        (np.eye(2)[None].repeat(2, axis=0), np.array([[1.0, 0.0]])),
        (np.eye(2)[None].repeat(2, axis=0), np.array([[1.0], [1.0]])),
    ):
        dm_bad = np.eye(2)[None].repeat(2, axis=0).view(Tagged)
        dm_bad.mo_coeff = wrap(bad_coeff)
        dm_bad.mo_occ = bad_occ
        with pytest.raises(DeePHFCapabilityError, match="float64 UKS MO factors"):
            gpu_uks_xc._scf_density(ni, grids, dm_bad)

    # Stale gdftopt for another molecule is rebuilt.
    ni.gdftopt = SimpleNamespace(mol=other_mol, _sorted_mol=other_mol)
    gpu_uks_xc.scf_nr_uks(ni, mol, grids, "pbe", np.eye(2)[None].repeat(2, axis=0))
    assert ni.gdftopt.mol is mol

    # Non-default stream inside scf_nr_uks is rejected.
    stream_ptr[0] = 123
    with pytest.raises(DeePHFCapabilityError, match="default CUDA stream"):
        gpu_uks_xc.scf_nr_uks(ni, mol, grids, "pbe", np.eye(2)[None].repeat(2, axis=0))


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_scf_xc_uses_native_stationarity_and_matches_both_density_paths(monkeypatch):
    """Check both spin potentials, including a partial final integration block."""
    pytest.importorskip("gpu4pyscf")
    import cupy as cp
    from gpu4pyscf.dft import numint

    if numint.num_devices != 1:
        pytest.skip("requires single-device GPU4PySCF")
    mol = gto.M(atom="H 0.14 -0.22 0.93; O 0 0 0", spin=1, basis="def2-svp", verbose=0)
    native = numint.NumInt.nr_uks
    accept = gpu_df_ks._accept_stationary_gpu_ks
    checks = []

    def check_stationarity(mf, *args, **kwargs):
        assert mf._numint.nr_uks.__func__ is native
        checks.append(mf)
        return accept(mf, *args, **kwargs)

    monkeypatch.setattr(gpu_df_ks, "_accept_stationary_gpu_ks", check_stationarity)
    mf = gpu_df_ks.build_gpu_df_ks_reference(
        mol, xc="wb97x", disp=None, atom_grid=(50, 194), scf_xc=True
    )
    assert checks and checks[-1] is mf and mf.converged
    assert mf._deepks_df_ks_spec["scf_xc"] is True
    assert mf.grids.size > numint.MIN_BLK_SIZE and mf.grids.size % numint.MIN_BLK_SIZE
    assert mol.nelec == (5, 4)
    ni = mf._numint
    tagged = mf.make_rdm1()
    plain = tagged.view(cp.ndarray).copy()
    # An untagged trial density should not reuse the converged MO projections.
    plain[1] *= 0.98
    assert hasattr(tagged, "mo_coeff") and not hasattr(plain, "mo_coeff")
    for dm in (tagged, plain):
        before = dm.copy()
        expected = ni.nr_uks(mol, mf.grids, mf.xc, dm)
        with gpu_uks_xc.scf_xc_context(mf):
            assert numint.NumInt.nr_uks is native
            assert ni.nr_uks != native.__get__(ni)
            electrons, exc, vxc = ni.nr_uks(mol, mf.grids, mf.xc, dm)
        assert ni.nr_uks.__func__ is native
        np.testing.assert_allclose(electrons, expected[0], rtol=0, atol=1e-11)
        np.testing.assert_allclose(exc, expected[1], rtol=0, atol=1e-11)
        assert vxc.shape == (2, mol.nao, mol.nao) and vxc.dtype == cp.float64
        cp.testing.assert_allclose(vxc, expected[2], rtol=0, atol=1e-11)
        cp.testing.assert_allclose(vxc, vxc.swapaxes(1, 2), rtol=0, atol=1e-13)
        cp.testing.assert_array_equal(dm, before)

    with pytest.raises(RuntimeError, match="interrupted"):
        with gpu_uks_xc.scf_xc_context(mf):
            raise RuntimeError("interrupted")
    assert ni.nr_uks.__func__ is native and "nr_uks" not in vars(ni)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_scf_xc_rejects_restricted_reference():
    pytest.importorskip("gpu4pyscf")
    mol = gto.M(atom="H 0 0 0; H 0 0 0.74", basis="sto-3g", verbose=0)
    with pytest.raises(DeePHFCapabilityError):
        gpu_df_ks.build_gpu_df_ks_reference(mol, scf_xc=True)
