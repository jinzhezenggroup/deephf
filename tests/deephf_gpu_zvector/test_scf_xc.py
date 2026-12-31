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
