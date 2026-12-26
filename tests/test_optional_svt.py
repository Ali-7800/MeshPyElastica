__doc__ = """ Test that MeshPyElastica works without SVT, which only rendering needs """

import importlib
import sys

import pytest
import pyvista as pv


@pytest.fixture
def package_without_svt(monkeypatch):
    """
    This fixture imports MeshPyElastica anew, as if SVT is not installed.
    """
    for name in list(sys.modules):
        if name.split(".")[0] in ("mesh_pyelastica", "svt"):
            monkeypatch.delitem(sys.modules, name)
    monkeypatch.setitem(sys.modules, "svt", None)
    return importlib.import_module("mesh_pyelastica")


def test_import_without_svt(package_without_svt):
    geometry = package_without_svt.Geometry(mesh=pv.Cube())
    assert geometry.n_faces == 12
    assert not hasattr(package_without_svt, "unknown")


def test_scene_classes_say_that_svt_is_missing(package_without_svt):
    with pytest.raises(ImportError, match="SceneRod needs SVT, which is not installed"):
        package_without_svt.SceneRod
