__doc__ = """ Test that MeshPyElastica works without SVT, which only rendering needs """

import subprocess
import sys

# None in sys.modules makes Python act as if the package is not installed
WITHOUT_SVT = "import sys; sys.modules['svt'] = None; "


def run_without_svt(code):
    return subprocess.run(
        [sys.executable, "-c", WITHOUT_SVT + code], capture_output=True, text=True
    )


def test_import_without_svt():
    result = run_without_svt(
        "import mesh_pyelastica, pyvista; "
        "mesh_pyelastica.Geometry(mesh=pyvista.Cube()); "
        "assert not hasattr(mesh_pyelastica, 'unknown')"
    )
    assert result.returncode == 0, result.stderr


def test_scene_classes_say_that_svt_is_missing():
    result = run_without_svt("from mesh_pyelastica import SceneRod")
    assert result.returncode != 0
    assert "SceneRod needs SVT, which is not installed" in result.stderr
