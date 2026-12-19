"""Conversions for SAM 3D Objects point maps, poses and colored meshes."""

import sys
from importlib import import_module
from types import ModuleType
from typing import Any

import numpy as np
from numpy.typing import NDArray


def install_kaolin_stub() -> None:
    """Allow the notebook imports in workers without interactive visualization."""
    sys.modules.setdefault("pycolmap", ModuleType("pycolmap"))
    if "kaolin" in sys.modules:
        return

    class Unavailable:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise RuntimeError("This visualization requires Kaolin")

    def register(name: str, **members: Any) -> None:
        module = ModuleType(name)
        vars(module).update(members)
        sys.modules[name] = module
        parent, _, key = name.rpartition(".")
        if parent:
            setattr(sys.modules[parent], key, module)

    register("kaolin")
    register("kaolin.visualize", IpyTurntableVisualizer=Unavailable)
    register("kaolin.render")
    register(
        "kaolin.render.camera",
        Camera=Unavailable,
        CameraExtrinsics=Unavailable,
        PinholeIntrinsics=Unavailable,
    )
    register("kaolin.utils")
    register("kaolin.utils.testing", check_tensor=lambda *args, **kwargs: True)


def to_pytorch3d_coords(pointmap: Any) -> Any:
    result = pointmap.clone() if hasattr(pointmap, "clone") else pointmap.copy()
    result[..., :2] = -result[..., :2]
    return result


def sam3d_rotation_to_matrix(rotation: Any) -> Any:
    torch = import_module("torch")
    values = torch.as_tensor(rotation, dtype=torch.float32)
    if values.numel() == 9:
        return values.reshape(3, 3)
    if values.numel() == 4:
        transforms = import_module("pytorch3d.transforms")
        return transforms.quaternion_to_matrix(values.reshape(1, 4))[0]
    raise ValueError("Expected a real-first quaternion or a 3x3 rotation matrix")


def extract_glb_mesh(out: dict[str, Any]) -> Any:
    glb = out.get("glb")
    if glb is not None and hasattr(glb, "geometry"):
        return next(iter(glb.geometry.values()), None)
    return glb


def _array(data: Any) -> NDArray[Any]:
    if hasattr(data, "detach"):
        data = data.detach().cpu().numpy()
    array = np.asarray(data)
    return np.asarray(array[0]) if array.ndim == 3 else array


def _bytes(colors: NDArray[Any]) -> NDArray[np.uint8]:
    if colors.size and colors.max() <= 1:
        colors = np.clip(colors * 255.0, 0, 255)
    return np.asarray(colors, dtype=np.uint8)


def select_sam3d_vertices_faces_colors(
    out: dict[str, Any],
) -> tuple[Any, Any, Any, bool | None]:
    mesh = extract_glb_mesh(out)
    is_glb = mesh is not None
    if not is_glb:
        if not out.get("mesh"):
            return None, None, None, None
        mesh = out["mesh"][0]

    vertices = _array(mesh.vertices).astype(np.float32)
    faces = _array(mesh.faces).astype(np.int32)
    visual = getattr(mesh, "visual", None)
    attrs = (
        getattr(visual, "vertex_colors", None)
        if is_glb
        else getattr(mesh, "vertex_attrs", None)
    )
    colors = None
    if attrs is not None:
        values = _array(attrs)
        if len(values) == len(vertices):
            colors = _bytes(values if is_glb else values[:, :3])
    face_colors = getattr(visual, "face_colors", None) if colors is None else None
    if is_glb and face_colors is not None:
        # Each incident triangle contributes one vote to each corner.
        sums = np.zeros_like(vertices, dtype=np.float32)
        indices = faces.ravel()
        rgb = np.asarray(face_colors)[:, :3]
        np.add.at(sums, indices, np.repeat(rgb, faces.shape[1], axis=0))
        counts = np.bincount(indices, minlength=len(vertices)).astype(np.float32)
        colors = _bytes(sums / np.maximum(counts[:, None], 1))
    return vertices, faces, colors, is_glb


def ensure_export_mesh_colors(
    vertices: Any,
    colors: Any,
    pointmap: Any,
    image_np: Any,
    mask: Any,
    max_points: int,
    context: str = "sam3d_mesh",
) -> NDArray[np.uint8]:
    """Validate model RGB without resampling colors from the input image."""
    if vertices is None:
        raise RuntimeError(f"{context}: missing_vertices")
    xyz = np.asarray(vertices)
    if xyz.ndim > 2 and xyz.shape[-1] == 3:
        xyz = xyz.reshape(-1, 3)
    if xyz.ndim != 2 or not len(xyz):
        raise RuntimeError(f"{context}: invalid_vertices_shape={xyz.shape}")
    values = np.asarray(colors)
    if values.ndim > 2:
        values = values.reshape(-1, values.shape[-1])
    if values.ndim != 2 or values.shape[1] < 3 or len(values) != len(xyz):
        raise RuntimeError(f"{context}: missing_vertex_colors")
    rgb = _bytes(values[:, :3])
    if np.all(np.ptp(rgb, axis=0) <= 1):
        raise RuntimeError(f"{context}: uniform_vertex_colors")
    sample = rgb
    if len(rgb) > 50000:
        sample = rgb[np.random.default_rng(0).choice(len(rgb), 50000, replace=False)]
    count = len(np.unique(sample, axis=0))
    if count < 16:
        raise RuntimeError(f"{context}: low_color_diversity unique_colors={count} < 16")
    return rgb
