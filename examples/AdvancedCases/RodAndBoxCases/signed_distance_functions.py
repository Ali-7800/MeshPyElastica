import numpy as np
from numba import njit
from mesh_pyelastica import SDF


@njit(cache=True)
def sdf_box_with_grad(x, y, z, b):
    """
    Axis-aligned box SDF and gradient.
    x,y,z: scalars or arrays (same shape)
    b: (3,) half extents
    returns: d, (gx, gy, gz)
    """
    px = np.abs(x) - b[0]
    py = np.abs(y) - b[1]
    pz = np.abs(z) - b[2]

    qx = np.maximum(px, 0.0)
    qy = np.maximum(py, 0.0)
    qz = np.maximum(pz, 0.0)

    d_out = np.sqrt(qx*qx + qy*qy + qz*qz)
    d_in  = np.minimum(np.maximum(np.maximum(px, py), pz), 0.0)
    d = d_out + d_in

    # gradient
    gx = np.zeros_like(d)
    gy = np.zeros_like(d)
    gz = np.zeros_like(d)

    outside = d_out > 0

    # Outside gradient
    nx = qx / (d_out + 1e-12)
    ny = qy / (d_out + 1e-12)
    nz = qz / (d_out + 1e-12)

    gx[outside] = nx[outside] * np.sign(x[outside])
    gy[outside] = ny[outside] * np.sign(y[outside])
    gz[outside] = nz[outside] * np.sign(z[outside])

    # Inside gradient (nearest face)
    inside = ~outside
    if np.any(inside):
        px_i = px[inside]
        py_i = py[inside]
        pz_i = pz[inside]

        idx = np.empty(px_i.shape, dtype=np.int64)
        for i in range(px_i.shape[0]):
            xx = px_i[i]
            yy = py_i[i]
            zz = pz_i[i]

            if xx >= yy and xx >= zz:
                idx[i] = 0
            elif yy >= zz:
                idx[i] = 1
            else:
                idx[i] = 2

        gx_i = np.zeros_like(px_i)
        gy_i = np.zeros_like(px_i)
        gz_i = np.zeros_like(px_i)

        gx_i[idx == 0] = 1.0
        gy_i[idx == 1] = 1.0
        gz_i[idx == 2] = 1.0

        gx[inside] = gx_i * np.sign(x[inside])
        gy[inside] = gy_i * np.sign(y[inside])
        gz[inside] = gz_i * np.sign(z[inside])

    return d, gx, gy, gz

@njit(cache=True)
def sdf_hollow_box_with_grad(x, y, z, b_outer, thickness):
    b_inner = b_outer - thickness

    d_out, gx_o, gy_o, gz_o = sdf_box_with_grad(x, y, z, b_outer)
    d_in,  gx_i, gy_i, gz_i = sdf_box_with_grad(x, y, z, b_inner)

    use_outer = d_out > -d_in

    d = np.where(use_outer, d_out, -d_in)

    gx = np.where(use_outer, gx_o, -gx_i)
    gy = np.where(use_outer, gy_o, -gy_i)
    gz = np.where(use_outer, gz_o, -gz_i)

    return d, gx, gy, gz

@njit(cache=True)
def sdf_square_hole_on_side_with_grad(x, y, z, x_face, h, depth, offset):
    """
    Square hole cut into +x face, offset in y,z.

    x,y,z: coords (scalars or arrays)
    x_face: x location of outer face (b_outer[0])
    h: (h_y, h_z) half-widths of square hole
    depth: how far hole goes into wall
    offset: (y0, z0) center offset on the face
    """
    center_x = x_face - depth / 2.0
    x_loc = x - center_x

    y_loc = y - offset[0]
    z_loc = z - offset[1]

    b_cut_x = depth / 2.0
    b_cut_y = h[0]
    b_cut_z = h[1]

    return sdf_box_with_grad(
        x_loc, y_loc, z_loc,
        np.array([b_cut_x, b_cut_y, b_cut_z])
    )

def sdf_hollow_box_with_side_hole_with_grad(
    b_outer, thickness,
    h, depth,
    offset
):  
    @njit(cache=True)
    def sdf(x,y,z):
        d_shell, gx_s, gy_s, gz_s = sdf_hollow_box_with_grad(x, y, z, b_outer, thickness)

        x_face = b_outer[0]
        d_hole, gx_h, gy_h, gz_h = sdf_square_hole_on_side_with_grad(
            x, y, z,
            x_face,
            h, depth,
            offset
        )

        use_shell = d_shell > -d_hole

        d = np.where(use_shell, d_shell, -d_hole)
        gx = np.where(use_shell, gx_s, -gx_h)
        gy = np.where(use_shell, gy_s, -gy_h)
        gz = np.where(use_shell, gz_s, -gz_h)

        return d, np.vstack((gx, gy, gz))
    return sdf

class HollowBoxWithSquareHoleSDF(SDF):
    def __init__(self,
                b_outer,
                thickness,
                h,
                depth,
                offset):
        super().__init__(sdf_hollow_box_with_side_hole_with_grad(b_outer, thickness,h, depth,offset))
    
