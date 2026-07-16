import numpy as np
import matplotlib.pyplot as plt
from skimage import measure
from numba import njit
from elastica._linalg import _batch_norm


@njit(inline="always")
def clamp(x, a, b):
    return np.minimum(np.maximum(x, a), b)


@njit(cache=True)
def segment_distance(px, py, ax, ay, bx, by):

    N = px.shape[0]

    dist = np.empty(N)
    dx = np.empty(N)
    dy = np.empty(N)

    bax = bx - ax
    bay = by - ay
    denom = bax * bax + bay * bay + 1e-12

    for i in range(N):

        pax = px[i] - ax
        pay = py[i] - ay

        h = (pax * bax + pay * bay) / denom

        if h < 0.0:
            h = 0.0
        elif h > 1.0:
            h = 1.0

        dx_i = pax - bax * h
        dy_i = pay - bay * h

        dx[i] = dx_i
        dy[i] = dy_i
        dist[i] = np.sqrt(dx_i * dx_i + dy_i * dy_i)

    return dist, dx, dy


@njit(cache=True)
def polygon_sdf_normal(px, py, vertices):

    N = px.shape[0]
    n = vertices.shape[0]

    d = np.full(N, 1e20)
    nx = np.zeros(N)
    ny = np.zeros(N)
    inside = np.zeros(N, dtype=np.bool_)

    for e in range(n):

        j = (e + 1) % n

        ax = vertices[e, 0]
        ay = vertices[e, 1]

        bx = vertices[j, 0]
        by = vertices[j, 1]

        dist, dx, dy = segment_distance(px, py, ax, ay, bx, by)

        for i in range(N):

            if dist[i] < d[i]:
                d[i] = dist[i]
                nx[i] = dx[i]
                ny[i] = dy[i]

            cond = ((ay > py[i]) != (by > py[i])) and (
                px[i] < (bx - ax) * (py[i] - ay) / (by - ay + 1e-12) + ax
            )

            if cond:
                inside[i] = not inside[i]

    for i in range(N):

        nrm = np.sqrt(nx[i] * nx[i] + ny[i] * ny[i]) + 1e-12
        nx[i] /= nrm
        ny[i] /= nrm

        if inside[i]:
            d[i] = -d[i]

    return d, nx, ny


class SDF:
    def __init__(
        self,
        defining_function,
        coordinate_system="cartesian",
    ):
        """
        Parameters:
        -----------
        defining_function: callable
            A function defining the signed distance function
        coordinate_system: string
            The coordinate system for the signed distance function should be one of "cartesian","spherical", or "cylindrical"
        bounds: tuple
            A tuple of three tuples, each containing the min and max values for x, y, and z axes respectively.
            Example: ((xmin,xmax), (ymin,ymax), (zmin,zmax))
        number_of_points: tuple
            A tuple of three integers representing the number of points along each axis for mesh generation.
            Example: (n_x, n_y, n_z)
        """
        assert coordinate_system in [
            "cartesian",
            "cylindrical",
            "spherical",
        ], "coordinate_system must be 'cartesian', 'cylindrical', or 'spherical'"
        assert callable(defining_function), "defining_function must be callable"
        # assert defining_function.__code__.co_argcount == 3, "defining_function must take three arguments (x,y,z) for cartesian, (r,theta,z) for cylindrical, or (r,theta,phi) for spherical coordinates"
        self.defining_function = defining_function
        self.coordinate_system = coordinate_system

    def translate(self, translation_vector):

        tx, ty, tz = translation_vector
        f = self.defining_function
        cs = self.coordinate_system

        if cs == "cartesian":

            @njit(cache=True)
            def sdf(x, y, z):
                return f(x - tx, y - ty, z - tz)

        elif cs == "cylindrical":

            @njit(cache=True)
            def sdf(r, theta, z):

                x = r * np.cos(theta) - tx
                y = r * np.sin(theta) - ty
                z = z - tz

                r2 = np.sqrt(x * x + y * y)
                theta2 = np.arctan2(y, x)

                return f(r2, theta2, z)

        else:  # spherical

            @njit(cache=True)
            def sdf(r, theta, phi):
                x = r * np.sin(phi) * np.cos(theta) - tx
                y = r * np.sin(phi) * np.sin(theta) - ty
                z = r * np.cos(phi) - tz
                rr = np.sqrt(x * x + y * y + z * z)
                theta2 = np.arctan2(y, x)
                phi2 = np.arccos(z / (rr + 1e-12))

                return f(rr, theta2, phi2)

        return SDF(sdf, coordinate_system=cs)

    def rotate(self, rotation_axis, rotation_angle):
        kx, ky, kz = rotation_axis / np.linalg.norm(rotation_axis)

        c = np.cos(rotation_angle)
        s = np.sin(rotation_angle)
        v = 1 - c

        R00 = c + kx * kx * v
        R01 = kx * ky * v - kz * s
        R02 = kx * kz * v + ky * s

        R10 = ky * kx * v + kz * s
        R11 = c + ky * ky * v
        R12 = ky * kz * v - kx * s

        R20 = kz * kx * v - ky * s
        R21 = kz * ky * v + kx * s
        R22 = c + kz * kz * v

        f = self.defining_function
        cs = self.coordinate_system

        if cs == "cartesian":

            @njit(cache=True)
            def sdf(x, y, z):

                xr = R00 * x + R10 * y + R20 * z
                yr = R01 * x + R11 * y + R21 * z
                zr = R02 * x + R12 * y + R22 * z
                d, n = f(xr, yr, zr)
                nx = R00 * n[0] + R01 * n[1] + R02 * n[2]
                ny = R10 * n[0] + R11 * n[1] + R12 * n[2]
                nz = R20 * n[0] + R21 * n[1] + R22 * n[2]

                return d, np.vstack((nx, ny, nz))

        elif cs == "cylindrical":

            @njit(cache=True)
            def sdf(r, theta, z):

                x = r * np.cos(theta)
                y = r * np.sin(theta)

                xr = R00 * x + R10 * y + R20 * z
                yr = R01 * x + R11 * y + R21 * z
                zr = R02 * x + R12 * y + R22 * z

                r2 = np.sqrt(xr * xr + yr * yr)
                theta2 = np.arctan2(yr, xr)
                d, n = f(r2, theta2, zr)

                nx = R00 * n[0] + R01 * n[1] + R02 * n[2]
                ny = R10 * n[0] + R11 * n[1] + R12 * n[2]
                nz = R20 * n[0] + R21 * n[1] + R22 * n[2]

                return d, np.vstack((nx, ny, nz))

        else:  # spherical

            @njit(cache=True)
            def sdf(r, theta, phi):

                x = r * np.sin(phi) * np.cos(theta)
                y = r * np.sin(phi) * np.sin(theta)
                z = r * np.cos(phi)

                xr = R00 * x + R10 * y + R20 * z
                yr = R01 * x + R11 * y + R21 * z
                zr = R02 * x + R12 * y + R22 * z

                rr = np.sqrt(xr * xr + yr * yr + zr * zr)

                theta2 = np.arctan2(yr, xr)
                phi2 = np.arccos(zr / (rr + 1e-12))
                d, n = f(rr, theta2, phi2)

                nx = R00 * n[0] + R01 * n[1] + R02 * n[2]
                ny = R10 * n[0] + R11 * n[1] + R12 * n[2]
                nz = R20 * n[0] + R21 * n[1] + R22 * n[2]

                return d, np.vstack((nx, ny, nz))

        return SDF(sdf, coordinate_system=cs)

    def scale(self, scale_factor):
        f = self.defining_function
        cs = self.coordinate_system
        s = scale_factor

        if cs == "cartesian":

            @njit(cache=True)
            def sdf(x, y, z):
                d, nx, ny, nz = f(x / s, y / s, z / s)
                return d * s, np.vstack((nx, ny, nz))

        elif cs == "cylindrical":

            @njit(cache=True)
            def sdf(r, theta, z):
                d, nx, ny, nz = f(r / s, theta, z / s)
                return d * s, np.vstack((nx, ny, nz))

        else:

            @njit(cache=True)
            def sdf(r, theta, phi):
                d, nx, ny, nz = f(r / s, theta, phi)
                return d * s, np.vstack((nx, ny, nz))

        return SDF(sdf, coordinate_system=cs)

    def visualize(self, x_range, y_range, z_range, resolution):
        x = np.linspace(x_range[0], x_range[1], resolution)
        y = np.linspace(y_range[0], y_range[1], resolution)
        z = np.linspace(z_range[0], z_range[1], resolution)
        X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
        D = self.defining_function(X.flatten(), Y.flatten(), Z.flatten())[0].reshape(
            X.shape
        )

        verts, faces, normals, values = measure.marching_cubes(D, 0)

        # Scale verts back to original coordinates
        verts[:, 0] = x[0] + verts[:, 0] * (x[-1] - x[0]) / (resolution - 1)
        verts[:, 1] = y[0] + verts[:, 1] * (y[-1] - y[0]) / (resolution - 1)
        verts[:, 2] = z[0] + verts[:, 2] * (z[-1] - z[0]) / (resolution - 1)

        fig = plt.figure()
        ax = fig.add_subplot(111, projection="3d")
        ax.plot_trisurf(
            verts[:, 0],
            verts[:, 1],
            verts[:, 2],
            triangles=faces,
            alpha=0.2,
            color="blue",
        )
        # Plot normals as quivers, subsampling for clarity
        subsample = 10  # every 10th vertex
        ax.quiver(
            verts[::subsample, 0],
            verts[::subsample, 1],
            verts[::subsample, 2],
            normals[::subsample, 0],
            normals[::subsample, 1],
            normals[::subsample, 2],
            length=0.1,
            color="red",
            alpha=0.7,
        )
        ax.set_box_aspect([1, 1, 1])
        ax.set_xlim(x_range)
        ax.set_ylim(y_range)
        ax.set_zlim(z_range)
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.set_zlabel("Z")
        plt.show()

    def union(self, other):
        f1 = self.defining_function
        f2 = other.defining_function

        @njit(cache=True)
        def sdf(x, y, z):
            d1, n1 = f1(x, y, z)
            d2, n2 = f2(x, y, z)
            n1x, n1y, n1z = n1[0], n1[1], n1[2]
            n2x, n2y, n2z = n2[0], n2[1], n2[2]

            mask = d1 < d2

            d = np.where(mask, d1, d2)
            nx = np.where(mask, n1x, n2x)
            ny = np.where(mask, n1y, n2y)
            nz = np.where(mask, n1z, n2z)
            return d, np.vstack((nx, ny, nz))

        return SDF(sdf, self.coordinate_system)

    def intersection(self, other):
        f1 = self.defining_function
        f2 = other.defining_function

        @njit(cache=True)
        def sdf(x, y, z):

            d1, n1 = f1(x, y, z)
            d2, n2 = f2(x, y, z)
            n1x, n1y, n1z = n1[0], n1[1], n1[2]
            n2x, n2y, n2z = n2[0], n2[1], n2[2]

            mask = d1 > d2

            d = np.where(mask, d1, d2)
            nx = np.where(mask, n1x, n2x)
            ny = np.where(mask, n1y, n2y)
            nz = np.where(mask, n1z, n2z)

            return d, np.vstack((nx, ny, nz))

        return SDF(sdf, self.coordinate_system)

    def __sub__(self, other):
        f1 = self.defining_function
        f2 = other.defining_function

        @njit(cache=True)
        def sdf(x, y, z):

            d1, n1 = f1(x, y, z)
            d2, n2 = f2(x, y, z)
            n1x, n1y, n1z = n1[0], n1[1], n1[2]
            n2x, n2y, n2z = n2[0], n2[1], n2[2]

            d2 = -d2
            n2x, n2y, n2z = -n2x, -n2y, -n2z

            mask = d1 > d2

            d = np.where(mask, d1, d2)
            nx = np.where(mask, n1x, n2x)
            ny = np.where(mask, n1y, n2y)
            nz = np.where(mask, n1z, n2z)

            return d, np.vstack((nx, ny, nz))

        return SDF(sdf, self.coordinate_system)

    def smooth_union(self, other, k):
        f1 = self.defining_function
        f2 = other.defining_function

        @njit(cache=True)
        def sdf(x, y, z):

            d1, n1 = f1(x, y, z)
            d2, n2 = f2(x, y, z)
            n1x, n1y, n1z = n1[0], n1[1], n1[2]
            n2x, n2y, n2z = n2[0], n2[1], n2[2]

            h = clamp(0.5 + 0.5 * (d2 - d1) / k, 0.0, 1.0)

            d = (1 - h) * d2 + h * d1 - k * h * (1 - h)

            nx = (1 - h) * n2x + h * n1x
            ny = (1 - h) * n2y + h * n1y
            nz = (1 - h) * n2z + h * n1z

            nrm = np.sqrt(nx * nx + ny * ny + nz * nz)

            nx /= nrm + 1e-12
            ny /= nrm + 1e-12
            nz /= nrm + 1e-12

            return d, np.vstack((nx, ny, nz))

        return SDF(sdf, self.coordinate_system)

    def smooth_subtract(self, other, k):
        f1 = self.defining_function
        f2 = other.defining_function

        @njit(cache=True)
        def sdf(x, y, z):

            d1, n1 = f1(x, y, z)
            d2, n2 = f2(x, y, z)
            n1x, n1y, n1z = n1[0], n1[1], n1[2]
            n2x, n2y, n2z = n2[0], n2[1], n2[2]

            d2 = -d2
            n2x, n2y, n2z = -n2x, -n2y, -n2z

            h = clamp(0.5 - 0.5 * (d2 + d1) / k, 0.0, 1.0)

            d = (1 - h) * d1 + h * d2 + k * h * (1 - h)

            nx = (1 - h) * n1x + h * n2x
            ny = (1 - h) * n1y + h * n2y
            nz = (1 - h) * n1z + h * n2z

            nrm = np.sqrt(nx * nx + ny * ny + nz * nz)

            nx /= nrm + 1e-12
            ny /= nrm + 1e-12
            nz /= nrm + 1e-12

            return d, np.vstack((nx, ny, nz))

        return SDF(sdf, self.coordinate_system)

    @staticmethod
    def Sphere(radius):
        @njit(cache=True)
        def sdf(x, y, z):
            p = np.vstack((x, y, z))
            norm = _batch_norm(p)

            d = norm - radius
            n = p / (norm + 1e-12)

            return d, n

        return SDF(sdf)

    @staticmethod
    def Cylinder(r, h):
        @njit(cache=True)
        def sdf(x, y, z):

            radial = np.sqrt(x * x + y * y)

            dx = radial - r
            dz = np.abs(z) - h / 2

            outside = np.sqrt(np.maximum(dx, 0.0) ** 2 + np.maximum(dz, 0.0) ** 2)
            inside = np.minimum(np.maximum(dx, dz), 0.0)

            d = outside + inside

            # normals
            nx = x / (radial + 1e-12)
            ny = y / (radial + 1e-12)
            nz = np.sign(z)

            # choose dominant feature
            mask_side = dx > dz
            mask_cap = dz >= dx

            nx = nx * mask_side
            ny = ny * mask_side
            nz = nz * mask_cap

            nrm = np.sqrt(nx * nx + ny * ny + nz * nz)

            nx /= nrm + 1e-14
            ny /= nrm + 1e-14
            nz /= nrm + 1e-14

            return d, np.vstack((nx, ny, nz))

        return SDF(sdf)

    @staticmethod
    def Cone(r, h):
        @njit(cache=True)
        def sdf(x, y, z):

            z = z + h / 2  # align with pv.Cone center

            radial = np.sqrt(x * x + y * y)

            k = r / h

            d_side = radial - k * (h - z)
            d_base = -z

            outside = np.sqrt(
                np.maximum(d_side, 0.0) ** 2 + np.maximum(d_base, 0.0) ** 2
            )
            inside = np.minimum(np.maximum(d_side, d_base), 0.0)

            d = outside + inside

            gx = x / (radial + 1e-12)
            gy = y / (radial + 1e-12)
            gz = k

            mask_side = d_side > d_base

            nx = gx * mask_side
            ny = gy * mask_side
            nz = gz * mask_side

            nx += 0.0 * (~mask_side)
            ny += 0.0 * (~mask_side)
            nz += -1.0 * (~mask_side)

            nrm = np.sqrt(nx * nx + ny * ny + nz * nz)

            nx /= nrm + 1e-14
            ny /= nrm + 1e-14
            nz /= nrm + 1e-14

            return d, np.vstack((nx, ny, nz))

        return SDF(sdf)

    @staticmethod
    def Box(a, b, c):
        """
        Box centered at origin with half extents a,b,c along x,y,z axes respectively.
        Parameters:
        a,b,c: half extents along x,y,z axes
        """

        @njit(cache=True)
        def sdf(x, y, z):
            qx = np.abs(x) - a
            qy = np.abs(y) - b
            qz = np.abs(z) - c

            outside = np.maximum(np.maximum(qx, qy), qz)
            inside = np.minimum(np.maximum(qx, np.maximum(qy, qz)), 0.0)

            # Face normals
            nx = np.zeros_like(x)
            ny = np.zeros_like(y)
            nz = np.zeros_like(z)

            ax = np.abs(x)
            ay = np.abs(y)
            az = np.abs(z)

            mask_x = (ax - a) >= np.maximum(ay - b, az - c)
            mask_y = (ay - b) > np.maximum(ax - a, az - c)
            mask_z = (az - c) > np.maximum(ax - a, ay - b)

            nx += np.sign(x) * mask_x
            ny += np.sign(y) * mask_y
            nz += np.sign(z) * mask_z

            nrm = np.sqrt(nx**2 + ny**2 + nz**2)
            nx /= nrm + 1e-14
            ny /= nrm + 1e-14
            nz /= nrm + 1e-14

            return outside + inside, np.vstack((nx, ny, nz))

        return SDF(sdf)

    @staticmethod
    def Torus(R, r):
        "Parameters: R = ring radius, r = tube radius"

        @njit(cache=True)
        def sdf(x, y, z):

            xy = np.sqrt(x * x + y * y)

            qx = xy - R
            qz = z

            qn = np.sqrt(qx * qx + qz * qz)

            d = qn - r

            # gradient
            gx = x * qx / (xy * qn + 1e-12)
            gy = y * qx / (xy * qn + 1e-12)
            gz = z / (qn + 1e-12)

            # normalize
            nrm = np.sqrt(gx * gx + gy * gy + gz * gz)

            nx = gx / (nrm + 1e-14)
            ny = gy / (nrm + 1e-14)
            nz = gz / (nrm + 1e-14)

            return d, np.vstack((nx, ny, nz))

        return SDF(sdf)

    @staticmethod
    def Polygon(vertices, height):
        vertices = np.array(vertices)

        @njit(cache=True)
        def sdf(x, y, z):
            N = x.shape[0]

            d2, nx2, ny2 = polygon_sdf_normal(x, y, vertices)

            d = np.empty(N)
            nx = np.zeros(N)
            ny = np.zeros(N)
            nz = np.zeros(N)

            for i in range(N):

                dz = abs(z[i]) - height / 2

                ax = d2[i] if d2[i] > 0 else 0
                ay = dz if dz > 0 else 0

                outside = np.sqrt(ax * ax + ay * ay)
                inside = min(max(d2[i], dz), 0)

                d[i] = outside + inside

                if d2[i] > dz:
                    nx[i] = nx2[i]
                    ny[i] = ny2[i]
                else:
                    nz[i] = 1.0 if z[i] >= 0 else -1.0

            return d, np.vstack((nx, ny, nz))

        return SDF(sdf, coordinate_system="cartesian")

    @staticmethod
    def RegularPolygon(n, r, height):
        vertices = [
            (
                r * np.cos(2 * i * np.pi / n + np.pi / 2),
                r * np.sin(2 * i * np.pi / n + np.pi / 2),
            )
            for i in range(n)
        ]  # start from np.pi/2 to match pv.Cylinder orientation
        return SDF.Polygon(vertices, height)

    @staticmethod
    def Star(n, r_inner, r_outer, height):
        vertices = []
        for i in range(2 * n):
            r = r_outer if i % 2 == 0 else r_inner
            angle = (
                i * np.pi / n + np.pi / 2
            )  # start from np.pi/2 to match pv.Cylinder orientation
            vertices.append((r * np.cos(angle), r * np.sin(angle)))
        return SDF.Polygon(vertices, height)

    @staticmethod
    def Link(link_length, circular_arc_radius, tube_radius):
        @njit(cache=True)
        def sdf(x, y, z):

            N = x.shape[0]

            d = np.empty(N)
            nx = np.zeros(N)
            ny = np.zeros(N)
            nz = np.zeros(N)

            eps = 1e-8

            for i in range(N):

                px = x[i]
                py = y[i]
                pz = z[i]

                ay = abs(py) - link_length / 2
                qy = ay if ay > 0.0 else 0.0

                # q = (px, qy, pz)

                lxy = np.sqrt(px * px + qy * qy)
                k = lxy - circular_arc_radius

                m = np.sqrt(k * k + pz * pz)

                d[i] = m - tube_radius

                # ---- gradient ----

                if m > eps:

                    dk_dx = px / (lxy + eps)
                    dk_dy = 0.0

                    if ay > 0.0:
                        dk_dy = (qy / (lxy + eps)) * np.sign(py)

                    nx[i] = (k / m) * dk_dx
                    ny[i] = (k / m) * dk_dy
                    nz[i] = pz / m

                # normalize gradient

                g = np.sqrt(nx[i] * nx[i] + ny[i] * ny[i] + nz[i] * nz[i]) + eps

                nx[i] /= g
                ny[i] /= g
                nz[i] /= g

            return d, np.vstack((nx, ny, nz))

        return SDF(sdf, coordinate_system="cartesian")

    @staticmethod
    def CutHollowSphere(R_outer, R_inner, h):
        """
        Parameters:
            R_outer : outer radius of the sphere
            R_inner : inner radius of the hollow part
            h       : half-height along z-axis to cut the sphere (keeps z <= h)
        """

        @njit(cache=True)
        def sdf(x, y, z):
            # distance from origin
            r = np.sqrt(x * x + y * y + z * z)

            # --- hollow sphere SDF ---
            r_mid = 0.5 * (R_outer + R_inner)
            thickness = 0.5 * (R_outer - R_inner)
            d_sphere = np.abs(r - r_mid) - thickness

            # gradient: d/dx |r - r_mid| = sign(r - r_mid) * x/r
            # BUG FIX: was using a malformed `q` that didn't correctly encode the sign
            sign = np.where(r - r_mid >= 0, 1.0, -1.0)
            q = sign / (r + 1e-12)

            gx_s = np.zeros_like(z)
            gy_s = np.zeros_like(z)
            gz_s = np.zeros_like(z)
            pos_idx = np.where(r > 1e-12)[0]
            gx_s[pos_idx] = (x * q)[pos_idx]
            gy_s[pos_idx] = (y * q)[pos_idx]
            gz_s[pos_idx] = (z * q)[pos_idx]

            # --- cut plane SDF: keep z <= h, so d_cut = z - h ---
            d_cut = z - h
            gx_c = np.zeros_like(z)
            gy_c = np.zeros_like(z)
            gz_c = np.ones_like(z)  # BUG FIX: was `zeros_like` + `+= 1.0` mutation

            # --- intersection: max(d_sphere, d_cut) ---
            d = d_sphere.copy()
            gx = gx_s.copy()
            gy = gy_s.copy()
            gz = gz_s.copy()

            cut_idx = np.where(d_cut >= d_sphere)[0]  # d_cut dominates → use it
            d[cut_idx] = d_cut[cut_idx]
            gx[cut_idx] = gx_c[cut_idx]
            gy[cut_idx] = gy_c[cut_idx]
            gz[cut_idx] = gz_c[cut_idx]

            # --- normalize gradient ---
            nrm = np.sqrt(gx * gx + gy * gy + gz * gz)
            nx = gx / (nrm + 1e-14)
            ny = gy / (nrm + 1e-14)
            nz = gz / (nrm + 1e-14)

            return d, np.vstack((nx, ny, nz))

        return SDF(sdf)


class SDFCoordinateTransform:
    @staticmethod
    @njit(cache=True)
    def _cartesian_SDF_coordinate_transform(body_position):
        return body_position

    @staticmethod
    @njit(cache=True)
    def _cylindrical_SDF_coordinate_transform(body_position):
        x = body_position[0, :]
        y = body_position[1, :]
        z = body_position[2, :]

        r = np.sqrt(x * x + y * y)
        theta = np.arctan2(y, x)

        return np.vstack((r, theta, z))

    @staticmethod
    @njit(cache=True)
    def _spherical_SDF_coordinate_transform(body_position):
        x = body_position[0, :]
        y = body_position[1, :]
        z = body_position[2, :]

        r = np.sqrt(x * x + y * y + z * z)
        theta = np.arctan2(y, x)
        phi = np.arccos(z / (r + 1e-12))

        return np.vstack((r, theta, phi))

    def _set_SDF_coordinate_transform(self, system):
        if system.SDF.coordinate_system == "cartesian":
            self.SDF_coordinate_transform = self._cartesian_SDF_coordinate_transform
        elif system.SDF.coordinate_system == "cylindrical":
            self.SDF_coordinate_transform = self._cylindrical_SDF_coordinate_transform
        elif system.SDF.coordinate_system == "spherical":
            self.SDF_coordinate_transform = self._spherical_SDF_coordinate_transform
