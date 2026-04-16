#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <tuple>
#include <vector>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

namespace py = pybind11;

namespace
{

    struct Vec3
    {
        double x;
        double y;
        double z;
    };

    Vec3 make_vec3(double x, double y, double z)
    {
        return Vec3{x, y, z};
    }

    Vec3 add(const Vec3 &a, const Vec3 &b)
    {
        return Vec3{a.x + b.x, a.y + b.y, a.z + b.z};
    }

    Vec3 sub(const Vec3 &a, const Vec3 &b)
    {
        return Vec3{a.x - b.x, a.y - b.y, a.z - b.z};
    }

    Vec3 mul(const Vec3 &a, double k)
    {
        return Vec3{a.x * k, a.y * k, a.z * k};
    }

    double norm(const Vec3 &v)
    {
        return std::sqrt(v.x * v.x + v.y * v.y + v.z * v.z);
    }

    Vec3 normalize(const Vec3 &v, double eps = 1e-9)
    {
        const double n = norm(v);
        if (n < eps)
        {
            return v;
        }
        return mul(v, 1.0 / n);
    }

    Vec3 cross(const Vec3 &a, const Vec3 &b)
    {
        return Vec3{
            a.y * b.z - a.z * b.y,
            a.z * b.x - a.x * b.z,
            a.x * b.y - a.y * b.x,
        };
    }

    double dot(const Vec3 &a, const Vec3 &b)
    {
        return a.x * b.x + a.y * b.y + a.z * b.z;
    }

    std::array<double, 9> rotation3x3(double pitch, double yaw, double roll)
    {
        const double cp = std::cos(pitch);
        const double sp = std::sin(pitch);
        const double cy = std::cos(yaw);
        const double sy = std::sin(yaw);
        const double cr = std::cos(roll);
        const double sr = std::sin(roll);

        // R = Ry(yaw) * Rx(pitch) * Rz(roll)
        return {
            cy * cr + sy * sp * sr,
            -cy * sr + sy * sp * cr,
            sy * cp,

            cp * sr,
            cp * cr,
            -sp,

            -sy * cr + cy * sp * sr,
            sy * sr + cy * sp * cr,
            cy * cp,
        };
    }

    Vec3 basis_forward(double pitch, double yaw, double roll)
    {
        const auto r = rotation3x3(pitch, yaw, roll);
        return make_vec3(r[2], r[5], r[8]);
    }

    Vec3 basis_up(double pitch, double yaw, double roll)
    {
        const auto r = rotation3x3(pitch, yaw, roll);
        return make_vec3(r[1], r[4], r[7]);
    }

    std::tuple<Vec3, Vec3, Vec3> gram_schmidt(const Vec3 &forward, const Vec3 &up)
    {
        const Vec3 f = normalize(forward);
        const Vec3 u_proj = sub(up, mul(f, dot(up, f)));
        Vec3 u = normalize(u_proj);
        Vec3 r = normalize(cross(f, u));
        u = normalize(cross(r, f));
        return std::make_tuple(r, u, f);
    }

    Vec3 load_vec3(const py::array_t<double, py::array::c_style | py::array::forcecast> &arr, const char *name)
    {
        if (arr.ndim() != 1 || arr.shape(0) != 3)
        {
            throw std::invalid_argument(std::string(name) + " must be a float64 vector with shape (3,)");
        }
        auto v = arr.unchecked<1>();
        return make_vec3(v(0), v(1), v(2));
    }

    py::array_t<double> dump_vec3(const Vec3 &v)
    {
        py::array_t<double> out(3);
        auto m = out.mutable_unchecked<1>();
        m(0) = v.x;
        m(1) = v.y;
        m(2) = v.z;
        return out;
    }

} // namespace

py::tuple update_ship(
    const py::array_t<double, py::array::c_style | py::array::forcecast> &position,
    const py::array_t<double, py::array::c_style | py::array::forcecast> &rotation,
    const py::array_t<double, py::array::c_style | py::array::forcecast> &velocity,
    bool thrust_forward,
    bool thrust_back,
    bool yaw_left,
    bool yaw_right,
    bool pitch_up,
    bool pitch_down,
    bool roll_left,
    bool roll_right,
    bool boost,
    double dt,
    double max_speed,
    double accel,
    double drag,
    double pitch_speed,
    double yaw_speed,
    double roll_speed,
    double boost_multiplier)
{
    Vec3 pos = load_vec3(position, "position");
    Vec3 rot = load_vec3(rotation, "rotation");
    Vec3 vel = load_vec3(velocity, "velocity");

    if (pitch_up)
    {
        rot.x -= pitch_speed * dt;
    }
    if (pitch_down)
    {
        rot.x += pitch_speed * dt;
    }
    if (yaw_left)
    {
        rot.y += yaw_speed * dt;
    }
    if (yaw_right)
    {
        rot.y -= yaw_speed * dt;
    }
    if (roll_left)
    {
        rot.z += roll_speed * dt;
    }
    if (roll_right)
    {
        rot.z -= roll_speed * dt;
    }

    double thrust_axis = 0.0;
    if (thrust_forward)
    {
        thrust_axis += 1.0;
    }
    if (thrust_back)
    {
        thrust_axis -= 1.0;
    }

    const double boost_scale = boost ? boost_multiplier : 1.0;
    const Vec3 forward = basis_forward(rot.x, rot.y, rot.z);
    vel = add(vel, mul(forward, thrust_axis * accel * dt * boost_scale));

    const double speed = norm(vel);
    const double speed_cap = max_speed * boost_scale;
    if (speed > speed_cap && speed > 1e-9)
    {
        vel = mul(vel, speed_cap / speed);
    }

    pos = add(pos, mul(vel, dt));
    const double drag_factor = std::max(0.0, 1.0 - drag * dt);
    vel = mul(vel, drag_factor);

    return py::make_tuple(dump_vec3(pos), dump_vec3(rot), dump_vec3(vel), dump_vec3(forward), dump_vec3(basis_up(rot.x, rot.y, rot.z)));
}

py::tuple camera_follow(
    const py::array_t<double, py::array::c_style | py::array::forcecast> &target_position,
    const py::array_t<double, py::array::c_style | py::array::forcecast> &target_forward,
    const py::array_t<double, py::array::c_style | py::array::forcecast> &target_up,
    double distance,
    double height)
{
    const Vec3 p = load_vec3(target_position, "target_position");
    const Vec3 f_raw = load_vec3(target_forward, "target_forward");
    const Vec3 u_raw = load_vec3(target_up, "target_up");

    auto [r, u, f] = gram_schmidt(f_raw, u_raw);
    const Vec3 cam_pos = add(sub(p, mul(f, distance)), mul(u, height));
    return py::make_tuple(dump_vec3(cam_pos), dump_vec3(f), dump_vec3(u), dump_vec3(r));
}

py::tuple project_points(
    const py::array_t<double, py::array::c_style | py::array::forcecast> &points,
    const py::array_t<double, py::array::c_style | py::array::forcecast> &view,
    const py::array_t<double, py::array::c_style | py::array::forcecast> &projection,
    int width,
    int height)
{
    if (points.ndim() != 2 || points.shape(1) != 3)
    {
        throw std::invalid_argument("points must have shape (N, 3)");
    }
    if (view.ndim() != 2 || view.shape(0) != 4 || view.shape(1) != 4)
    {
        throw std::invalid_argument("view must have shape (4, 4)");
    }
    if (projection.ndim() != 2 || projection.shape(0) != 4 || projection.shape(1) != 4)
    {
        throw std::invalid_argument("projection must have shape (4, 4)");
    }

    const auto pts = points.unchecked<2>();
    const auto v = view.unchecked<2>();
    const auto p = projection.unchecked<2>();

    const ssize_t n = points.shape(0);
    py::array_t<bool> visible(n);
    py::array_t<double> screen({n, static_cast<ssize_t>(2)});
    py::array_t<double> depth(n);

    auto vis_out = visible.mutable_unchecked<1>();
    auto scr_out = screen.mutable_unchecked<2>();
    auto dep_out = depth.mutable_unchecked<1>();

    for (ssize_t i = 0; i < n; ++i)
    {
        const double x = pts(i, 0);
        const double y = pts(i, 1);
        const double z = pts(i, 2);

        // view * hom
        const double vx = v(0, 0) * x + v(0, 1) * y + v(0, 2) * z + v(0, 3);
        const double vy = v(1, 0) * x + v(1, 1) * y + v(1, 2) * z + v(1, 3);
        const double vz = v(2, 0) * x + v(2, 1) * y + v(2, 2) * z + v(2, 3);
        const double vw = v(3, 0) * x + v(3, 1) * y + v(3, 2) * z + v(3, 3);

        // projection * view_hom
        const double cx = p(0, 0) * vx + p(0, 1) * vy + p(0, 2) * vz + p(0, 3) * vw;
        const double cy = p(1, 0) * vx + p(1, 1) * vy + p(1, 2) * vz + p(1, 3) * vw;
        const double cz = p(2, 0) * vx + p(2, 1) * vy + p(2, 2) * vz + p(2, 3) * vw;
        const double cw = p(3, 0) * vx + p(3, 1) * vy + p(3, 2) * vz + p(3, 3) * vw;

        if (std::abs(cw) < 1e-9)
        {
            vis_out(i) = false;
            scr_out(i, 0) = 0.0;
            scr_out(i, 1) = 0.0;
            dep_out(i) = 1e9;
            continue;
        }

        const double ndc_x = cx / cw;
        const double ndc_y = cy / cw;
        const double ndc_z = cz / cw;

        const bool in_frustum = (std::abs(ndc_x) <= 1.25) && (std::abs(ndc_y) <= 1.25) && (ndc_z >= -1.0) && (ndc_z <= 1.0);
        vis_out(i) = in_frustum;
        scr_out(i, 0) = (ndc_x + 1.0) * 0.5 * static_cast<double>(width);
        scr_out(i, 1) = (1.0 - ndc_y) * 0.5 * static_cast<double>(height);
        dep_out(i) = ndc_z;
    }

    return py::make_tuple(visible, screen, depth);
}

py::tuple project_points_styled(
    const py::array_t<double, py::array::c_style | py::array::forcecast> &points,
    const py::array_t<double, py::array::c_style | py::array::forcecast> &view,
    const py::array_t<double, py::array::c_style | py::array::forcecast> &projection,
    int width,
    int height,
    double min_radius,
    double max_radius)
{
    if (points.ndim() != 2 || points.shape(1) != 3)
    {
        throw std::invalid_argument("points must have shape (N, 3)");
    }
    if (view.ndim() != 2 || view.shape(0) != 4 || view.shape(1) != 4)
    {
        throw std::invalid_argument("view must have shape (4, 4)");
    }
    if (projection.ndim() != 2 || projection.shape(0) != 4 || projection.shape(1) != 4)
    {
        throw std::invalid_argument("projection must have shape (4, 4)");
    }

    const auto pts = points.unchecked<2>();
    const auto v = view.unchecked<2>();
    const auto p = projection.unchecked<2>();

    const ssize_t n = points.shape(0);
    py::array_t<bool> visible(n);
    py::array_t<double> screen({n, static_cast<ssize_t>(2)});
    py::array_t<double> depth(n);
    py::array_t<double> intensity(n);
    py::array_t<double> radius(n);

    auto vis_out = visible.mutable_unchecked<1>();
    auto scr_out = screen.mutable_unchecked<2>();
    auto dep_out = depth.mutable_unchecked<1>();
    auto intensity_out = intensity.mutable_unchecked<1>();
    auto radius_out = radius.mutable_unchecked<1>();

    for (ssize_t i = 0; i < n; ++i)
    {
        const double x = pts(i, 0);
        const double y = pts(i, 1);
        const double z = pts(i, 2);

        const double vx = v(0, 0) * x + v(0, 1) * y + v(0, 2) * z + v(0, 3);
        const double vy = v(1, 0) * x + v(1, 1) * y + v(1, 2) * z + v(1, 3);
        const double vz = v(2, 0) * x + v(2, 1) * y + v(2, 2) * z + v(2, 3);
        const double vw = v(3, 0) * x + v(3, 1) * y + v(3, 2) * z + v(3, 3);

        const double cx = p(0, 0) * vx + p(0, 1) * vy + p(0, 2) * vz + p(0, 3) * vw;
        const double cy = p(1, 0) * vx + p(1, 1) * vy + p(1, 2) * vz + p(1, 3) * vw;
        const double cz = p(2, 0) * vx + p(2, 1) * vy + p(2, 2) * vz + p(2, 3) * vw;
        const double cw = p(3, 0) * vx + p(3, 1) * vy + p(3, 2) * vz + p(3, 3) * vw;

        if (std::abs(cw) < 1e-9)
        {
            vis_out(i) = false;
            scr_out(i, 0) = 0.0;
            scr_out(i, 1) = 0.0;
            dep_out(i) = 1e9;
            intensity_out(i) = 0.0;
            radius_out(i) = min_radius;
            continue;
        }

        const double ndc_x = cx / cw;
        const double ndc_y = cy / cw;
        const double ndc_z = cz / cw;
        const bool in_frustum = (std::abs(ndc_x) <= 1.25) && (std::abs(ndc_y) <= 1.25) && (ndc_z >= -1.0) && (ndc_z <= 1.0);

        const double close_t = std::clamp(1.0 - ((ndc_z + 1.0) * 0.5), 0.0, 1.0);
        vis_out(i) = in_frustum;
        scr_out(i, 0) = (ndc_x + 1.0) * 0.5 * static_cast<double>(width);
        scr_out(i, 1) = (1.0 - ndc_y) * 0.5 * static_cast<double>(height);
        dep_out(i) = ndc_z;
        intensity_out(i) = 0.35 + 0.65 * close_t;
        radius_out(i) = min_radius + (max_radius - min_radius) * close_t;
    }

    return py::make_tuple(visible, screen, depth, intensity, radius);
}

py::tuple project_edges_styled(
    const py::array_t<double, py::array::c_style | py::array::forcecast> &vertices,
    const py::array_t<int, py::array::c_style | py::array::forcecast> &edges,
    const py::array_t<double, py::array::c_style | py::array::forcecast> &view,
    const py::array_t<double, py::array::c_style | py::array::forcecast> &projection,
    int width,
    int height,
    double base_thickness)
{
    if (vertices.ndim() != 2 || vertices.shape(1) != 3)
    {
        throw std::invalid_argument("vertices must have shape (N, 3)");
    }
    if (edges.ndim() != 2 || edges.shape(1) != 2)
    {
        throw std::invalid_argument("edges must have shape (M, 2)");
    }
    if (view.ndim() != 2 || view.shape(0) != 4 || view.shape(1) != 4)
    {
        throw std::invalid_argument("view must have shape (4, 4)");
    }
    if (projection.ndim() != 2 || projection.shape(0) != 4 || projection.shape(1) != 4)
    {
        throw std::invalid_argument("projection must have shape (4, 4)");
    }

    const auto pts = vertices.unchecked<2>();
    const auto e = edges.unchecked<2>();
    const auto v = view.unchecked<2>();
    const auto p = projection.unchecked<2>();
    const ssize_t n = vertices.shape(0);
    const ssize_t m = edges.shape(0);

    std::vector<double> sx(n, 0.0);
    std::vector<double> sy(n, 0.0);
    std::vector<double> sz(n, 1e9);
    std::vector<bool> sv(n, false);

    for (ssize_t i = 0; i < n; ++i)
    {
        const double x = pts(i, 0);
        const double y = pts(i, 1);
        const double z = pts(i, 2);

        const double vx = v(0, 0) * x + v(0, 1) * y + v(0, 2) * z + v(0, 3);
        const double vy = v(1, 0) * x + v(1, 1) * y + v(1, 2) * z + v(1, 3);
        const double vz = v(2, 0) * x + v(2, 1) * y + v(2, 2) * z + v(2, 3);
        const double vw = v(3, 0) * x + v(3, 1) * y + v(3, 2) * z + v(3, 3);

        const double cx = p(0, 0) * vx + p(0, 1) * vy + p(0, 2) * vz + p(0, 3) * vw;
        const double cy = p(1, 0) * vx + p(1, 1) * vy + p(1, 2) * vz + p(1, 3) * vw;
        const double cz = p(2, 0) * vx + p(2, 1) * vy + p(2, 2) * vz + p(2, 3) * vw;
        const double cw = p(3, 0) * vx + p(3, 1) * vy + p(3, 2) * vz + p(3, 3) * vw;

        if (std::abs(cw) < 1e-9)
        {
            continue;
        }

        const double ndc_x = cx / cw;
        const double ndc_y = cy / cw;
        const double ndc_z = cz / cw;
        const bool in_frustum = (std::abs(ndc_x) <= 1.25) && (std::abs(ndc_y) <= 1.25) && (ndc_z >= -1.0) && (ndc_z <= 1.0);
        if (!in_frustum)
        {
            continue;
        }

        sv[i] = true;
        sx[i] = (ndc_x + 1.0) * 0.5 * static_cast<double>(width);
        sy[i] = (1.0 - ndc_y) * 0.5 * static_cast<double>(height);
        sz[i] = ndc_z;
    }

    py::array_t<bool> visible(m);
    py::array_t<double> lines({m, static_cast<ssize_t>(4)});
    py::array_t<double> intensity(m);
    py::array_t<int> thickness(m);

    auto vis_out = visible.mutable_unchecked<1>();
    auto line_out = lines.mutable_unchecked<2>();
    auto intensity_out = intensity.mutable_unchecked<1>();
    auto thickness_out = thickness.mutable_unchecked<1>();

    for (ssize_t i = 0; i < m; ++i)
    {
        const int a = e(i, 0);
        const int b = e(i, 1);
        if (a < 0 || b < 0 || a >= n || b >= n || !sv[a] || !sv[b])
        {
            vis_out(i) = false;
            line_out(i, 0) = 0.0;
            line_out(i, 1) = 0.0;
            line_out(i, 2) = 0.0;
            line_out(i, 3) = 0.0;
            intensity_out(i) = 0.0;
            thickness_out(i) = 1;
            continue;
        }

        const double z_avg = 0.5 * (sz[a] + sz[b]);
        const double close_t = std::clamp(1.0 - ((z_avg + 1.0) * 0.5), 0.0, 1.0);

        vis_out(i) = true;
        line_out(i, 0) = sx[a];
        line_out(i, 1) = sy[a];
        line_out(i, 2) = sx[b];
        line_out(i, 3) = sy[b];
        intensity_out(i) = 0.25 + 0.75 * close_t;
        thickness_out(i) = static_cast<int>(std::round(base_thickness + 2.0 * close_t));
    }

    return py::make_tuple(visible, lines, intensity, thickness);
}

py::tuple project_triangles_styled(
    const py::array_t<double, py::array::c_style | py::array::forcecast> &vertices,
    const py::array_t<int, py::array::c_style | py::array::forcecast> &faces,
    const py::array_t<double, py::array::c_style | py::array::forcecast> &view,
    const py::array_t<double, py::array::c_style | py::array::forcecast> &projection,
    int width,
    int height)
{
    if (vertices.ndim() != 2 || vertices.shape(1) != 3)
    {
        throw std::invalid_argument("vertices must have shape (N, 3)");
    }
    if (faces.ndim() != 2 || faces.shape(1) != 3)
    {
        throw std::invalid_argument("faces must have shape (M, 3)");
    }
    if (view.ndim() != 2 || view.shape(0) != 4 || view.shape(1) != 4)
    {
        throw std::invalid_argument("view must have shape (4, 4)");
    }
    if (projection.ndim() != 2 || projection.shape(0) != 4 || projection.shape(1) != 4)
    {
        throw std::invalid_argument("projection must have shape (4, 4)");
    }

    const auto pts = vertices.unchecked<2>();
    const auto f = faces.unchecked<2>();
    const auto v = view.unchecked<2>();
    const auto p = projection.unchecked<2>();
    const ssize_t n = vertices.shape(0);
    const ssize_t m = faces.shape(0);

    std::vector<double> sx(n, 0.0);
    std::vector<double> sy(n, 0.0);
    std::vector<double> sz(n, 1e9);
    std::vector<bool> sv(n, false);

    for (ssize_t i = 0; i < n; ++i)
    {
        const double x = pts(i, 0);
        const double y = pts(i, 1);
        const double z = pts(i, 2);

        const double vx = v(0, 0) * x + v(0, 1) * y + v(0, 2) * z + v(0, 3);
        const double vy = v(1, 0) * x + v(1, 1) * y + v(1, 2) * z + v(1, 3);
        const double vz = v(2, 0) * x + v(2, 1) * y + v(2, 2) * z + v(2, 3);
        const double vw = v(3, 0) * x + v(3, 1) * y + v(3, 2) * z + v(3, 3);

        const double cx = p(0, 0) * vx + p(0, 1) * vy + p(0, 2) * vz + p(0, 3) * vw;
        const double cy = p(1, 0) * vx + p(1, 1) * vy + p(1, 2) * vz + p(1, 3) * vw;
        const double cz = p(2, 0) * vx + p(2, 1) * vy + p(2, 2) * vz + p(2, 3) * vw;
        const double cw = p(3, 0) * vx + p(3, 1) * vy + p(3, 2) * vz + p(3, 3) * vw;

        if (std::abs(cw) < 1e-9)
        {
            continue;
        }

        const double ndc_x = cx / cw;
        const double ndc_y = cy / cw;
        const double ndc_z = cz / cw;
        const bool in_frustum = (std::abs(ndc_x) <= 1.35) && (std::abs(ndc_y) <= 1.35) && (ndc_z >= -1.0) && (ndc_z <= 1.0);
        if (!in_frustum)
        {
            continue;
        }

        sv[i] = true;
        sx[i] = (ndc_x + 1.0) * 0.5 * static_cast<double>(width);
        sy[i] = (1.0 - ndc_y) * 0.5 * static_cast<double>(height);
        sz[i] = ndc_z;
    }

    py::array_t<bool> visible(m);
    py::array_t<double> tris({m, static_cast<ssize_t>(6)});
    py::array_t<double> depth(m);
    py::array_t<double> intensity(m);

    auto vis_out = visible.mutable_unchecked<1>();
    auto tri_out = tris.mutable_unchecked<2>();
    auto dep_out = depth.mutable_unchecked<1>();
    auto intensity_out = intensity.mutable_unchecked<1>();

    const Vec3 light = normalize(make_vec3(0.2, 0.7, 1.0));

    for (ssize_t i = 0; i < m; ++i)
    {
        const int a = f(i, 0);
        const int b = f(i, 1);
        const int c = f(i, 2);
        if (a < 0 || b < 0 || c < 0 || a >= n || b >= n || c >= n || !sv[a] || !sv[b] || !sv[c])
        {
            vis_out(i) = false;
            tri_out(i, 0) = 0.0;
            tri_out(i, 1) = 0.0;
            tri_out(i, 2) = 0.0;
            tri_out(i, 3) = 0.0;
            tri_out(i, 4) = 0.0;
            tri_out(i, 5) = 0.0;
            dep_out(i) = 1e9;
            intensity_out(i) = 0.0;
            continue;
        }

        // Back-face culling in screen space.
        const double area2 = (sx[b] - sx[a]) * (sy[c] - sy[a]) - (sy[b] - sy[a]) * (sx[c] - sx[a]);
        if (area2 >= 0.0)
        {
            vis_out(i) = false;
            tri_out(i, 0) = 0.0;
            tri_out(i, 1) = 0.0;
            tri_out(i, 2) = 0.0;
            tri_out(i, 3) = 0.0;
            tri_out(i, 4) = 0.0;
            tri_out(i, 5) = 0.0;
            dep_out(i) = 1e9;
            intensity_out(i) = 0.0;
            continue;
        }

        const Vec3 va = make_vec3(pts(a, 0), pts(a, 1), pts(a, 2));
        const Vec3 vb = make_vec3(pts(b, 0), pts(b, 1), pts(b, 2));
        const Vec3 vc = make_vec3(pts(c, 0), pts(c, 1), pts(c, 2));
        const Vec3 nrm = normalize(cross(sub(vb, va), sub(vc, va)));
        const double diffuse = std::max(0.0, dot(nrm, light));
        const double z_avg = (sz[a] + sz[b] + sz[c]) / 3.0;
        const double close_t = std::clamp(1.0 - ((z_avg + 1.0) * 0.5), 0.0, 1.0);

        vis_out(i) = true;
        tri_out(i, 0) = sx[a];
        tri_out(i, 1) = sy[a];
        tri_out(i, 2) = sx[b];
        tri_out(i, 3) = sy[b];
        tri_out(i, 4) = sx[c];
        tri_out(i, 5) = sy[c];
        dep_out(i) = z_avg;
        intensity_out(i) = 0.22 + diffuse * 0.68 + close_t * 0.16;
    }

    return py::make_tuple(visible, tris, depth, intensity);
}

PYBIND11_MODULE(cpp_engine, m)
{
    m.doc() = "C++ backend for game simulation and projection";

    m.def(
        "update_ship",
        &update_ship,
        py::arg("position"),
        py::arg("rotation"),
        py::arg("velocity"),
        py::arg("thrust_forward"),
        py::arg("thrust_back"),
        py::arg("yaw_left"),
        py::arg("yaw_right"),
        py::arg("pitch_up"),
        py::arg("pitch_down"),
        py::arg("roll_left"),
        py::arg("roll_right"),
        py::arg("boost"),
        py::arg("dt"),
        py::arg("max_speed"),
        py::arg("accel"),
        py::arg("drag"),
        py::arg("pitch_speed"),
        py::arg("yaw_speed"),
        py::arg("roll_speed"),
        py::arg("boost_multiplier") = 2.0);

    m.def(
        "camera_follow",
        &camera_follow,
        py::arg("target_position"),
        py::arg("target_forward"),
        py::arg("target_up"),
        py::arg("distance") = 10.0,
        py::arg("height") = 3.0);

    m.def(
        "project_points",
        &project_points,
        py::arg("points"),
        py::arg("view"),
        py::arg("projection"),
        py::arg("width"),
        py::arg("height"));

    m.def(
        "project_points_styled",
        &project_points_styled,
        py::arg("points"),
        py::arg("view"),
        py::arg("projection"),
        py::arg("width"),
        py::arg("height"),
        py::arg("min_radius") = 1.0,
        py::arg("max_radius") = 4.0);

    m.def(
        "project_edges_styled",
        &project_edges_styled,
        py::arg("vertices"),
        py::arg("edges"),
        py::arg("view"),
        py::arg("projection"),
        py::arg("width"),
        py::arg("height"),
        py::arg("base_thickness") = 1.0);

    m.def(
        "project_triangles_styled",
        &project_triangles_styled,
        py::arg("vertices"),
        py::arg("faces"),
        py::arg("view"),
        py::arg("projection"),
        py::arg("width"),
        py::arg("height"));
}
