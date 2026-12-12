/**
 * @file coverage_credit.cpp
 * @brief Crediting what a depth frame saw: each target's view quality, from range, incidence and
 * where in the image it fell.
 */

#include <algorithm>
#include <cmath>
#include <cstring>

#include "canopy/map/coverage_map.hpp"

namespace canopy
{

namespace
{

float incidenceLimitCos(double limit) { return static_cast<float>(std::cos(limit)); }

}  // namespace

float CoverageMap::viewQuality(
    double range, double cos_incidence, double edge_weight, TargetKind kind) const
{
    if (range < params_.min_range || range >= params_.max_range || edge_weight <= 0.0)
    {
        return 0.0F;
    }
    double limit = params_.face_incidence_limit;
    if (kind == TargetKind::kFloor)
    {
        limit = params_.floor_incidence_limit;
    }
    else if (kind == TargetKind::kSurface)
    {
        limit = params_.surface_incidence_limit;
    }
    const double cos_limit = incidenceLimitCos(limit);
    if (cos_incidence <= cos_limit)
    {
        return 0.0F;
    }
    const double angle_weight = (cos_incidence - cos_limit) / (1.0 - cos_limit);
    const double range_weight =
        range <= params_.good_range ?
            1.0 :
            (params_.max_range - range) / (params_.max_range - params_.good_range);
    return static_cast<float>(range_weight * angle_weight * edge_weight);
}

void CoverageMap::rebuildRays(const Intrinsics& intrinsics)
{
    rays_.clear();
    const int stride = std::max(1, params_.pixel_stride);
    // Offset by half a stride so the samples sit symmetrically about the centre.
    for (int v = stride / 2; v < intrinsics.height; v += stride)
    {
        for (int u = stride / 2; u < intrinsics.width; u += stride)
        {
            PixelRay ray{};
            ray.x       = static_cast<float>((u - intrinsics.cx) / intrinsics.fx);
            ray.y       = static_cast<float>((v - intrinsics.cy) / intrinsics.fy);
            ray.stretch = std::sqrt((ray.x * ray.x) + (ray.y * ray.y) + 1.0F);
            ray.edge    = edgeWeight(
                (u - intrinsics.cx) / (0.5 * intrinsics.width),
                (v - intrinsics.cy) / (0.5 * intrinsics.height));
            ray.u = u;
            ray.v = v;
            rays_.push_back(ray);
        }
    }
    rays_for_    = intrinsics;
    rays_stride_ = stride;
}

void CoverageMap::credit(std::size_t index, float quality, float seen_at)
{
    const auto scaled =
        static_cast<std::uint8_t>(std::lround(std::clamp(quality, 0.0F, 1.0F) * 255.0F));
    quality_[index] = std::max(quality_[index], scaled);
    if (quality >= params_.well_seen)
    {
        seen_at_[index] = std::max(seen_at_[index], seen_at);
    }
}

int CoverageMap::faceFacing(
    const Eigen::Vector3d& point, const Eigen::Vector3d& towards, std::size_t index) const
{
    const auto facing = [this, &towards](int face) {
        const cv::Vec2f normal = normal_[static_cast<std::size_t>(face)];
        return (towards.x() * normal[0]) + (towards.y() * normal[1]) > 0.1;
    };
    const int nearest = nearest_face_[index];
    if (nearest < 0 || facing(nearest))
    {
        return nearest;
    }
    // A thin wall and a localisation error can put the sample past the wall's middle, nearest the
    // face on its far side. Walk back towards the camera to the face that looks at it.
    const double length = std::hypot(towards.x(), towards.y());
    if (length < 1e-6)
    {
        return -1;
    }
    const int steps = std::max(1, geometry_.cellsFor(params_.face_reach));
    for (int step = 1; step <= steps; ++step)
    {
        const double    back = step * geometry_.resolution / length;
        const CellIndex cell =
            geometry_.toCell(point.x() + (back * towards.x()), point.y() + (back * towards.y()));
        if (!geometry_.contains(cell))
        {
            break;
        }
        const int face = nearest_face_[static_cast<std::size_t>(geometry_.index(cell))];
        if (face >= 0 && facing(face))
        {
            return face;
        }
    }
    return -1;
}

std::size_t CoverageMap::integrate(
    const DepthImage& depth, const Intrinsics& intrinsics, const Eigen::Isometry3d& map_from_camera,
    double stamp_s)
{
    ++version_;
    if (cells_.empty() || depth.data == nullptr || depth.width != intrinsics.width ||
        depth.height != intrinsics.height)
    {
        return 0;
    }
    if (!(intrinsics == rays_for_) || rays_stride_ != std::max(1, params_.pixel_stride))
    {
        rebuildRays(intrinsics);
    }

    if (!origin_set_)
    {
        origin_s_   = stamp_s;
        origin_set_ = true;
    }
    const auto            seen_at  = static_cast<float>(stamp_s - origin_s_);
    const Eigen::Matrix3d rotation = map_from_camera.linear();
    const Eigen::Vector3d origin   = map_from_camera.translation();
    std::size_t           improved = 0;
    const auto            before   = [this](std::size_t index, bool surface) {
        return surface ? surface_quality_[index] : quality_[index];
    };

    for (const PixelRay& ray : rays_)
    {
        float z = 0.0F;
        std::memcpy(
            &z,
            depth.data + (static_cast<std::size_t>(ray.v) * depth.row_stride) + ray.u,
            sizeof(float));
        if (!std::isfinite(z) || z <= 0.0F)
        {
            continue;
        }
        const double range = static_cast<double>(z) * ray.stretch;
        if (range < params_.min_range || range >= params_.max_range)
        {
            continue;
        }
        const Eigen::Vector3d in_camera(
            static_cast<double>(ray.x) * z,
            static_cast<double>(ray.y) * z,
            z);
        const Eigen::Vector3d point   = (rotation * in_camera) + origin;
        const Eigen::Vector3d towards = (origin - point) / range;
        const CellIndex       cell    = geometry_.toCell(point.x(), point.y());
        if (!geometry_.contains(cell))
        {
            continue;
        }
        const auto index = static_cast<std::size_t>(geometry_.index(cell));

        if (std::abs(point.z()) <= params_.floor_band)
        {
            if (kind_[index] == static_cast<std::uint8_t>(TargetKind::kFloor))
            {
                const std::uint8_t old = before(index, false);
                const float quality = viewQuality(range, towards.z(), ray.edge, TargetKind::kFloor);
                credit(index, quality, seen_at);
                improved += static_cast<std::size_t>(quality_[index] > old);
            }
            continue;
        }

        const int slot = surface_at_[index];
        if (slot >= 0 && std::abs(point.z() - surface_height_[static_cast<std::size_t>(slot)]) <=
                             params_.surface_band)
        {
            const std::uint8_t old = before(index, true);
            const auto quality = viewQuality(range, towards.z(), ray.edge, TargetKind::kSurface);
            const auto scaled =
                static_cast<std::uint8_t>(std::lround(std::clamp(quality, 0.0F, 1.0F) * 255.0F));
            surface_quality_[index] = std::max(surface_quality_[index], scaled);
            if (quality >= params_.well_seen)
            {
                surface_seen_at_[index] = std::max(surface_seen_at_[index], seen_at);
            }
            improved += static_cast<std::size_t>(surface_quality_[index] > old);
            continue;
        }

        if (point.z() < params_.face_min_z || point.z() > params_.face_max_z)
        {
            continue;
        }
        const int face = faceFacing(point, towards, index);
        if (face < 0)
        {
            continue;
        }
        const auto      face_index = static_cast<std::size_t>(face);
        const cv::Vec2f normal     = normal_[face_index];
        // Against the face's horizontal normal, or its top: a table or a bed is mostly seen from
        // above, and its top is as good a view of it as its side.
        const double cos_incidence =
            std::max((towards.x() * normal[0]) + (towards.y() * normal[1]), towards.z());
        const std::uint8_t old = before(face_index, false);
        credit(face_index, viewQuality(range, cos_incidence, ray.edge, TargetKind::kFace), seen_at);
        improved += static_cast<std::size_t>(quality_[face_index] > old);
    }
    return improved;
}

}  // namespace canopy
