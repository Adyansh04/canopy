/**
 * @file gain.cpp
 * @brief What seeing a target is worth.
 */

#include "canopy/planning/detail/view_scoring.hpp"

namespace canopy::detail
{

double targetWeight(TargetKind kind, const PlannerParams& params)
{
    switch (kind)
    {
        case TargetKind::kFace:
            return params.face_weight;
        case TargetKind::kSurface:
            return params.surface_weight;
        default:
            return 1.0;
    }
}

}  // namespace canopy::detail
