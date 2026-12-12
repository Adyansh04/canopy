/**
 * @file observation_batch.cpp
 * @brief The arena behind one ingest step's observations.
 */

#include <algorithm>

#include "canopy/observations/observation.hpp"

namespace canopy
{

ObservationBatch::ObservationBatch(
    std::size_t arena_bytes, std::size_t scratch_bytes, std::pmr::memory_resource* upstream)
  : first_block_(std::max<std::size_t>(arena_bytes, 1))
  , scratch_block_(std::max<std::size_t>(scratch_bytes, 1))
  , arena_(first_block_.data(), first_block_.size(), upstream)
  , scratch_(scratch_block_.data(), scratch_block_.size(), upstream)
  , observations_(&arena_)
  , views_(&arena_)
{}

std::span<Eigen::Vector3f> ObservationBatch::allocatePoints(std::size_t count)
{
    void* memory = arena_.allocate(count * sizeof(Eigen::Vector3f), alignof(Eigen::Vector3f));
    return { static_cast<Eigen::Vector3f*>(memory), count };
}

std::span<float> ObservationBatch::allocateFloats(std::size_t count)
{
    void* memory = arena_.allocate(count * sizeof(float), alignof(float));
    return { static_cast<float*>(memory), count };
}

std::string_view ObservationBatch::keepText(std::string_view text)
{
    auto* memory = static_cast<char*>(arena_.allocate(text.size(), alignof(char)));
    std::ranges::copy(text, memory);
    return { memory, text.size() };
}

void ObservationBatch::add(const Observation& observation) { observations_.push_back(observation); }

void ObservationBatch::add(const SourceView& view) { views_.push_back(view); }

void ObservationBatch::clear()
{
    // The vectors' storage is in the arena: they let go of it before the arena starts over.
    observations_ = std::pmr::vector<Observation>(&arena_);
    views_        = std::pmr::vector<SourceView>(&arena_);
    arena_.release();
    scratch_.release();
}

}  // namespace canopy
