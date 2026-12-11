#include "canopy/metrics/latency_histogram.hpp"

#include <algorithm>
#include <cmath>

namespace canopy
{

void LatencyHistogram::record(double seconds)
{
    if (!(seconds >= 0.0))
    {
        return;
    }
    const double octaves = seconds > kFloorS ? std::log2(seconds / kFloorS) : 0.0;
    const auto   bucket  = static_cast<std::size_t>(
        std::clamp(octaves * kBucketsPerOctave, 0.0, static_cast<double>(kBuckets - 1)));
    ++buckets_[bucket];
    ++count_;
    sum_s_ += seconds;
    max_s_ = std::max(max_s_, seconds);
}

double LatencyHistogram::quantile(double share) const
{
    if (count_ == 0)
    {
        return 0.0;
    }
    // The smallest count of durations that covers the share, and at least the first one.
    const auto wanted = std::max<std::uint64_t>(
        1,
        static_cast<std::uint64_t>(
            std::ceil(std::clamp(share, 0.0, 1.0) * static_cast<double>(count_))));
    std::uint64_t seen = 0;
    for (std::size_t bucket = 0; bucket < kBuckets; ++bucket)
    {
        seen += buckets_[bucket];
        if (seen >= wanted)
        {
            // The last bucket holds everything longer, so only the maximum bounds it.
            if (bucket == kBuckets - 1)
            {
                return max_s_;
            }
            const double upper =
                kFloorS * std::exp2(static_cast<double>(bucket + 1) / kBucketsPerOctave);
            return std::min(upper, max_s_);
        }
    }
    return max_s_;
}

void LatencyHistogram::reset()
{
    buckets_.fill(0);
    count_ = 0;
    sum_s_ = 0.0;
    max_s_ = 0.0;
}

}  // namespace canopy
