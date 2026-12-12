/**
 * @file latency_histogram.hpp
 * @brief Durations counted in log-spaced buckets, for percentiles of a path's latency.
 */

#ifndef CANOPY__METRICS__LATENCY_HISTOGRAM_HPP_
#define CANOPY__METRICS__LATENCY_HISTOGRAM_HPP_

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>

namespace canopy
{

/**
 * @class LatencyHistogram
 * @brief Counts durations in buckets 1/16 octave wide (about 4.4 %), from 1 us to about 134 s.
 * @details Recording takes constant time and never allocates, so it can sit on a hot path.
 * Percentiles are read back to the resolution of one bucket; durations below 1 us count in the
 * first bucket and those above 134 s in the last, where only the maximum is exact.
 */
class LatencyHistogram
{
public:
    /**
     * @brief Counts one duration.
     * @param seconds The duration, s. A negative or NaN duration is ignored.
     */
    void record(double seconds);

    /**
     * @brief Counts one duration.
     * @param took The duration.
     */
    void record(std::chrono::steady_clock::duration took)
    {
        record(std::chrono::duration<double>(took).count());
    }

    /**
     * @brief The duration that a share of the counted ones do not exceed.
     * @param share The share, from 0 to 1; outside that range it is clamped.
     * @return The upper edge of the bucket the share falls in, s, never above the maximum; 0 when
     *         nothing was counted.
     */
    [[nodiscard]] double quantile(double share) const;

    /// @return How many durations were counted.
    [[nodiscard]] std::uint64_t count() const { return count_; }

    /// @return The longest duration counted, s; 0 when nothing was counted.
    [[nodiscard]] double max() const { return max_s_; }

    /// @return The mean of the durations counted, s; 0 when nothing was counted.
    [[nodiscard]] double mean() const
    {
        return count_ > 0 ? sum_s_ / static_cast<double>(count_) : 0.0;
    }

    /// Forgets every duration counted.
    void reset();

private:
    static constexpr double      kFloorS           = 1e-6;
    static constexpr int         kBucketsPerOctave = 16;
    static constexpr int         kOctaves          = 27;
    static constexpr std::size_t kBuckets = static_cast<std::size_t>(kBucketsPerOctave) * kOctaves;

    std::array<std::uint64_t, kBuckets> buckets_{};
    std::uint64_t                       count_ = 0;
    double                              sum_s_ = 0.0;
    double                              max_s_ = 0.0;
};

}  // namespace canopy

#endif  // CANOPY__METRICS__LATENCY_HISTOGRAM_HPP_
