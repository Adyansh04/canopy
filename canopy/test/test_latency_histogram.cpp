#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <chrono>
#include <cmath>
#include <limits>

#include "canopy/metrics/latency_histogram.hpp"

namespace canopy
{
namespace
{

// One bucket is 1/16 octave wide: a percentile reads back within 2^(1/16) - 1 of the truth.
constexpr double kBucketShare = 0.0443;

TEST(LatencyHistogram, IsZeroUntilSomethingIsCounted)
{
    const LatencyHistogram histogram;
    EXPECT_EQ(histogram.count(), 0U);
    EXPECT_EQ(histogram.quantile(0.5), 0.0);
    EXPECT_EQ(histogram.max(), 0.0);
    EXPECT_EQ(histogram.mean(), 0.0);
}

TEST(LatencyHistogram, OneDurationIsEveryPercentile)
{
    LatencyHistogram histogram;
    histogram.record(0.020);
    EXPECT_EQ(histogram.count(), 1U);
    EXPECT_DOUBLE_EQ(histogram.max(), 0.020);
    EXPECT_DOUBLE_EQ(histogram.mean(), 0.020);
    // Capped by the maximum, so a single sample reads back exactly.
    EXPECT_DOUBLE_EQ(histogram.quantile(0.0), 0.020);
    EXPECT_DOUBLE_EQ(histogram.quantile(1.0), 0.020);
}

TEST(LatencyHistogram, PercentilesOfAnEvenSpreadFallWithinOneBucket)
{
    LatencyHistogram histogram;
    for (int ms = 1; ms <= 1000; ++ms)
    {
        histogram.record(ms * 1e-3);
    }
    EXPECT_EQ(histogram.count(), 1000U);
    EXPECT_NEAR(histogram.quantile(0.5), 0.500, 0.500 * kBucketShare);
    EXPECT_NEAR(histogram.quantile(0.9), 0.900, 0.900 * kBucketShare);
    EXPECT_NEAR(histogram.quantile(0.99), 0.990, 0.990 * kBucketShare);
    EXPECT_DOUBLE_EQ(histogram.quantile(1.0), 1.0);
    EXPECT_NEAR(histogram.mean(), 0.5005, 1e-9);
}

TEST(LatencyHistogram, PercentilesNeverDecrease)
{
    LatencyHistogram histogram;
    for (int i = 0; i < 500; ++i)
    {
        histogram.record(std::pow(10.0, -5.0 + ((i % 50) * 0.1)));
    }
    double previous = 0.0;
    for (int step = 0; step <= 100; ++step)
    {
        const double value = histogram.quantile(step / 100.0);
        EXPECT_GE(value, previous) << "at share " << step / 100.0;
        previous = value;
    }
}

TEST(LatencyHistogram, KeepsDurationsOutsideItsRangeAndIgnoresInvalidOnes)
{
    LatencyHistogram histogram;
    histogram.record(1e-9);
    histogram.record(500.0);
    histogram.record(-1.0);
    histogram.record(std::numeric_limits<double>::quiet_NaN());
    EXPECT_EQ(histogram.count(), 2U);
    EXPECT_LE(histogram.quantile(0.0), 2e-6);
    EXPECT_DOUBLE_EQ(histogram.quantile(1.0), 500.0);
    EXPECT_DOUBLE_EQ(histogram.max(), 500.0);
}

TEST(LatencyHistogram, TakesSteadyClockDurations)
{
    LatencyHistogram histogram;
    histogram.record(std::chrono::milliseconds(25));
    EXPECT_DOUBLE_EQ(histogram.max(), 0.025);
}

TEST(LatencyHistogram, ResetForgetsEverything)
{
    LatencyHistogram histogram;
    histogram.record(0.1);
    histogram.reset();
    EXPECT_EQ(histogram.count(), 0U);
    EXPECT_EQ(histogram.quantile(0.5), 0.0);
    EXPECT_EQ(histogram.max(), 0.0);
}

}  // namespace
}  // namespace canopy
