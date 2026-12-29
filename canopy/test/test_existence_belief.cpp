#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <cmath>

#include "canopy/objects/existence_belief.hpp"
#include "canopy/objects/object_map.hpp"

namespace canopy
{
namespace
{

constexpr SensorReliability kCamera{ .p_miss = 0.1, .p_false = 0.05 };
constexpr double            kHour = 3600.0;

TEST(ExistenceBelief, DecaysAsItsPriorWithNothingSeen)
{
    const ExistenceBelief mug(SurvivalPrior{ .mean_life_s = 4.0 * kHour, .staying = 0.2 }, 100.0);
    EXPECT_DOUBLE_EQ(mug.probability(100.0), 1.0);
    EXPECT_NEAR(mug.probability(100.0 + (4.0 * kHour)), 0.2 + (0.8 * std::exp(-1.25)), 1e-12);
    // In the first minutes as if all of them would leave.
    EXPECT_NEAR(mug.probability(100.0 + (0.04 * kHour)), std::exp(-0.01), 1e-4);
    EXPECT_DOUBLE_EQ(mug.probability(50.0), 1.0);  // Before its last update: as then.
}

TEST(ExistenceBelief, OneLookSettlesNothingAgainstAThingOfAnOldMapAndOneForItDoes)
{
    constexpr double      kMonths = 75.0 * 24.0 * kHour;
    const ExistenceBelief clock(SurvivalPrior{}, 0.0);
    const ExistenceParams limits;
    EXPECT_GT(clock.probability(kMonths), limits.stale_below);

    ExistenceBelief seen = clock;
    seen.observe(kMonths, true, kCamera);
    EXPECT_GT(seen.probability(kMonths), 0.9);

    ExistenceBelief missed = clock;
    missed.observe(kMonths, false, kCamera);
    EXPECT_GT(missed.probability(kMonths), limits.remove_below);
    EXPECT_LT(missed.probability(kMonths), limits.stale_below);
    missed.observe(kMonths + 1.0, false, kCamera);
    EXPECT_LT(missed.probability(kMonths + 1.0), limits.remove_below);
}

TEST(ExistenceBelief, AFewAbsencesTakeItAwayAndADetectionBringsItBack)
{
    ExistenceBelief chair(SurvivalPrior{ .mean_life_s = 24.0 * kHour }, 0.0);
    double          stamp = kHour;  // An hour unseen: easier to call gone.
    int             looks = 0;
    while (chair.probability(stamp) >= 0.05)
    {
        chair.observe(stamp, false, kCamera);
        stamp += 1.0;
        ++looks;
        ASSERT_LT(looks, 20) << "absences never took it away";
    }
    EXPECT_LE(looks, 5);
    chair.observe(stamp, true, kCamera);
    EXPECT_GT(chair.probability(stamp), 0.3);
    EXPECT_DOUBLE_EQ(chair.lastDetected(), stamp);
}

TEST(ExistenceBelief, FalseAlarmsAmongAbsencesStayBounded)
{
    // A source that keeps looking through the spot, with now and then a false detection.
    ExistenceBelief ghost(SurvivalPrior{}, 0.0);
    double          most  = 0.0;
    double          stamp = kHour;
    for (int look = 0; look < 200; ++look, stamp += 10.0)
    {
        ghost.observe(stamp, look % 10 == 9, kCamera);
        if (look > 20)
        {
            most = std::max(most, ghost.probability(stamp));
        }
    }
    EXPECT_LT(most, 0.5);
}

TEST(ExistenceBelief, TakesALateLookAtItsLastUpdate)
{
    ExistenceBelief table(SurvivalPrior{ .mean_life_s = 720.0 * kHour }, 0.0);
    table.observe(1000.0, false, kCamera);
    const double after = table.probability(1000.0);
    table.observe(900.0, false, kCamera);  // Older than the last update.
    EXPECT_LT(table.probability(1000.0), after);
    EXPECT_DOUBLE_EQ(table.lastDetected(), 0.0);
}

TEST(ExistenceBelief, CountsTheLooksThatMissedItSinceItsLastDetection)
{
    ExistenceBelief cup(SurvivalPrior{}, 0.0);
    cup.observe(1.0, false, kCamera);
    cup.observe(2.0, false, kCamera);
    EXPECT_EQ(cup.missesSinceDetected(), 2);
    cup.observe(1.5, true, kCamera);  // Late, older than the last miss: that miss still stands.
    EXPECT_EQ(cup.missesSinceDetected(), 2);
    cup.observe(3.0, true, kCamera);
    EXPECT_EQ(cup.missesSinceDetected(), 0);
    cup.observe(2.5, false, kCamera);  // Late, from before the detection.
    EXPECT_EQ(cup.missesSinceDetected(), 0);
    cup.observe(4.0, false, kCamera);
    cup.observe(5.0, false, kCamera);
    // The count is not saved: a restored belief that was missed counts one.
    EXPECT_EQ(ExistenceBelief::restored(cup.prior(), cup.state()).missesSinceDetected(), 1);
}

TEST(ExistenceBelief, IsRestoredAsSaved)
{
    ExistenceBelief lamp(SurvivalPrior{}, 0.0);
    lamp.observe(kHour, false, kCamera);
    const auto restored = ExistenceBelief::restored(lamp.prior(), lamp.state());
    EXPECT_EQ(restored, lamp);
    EXPECT_DOUBLE_EQ(restored.probability(2.0 * kHour), lamp.probability(2.0 * kHour));
}

}  // namespace
}  // namespace canopy
