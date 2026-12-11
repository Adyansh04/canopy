#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <memory>
#include <string>

#include "canopy/registry/params.hpp"
#include "canopy/registry/registry.hpp"

namespace canopy
{
namespace
{

using ::testing::ElementsAre;
using ::testing::HasSubstr;

Params cameraParams()
{
    return Params(
        "source.head_camera",
        { { "type", std::string("camera_masks") },
          { "credits_coverage", true },
          { "max_depth_m", std::int64_t{ 4 } },
          { "colour_topic", std::string("head/color") } });
}

TEST(Params, ReadsValuesAndTheirFallbacks)
{
    const Params params = cameraParams();
    EXPECT_EQ(params.require<std::string>("type"), "camera_masks");
    EXPECT_TRUE(params.get("credits_coverage", false));
    EXPECT_DOUBLE_EQ(params.get("max_depth_m", 2.5), 4.0);  // An integer where a double is asked.
    EXPECT_DOUBLE_EQ(params.get("min_depth_m", 0.25), 0.25);
}

TEST(Params, ListsWhatNothingReadAsTypos)
{
    const Params params = cameraParams();
    static_cast<void>(params.require<std::string>("type"));
    static_cast<void>(params.get("credits_coverage", true));
    static_cast<void>(params.get("max_depth_m", 4.5));
    EXPECT_THAT(params.unread(), ElementsAre("colour_topic"));
}

TEST(Params, RefusesAMissingOrMistypedValue)
{
    const Params params = cameraParams();
    try
    {
        static_cast<void>(params.require<std::string>("color_topic"));
        FAIL() << "a missing value was taken";
    }
    catch (const ConfigError& error)
    {
        EXPECT_THAT(error.what(), HasSubstr("source.head_camera.color_topic is required"));
    }
    EXPECT_THROW(static_cast<void>(params.get("type", 1.0)), ConfigError);
}

struct Source
{
    virtual ~Source()                               = default;
    [[nodiscard]] virtual std::string topic() const = 0;
};

class Lidar : public Source
{
public:
    explicit Lidar(std::string topic)
      : topic_(std::move(topic))
    {}
    [[nodiscard]] std::string topic() const override { return topic_; }

private:
    std::string topic_;
};

TEST(Registry, MakesARegisteredTypeFromItsParameters)
{
    Registry<Source> registry;
    registry.add("scan_view", [](const Params& params) {
        return std::make_unique<Lidar>(params.require<std::string>("topic"));
    });
    const Params params("source.lidar", { { "topic", std::string("/livox/lidar") } });
    EXPECT_EQ(registry.make("scan_view", params)->topic(), "/livox/lidar");
    EXPECT_THAT(registry.types(), ElementsAre("scan_view"));
}

TEST(Registry, RefusesAnUnknownTypeNamingTheKnownOnes)
{
    Registry<Source> registry;
    registry.add("scan_view", [](const Params&) { return std::make_unique<Lidar>(""); });
    const Params params("source.lidar", {});
    try
    {
        static_cast<void>(registry.make("scan", params));
        FAIL() << "an unknown type was made";
    }
    catch (const ConfigError& error)
    {
        EXPECT_THAT(
            error.what(),
            HasSubstr("source.lidar.type 'scan' is unknown; known: scan_view"));
    }
    EXPECT_THROW(registry.add("scan_view", [](const Params&) { return nullptr; }), ConfigError);
}

}  // namespace
}  // namespace canopy
