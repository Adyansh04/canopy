/**
 * @file test_view_store.cpp
 * @brief Saved views on disk: kept under a limit, forgotten for good, and chosen from.
 */

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <numbers>
#include <string>
#include <vector>

#include "canopy/store/view_store.hpp"
#include "object_scene.hpp"

namespace canopy
{
namespace
{

using ::testing::ElementsAre;
using ::testing::IsEmpty;
using ::testing::SizeIs;

constexpr std::uint64_t kRoomy = 1ULL << 30U;

class SavedViews : public ::testing::Test
{
protected:
    void SetUp() override
    {
        directory_ = std::filesystem::temp_directory_path() /
                     ("canopy_views_" +
                      std::string(::testing::UnitTest::GetInstance()->current_test_info()->name()));
        std::filesystem::remove_all(directory_);
    }

    void TearDown() override { std::filesystem::remove_all(directory_); }

    /// A view from (@p x, 0) at @p stamp_s, looking @p yaw round.
    [[nodiscard]] SavedView view(double stamp_s, double x = 0.0, double yaw = 0.0) const
    {
        SavedView made;
        made.stamp_s         = stamp_s;
        made.camera          = "head";
        made.shows           = { { 0, 0, 10 } };
        made.intrinsics      = camera_.intrinsics;
        made.map_from_camera = camera_.pose(x, 0.0, yaw);
        return made;
    }

    /// Puts a picture whose every pixel tells its stamp into @p store.
    static std::string keep(ViewStore& store, const SavedView& view)
    {
        const cv::Mat colour(48, 64, CV_8UC3, cv::Scalar(10, 20, static_cast<int>(view.stamp_s)));
        cv::Mat       depth(48, 64, CV_16UC1);
        // Unlike a flat picture, a real one does not pack to nothing.
        cv::randu(depth, 500, 4000);
        return store.add(view, colour, depth);
    }

    [[nodiscard]] std::size_t files() const
    {
        return static_cast<std::size_t>(std::distance(
            std::filesystem::directory_iterator(directory_),
            std::filesystem::directory_iterator()));
    }

    static std::vector<double> stampsOf(const ViewStore& store)
    {
        std::vector<double> stamps;
        for (const SavedView& view : store.views())
        {
            stamps.push_back(view.stamp_s);
        }
        return stamps;
    }

    Camera                camera_;
    std::filesystem::path directory_;
};

TEST_F(SavedViews, ComeBackAsTheyWereSaved)
{
    SavedView kept = view(100.25, 1.5, 0.7);
    kept.shows     = { { -3, 0, 7 }, { 12, -1, 2 } };
    kept.robot     = "a";
    {
        ViewStore store(directory_, kRoomy);
        ASSERT_EQ(keep(store, kept), "");
    }
    ViewStore store(directory_, kRoomy);
    ASSERT_EQ(store.open(1000.0), "");
    ASSERT_EQ(store.views().size(), 1U);
    const SavedView back = store.views()[0];
    EXPECT_EQ(back.id, "100250_head");
    EXPECT_NEAR(back.stamp_s, 1100.25, 1e-6) << "carried to this session's clock";
    EXPECT_EQ(back.shows, kept.shows);
    EXPECT_EQ(back.robot, "a");
    EXPECT_EQ(back.intrinsics.width, kept.intrinsics.width);
    EXPECT_NEAR(back.intrinsics.fx, kept.intrinsics.fx, 1e-3);
    EXPECT_TRUE(back.map_from_camera.isApprox(kept.map_from_camera, 1e-4));
    EXPECT_GT(store.picture(back.id).size(), 100U);
    const cv::Mat depth = store.depth(back.id);
    EXPECT_EQ(depth.type(), CV_16UC1);
    EXPECT_EQ(depth.size(), cv::Size(64, 48));
    EXPECT_EQ(store.bytes(), back.bytes);
}

TEST_F(SavedViews, TheOldestGoWhenTheLimitIsReached)
{
    ViewStore probe(directory_, kRoomy);
    ASSERT_EQ(keep(probe, view(1.0)), "");
    const std::uint64_t one = probe.bytes();
    std::filesystem::remove_all(directory_);

    ViewStore store(directory_, (3 * one) + (one / 2));
    for (const double stamp : { 1.0, 2.0, 3.0, 4.0, 5.0 })
    {
        ASSERT_EQ(keep(store, view(stamp)), "");
    }
    EXPECT_THAT(stampsOf(store), ElementsAre(3.0, 4.0, 5.0));
    EXPECT_LE(store.bytes(), (3 * one) + (one / 2));
    EXPECT_EQ(files(), 7U) << "two files each, and the index";
    EXPECT_THAT(store.picture("1000_head"), IsEmpty());
    // The index on disk agrees.
    ViewStore again(directory_, kRoomy);
    ASSERT_EQ(again.open(0.0), "");
    EXPECT_THAT(stampsOf(again), ElementsAre(3.0, 4.0, 5.0));
}

TEST_F(SavedViews, WhatIsForgottenLeavesNothing)
{
    ViewStore store(directory_, kRoomy);
    for (const double stamp : { 1.0, 2.0, 3.0 })
    {
        ASSERT_EQ(keep(store, view(stamp)), "");
    }
    EXPECT_EQ(store.forget([](const SavedView& view) { return view.stamp_s < 2.5; }), 2U);
    EXPECT_THAT(stampsOf(store), ElementsAre(3.0));
    EXPECT_EQ(files(), 3U);
    {
        std::ifstream     index(directory_ / "views.csv");
        const std::string text{ std::istreambuf_iterator<char>(index),
                                std::istreambuf_iterator<char>() };
        EXPECT_EQ(text.find("1000_head"), std::string::npos);
    }
    EXPECT_EQ(store.forget([](const SavedView&) { return true; }), 1U);
    EXPECT_EQ(store.bytes(), 0U);
    EXPECT_EQ(files(), 1U);
}

TEST_F(SavedViews, ClearedNoFileIsLeftThatAnIndexDoesNotName)
{
    ViewStore store(directory_, kRoomy);
    EXPECT_EQ(store.clear(), 0U);  // There is no folder yet.
    ASSERT_EQ(keep(store, view(1.0)), "");
    std::ofstream(directory_ / "views.csv") << "of another form\n";
    ViewStore later(directory_, kRoomy);
    EXPECT_NE(later.open(0.0), "");
    EXPECT_EQ(files(), 3U);  // Not canopy's to judge, until somebody wants all gone.
    EXPECT_EQ(later.clear(), 0U);
    EXPECT_EQ(files(), 1U);
    ASSERT_EQ(keep(later, view(2.0)), "");
    EXPECT_EQ(later.clear(), 1U);
    EXPECT_EQ(later.bytes(), 0U);
    EXPECT_EQ(files(), 1U);
}

TEST_F(SavedViews, ACrashLeavesNoHalfView)
{
    {
        ViewStore store(directory_, kRoomy);
        for (const double stamp : { 1.0, 2.0, 3.0 })
        {
            ASSERT_EQ(keep(store, view(stamp)), "");
        }
    }
    std::filesystem::remove(directory_ / "2000_head.png");
    std::ofstream(directory_ / "9000_head.jpg.tmp") << "half a picture";
    std::ofstream(directory_ / "views.csv", std::ios::app) << "4000_head,4.0,hea";
    ViewStore store(directory_, kRoomy);
    ASSERT_EQ(store.open(0.0), "");
    EXPECT_THAT(stampsOf(store), ElementsAre(1.0, 3.0));
    EXPECT_EQ(files(), 5U);
}

TEST_F(SavedViews, LateAndRepeatedFramesKeepTheOrder)
{
    ViewStore store(directory_, kRoomy);
    for (const double stamp : { 2.0, 1.0, 3.0, 2.0 })
    {
        ASSERT_EQ(keep(store, view(stamp)), "");
    }
    EXPECT_THAT(stampsOf(store), ElementsAre(1.0, 2.0, 3.0));
    EXPECT_EQ(files(), 7U);
    // No file is read by a name that is no view's.
    EXPECT_THAT(store.picture("../views"), IsEmpty());
    EXPECT_NE(store.add(view(5.0), cv::Mat(), cv::Mat()), "");
}

TEST_F(SavedViews, OfOneOutlookOnlyTheNewestIsSearched)
{
    const std::vector<SavedView> views{ view(1.0, 0.0),
                                        view(2.0, 4.0),
                                        view(3.0, 0.1),
                                        view(4.0, 0.1, 1.5),
                                        view(5.0, 4.1) };
    EXPECT_THAT(viewsToSearch(views, {}, 10), ElementsAre(4U, 3U, 2U));
    EXPECT_THAT(viewsToSearch(views, {}, 2), ElementsAre(4U, 3U));
    const ViewFilter early{ .in_place = {}, .from_s = 1.5, .to_s = 3.5 };
    EXPECT_THAT(viewsToSearch(views, early, 10), ElementsAre(2U, 1U));
    const ViewFilter elsewhere{ .in_place = [](double x, double) { return x > 3.0; } };
    EXPECT_THAT(viewsToSearch(views, elsewhere, 10), IsEmpty());
}

TEST_F(SavedViews, TheFewViewsSearchedAreSpreadOverTheBuilding)
{
    // A walk of 39 m with a picture at every metre: the last five would all be from its end.
    std::vector<SavedView> views;
    views.reserve(40);
    for (int metre = 0; metre < 40; ++metre)
    {
        views.push_back(view(metre, metre));
    }
    const std::vector<std::size_t> searched = viewsToSearch(views, {}, 5);
    ASSERT_THAT(searched, SizeIs(5));
    EXPECT_EQ(searched.front(), 39U);
    EXPECT_EQ(searched.back(), 0U);
    for (std::size_t i = 1; i < searched.size(); ++i)
    {
        EXPECT_LE(searched[i - 1] - searched[i], 11U);
        EXPECT_GE(searched[i - 1] - searched[i], 8U);
    }
}

TEST_F(SavedViews, TheBestViewShowsAThingWholeAndNear)
{
    // A mug on a table 1.2 m ahead of the first camera along y.
    camera_.pitch = 0.45;
    const Footprint mug{ { 0.0, 1.2 }, { 0.1, 0.1 }, 0.0 };
    const double    ahead = std::numbers::pi / 2.0;
    const auto      near  = boxInView(view(1.0, 0.0, ahead), mug, 0.75, 0.87);
    ASSERT_TRUE(near);
    EXPECT_NEAR(near->area.x + (0.5 * near->area.width), camera_.intrinsics.cx, 5.0);
    EXPECT_FALSE(boxInView(view(1.0, 0.0, -ahead), mug, 0.75, 0.87)) << "behind the camera";
    EXPECT_FALSE(boxInView(view(1.0, 3.0, ahead), mug, 0.75, 0.87)) << "outside the picture";

    const std::vector<SavedView> views{ view(1.0, 0.8, ahead),
                                        view(2.0, 0.0, ahead),
                                        view(3.0, 6.0) };
    const auto                   any  = [](const SavedView&) { return true; };
    const auto                   best = bestViewOf(views, {}, mug, 0.75, 0.87, any);
    ASSERT_TRUE(best);
    EXPECT_EQ(best->first, 1U);
    // Something stands before it there: the next best.
    const auto hidden = [](const SavedView& view) { return view.stamp_s != 2.0; };
    const auto next   = bestViewOf(views, {}, mug, 0.75, 0.87, hidden);
    ASSERT_TRUE(next);
    EXPECT_EQ(next->first, 0U);
    EXPECT_FALSE(bestViewOf(views, { .in_place = {}, .from_s = 2.5 }, mug, 0.75, 0.87, any));
}

TEST_F(SavedViews, AViewIsOfThePlacesItShowsAGoodPartOf)
{
    // Nine pixels in ten of it lie in the west, one in the east; a row further off shows nothing.
    SavedView shown = view(1.0);
    shown.shows     = { { 0, 0, 60 }, { 1, 0, 31 }, { 8, 2, 9 } };
    const auto in   = [&](double low, double high) {
        const ViewFilter filter{ .in_place = [=](double x, double) { return x > low && x < high; } };
        return filter.passes(shown);
    };
    EXPECT_TRUE(in(-1.0, 2.0));
    EXPECT_FALSE(in(3.0, 9.0)) << "a glimpse through a door";
    EXPECT_FALSE(in(20.0, 30.0));
    EXPECT_TRUE(ViewFilter{}.passes(shown));

    // What the depth of a camera on the floor plan's edge shows, all of it ahead.
    const std::vector<float>     flat(static_cast<std::size_t>(64 * 48), 2.0F);
    const DepthImage             depth{ flat.data(), 64, 48, 64 };
    const Intrinsics             k{ 32.0, 32.0, 32.0, 24.0, 64, 48 };
    const std::vector<ShownCell> cells = cellsShown(depth, k, camera_.pose(0.0, 0.0, 0.0));
    int                          all   = 0;
    for (const ShownCell& cell : cells)
    {
        EXPECT_GE(cell.x, 0);
        all += cell.samples;
    }
    EXPECT_EQ(all, 16 * 9);
}

TEST_F(SavedViews, AnotherSessionsInstantOverwritesNothing)
{
    {
        ViewStore store(directory_, kRoomy);
        ASSERT_EQ(keep(store, view(5.0)), "");
    }
    // A simulator's clock starts at zero again.
    ViewStore store(directory_, kRoomy);
    ASSERT_EQ(store.open(-100.0), "");
    ASSERT_EQ(keep(store, view(5.0)), "");
    EXPECT_THAT(stampsOf(store), ElementsAre(-95.0, 5.0));
    EXPECT_FALSE(store.picture("5000_head").empty());
    EXPECT_FALSE(store.picture("5000_head_2").empty());
    // The same instant of this session still takes the first one's place.
    ASSERT_EQ(keep(store, view(5.0)), "");
    EXPECT_THAT(stampsOf(store), ElementsAre(-95.0, 5.0));
}

}  // namespace
}  // namespace canopy
