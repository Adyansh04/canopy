/**
 * @file test_room_model.cpp
 * @brief Rooms keep their identity across re-segmentation, and are found by place, label or name.
 */

#include <gmock/gmock.h>

#include <opencv2/imgcodecs.hpp>
#include <string>

#include "canopy/objects/object_map.hpp"
#include "canopy/rooms/room_model.hpp"

namespace canopy
{
namespace
{

cv::Mat apartment()
{
    const cv::Mat image =
        cv::imread(std::string(CANOPY_TEST_MAPS) + "/apartment.pgm", cv::IMREAD_GRAYSCALE);
    cv::Mat cells(image.size(), CV_8UC1, cv::Scalar(kUnknown));
    cells.setTo(kFree, image >= 250);
    cells.setTo(kOccupied, image <= 50);
    cv::flip(cells, cells, 0);
    return cells;
}

class RoomModelTest : public testing::Test
{
protected:
    void SetUp() override
    {
        cells_    = apartment();
        geometry_ = { 0.05, 0.0, 0.0, cells_.cols, cells_.rows };
        model_.resegment(cells_, geometry_, {});
        ASSERT_GE(model_.rooms().size(), 3U);
    }

    cv::Mat      cells_;
    GridGeometry geometry_;
    RoomModel    model_;
};

TEST_F(RoomModelTest, KeepsEachRoomsIdAcrossResegmentation)
{
    const std::vector<Room> before = model_.rooms();
    const int               next   = model_.nextRoom();
    model_.resegment(cells_, geometry_, {});
    ASSERT_EQ(model_.rooms().size(), before.size());
    for (std::size_t i = 0; i < before.size(); ++i)
    {
        EXPECT_EQ(model_.rooms()[i].id, before[i].id);
        EXPECT_EQ(model_.rooms()[i].name, before[i].name);
    }
    EXPECT_EQ(model_.nextRoom(), next);
    EXPECT_EQ(model_.rooms().front().id, "R1");
    EXPECT_EQ(model_.rooms().front().name, "room A");
}

TEST_F(RoomModelTest, FindsARoomByPlaceLabelAndName)
{
    for (const Room& room : model_.rooms())
    {
        const Eigen::Vector2d inside = model_.pointIn(room);
        EXPECT_EQ(model_.labelAt(inside.x(), inside.y()), room.region.label) << room.id;
        EXPECT_EQ(model_.byLabel(room.region.label), &room);
    }
    const Room& first = model_.rooms().front();
    EXPECT_EQ(model_.byText("r1"), &first);
    EXPECT_EQ(model_.byText("ROOM A"), &first);
    EXPECT_EQ(model_.byText("no such room"), nullptr);
    EXPECT_EQ(model_.byLabel(0), nullptr);
}

TEST_F(RoomModelTest, TakesADescribersTypeUnlessAnOperatorTypedTheRoom)
{
    EXPECT_TRUE(model_.takeDescription("R1", "kitchen", 0.9));
    EXPECT_EQ(model_.rooms().front().type, "kitchen");
    EXPECT_EQ(model_.rooms().front().type_source, TypeSource::kDescriber);
    EXPECT_FALSE(model_.takeDescription("R1", "other", 0.9));
    EXPECT_FALSE(model_.takeDescription("R1", "", 0.9));

    std::vector<RoomRecord> records = model_.records();
    records.front().type            = "office";
    records.front().type_source     = TypeSource::kOperator;
    model_.applyRecords(records);
    EXPECT_FALSE(model_.takeDescription("R1", "kitchen", 0.9));
    EXPECT_EQ(model_.rooms().front().type, "office");
}

TEST_F(RoomModelTest, ASavedWorldsNamesAndTypesComeBack)
{
    EXPECT_TRUE(model_.takeDescription("R2", "bedroom", 0.7));
    std::vector<RoomRecord> saved = model_.records();
    saved.front().name            = "the den";
    const int next                = model_.nextRoom();

    RoomModel restored;
    restored.reserveIds(next);
    restored.resegment(cells_, geometry_, {});
    restored.applyRecords(saved);
    ASSERT_EQ(restored.rooms().size(), model_.rooms().size());
    EXPECT_EQ(restored.rooms().front().name, "the den");
    EXPECT_EQ(restored.byText("R2")->type, "bedroom");
    EXPECT_GE(restored.nextRoom(), next);
}

TEST_F(RoomModelTest, AnEmptyTableTypesNothing)
{
    const ObjectMap objects;
    EXPECT_FALSE(model_.typeFromObjects(objects, RoomTypeTable{}, 0.8));
}

}  // namespace
}  // namespace canopy
