#ifndef CANOPY__ROOMS__ROOM_MODEL_HPP_
#define CANOPY__ROOMS__ROOM_MODEL_HPP_

/**
 * @file room_model.hpp
 * @brief The map's rooms kept across re-segmentation: their ids, names and types, and which room
 *        each cell is in.
 */

#include <Eigen/Core>
#include <opencv2/core.hpp>
#include <string>
#include <string_view>
#include <vector>

#include "canopy/map/grid.hpp"
#include "canopy/rooms/room_segmentation.hpp"
#include "canopy/rooms/room_typing.hpp"
#include "canopy/rooms/room_uses.hpp"

namespace canopy
{

class ObjectMap;

/// A room as canopy keeps it: what it is called and typed as, and its region on the current map.
struct Room
{
    std::string id;                     ///< "R3"; stays with the room as the map grows.
    std::string name;                   ///< "room C", or an operator's name.
    std::string type;                   ///< A room type of the table, or empty.
    double      type_confidence = 0.0;  ///< How sure whatever typed it was, 0 to 1.
    TypeSource  type_source     = TypeSource::kNone;
    bool        checked         = false;  ///< An operator reviewed it in a map editor.
    RoomOutline drawn;                    ///< Its outline as an operator drew it; empty when the
                                          ///< walls alone shape it.
    Region region;                        ///< Its region in the latest segmentation.
};

/// What survives about a room; its geometry is re-segmented from the map on load.
struct RoomRecord
{
    std::string id;    ///< "R3".
    std::string name;  ///< "room C", or an operator's name.
    std::string type;
    double      type_confidence = 0.0;
    TypeSource  type_source     = TypeSource::kNone;
    double      x               = 0.0;  ///< A point inside the room, to find it again, m.
    double      y               = 0.0;
    bool        checked         = false;  ///< An operator reviewed it; carried for tools.
    RoomOutline drawn;                    ///< As Room::drawn; it shapes the room again on load.
    /// Its outline when saved, for tools: loading re-segments the map instead.
    RoomOutline outline;
};

/**
 * @class RoomModel
 * @brief The rooms of the map and the room label of every cell, kept across re-segmentation.
 * @details A region that continues one of the previous segmentation's keeps that room's id, name
 * and type; a new region gets the next id and an alias people can say ("room D"). A room an
 * operator drew keeps the outline, and is the region that fills it.
 */
class RoomModel
{
public:
    /**
     * @brief Segments the walls-only map into rooms, carrying each room over to the region that
     *        continues it.
     *
     * @param walls_only CV_8U Cell values with the furniture taken out.
     * @param geometry   Placement of @p walls_only.
     * @param params     Segmentation thresholds.
     */
    void resegment(
        const cv::Mat& walls_only, const GridGeometry& geometry,
        const RoomSegmentationParams& params);

    /**
     * @brief Parts each open room that is two by what stands in it, such as a kitchen that opens
     * onto the living room, and joins those that no longer are.
     * @details The parts are rooms like any other, of one open space, and stay parted in every
     * later segmentation. A room an operator typed, checked or drew is left as it is.
     *
     * @param walls_only As for resegment(), which this calls when a line changed.
     * @param things     What stands in the building.
     * @param yaw        The walls' yaw, rad.
     * @return Whether any room was parted or joined.
     */
    bool partByUse(
        const cv::Mat& walls_only, const GridGeometry& geometry,
        const RoomSegmentationParams& params, const std::vector<Furnishing>& things, double yaw,
        const RoomTypeTable& table, const RoomUseParams& uses);

    /// The lines that part rooms by their use.
    [[nodiscard]] const std::vector<RoomCut>& cuts() const { return cuts_; }

    /// Takes what shaped a saved world's rooms beside its walls, the lines and the rooms among
    /// @p records an operator drew, in place of the rooms there are; for the next resegment().
    void restoreShapes(std::vector<RoomCut> cuts, const std::vector<RoomRecord>& records);

    /// Carries the room labels onto a grown or shifted grid, nearest cell.
    void resample(const GridGeometry& geometry);

    /// Ids handed to new rooms start at @p next_room or later, so none repeats a saved one.
    void reserveIds(int next_room);

    /// Takes the names and types saved with a world onto the rooms that now contain their points.
    /// Drawn rooms are left out of it: restoreShapes() brought them whole.
    void applyRecords(const std::vector<RoomRecord>& records);

    /// The rooms as saved: names, types and a point inside each.
    [[nodiscard]] std::vector<RoomRecord> records() const;

    /**
     * @brief Types the rooms from the confirmed objects in them, where those settle it.
     *
     * @param objects The object map.
     * @param table   Room types and their objects; an empty table types nothing.
     * @param settled Confidence from which the objects' type replaces a describer's.
     * @return Whether any room's type or confidence changed.
     */
    bool typeFromObjects(const ObjectMap& objects, const RoomTypeTable& table, double settled);

    /**
     * @brief Takes a describer's type for a room, unless an operator typed it.
     * @return Whether the room's type changed; "other" and an empty type change nothing.
     */
    bool takeDescription(std::string_view id, std::string_view type, double confidence);

    /// The room label of the cell at (@p x, @p y), or of the nearest room within 1.5 m; 0 for none.
    [[nodiscard]] int labelAt(double x, double y) const;

    /// A number the rooms of one open space share, those with no door between them, at (@p x, @p y)
    /// as labelAt() places it; 0 outside every room.
    [[nodiscard]] int openSpaceAt(double x, double y) const;

    /**
     * @brief Whether who stands at @p spot faces @p thing with no wall in between.
     * @details Floor of some room, bare or under furniture, lies all the way to it, the last of it
     * in the open space the thing stands in: one at a wall is not faced from next door, and one in
     * a closet is faced through the closet's door. Nothing is in between while no room is known.
     *
     * @param spot      Map frame, m.
     * @param thing     Its footprint.
     * @param seen_from Where it was seen from: one whose middle is mapped in a wall hangs on that
     *                  side of it. Its own middle when nobody knows.
     */
    [[nodiscard]] bool faces(
        const Eigen::Vector2d& spot, const Footprint& thing, const Eigen::Vector2d& seen_from) const;

    /// The room with region label @p label, or nullptr.
    [[nodiscard]] const Room* byLabel(int label) const;

    /// The room whose id, name or type is @p text, whatever its case, or nullptr.
    [[nodiscard]] const Room* byText(std::string_view text) const;

    /// A point inside @p room: its centroid, or its first cell when a bent room leaves it outside.
    [[nodiscard]] Eigen::Vector2d pointIn(const Room& room) const;

    [[nodiscard]] const std::vector<Room>& rooms() const { return rooms_; }

    /// CV_32S room labels on the latest map, 0 outside every room; empty before the first.
    [[nodiscard]] const cv::Mat& labels() const { return labels_; }

    /// The number the next new room's id takes.
    [[nodiscard]] int nextRoom() const { return next_room_; }

    /// @return Moves with every change to the rooms, so a reader that keeps a copy knows when the
    ///         copy is behind.
    [[nodiscard]] std::uint64_t version() const { return version_; }

private:
    /// The open space @p thing stands in, or hangs in by where it was @p seen_from; 0 for none.
    [[nodiscard]] int spaceOf(const Footprint& thing, const Eigen::Vector2d& seen_from) const;

    /// The rooms somebody drew: those on the map, then those beyond_ it.
    [[nodiscard]] std::vector<Room> drawnRooms() const;
    /// Whether an operator typed, checked or drew @p room, so that nothing parts or joins it.
    [[nodiscard]] static bool isSettled(const Room& room);

    std::vector<Room>    rooms_;   // rooms_[i] has region label i + 1.
    std::vector<Room>    beyond_;  // Drawn, with no free floor inside on this map yet.
    std::vector<RoomCut> cuts_;
    std::vector<int>     spaces_;  // The lowest region label of each room's open space.
    cv::Mat              labels_;
    GridGeometry         geometry_;
    int                  next_room_ = 1;
    std::uint64_t        version_   = 0;
};

}  // namespace canopy

#endif  // CANOPY__ROOMS__ROOM_MODEL_HPP_
