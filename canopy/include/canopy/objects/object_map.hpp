#ifndef CANOPY__OBJECTS__OBJECT_MAP_HPP_
#define CANOPY__OBJECTS__OBJECT_MAP_HPP_

/**
 * @file object_map.hpp
 * @brief Objects fused from detector masks and depth, in the map frame.
 *
 * Each mask is lifted to 3D, voxelised and cut to its largest connected cluster, then matched
 * to the mapped objects near it on geometric overlap and on what it was called (label votes, or
 * embeddings when both sides have them). A same-label detection a few decimetres off still
 * matches, since the map drifts by that much between visits. Overlap is measured from the
 * detection's side, so a mug on a table is not swallowed by the table. Whether an object is
 * still there is a belief (ExistenceBelief): detections raise it, views that see through its place
 * lower it, and time wears it down by its label's lifetime; below a threshold it is stale, then
 * removed. After ConceptGraphs and DynaMem.
 *
 * @see ConceptGraphs: https://github.com/concept-graphs/concept-graphs
 * @see DynaMem: https://github.com/hello-robot/stretch_ai
 */

#include <Eigen/Geometry>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <deque>
#include <functional>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "canopy/map/coverage_map.hpp"
#include "canopy/objects/existence_belief.hpp"
#include "canopy/objects/expected_place.hpp"
#include "canopy/objects/frame_alignment.hpp"
#include "canopy/observations/camera_lift.hpp"
#include "canopy/observations/colour_signature.hpp"
#include "canopy/observations/observation.hpp"

namespace canopy
{

/// How long objects stay put, and how unsure the map may get before it lets them go.
struct ExistenceParams
{
    double stale_below         = 0.3;       ///< Below this belief an object is stale.
    double remove_below        = 0.05;      ///< Below this it is removed.
    double staying_share       = 0.35;      ///< Of all things, those that nobody ever moves.
    double default_mean_life_s = 259200.0;  ///< A label's lifetime unless listed, s (72 h).
    /// Lifetimes by label, as two lists of one length: a cup moves within hours, a table rarely.
    std::vector<std::string> labels;
    std::vector<double>      mean_life_s;  ///< s.

    /// The prior for an object called @p label.
    [[nodiscard]] SurvivalPrior priorFor(std::string_view label) const;
};

struct ObjectMapParams
{
    double voxel           = 0.04;  ///< Voxel edge, m.
    double min_depth       = 0.25;  ///< Mask pixels nearer than this are ignored, m.
    double max_depth       = 4.5;   ///< And farther than this: depth is too coarse there, m.
    double floor_cut       = 0.03;  ///< Points this low are floor bleeding into a mask, m.
    int    max_points      = 4000;  ///< Mask pixels lifted per detection, evenly subsampled.
    int    min_voxels      = 4;     ///< Smaller clusters are noise.
    double min_score       = 0.30;  ///< Weaker detections never start an object.
    double match_radius    = 1.5;   ///< Only objects this close are candidates, m.
    double min_match       = 0.55;  ///< Association score to join an object.
    double strong_overlap  = 0.60;  ///< Overlap that joins whatever the label says...
    double strong_share    = 0.20;  ///< ...if the mask is not a sliver of the object.
    double geometry_weight = 0.6;
    double semantic_weight = 0.4;
    double min_geometric   = 0.15;  ///< Least geometric agreement a label or embedding joins.
    double embedding_floor = 0.5;   ///< Embedding cosine from which it counts towards a match...
    double embedding_span  = 0.4;   ///< ...in full this much higher.
    double clipped_view    = 0.4;   ///< Best-view score of a mask the frame edge cuts, as a share.
    double position_tolerance = 0.35;  ///< Same label, this near the box: localisation drift, m.
    double merge_distance     = 1.5;   ///< Merge pass: centres this close are compared, m.
    double merge_overlap      = 0.5;   ///< And merged above this overlap, either way round.
    double kin_similarity     = 0.85;  ///< Embedding cosine that stands in for a shared label.
    double merge_gap          = 0.10;  ///< Same label, boxes this close: sides of one object, m.
    double support_merge_gap  = 1.0;   ///< For tables and shelves, seen as legs and ends, m.
    double top_layer_share    = 0.2;   ///< Of the densest layer's voxels, the top layer has this...
    double top_clutter_height = 0.3;   ///< ...among those this far below the highest voxel, m.
    double max_merged_extent  = 3.5;   ///< The support gap joins nothing longer, m.
    double housekeeping_period_s = 5.0;  ///< Between merging and pruning passes, s.
    ExistenceParams existence;
    int             max_voxels = 20000;  ///< Per object; big furniture is thinned beyond it.
    int    min_observations    = 2;      ///< Fewer, this long after the first: a fragment, dropped.
    double confirm_s           = 120.0;  ///< Unconfirmed this long after the first: dropped, s.
    double sighting_gap_s      = 0.05;   ///< Detections closer in time are one sighting, s.
    double box_trim            = 0.02;   ///< Share of footprint points left off each box side.
    double turned_area_ratio   = 0.7;    ///< A box leaves the walls only this much tighter.
    double miss_margin         = 0.30;   ///< Depth this far behind an object sees through it, m;
                                         ///< less for small objects, down to one voxel.
    double miss_range = 3.5;  ///< Farther from the camera, an object collects no miss, m.
    /// How far a view taken while moving may be turned from its pose: it shows an object gone only
    /// where every pixel this far around sees through, rad.
    double moving_pose_error_rad = 0.02;
    /// The same for a view from standstill, rad: a small object far away is a few pixels wide, and
    /// the robot's pose is not exact to that. 0 takes such a view's pose as exact.
    double still_pose_error_rad = 0.0;
    /// A camera shows an object gone at most this often, s: the frames of one stop are one look,
    /// repeated, and the belief takes each update as independent.
    double view_absence_gap_s = 1.0;
    /// A LiDAR shows an object gone at most this often, s: its scans are one look, repeated.
    double scan_absence_gap_s = 1.0;
    double scan_bin_rad       = 0.0175;  ///< Directions a scan's rays are binned by, rad.
    double support_below  = 0.08;    ///< A bottom this far below a support's top rests on it, m...
    double support_above  = 0.10;    ///< ...and this far above it, m...
    double support_margin = 0.05;    ///< ...within this of its sides, m.
    double move_distance  = 0.5;     ///< A box moving this far, clear of its old place, moved, m.
    double relink_s       = 3600.0;  ///< How far apart, s, going missing and a new kin may link.
    /// Looks through an object's place since it was last detected that take it for gone, so that a
    /// kin found elsewhere may be it, moved; a stale belief takes it for gone after fewer.
    int relink_misses = 2;
    /// A new object is one gone missing only when that explains all of them better than any other
    /// story, by this much moving in all, m; else it is one of those it may be.
    double move_margin_m = 2.5;
    /// While a like object of the same open space has not been looked at since a new one was first
    /// seen, it may be that one: the verdict waits for a look at it, this long at most, s.
    double move_settle_s = 90.0;
    int    max_events    = 2000;  ///< History kept; the oldest go first.
    /// What is seen this near a hand that holds an object is that object, if its label or
    /// embedding agrees, m; half as near, whatever it is taken for. So is what a hand has picked,
    /// and a top half as near beside it is what it puts an object down on.
    double held_reach_m = 0.30;
    /// Where an object may be that no camera has shown there since.
    ExpectationParams expectation;
    /// When the things of a frame show that the pose it was taken with is off.
    AlignmentParams alignment;

    /// The robot's own body in its base frame: points inside are dropped, so a camera that sees a
    /// leg or an arm maps nothing there. Empty (the default) keeps every point.
    Eigen::AlignedBox3d self_box;

    /// Labels whose tops hold other objects, alone or as a label's last words: "desk" stands for
    /// an "office desk" too. The node adds each one's other words from the room table's synonyms.
    std::vector<std::string> support_labels{ "table",    "desk",      "counter",    "countertop",
                                             "shelf",    "bookshelf", "nightstand", "cabinet",
                                             "dresser",  "sideboard", "vanity",     "workbench",
                                             "tv stand", "tv unit" };
};

/// An object's pixels in a camera frame: a region of interest and its mask.
struct ObjectSilhouette
{
    int                       x      = 0;
    int                       y      = 0;
    int                       width  = 0;
    int                       height = 0;
    std::vector<std::uint8_t> mask;  ///< width x height, row-major; non-zero where it shows.
};

enum class ObjectState : std::uint8_t
{
    kActive  = 0,
    kStale   = 1,
    kRemoved = 2,
};

/// Something that happened to a confirmed object, for questions such as where the mug was this
/// morning. Missing means looked at and not found, depth seeing through where it stood; a missed
/// detection alone is never an absence.
struct ObjectEvent
{
    enum class Kind : std::uint8_t
    {
        kAppeared,   ///< Confirmed here. `other`: one of its label that went missing first, which
                     ///< it may be.
        kMoved,      ///< Its box moved move_distance or more since the last event, clear of it.
        kMissing,    ///< Looked at and not found: stale.
        kSeenAgain,  ///< Found again after it went missing.
        kRemoved,    ///< Not found again and again, or cleaned up, as `detail` says.
        kMerged,     ///< Found to be part of `other`, which keeps its history from here.
        kPicked,     ///< Taken by a robot, `detail`, which holds it from here.
        kPlaced,     ///< Put down here by a robot, `detail`.
        kRodeAlong,  ///< `other`, which it stood on, was moved, and it is taken to be here with it.
        kTold,       ///< A person, `detail`, said it is here.
    };

    double          stamp = 0.0;  ///< s.
    int             id    = 0;
    Kind            kind  = Kind::kAppeared;
    std::string     label;
    Eigen::Vector2d at    = Eigen::Vector2d::Zero();  ///< Its footprint's centre then, map frame.
    int             other = 0;
    std::string     detail;
    /// Where it was before, for kMoved, kPlaced and kRodeAlong: its footprint's centre then, map
    /// frame.
    std::optional<Eigen::Vector2d> from;
    SourceId source = kNoSource;  ///< Whose observation made it happen; none for time.

    friend bool operator==(const ObjectEvent&, const ObjectEvent&) = default;
};

/// "appeared", "moved", "missing", "seen_again", "removed", "merged", "picked", "placed",
/// "rode_along", "told".
[[nodiscard]] std::string_view kindName(ObjectEvent::Kind kind);

/// The kind a name names, for loading.
[[nodiscard]] std::optional<ObjectEvent::Kind> kindNamed(std::string_view name);

/// How many counted sighting stamps an object keeps.
inline constexpr std::size_t kMaxSightingStamps = 16;

/**
 * @brief Whether a detection at @p stamp_s is a sighting of its own.
 *
 * Late, out-of-order keyframe masks count: only a counted sighting within @p gap_s on either side
 * makes it one instant with that one.
 *
 * @param[in] counted The stamps of the sightings counted so far, any order.
 */
[[nodiscard]] bool isNewSighting(std::span<const double> counted, double stamp_s, double gap_s);

/// Adds @p stamp_s to @p counted, keeping the newest kMaxSightingStamps in order.
void recordSighting(std::vector<double>& counted, double stamp_s);

/// An object's embedding. Two are equal when their bytes are: each snapshot compares those of all
/// objects, which number by number is most of its time.
struct Embedding : std::vector<float>
{
    using std::vector<float>::vector;

    friend bool operator==(const Embedding& a, const Embedding& b)
    {
        return a.size() == b.size() &&
               (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
    }
};

/// Embeddings of unlike views an object keeps.
inline constexpr std::size_t kMaxViews = 4;

/// What a still look at an object's place showed when no camera detected the object in it.
struct PlaceLook
{
    double stamp  = 0.0;   ///< When, s; 0 for no such look.
    float  shown  = 0.0F;  ///< The share of it that was in view: seen past, or something is there.
    float  hidden = 0.0F;  ///< The share that something nearer hid.
    int    behind = 0;     ///< The object that hid most of it, by id; 0 for none known.

    friend bool operator==(const PlaceLook&, const PlaceLook&) = default;
};

struct MappedObject
{
    int                          id              = 0;
    int                          embedding_count = 0;  ///< Views in the mean `embedding`.
    std::map<std::string, float> votes;
    std::string                  name;  ///< From the describer; empty until described.
    std::string                  caption;
    std::vector<std::string>     other_names;  ///< More words for it, from the describer.
    Embedding                    embedding;    ///< Running mean, re-normalised.
    /// Embeddings of the views of it that looked least alike: a mean blurs its sides together.
    std::vector<Embedding>         views;
    std::optional<ColourSignature> colour;  ///< Its colours in its best view.

    std::vector<std::uint64_t> voxels;                                ///< Sorted voxel keys.
    Eigen::Vector2d            box_centre = Eigen::Vector2d::Zero();  ///< Footprint, map frame.
    Eigen::Vector2d            seen_from  = Eigen::Vector2d::Zero();  ///< Base, first sighting.
    Eigen::Vector2d            box_size   = Eigen::Vector2d::Zero();  ///< Along the box axes, m.
    Eigen::Vector3d            centroid   = Eigen::Vector3d::Zero();
    double                     box_yaw    = 0.0;
    double                     z_min      = 0.0;
    double                     z_max      = 0.0;
    double                     top        = 0.0;  ///< Its top surface, below what stands on it.

    double          first_seen = 0.0;
    double          last_seen  = 0.0;
    ExistenceBelief existence;  ///< Whether it is still there.
    /// A mask of it stopped short of its image's upper edge: z_max is its own top, not merely
    /// as high as a camera looked.
    bool top_seen = false;
    /// A source has measured all of it as a box, whose faces are among its voxels: between the legs
    /// of a table they are air.
    bool whole = false;
    /// Seen at least once by a still sensor: frames taken while moving only seed candidates.
    bool        still_seen   = true;
    ObjectState state        = ObjectState::kActive;
    int         observations = 0;  ///< Sightings: instants, not the frames or cameras in one.
    int         support      = 0;  ///< Id of the object it rests on, 0 if none.
    /// Bit n set: source n has observed it since the world was loaded.
    std::uint32_t sources = 0;
    /// The source whose observation or view changed it in the fusion step under way.
    SourceId touched_by = kNoSource;
    /// The source of its latest sighting since the world was loaded; kNoSource before one.
    SourceId seen_by = kNoSource;
    /// Stamps of the latest counted sightings, oldest first, s: a mask that comes back late counts
    /// against these, not only against the newest.
    std::vector<double> sighting_stamps;
    /// Its best view so far, for crops and captions: mask area weighted towards the image centre.
    double best_view_score = 0.0;

    /// What an operator said it is, from a map editor; the votes keep counting underneath.
    std::string operator_label;
    /// An operator placed the box: the voxels no longer refit it.
    bool box_pinned = false;
    bool checked    = false;  ///< An operator reviewed it; carried for tools.
    /// An operator named it: the describer leaves its name and caption alone.
    bool operator_named = false;
    /// Why the clean-up removed it, for a person to judge; empty for anything else.
    std::string removed_by;

    /// The robot that holds it; empty for one that stands somewhere.
    std::string held_by;
    /// The places it may be at that no camera has shown it at since, at most one of them a guess.
    std::vector<ExpectedPlace> expected;
    /// What the task that picked it calls it, for a detector to look for until it is seen again.
    std::string words;
    /// The ids of missing objects it may be, likeliest first, while nothing tells which.
    std::vector<int> may_be;
    /// The look that showed most of its place since a camera last detected it.
    PlaceLook look;

    /// Where it last stood before it moved; nullptr for one that was never seen to.
    [[nodiscard]] const ExpectedPlace* cameFrom() const;

    /// The guess it stands here on, no camera having seen it here: where it is and its shape are a
    /// hand's word or what a moved table tells, until the next sighting gives both. nullptr once it
    /// has been seen.
    [[nodiscard]] const ExpectedPlace* guess() const
    {
        const auto found = std::ranges::find_if(expected, &ExpectedPlace::isGuess);
        return found == expected.end() ? nullptr : &*found;
    }

    /// Whether @p source has observed it since the world was loaded.
    [[nodiscard]] bool observedBy(SourceId source) const
    {
        return source < 32U && (sources & (1U << source)) != 0U;
    }

    /// Whether an operator has said anything about it; such an object keeps its id in a merge.
    [[nodiscard]] bool touchedByOperator() const
    {
        return !operator_label.empty() || operator_named || box_pinned || checked;
    }

    /// The operator's label, else the one with the most votes; empty without any.
    [[nodiscard]] const std::string& label() const;

    /// Share of all votes the leading label holds, 0..1; 1 for an operator's label.
    [[nodiscard]] float confidence() const;

    /// Since when it has stood where it does, as far as the map knows, s.
    [[nodiscard]] double standsSince() const;

    [[nodiscard]] double height() const { return z_max - z_min; }

    [[nodiscard]] Footprint box() const { return { box_centre, box_size, box_yaw }; }

    friend bool operator==(const MappedObject&, const MappedObject&) = default;
};

/// Where a point of the map is, to tell a move within a room from one to another.
struct RoomAt
{
    std::string_view room;       ///< The room's id; empty outside every room.
    int              space = 0;  ///< The same for rooms with no door between them; 0 outside.
};

/// A robot taking hold of an object.
struct Grasp
{
    int             id = 0;  ///< The object; 0 for one the map does not know.
    std::string     words;   ///< What the task calls it, a label a detector may give it too.
    std::string     hand;    ///< The TF frame of the hand.
    std::string     robot;   ///< Who holds it.
    Eigen::Vector3d at    = Eigen::Vector3d::Zero();  ///< The hand, map frame.
    double          stamp = 0.0;                      ///< s.
};

/// An object in a robot's hand: off the map, so nothing plans to it, merges with it or misses it
/// from where it stood.
struct HeldObject
{
    MappedObject    object;  ///< As it stood, its box where the hand is.
    std::string     hand;    ///< The TF frame of the hand.
    Eigen::Vector3d at       = Eigen::Vector3d::Zero();  ///< The hand, map frame.
    Eigen::Vector2d from     = Eigen::Vector2d::Zero();  ///< Where it was picked, map frame.
    double          picked_s = 0.0;                      ///< When, s.
    /// Where the hand was when the frame being fused was taken, which can be seconds ago.
    Eigen::Vector3d in_frame = Eigen::Vector3d::Zero();
};

/// What happened to one observation of a batch.
struct ObservationOutcome
{
    int    object     = 0;      ///< Id of the object it joined or started; 0 if dropped.
    bool   best_view  = false;  ///< It became the object's best view: take a new crop.
    double view_score = 0.0;    ///< How well it shows the object; 0 for no view worth a crop.
};

/// What one batch did to the map.
struct FusionOutcome
{
    std::vector<ObservationOutcome> outcomes;  ///< One per observation, in the batch's order.
    std::vector<ObjectEvent>        events;    ///< Added to the history, in time order.
    std::vector<int> changed_ids;  ///< Objects whose geometry, labels or belief changed.
    /// Objects the batch left for another look to settle: seen, but not often enough yet to be
    /// confirmed, or looked for and not found, but not often enough yet to be removed.
    int              in_doubt = 0;
    std::vector<int> missed;  ///< Of those, the ones looked for and not found.
    /// What the frame's pose was put right by; identity when it fitted the map.
    Eigen::Isometry3d shift = Eigen::Isometry3d::Identity();
};

/// What cleanUp() removes once exploring is over: objects that are the floor, and fragments
/// inside another floor-standing object.
struct CleanupParams
{
    double floor_top    = 0.14;  ///< An object whose top is this low is the floor, m...
    double floor_extent = 0.6;   ///< ...when it is this long: a basket or a shoe is as low, m...
    /// ...unless it is one of these and the describer did not call it floor.
    std::vector<std::string> flat_labels{ "rug", "mat", "carpet", "doormat" };
    double floor_standing = 0.15;  ///< Objects whose bottom is this low stand on the floor, m.
    double fragment_share = 0.5;   ///< A floor-standing object this much inside another...
    double fragment_ratio = 4.0;   ///< ...with this many times its votes is a piece of it.
};

class ObjectMap
{
public:
    explicit ObjectMap(ObjectMapParams params = {});

    /// The walls' yaw (dominantAxis), which boxes lie along; refits every object.
    void setFrame(double yaw);

    /**
     * @brief Fuses one batch, whatever its sources: the only way observations reach the map.
     * @details Observations are associated with the objects near them and absorbed, or start
     * new objects; a camera's depth views then look for objects gone from where they stood,
     * leaving out those the same source saw in the same frame. Merging and pruning run every
     * housekeeping_period_s.
     *
     * @param batch The step's observations and views.
     * @param now   The step's time, s.
     * @return What the batch did.
     */
    FusionOutcome integrate(const ObservationBatch& batch, double now);

    /**
     * @brief What a depth view shows of the objects in it: free space, and what is gone.
     * @details Each voxel is tested along its pixel's ray. A still view removes voxels it sees
     * more than `miss_margin` past (never an object's base), from objects it detected too. An
     * object not in @p matched that the view mostly sees through, by a margin that shrinks with
     * its size, keeps its voxels and takes an absence into its belief, at most every
     * `view_absence_gap_s`. Seen through, and seen past for removal, mean all of the voxel, also
     * if the pose is off by `still_pose_error_rad`, or `moving_pose_error_rad` for a moving view,
     * which removes no voxels. Occluded ones, with depth short of them, are left as they are.
     * An object measured whole is absent only when nothing shows within its box either, and it
     * loses no voxels to a view that did not detect it: one sees through an open table.
     * A still view also marks as empty the places objects are expected at that it sees through,
     * takes an object for absent where another that came later fills its very place, and notes of
     * one it neither found nor missed how much of its place it showed (MappedObject::look).
     */
    void clearView(const DepthView& view, std::span<const int> matched);

    /**
     * @brief What a LiDAR scan shows of the objects in range: what is gone.
     * @details The scan's returns are binned by direction from its origin. A voxel shows as gone
     * where every return in its direction, and around it as far as `moving_pose_error_rad` turns a
     * view, lies well past it, and as there where one lies on the object. An object mostly gone
     * takes an absence, weighted by the scan source's reliability, at most every
     * `scan_absence_gap_s`; one measured whole only when no return lies within its box. A scan
     * removes no voxels, and one that is not steady shows nothing.
     */
    void clearScan(const ScanView& scan);

    /**
     * @brief Where @p object shows in a still depth view, for a crop of an object no mask has
     *        outlined.
     * @return The pixels its voxels fall on where the depth agrees; nothing when the frame cuts
     *         it off, something stands in front of it, or it shows smaller than @p min_size_px.
     */
    [[nodiscard]] std::optional<ObjectSilhouette>
    silhouette(const MappedObject& object, const DepthView& view, int min_size_px) const;

    /// How a camera lifts its masks for this map: its voxels and depth limits.
    [[nodiscard]] LiftParams liftParams() const;

    /// Tells where a point of the map is: a moved object is looked for in its own open space, and
    /// beyond it only when it is the only one of its kind. Without one, any place will do.
    void setRoomLookup(std::function<RoomAt(const Eigen::Vector2d&)> room_of)
    {
        room_of_ = std::move(room_of);
    }

    /// What each source's detections and absences are worth, by SourceId; unlisted sources get
    /// the defaults.
    void                            setReliabilities(std::vector<SensorReliability> reliabilities);
    [[nodiscard]] SensorReliability reliabilityOf(SourceId source) const;

    /// Merges duplicates: objects close together that overlap and agree on what they are.
    int mergeDuplicates();

    /// Drops objects still unconfirmed confirm_s after their first sighting.
    int pruneUnconfirmed(double now);

    /// Seen often enough, once from a still camera, to be real rather than a glimpse still
    /// waiting to be confirmed.
    [[nodiscard]] bool confirmed(const MappedObject& object) const
    {
        return object.observations >= params_.min_observations && object.still_seen;
    }

    /// Unconfirmed objects, less pieces of a confirmed one of their label (those merge into it)
    /// and those seen only once and only while moving (a second sighting first): what a second
    /// look from where they were seen confirms or drops.
    [[nodiscard]] std::vector<const MappedObject*> glimpses() const;

    /// Labels of what pruneUnconfirmed() has dropped since the last call.
    [[nodiscard]] std::vector<std::string> takeDropped() { return std::exchange(dropped_, {}); }

    /// Recomputes which object rests on which.
    void relateSupports();

    /// The id of the highest top that something of footprint @p box with its bottom at @p bottom,
    /// m, stands on; 0 for none known.
    [[nodiscard]] int supportOf(const Footprint& box, double bottom) const;

    /**
     * @brief Takes an object off the map into a robot's hand.
     * @details One the map does not know joins it under the grasp's words. What the hand held
     * before is lost there.
     * @return The object's id.
     */
    int pickUp(const Grasp& grasp);

    /// Moves what @p hand holds to where the hand is, @p at in the map frame.
    void carry(std::string_view hand, const Eigen::Vector3d& at);

    /// Says where @p hand was when the next batch's frame was taken, so that what it held then is
    /// recognised in that frame; the object stays where carry() put it.
    void setHandInFrame(std::string_view hand, const Eigen::Vector3d& at);

    /**
     * @brief Puts what @p hand holds down under it, on the highest top there or the floor.
     * @details Held high above the floor where the map has no top, it stands on something nobody
     * has mapped, and stays at that height. It keeps its id, and its next sighting within
     * expectation.reach_m gives its exact place and shape; so does whatever is seen half as near
     * that is no other object's.
     * @return Its id; 0 when the hand holds nothing.
     */
    int putDown(std::string_view hand, double stamp);

    /// As putDown(), for an object nobody knows the whereabouts of: it lies under the hand, on the
    /// highest top there or the floor, stale, and is found again as any moved object is.
    int lose(std::string_view hand, double stamp);

    /**
     * @brief Takes a person's word for where object @p id is.
     * @details It stays where a camera last showed it, believed there no more than
     * expectation.doubted, and the place joins those it is looked for at, until the next sighting.
     *
     * @param place Where, for the reason kTold; who said so in `detail`.
     * @return False for a word that says nothing new: the map has it there, and it stays believed.
     */
    bool tell(int id, ExpectedPlace place);

    /// The same for a thing no object on the map is, or for an old picture of one: @p place is kept
    /// under @p words until an object of that label appears, or forgetTold(). A person's word takes
    /// the place of an earlier one; what pictures show adds up.
    void tell(const std::string& words, ExpectedPlace place);

    /**
     * @brief Takes a person's word on whether object @p id stands where the map has it.
     * @details It counts as a look would: there, it is believed again; gone, it is missing, and is
     * found elsewhere as any moved object is.
     *
     * @param by Who said so, for the history.
     * @return False for an object that stands nowhere: none of that id, or one in a hand.
     */
    bool confirm(int id, bool there, const std::string& by, double now);

    /// Takes a person's word that there is no such thing as object @p id: it is removed, and
    /// nothing is taken for it again. False for one the map does not have.
    bool dismiss(int id, const std::string& by, double now);

    /**
     * @brief Takes a person's word that what was found at a new place is not object @p id, moved.
     * @details The thing there gets an id of its own, and the object is missing again from where it
     * last stood; the two are never taken for one from here on.
     * @return The new thing's id; 0 when the map knows no place the object was moved from.
     */
    int partMove(int id, const std::string& by, double now);

    /**
     * @brief Takes a person's word that object @p id is object @p known, moved there.
     * @details It goes on under the id of @p known, as after a move the map found out by itself,
     * also when a person told the two apart before.
     * @return False unless the two are objects of the map, standing somewhere or missing.
     */
    bool joinMove(int id, int known, const std::string& by, double now);

    /// Pairs of objects a person has told apart, the lower id first.
    [[nodiscard]] const std::set<std::pair<int, int>>& toldApart() const { return told_apart_; }

    /// Replaces them, as from a saved world.
    void restoreToldApart(std::set<std::pair<int, int>> pairs);

    /// Pairs of tables or shelves that a view has looked through between, the lower id first.
    [[nodiscard]] const std::set<std::pair<int, int>>& openBetween() const { return open_between_; }

    /// Replaces them, as from a saved world.
    void restoreOpenBetween(std::set<std::pair<int, int>> pairs);

    /// What tell() was told of that is not on the map.
    [[nodiscard]] const std::vector<ToldThing>& told() const { return told_; }

    /// Forgets what was told of @p words, whatever their case: an object of that name is found that
    /// has been on the map since @p since, s. What a person said later is of another one, and stays.
    void forgetTold(std::string_view words, double since);

    /// Replaces what was told, as from a saved world.
    void restoreTold(std::vector<ToldThing> told);

    /// A search has looked all through room @p room since @p since, s, for the objects @p ids and
    /// what was told of @p words, and found none: they are not where they were said to be in it.
    void foundNoneIn(
        std::string_view room, std::span<const int> ids, std::string_view words, double since,
        double now);

    /// The highest top about level with a hand at @p hand, map frame, or below it, within half of
    /// held_reach_m: the point of it nearest to the hand; nullopt where the map has none.
    [[nodiscard]] std::optional<Eigen::Vector3d> topUnder(const Eigen::Vector3d& hand) const;

    /// What the robots hold.
    [[nodiscard]] const std::vector<HeldObject>& held() const { return held_; }

    /// Whether @p id is an object on the map or in a hand.
    [[nodiscard]] bool knows(int id) const;

    /// Removes what exploring left that is not an object, never anything an operator worked on:
    /// marked removed with the reason, so a person can bring it back. Returns "id label (why)".
    std::vector<std::string> cleanUp(const CleanupParams& params);

    [[nodiscard]] const std::vector<MappedObject>& objects() const { return objects_; }

    [[nodiscard]] MappedObject*       find(int id);
    [[nodiscard]] const MappedObject* find(int id) const;

    /// Replaces everything, e.g. from a saved world. Ids continue from @p next_id, or after the
    /// highest if that is higher: an id, and the crop saved under it, is never reused.
    void restore(std::vector<MappedObject> objects, int next_id = 1);

    /// The id the next new object gets.
    [[nodiscard]] int nextId() const { return next_id_; }

    /// What happened to confirmed objects, oldest first: at most max_events.
    [[nodiscard]] const std::deque<ObjectEvent>& events() const { return events_; }

    /// What has happened since the last call or fusion step, for changes made between steps.
    [[nodiscard]] std::vector<ObjectEvent> takeStepEvents()
    {
        return std::exchange(step_events_, {});
    }

    /// Notes in the history what changed since the last note, at @p stamp: after a clean-up or
    /// an operator's edit. integrate() notes its own changes at the frame's stamp.
    void noteChanges(double stamp);

    /// Replaces the history, as from a saved world; restore() the objects first.
    void restoreEvents(std::vector<ObjectEvent> events);

    /**
     * @brief What happened to the objects @p query names, oldest first, newer than @p since.
     *
     * @p query is an id ("O12") or words of a label or name; empty names every object. The story
     * of an object includes the one it may have become, or come from, after a move.
     */
    [[nodiscard]] std::vector<ObjectEvent>
    history(std::string_view query, double since, std::size_t max) const;

    /// As history() for a query, for objects already picked out, such as by a search.
    [[nodiscard]] std::vector<ObjectEvent>
    history(std::set<int> ids, double since, std::size_t max) const;

    /// Support-type objects at least 0.2 m tall whose top has been seen, as coverage surfaces
    /// (top face only).
    [[nodiscard]] std::vector<Surface> surfaces() const;

    /// Whether things stand on what @p label names: one of the support labels, or ending in one.
    [[nodiscard]] bool isSupport(std::string_view label) const;

    [[nodiscard]] const ObjectMapParams& params() const { return params_; }

    /// @return Moves with every call that may change an object or the history, the non-const
    ///         find() included, so a reader that keeps a copy knows when the copy may be behind.
    [[nodiscard]] std::uint64_t version() const { return version_; }

    /// Voxel key of a point, and the centre of a key; exposed for persistence and tests.
    [[nodiscard]] std::uint64_t   keyOf(const Eigen::Vector3d& point) const;
    [[nodiscard]] Eigen::Vector3d centreOf(std::uint64_t key) const;

    /// Cosine of two unit embeddings; -1 when either is missing or their sizes differ.
    [[nodiscard]] static double similarity(std::span<const float> a, std::span<const float> b);

private:
    /// An observation's points as this map's voxels.
    struct Detection
    {
        std::vector<std::uint64_t> voxels;  // Sorted, unique.
        Eigen::Vector3d            centroid = Eigen::Vector3d::Zero();
        bool                       top_seen = false;  // See MappedObject::top_seen.
    };

    /// Fills @p detection from @p observation, its points moved by @p shift, null to leave them
    /// where they are; false when too few voxels remain.
    bool voxelise(
        const Observation& observation, const Eigen::Isometry3d* shift, Detection& detection) const;
    /// Puts the camera frame of @p batch right when its pose is off from where the things in it are
    /// mapped: moves the detections that are @p usable, and returns what moved them. Identity when
    /// the pose fits, or too few things tell.
    Eigen::Isometry3d alignFrame(const ObservationBatch& batch, std::vector<bool>& usable);
    /// Share of @p from's voxels with one of @p into's at most a voxel away; 0 once it is certain
    /// to stay below @p enough.
    [[nodiscard]] static double overlap(
        const std::vector<std::uint64_t>& from, const std::vector<std::uint64_t>& into,
        double enough = 0.0);
    [[nodiscard]] double proximity(const Detection& detection, const MappedObject& object) const;
    /// Whether @p seen, at the place of @p object, is another thing: called what the object never
    /// was, and looking nothing like it.
    [[nodiscard]] static bool contradicts(const Observation& seen, const MappedObject& object);
    /// Whether @p other, which came later, fills the very place of @p object.
    [[nodiscard]] bool replaces(const MappedObject& other, const MappedObject& object) const;
    /// A look at @p stamp, s, by @p source found @p object absent.
    void miss(MappedObject& object, double stamp, SourceId source, SensorReliability reliability);
    /// The object each observation joins, by index, each object once; the largest index for none.
    [[nodiscard]] std::vector<std::size_t>
    match(std::span<const Observation> observations, const std::vector<bool>& usable) const;
    /// How far behind @p object a view must see to see through it, m. Small objects need a small
    /// margin to be missed: a mug gone from a table leaves the table top only a few centimetres
    /// behind where the mug was. So does a long, low one, such as a wrench: its height counts.
    [[nodiscard]] double missMargin(const MappedObject& object) const;
    /// Takes in what every source measures: where it is, what it is called, when it was seen.
    void absorb(MappedObject& object, const Detection& detection, const Observation& observation);
    /// Keeps the embedding of a view that shows a side of the object none kept so far does.
    static void absorbLook(MappedObject& object, std::span<const float> embedding);
    /// Takes in what only an image shows: whether this view is the object's best.
    void absorbView(
        MappedObject& object, const Observation& observation, ObservationOutcome& outcome) const;
    void refreshShape(MappedObject& object) const;
    /// Moves an object's voxels by @p to, map frame, and a box an operator drew with them.
    void relocate(MappedObject& object, const Eigen::Isometry3d& to) const;
    /// Where @p object's own bottom is, m: a mask's edge drags a little of what it stands on into
    /// its voxels, so it is where nine in ten of them lie above.
    [[nodiscard]] double bottomOf(const MappedObject& object);
    /// Whether something with this footprint and its bottom at @p bottom, m, rests on the top of
    /// @p under.
    [[nodiscard]] bool restsOn(const Footprint& box, double bottom, const MappedObject& under) const;
    /// Sets an object's state from its belief at @p now: stale or removed below the thresholds,
    /// once a look has seen through its place since it was last detected. Time alone only lowers
    /// the belief.
    void settle(MappedObject& object, double now) const;
    /// What frames showed beside object @p from stands beside @p to, which goes on in its place.
    void inheritNeighbours(int from, int to);
    /// The same for what a view has looked through between @p from and others.
    void inheritOpenings(int from, int to);
    /// Newly confirmed objects that are a missing one moved: each hands its geometry to that
    /// object's id and is dropped. Returns each dropped id with the id it moved to.
    std::vector<std::pair<int, int>> linkMoves(double now);
    /// The missing and the new objects that are one beyond doubt, by id, among tables and shelves
    /// when @p supports, else among all other things. A new one in doubt gets its may_be.
    std::vector<std::pair<int, int>> settledMoves(bool supports, double now);
    /// Object @p moved turns out to be @p gone, moved: the id and its history go on there.
    void linkMove(int gone, int moved, double now);
    /// Whether the map has @p object at @p place, and has not found it gone from there.
    [[nodiscard]] bool standsAt(const MappedObject& object, const ExpectedPlace& place) const;
    /// Whether two objects are of one kind: a label, or as good as one by their looks.
    [[nodiscard]] bool alike(const MappedObject& a, const MappedObject& b) const;
    /// What speaks for @p fresh being @p old, moved, in metres that a thing would sooner be moved
    /// than taken for another (MovePair::worth): 0 when it cannot be.
    [[nodiscard]] double moveWorth(const MappedObject& old, const MappedObject& fresh) const;
    /// Whether something like @p fresh, in its open space, has not been looked at since @p fresh
    /// was first seen.
    [[nodiscard]] bool awaitsItsLikes(const MappedObject& fresh) const;
    /// How far @p fresh is from the nearest place @p old is expected at, m; nullopt when it is at
    /// none of them. Where it stood before counts only once it is @p gone from where it stands: a
    /// robot's hand, a moved table and a person say that it is.
    [[nodiscard]] std::optional<double>
    offExpected(const MappedObject& old, const MappedObject& fresh, bool gone) const;
    /// Keeps where @p object stands as a place it may be found at again, before it is moved: not a
    /// spot a hand let go at that no camera has seen it at.
    void rememberPlace(MappedObject& object) const;
    /// Whether what @p object stood on has been looked for in vain and neither found elsewhere nor
    /// given up: where that is will tell where @p object is.
    [[nodiscard]] bool awaitsItsSupport(const MappedObject& object) const;
    /// The ids of what stood on @p support when it was last seen at its place: confirmed, not found
    /// gone while it still stood there, and not seen there after @p elsewhere_s, the time it was
    /// first seen in its new place.
    [[nodiscard]] std::vector<int> standingOn(const MappedObject& support, double elsewhere_s);
    /// Takes what stood on @p support, moved from @p was with its top at @p was_top, m, to its new
    /// place with it, along with every place expected to be on it.
    void carryAlong(
        const MappedObject& support, const Footprint& was, double was_top,
        std::span<const int> riders, double now);
    /// Moves what rode along on a support, unseen since, by as much as the support has turned out
    /// to stand elsewhere than when it was found.
    void followSupports();
    /// Whether @p glimpse, seen but once, is right where something like it is taken to be on a
    /// hand's or a moved support's word.
    [[nodiscard]] bool awaited(const MappedObject& glimpse) const;
    /// Whether @p object is taken for gone from its place: relink_misses looks through it since it
    /// was last detected, or a belief stale or removed.
    [[nodiscard]] bool takenForGone(const MappedObject& object) const;
    /// Whether the history tells that a robot had @p id in its hand: it is no missing one, moved.
    [[nodiscard]] bool handled(int id) const;
    /// The object in a hand that @p detection shows, or nullptr: at the hand, or, in a frame from
    /// before it was picked, where it stood.
    [[nodiscard]] HeldObject* heldIn(const Detection& detection, const Observation& observation);
    /// Whether @p detection shows an object a robot has since put down near there, still in its
    /// hand: the frame is from before that.
    [[nodiscard]] bool
    beforePlacing(const Detection& detection, const Observation& observation) const;
    /// Takes what @p hand holds out of it and stands it under the hand, on the floor where nothing
    /// known is under it, or as high as it was held when it was @p placed there; nullopt for an
    /// empty hand.
    std::optional<MappedObject> release(std::string_view hand, bool placed, Eigen::Vector2d& from);
    /// Notes, from one step's detections, which objects of one label a frame showed side by side,
    /// and which of those one mask covers.
    void noteNeighbours(std::span<const Observation> observations, const FusionOutcome& fused);
    /// Whether the frames so far say @p a and @p b, of one label, are two objects.
    [[nodiscard]] bool seenApart(const MappedObject& a, const MappedObject& b) const;
    /// Whether @p a and @p b may be two ends of one table or shelf, or its legs: of one label, no
    /// farther apart than support_merge_gap and no longer together than max_merged_extent, and no
    /// view has looked through between them.
    [[nodiscard]] bool mayBeEnds(const MappedObject& a, const MappedObject& b) const;
    void               mergeInto(MappedObject& keep, MappedObject& drop) const;

    /// What the history last said of an object.
    struct Noted
    {
        ObjectState state = ObjectState::kActive;
        Footprint   box;  // Where it last said the object was.
    };

    /// Records what a person's word did to @p object, which the next noteChanges() leaves at that.
    void noteWord(
        const MappedObject& object, ObjectEvent::Kind kind, const std::string& detail, double now);
    void record(ObjectEvent event);
    void note(const MappedObject& object, double stamp);
    /// The id of a confirmed object of @p object's label taken for gone from its place, found
    /// missing within relink_s of its appearing, the nearest; 0 if none.
    [[nodiscard]] int missingKin(const MappedObject& object) const;
    /// How far apart two objects of one label may stand and still pass for one, m: for parts of
    /// one object (merge_gap), or one for a glimpse of the other (position_tolerance).
    [[nodiscard]] double neighbourGap() const
    {
        return std::max(params_.merge_gap, params_.position_tolerance);
    }

    ObjectMapParams                    params_;
    std::set<std::string, std::less<>> supports_;  ///< params_.support_labels, to look words up.
    std::vector<MappedObject>          objects_;
    std::vector<HeldObject>            held_;
    std::vector<ToldThing>             told_;
    std::set<std::pair<int, int>>      told_apart_;
    std::vector<std::string>           dropped_;
    /// A few frames settle whether two objects are one, however many said the other.
    static constexpr int kMostFrames = 3;
    /// By the two ids, the lower first: above 0 while frames show two objects there, not one.
    std::map<std::pair<int, int>, int> apart_;
    /// Tables or shelves that a view has looked through between, by the two ids, the lower first.
    std::set<std::pair<int, int>>  open_between_;
    std::map<int, Noted>           noted_;
    std::deque<ObjectEvent>        events_;
    std::vector<ObjectEvent>       step_events_;  // Recorded by this step, all of them.
    std::uint64_t                  version_ = 0;
    int                            next_id_ = 1;
    std::vector<int>               missed_;  // Not found by this step, and not yet removed.
    std::optional<double>          last_housekeeping_;  // When merging and pruning last ran, s.
    std::vector<SensorReliability> reliabilities_;      // By SourceId.
    std::function<RoomAt(const Eigen::Vector2d&)> room_of_;
    std::vector<Detection> detections_;    // Per observation, reused between batches.
    std::vector<float>     scan_nearest_;  // Per direction bin, reused between scans, m.
    std::vector<double>    heights_;       // An object's voxels', reused between objects, m.
    double                 frame_yaw_ = 0.0;
};

struct MapFitParams
{
    double reach       = 0.15;  ///< A blob this near an object's box is under it, m.
    double max_growth  = 3.0;   ///< A share larger than this many boxes is something bigger.
    double min_share   = 0.25;  ///< And one smaller than this share is a leg, not the object.
    double max_stretch = 1.0;   ///< Cells further than this outside an object's box are not its, m.
    double edge_bleed  = 0.05;  ///< The scan's blur past a side that faces free floor, m.
    /// A box more than this share of it on floor the scan saw free has drifted: the map's
    /// outline under it replaces it, if at least min_adrift_share, m2; a plant's pot, alone in
    /// the scan under its leaves, is not the plant.
    double adrift_free      = 0.5;
    double min_adrift_share = 0.04;
    double wall_reach       = 0.2;  ///< Furthest a side reaches back to the wall behind it, m.
};

/**
 * @brief Boxes for floor objects from the furniture the map shows, sharper than fused voxels.
 *
 * Each furniture cell goes to the box it lies deepest in, counted in box widths, or outside them
 * all to the nearest for its size; an object keeps its share only when that is about its own size.
 * A box an operator set holds the cells under it and is not refitted. So does the place something
 * has left: a saved map goes on showing it, and its neighbours would grow into it.
 *
 * @param furniture CV_8U on @p geometry, non-zero where the map is occupied but not by a wall.
 * @param plan      CV_8U Cell values of the floor plan, to tell a drifted box; may be empty.
 * @return Fitted boxes by object id, each along its object's own box axes.
 */
[[nodiscard]] std::map<int, Footprint> fitToMap(
    const std::vector<MappedObject>& objects, const cv::Mat& furniture,
    const GridGeometry& geometry, const MapFitParams& params = {}, const cv::Mat& plan = {});

/**
 * @brief Moves each side of fitted boxes to where the plan says the object ends.
 *
 * A side facing free floor comes in by edge_bleed, the scan's blur. A side facing solid that no
 * wall return marks, with the wall right behind it, goes out to the wall: the wall's band took
 * the back of a counter with it. A side facing anything else stays.
 *
 * @param plan  CV_8U Cell values of the floor plan the boxes were fitted on.
 * @param walls CV_8U, non-zero where the LiDAR hit wall height.
 */
void settleSides(
    std::map<int, Footprint>& fitted, const cv::Mat& plan, const cv::Mat& walls,
    const GridGeometry& geometry, const MapFitParams& params = {});

/**
 * @brief What happened to the objects @p query names, oldest first, newer than @p since.
 * @details ObjectMap::history() over a history and objects held elsewhere, such as a snapshot's.
 *
 * @param query An id ("O12") or words of a label or name; empty names every object.
 * @param events The history, oldest first.
 * @param objects The objects whose names @p query may match.
 * @param since The oldest stamp kept, s.
 * @param max The most events returned, the newest.
 * @return The events, oldest first.
 */
[[nodiscard]] std::vector<ObjectEvent> historyOf(
    std::string_view query, const std::deque<ObjectEvent>& events,
    std::span<const MappedObject* const> objects, double since, std::size_t max);

/// historyOf() for objects already picked out by id, such as by a search.
[[nodiscard]] std::vector<ObjectEvent>
historyOf(std::set<int> ids, const std::deque<ObjectEvent>& events, double since, std::size_t max);

}  // namespace canopy

#endif  // CANOPY__OBJECTS__OBJECT_MAP_HPP_
