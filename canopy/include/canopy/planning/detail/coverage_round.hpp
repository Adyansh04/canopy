#ifndef CANOPY__PLANNING__DETAIL__COVERAGE_ROUND_HPP_
#define CANOPY__PLANNING__DETAIL__COVERAGE_ROUND_HPP_

/**
 * @file coverage_round.hpp
 * @brief The working state of one coverage request. Not part of the public API: only the
 *        viewpoint planner's sources use it.
 */

#include <cstdint>
#include <opencv2/core.hpp>
#include <optional>
#include <vector>

#include "canopy/map/coverage_map.hpp"
#include "canopy/map/grid.hpp"
#include "canopy/planning/detail/view_scoring.hpp"
#include "canopy/planning/viewpoint_planner.hpp"

namespace canopy::detail
{

/**
 * @class CoverageRound
 * @brief One coverage request: the targets left, the rooms, the positions worth evaluating and
 *        what each heading there would see.
 *
 * Built and used within one ViewpointPlanner::nextCoverage() call. It reads the planner's
 * parameters, cameras, travel field and outcomes, and keeps the planner's per-target marks and
 * focus up to date.
 */
class CoverageRound
{
public:
    /// One pass over the candidates: the best viewpoint, and every one worth a visit.
    using Choice = CoverageChoice;

    /// @param only_room A room label to plan inside, its targets alone pending; 0 for all.
    CoverageRound(
        ViewpointPlanner& planner, CoverageMap& coverage, const cv::Mat& room_labels,
        const Pose2D& robot, int only_room = 0);

    /// Whether any target is still waiting to be seen.
    [[nodiscard]] bool anyPending() const { return pending_count_ > 0; }

    /// Tallies the rooms, samples the positions worth evaluating and lays out the cameras' rays.
    void prepare();

    /// Evaluates every candidate; the robot keeps to its room while the room has work worth it.
    [[nodiscard]] Choice choose();

    /// Whether some room is still short of its share of floor or faces seen.
    [[nodiscard]] bool anyShort() const { return any_short_; }

    /// Whether some room was given up on: the robot never got in after max_room_failures tries.
    [[nodiscard]] bool anyGivenUp() const;

    /// Forgets the failed visits in given-up rooms, so they get one more round.
    void forgiveGivenUpRooms();

    /// Writes off every pending target, of the one room planned for, that no standable position
    /// sees well; returns how many.
    int writeOffUnseeable();

    /// The first stop of the shortest walk through the few @p options that together see the most.
    [[nodiscard]] std::optional<Viewpoint> tourStart(std::vector<Viewpoint> options) const;

    /// Per target, 1 where an evaluated position predicts a good view of it.
    [[nodiscard]] const std::vector<std::uint8_t>& predictedAny() const { return predicted_any_; }

private:
    struct Candidate
    {
        int    index;
        double score;  // Pending work in sight per second, when there are too many to evaluate.
    };

    struct Attempts
    {
        int  failures = 0;
        bool entered  = false;
    };

    /// What one camera sees from a candidate, and where across its image each of its rays falls.
    struct CameraRays
    {
        const CameraModel*                 camera = nullptr;
        std::vector<ViewpointPlanner::Hit> hits;
        std::vector<int>                   offsets;
        int                                half_rays = 0;
        int                                yaw_rays  = 0;
        std::vector<float> rho_h;  // Horizontal image offset per ray from the optical axis.
    };

    [[nodiscard]] int roomAt(int x, int y) const
    {
        return has_rooms_ ? room_labels_.at<int>(y, x) : 0;
    }
    /// The room at (@p x, @p y) in the map frame; 0 off the grid or without rooms.
    [[nodiscard]] int  roomAtPoint(double x, double y) const;
    [[nodiscard]] bool givenUp(int room) const;
    void               tallyAttempts();
    void               sampleCandidates();
    [[nodiscard]] bool roomHasWork() const;
    void               keepTheBest();
    void               layOutRays();
    void               findShortRooms();
    /// Casts every camera's rays from (@p x, @p y); false when none reaches a target.
    bool castAll(double x, double y);
    /// Whether @p target counts: once focusing, only targets in rooms short of their share do.
    [[nodiscard]] bool counts(int target) const;
    /// Works out what seeing each target is worth, as the rooms and the focus are.
    void weighTargets();
    /// Gain of @p heading over targets no chosen heading covers yet; @p commit marks them chosen
    /// and adds them to @p seen.
    double headingGain(int heading, bool commit, std::vector<int>* seen);
    /// The viewpoint at @p candidate with its best few headings, or nothing worth facing there.
    std::optional<Viewpoint> evaluate(const Candidate& candidate);

    ViewpointPlanner*         planner_;          // Not null: the planner this round plans for.
    CoverageMap*              coverage_;         // Not null.
    double                    reach_     = 0.0;  // Farthest a target can be seen from, m.
    double                    ray_angle_ = 0.0;
    Pose2D                    robot_;
    std::vector<Attempts>     attempts_;  // By room label.
    std::vector<Candidate>    candidates_;
    std::vector<Candidate>    rest_;  // Standable but not evaluated: only the write-off uses them.
    std::vector<CameraRays>   views_;
    std::vector<std::uint8_t> short_room_;  // By room label.
    std::vector<std::uint8_t> predicted_any_;
    /// Per target, what seeing it is worth: every ray of every heading of every candidate asks.
    std::vector<double> worth_;
    GridGeometry        geometry_;
    cv::Mat             room_labels_;
    cv::Mat             pending_;  // CV_8U, 255 where a floor or face cell or a surface is due.
    PlannerParams       params_;
    int                 count_;
    int                 only_room_     = 0;  // Plan inside this room alone; 0 for anywhere.
    int                 pending_count_ = 0;
    int                 current_room_  = 0;
    int                 per_heading_   = 1;
    int                 room_count_    = 0;
    float               well_seen_     = 0.0F;
    bool                has_rooms_;
    bool                room_has_work_ = false;
    bool                any_short_     = false;
    bool                room_short_    = false;  // The robot's own room is short.
};

}  // namespace canopy::detail

#endif  // CANOPY__PLANNING__DETAIL__COVERAGE_ROUND_HPP_
