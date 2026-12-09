/**
 * @file coverage_round.cpp
 * @brief One coverage request: candidate positions, heading choice, room rules and write-offs.
 */

#include "canopy/planning/detail/coverage_round.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <opencv2/imgproc.hpp>
#include <optional>
#include <ranges>
#include <utility>
#include <vector>

#include "canopy/planning/detail/planner_support.hpp"

namespace canopy::detail
{

CoverageRound::CoverageRound(
    ViewpointPlanner& planner, CoverageMap& coverage, const cv::Mat& room_labels,
    const Pose2D& robot, const cv::Mat& floor)
  : planner_(&planner)
  , params_(planner.params_)
  , coverage_(&coverage)
  , geometry_(coverage.geometry())
  , room_labels_(room_labels)
  , floor_(floor)
  , robot_(robot)
  , count_(static_cast<int>(geometry_.cellCount()))
  , has_rooms_(!room_labels.empty() && room_labels.size() == coverage.cells().size())
  , pending_(coverage.cells().size(), CV_8UC1, cv::Scalar(0))
{
    for (int index = 0; index < count_; ++index)
    {
        if (coverage.pending(index) || coverage.surfacePending(index))
        {
            pending_.ptr<std::uint8_t>(0)[index] = 255;
            ++pending_count_;
        }
    }
}

void CoverageRound::prepare()
{
    // How far a pending target can be from a pose that might see it: the lowest camera reaches
    // furthest.
    const double lowest = std::ranges::min(planner_->cameras_, {}, &CameraModel::height).height;
    reach_              = std::sqrt(std::max(
        0.0,
        (coverage_->params().max_range * coverage_->params().max_range) - (lowest * lowest)));
    const CellIndex robot_cell = geometry_.toCell(robot_.x, robot_.y);
    current_room_ = geometry_.contains(robot_cell) ? roomAt(robot_cell.x, robot_cell.y) : 0;
    tallyAttempts();
    sampleCandidates();
    room_has_work_ = roomHasWork();
    if (static_cast<int>(candidates_.size()) > params_.max_candidates)
    {
        keepTheBest();
    }
    planner_->chosen_mark_.resize(static_cast<std::size_t>(count_) * 2, 0);
    planner_->heading_mark_.resize(static_cast<std::size_t>(count_) * 2, 0);
    predicted_any_.assign(static_cast<std::size_t>(count_) * 2, 0);
    layOutRays();
    findShortRooms();
    well_seen_ = static_cast<float>(coverage_->params().well_seen);
}

int CoverageRound::roomAtPoint(double x, double y) const
{
    const CellIndex cell = geometry_.toCell(x, y);
    return geometry_.contains(cell) ? roomAt(cell.x, cell.y) : 0;
}

bool CoverageRound::givenUp(int room) const
{
    return room > 0 && room < static_cast<int>(attempts_.size()) &&
           !attempts_[static_cast<std::size_t>(room)].entered &&
           attempts_[static_cast<std::size_t>(room)].failures >= params_.max_room_failures;
}

void CoverageRound::tallyAttempts()
{
    // A room the robot has never got into after a few tries has a way in Nav2 will not take: too
    // tight, or shut. Once inside, failures are local and the spot blacklist deals with them.
    // Replayed against today's labels, which re-segmentation renumbers.
    if (!has_rooms_)
    {
        return;
    }
    for (const ViewpointPlanner::Outcome& outcome : planner_->outcomes_)
    {
        const int room = roomAtPoint(outcome.x, outcome.y);
        if (room <= 0)
        {
            continue;
        }
        if (room >= static_cast<int>(attempts_.size()))
        {
            attempts_.resize(static_cast<std::size_t>(room) + 1);
        }
        Attempts& tally = attempts_[static_cast<std::size_t>(room)];
        tally.entered   = tally.entered || outcome.reached;
        tally.failures += static_cast<int>(!outcome.reached);
    }
}

void CoverageRound::sampleCandidates()
{
    cv::Mat to_pending;
    cv::distanceTransform(pending_ == 0, to_pending, cv::DIST_L2, cv::DIST_MASK_PRECISE);
    to_pending *= geometry_.resolution;
    const TravelField& field         = planner_->field_;
    const cv::Mat&     clearance     = field.clearance();
    const int          spacing       = std::max(1, geometry_.cellsFor(params_.candidate_spacing));
    const double       min_clearance = params_.standClearance();
    for (int y = spacing / 2; y < geometry_.height; y += spacing)
    {
        for (int x = spacing / 2; x < geometry_.width; x += spacing)
        {
            const int index = geometry_.index(x, y);
            if (floor_.at<std::uint8_t>(y, x) != kFree ||
                clearance.at<float>(y, x) < min_clearance || to_pending.at<float>(y, x) > reach_)
            {
                continue;
            }
            // The rest only feeds the write-off, so that where the robot happens to be never
            // decides what exists.
            const bool reachable = field.reachable(index) && !givenUp(roomAt(x, y));
            (reachable ? candidates_ : rest_).push_back({ index, 0.0 });
        }
    }
}

bool CoverageRound::roomHasWork() const
{
    if (current_room_ <= 0)
    {
        return false;
    }
    int left = 0;
    for (int index = 0; index < count_; ++index)
    {
        if (pending_.ptr<std::uint8_t>(0)[index] != 0 &&
            room_labels_.ptr<int>(0)[index] == current_room_ &&
            ++left >= static_cast<int>(params_.min_viewpoint_gain))
        {
            return true;
        }
    }
    return false;
}

void CoverageRound::keepTheBest()
{
    // Rank by pending work in sight per second of getting there: by work alone the cut drops the
    // room the robot stands in, which it leaves half done and comes back to later.
    cv::Mat integral;
    cv::integral(pending_ / 255, integral, CV_32S);
    const int window = geometry_.cellsFor(reach_);
    for (Candidate& candidate : candidates_)
    {
        const int    x    = candidate.index % geometry_.width;
        const int    y    = candidate.index / geometry_.width;
        const int    x0   = std::max(0, x - window);
        const int    y0   = std::max(0, y - window);
        const int    x1   = std::min(geometry_.width, x + window + 1);
        const int    y1   = std::min(geometry_.height, y + window + 1);
        const double work = integral.at<int>(y1, x1) - integral.at<int>(y0, x1) -
                            integral.at<int>(y1, x0) + integral.at<int>(y0, x0);
        const double seconds = (planner_->field_.travelTo(candidate.index) / params_.travel_speed) +
                               params_.goal_overhead + params_.dwell_time;
        const bool elsewhere = room_has_work_ && roomAt(x, y) != current_room_;
        candidate.score      = work / (seconds * (elsewhere ? params_.room_switch_factor : 1.0));
    }
    std::nth_element(
        candidates_.begin(),
        candidates_.begin() + params_.max_candidates,
        candidates_.end(),
        [](const Candidate& a, const Candidate& b) { return a.score > b.score; });
    rest_.insert(rest_.end(), candidates_.begin() + params_.max_candidates, candidates_.end());
    candidates_.resize(static_cast<std::size_t>(params_.max_candidates));
}

void CoverageRound::layOutRays()
{
    per_heading_ = std::max(1, params_.ray_count / std::max(1, params_.heading_count));
    ray_angle_   = kTwoPi / params_.ray_count;
    views_.resize(planner_->cameras_.size());
    for (std::size_t c = 0; c < planner_->cameras_.size(); ++c)
    {
        CameraRays& view = views_[c];
        view.camera      = &planner_->cameras_[c];
        view.half_rays =
            static_cast<int>(std::floor(0.5 * view.camera->horizontal_fov / ray_angle_));
        view.yaw_rays           = static_cast<int>(std::lround(view.camera->yaw / ray_angle_));
        const double tan_half_h = std::tan(0.5 * view.camera->horizontal_fov);
        for (int offset = -view.half_rays; offset <= view.half_rays; ++offset)
        {
            view.rho_h.push_back(static_cast<float>(std::tan(offset * ray_angle_) / tan_half_h));
        }
    }
}

void CoverageRound::findShortRooms()
{
    // Rooms still short of their share of floor or faces seen; past the rate cut only they count.
    if (has_rooms_)
    {
        double highest = 0.0;
        cv::minMaxLoc(room_labels_, nullptr, &highest);
        room_count_ = static_cast<int>(highest);
    }
    short_room_.assign(static_cast<std::size_t>(room_count_) + 1, 0);
    if (room_count_ > 0)
    {
        const std::vector<CoverageTally> tallies = coverage_->tally(room_labels_, room_count_);
        for (int room = 1; room <= room_count_; ++room)
        {
            const CoverageTally& t = tallies[static_cast<std::size_t>(room)];
            const bool           is_short =
                (t.floor > 0 && t.floor_seen < params_.room_floor_goal * t.floor) ||
                (t.face > 0 && t.face_seen < params_.room_face_goal * t.face);
            short_room_[static_cast<std::size_t>(room)] = static_cast<std::uint8_t>(is_short);
            any_short_                                  = any_short_ || is_short;
        }
    }
    room_short_ = current_room_ > 0 && current_room_ <= room_count_ &&
                  short_room_[static_cast<std::size_t>(current_room_)] != 0;
}

bool CoverageRound::castAll(double x, double y)
{
    bool any = false;
    for (CameraRays& view : views_)
    {
        view.hits.clear();
        planner_->castRays(*coverage_, *view.camera, x, y, view.hits, view.offsets);
        any = any || !view.hits.empty();
    }
    return any;
}

double CoverageRound::counts(int target) const
{
    if (!planner_->focusing_)
    {
        return 1.0;
    }
    const int room = coverage_->roomOf(target, room_labels_);
    return room > 0 && room <= room_count_ && short_room_[static_cast<std::size_t>(room)] != 0 ?
               1.0 :
               0.0;
}

double CoverageRound::weight(TargetKind kind) const
{
    switch (kind)
    {
        case TargetKind::kFace:
            return params_.face_weight;
        case TargetKind::kSurface:
            return params_.surface_weight;
        default:
            return 1.0;
    }
}

double CoverageRound::headingGain(int heading, bool commit, std::vector<int>* seen)
{
    // Locals, so the stores into the marks cannot make the compiler reload them.
    const std::uint32_t  heading_value = ++planner_->heading_value_;
    const std::uint32_t  chosen_value  = planner_->chosen_value_;
    std::uint32_t* const heading_mark  = planner_->heading_mark_.data();
    std::uint32_t* const chosen_mark   = planner_->chosen_mark_.data();
    std::uint8_t* const  predicted_any = predicted_any_.data();
    const int            ray_count     = params_.ray_count;
    const float          well_seen     = well_seen_;
    double               gain          = 0.0;
    for (const CameraRays& view : views_)
    {
        for (int slot = 0; slot <= 2 * view.half_rays; ++slot)
        {
            const int   turned = (heading * per_heading_) + view.yaw_rays + slot - view.half_rays;
            const int   ray    = ((turned % ray_count) + ray_count) % ray_count;
            const float horizontal = std::abs(view.rho_h[static_cast<std::size_t>(slot)]);
            for (int h = view.offsets[static_cast<std::size_t>(ray)];
                 h < view.offsets[static_cast<std::size_t>(ray) + 1];
                 ++h)
            {
                const ViewpointPlanner::Hit& hit  = view.hits[static_cast<std::size_t>(h)];
                const float                  edge = CoverageMap::edgeWeight(horizontal, hit.rho_v);
                if (hit.base * edge < well_seen)
                {
                    continue;
                }
                const auto target     = static_cast<std::size_t>(hit.target);
                predicted_any[target] = 1;
                if (chosen_mark[target] == chosen_value || heading_mark[target] == heading_value)
                {
                    continue;
                }
                heading_mark[target] = heading_value;
                gain += weight(hit.kind) * counts(hit.target);
                if (commit)
                {
                    chosen_mark[target] = chosen_value;
                    if (seen != nullptr)
                    {
                        seen->push_back(hit.target);
                    }
                }
            }
        }
    }
    return gain;
}

std::optional<Viewpoint> CoverageRound::evaluate(const Candidate& candidate)
{
    const int    cx     = candidate.index % geometry_.width;
    const int    cy     = candidate.index / geometry_.width;
    const double x      = geometry_.centreX(cx);
    const double y      = geometry_.centreY(cy);
    const double factor = planner_->blacklistFactor(x, y);
    if (!std::isfinite(factor) || !castAll(x, y))
    {
        return std::nullopt;
    }

    ++planner_->chosen_value_;
    std::vector<double> headings;
    std::vector<int>    seen;
    double              gain = 0.0;
    std::vector<bool>   used(static_cast<std::size_t>(params_.heading_count), false);
    for (int pick = 0; pick < params_.max_headings; ++pick)
    {
        int    best_heading = -1;
        double best_added   = 0.0;
        for (int heading = 0; heading < params_.heading_count; ++heading)
        {
            if (used[static_cast<std::size_t>(heading)])
            {
                continue;
            }
            const double added = headingGain(heading, false, nullptr);
            if (added > best_added)
            {
                best_added   = added;
                best_heading = heading;
            }
        }
        const double needed = pick == 0 ? 1.0 : params_.min_heading_gain;
        if (best_heading < 0 || best_added < needed)
        {
            break;
        }
        used[static_cast<std::size_t>(best_heading)] = true;
        headingGain(best_heading, true, &seen);
        headings.push_back(wrapAngle(best_heading * per_heading_ * ray_angle_));
        gain += best_added;
    }
    if (headings.empty())
    {
        return std::nullopt;
    }

    const double travel_time = planner_->field_.travelTo(candidate.index) / params_.travel_speed;
    const double arrival     = arrivalYaw(robot_, x, y);
    double       cost        = travel_time + planner_->turnTime(arrival, headings) +
                  (static_cast<double>(headings.size()) * params_.dwell_time) +
                  params_.goal_overhead;
    cost *= factor;
    const int room = roomAt(cx, cy);
    if (room_has_work_ && room != current_room_)
    {
        cost *= params_.room_switch_factor;
    }
    Viewpoint here;
    here.x         = x;
    here.y         = y;
    here.headings  = std::move(headings);
    here.room      = room;
    here.gain      = gain;
    here.cost      = cost;
    here.predicted = std::move(seen);
    here.grid      = geometry_;
    return here;
}

CoverageRound::Choice CoverageRound::choose()
{
    Choice choice;
    for (const Candidate& candidate : candidates_)
    {
        std::optional<Viewpoint> here = evaluate(candidate);
        if (!here)
        {
            continue;
        }
        const double utility = here->gain / here->cost;
        choice.gain          = std::max(choice.gain, here->gain);
        if (here->gain >= params_.min_viewpoint_gain)
        {
            choice.options.push_back(*here);
        }
        if (utility > choice.utility)
        {
            choice.utility        = utility;
            choice.plan.status    = PlanStatus::kViewpoint;
            choice.plan.viewpoint = std::move(*here);
        }
    }
    // The room the robot stands in keeps it while short of its share, or while a viewpoint there
    // still pays the pass's rate: leaving either way means walking back for it later.
    const auto in_room = [this](const Viewpoint& option) { return option.room == current_room_; };
    const auto rate    = [](const Viewpoint& option) { return option.gain / option.cost; };
    const bool stay =
        current_room_ > 0 && std::ranges::any_of(choice.options, [&](const Viewpoint& option) {
            return in_room(option) && (room_short_ || rate(option) >= params_.min_viewpoint_rate);
        });
    if (stay)
    {
        std::erase_if(choice.options, [&](const Viewpoint& option) { return !in_room(option); });
        choice.plan.viewpoint = *std::ranges::max_element(choice.options, {}, rate);
    }
    return choice;
}

bool CoverageRound::anyGivenUp() const
{
    const auto rooms = std::views::iota(1, std::max(1, static_cast<int>(attempts_.size())));
    return std::ranges::any_of(rooms, [this](int room) { return givenUp(room); });
}

void CoverageRound::forgiveGivenUpRooms()
{
    std::erase_if(planner_->outcomes_, [this](const ViewpointPlanner::Outcome& outcome) {
        return !outcome.reached && givenUp(roomAtPoint(outcome.x, outcome.y));
    });
}

int CoverageRound::writeOffUnseeable()
{
    // Any heading can centre a ray, so only its vertical offset counts.
    for (const Candidate& candidate : rest_)
    {
        castAll(
            geometry_.centreX(candidate.index % geometry_.width),
            geometry_.centreY(candidate.index / geometry_.width));
        for (const CameraRays& view : views_)
        {
            for (const ViewpointPlanner::Hit& hit : view.hits)
            {
                if (hit.base * CoverageMap::edgeWeight(0.0, hit.rho_v) >= well_seen_)
                {
                    predicted_any_[static_cast<std::size_t>(hit.target)] = 1;
                }
            }
        }
    }
    // Nothing reachable predicts a good view of these: stop counting them as missing.
    int written_off = 0;
    for (int index = 0; index < count_; ++index)
    {
        if (coverage_->pending(index) && predicted_any_[static_cast<std::size_t>(index)] == 0)
        {
            coverage_->markUnobservable(index);
            ++written_off;
        }
        if (coverage_->surfacePending(index) &&
            predicted_any_[static_cast<std::size_t>(count_) + static_cast<std::size_t>(index)] == 0)
        {
            coverage_->markSurfaceUnobservable(index);
            ++written_off;
        }
    }
    return written_off;
}

std::optional<Viewpoint> CoverageRound::tourStart(std::vector<Viewpoint> options) const
{
    return planner_->tourStart(std::move(options), geometry_, [this](int target) {
        const double kind =
            target >= count_ ? params_.surface_weight : weight(coverage_->kind(target));
        return kind * counts(target);
    });
}

}  // namespace canopy::detail
