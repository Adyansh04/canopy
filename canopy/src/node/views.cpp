/**
 * @file views.cpp
 * @brief The pictures canopy keeps: taken at each stop, looked through for what the map does not
 * hold, shown, and forgotten on request.
 */

#include <algorithm>
#include <cmath>
#include <format>
#include <limits>
#include <map>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <tf2_eigen/tf2_eigen.hpp>
#include <tuple>
#include <utility>

#include "canopy/node/detail/node_support.hpp"
#include "canopy/node/world_model_node.hpp"
#include "canopy/objects/detail/object_support.hpp"

namespace canopy
{

using detail::bgrImage;
using detail::seconds;
using detail::stampOf;

namespace
{

/// A room is one a view shows when it has this share of the view's depth, and depth past this, m,
/// is too coarse to count.
constexpr double kShownShare = 0.1;
constexpr double kShownDepth = 6.0;

/// Two finds this near each other, m, are one thing seen twice.
constexpr double kOnePlaceM = 0.5;

/// What is found this near an object, m, is that object by another name.
constexpr double kSameThingM = 0.15;

/// The least of a thing's box that must show for a view to show the thing, by depth samples.
constexpr double kReachedShare = 0.4;

ViewFilter filterOf(
    const Room* room, const builtin_interfaces::msg::Time& since,
    const builtin_interfaces::msg::Time& until)
{
    const auto given = [](const builtin_interfaces::msg::Time& at) {
        return at.sec != 0 || at.nanosec != 0;
    };
    ViewFilter filter;
    filter.room   = room != nullptr ? room->id : std::string{};
    filter.from_s = given(since) ? seconds(since) : -std::numeric_limits<double>::infinity();
    filter.to_s   = given(until) ? seconds(until) : std::numeric_limits<double>::infinity();
    return filter;
}

sensor_msgs::msg::RegionOfInterest regionOf(const cv::Rect& area)
{
    sensor_msgs::msg::RegionOfInterest region;
    region.x_offset = static_cast<std::uint32_t>(std::max(0, area.x));
    region.y_offset = static_cast<std::uint32_t>(std::max(0, area.y));
    region.width    = static_cast<std::uint32_t>(std::max(0, area.width));
    region.height   = static_cast<std::uint32_t>(std::max(0, area.height));
    return region;
}

canopy_msgs::msg::SavedView viewMessage(const SavedView& view)
{
    canopy_msgs::msg::SavedView message;
    message.id       = view.id;
    message.stamp    = stampOf(view.stamp_s);
    message.camera   = view.camera;
    message.robot    = view.robot;
    message.pose     = tf2::toMsg(view.map_from_camera);
    message.room_ids = view.rooms;
    return message;
}

/// Depth in millimetres as metres, nothing where there was none.
cv::Mat metres(const cv::Mat& millimetres)
{
    cv::Mat out;
    millimetres.convertTo(out, CV_32F, 1e-3);
    out.setTo(std::numeric_limits<float>::quiet_NaN(), millimetres == 0);
    return out;
}

}  // namespace

std::vector<std::string> WorldModelNode::roomsShown(
    const DepthImage& depth, const Intrinsics& k, const Eigen::Isometry3d& pose) const
{
    std::map<int, int> shown;
    int                samples = 0;
    constexpr int      kAcross = 16;
    constexpr int      kDown   = 9;
    for (int n = 0; n < kAcross * kDown; ++n)
    {
        const int   u = ((2 * (n % kAcross)) + 1) * depth.width / (2 * kAcross);
        const int   v = ((2 * (n / kAcross)) + 1) * depth.height / (2 * kDown);
        const float z = depth.at(u, v);
        if (!std::isfinite(z) || z <= 0.0F || z > kShownDepth)
        {
            continue;
        }
        const Eigen::Vector3d point =
            pose * Eigen::Vector3d((u - k.cx) * z / k.fx, (v - k.cy) * z / k.fy, z);
        ++shown[rooms_.labelAt(point.x(), point.y())];
        ++samples;
    }
    std::vector<std::string> ids;
    for (const auto& [label, count] : shown)
    {
        const Room* room = rooms_.byLabel(label);
        if (room != nullptr && count >= kShownShare * samples)
        {
            ids.push_back(room->id);
        }
    }
    return ids;
}

void WorldModelNode::keepView(
    CameraFeed& camera, const DepthView& seen, const sensor_msgs::msg::Image::ConstSharedPtr& color,
    const std::vector<HiddenArea>& hidden)
{
    if (!views_ || color == nullptr ||
        !camera.saved.due(seen.map_from_camera, seen.stamp, view_rule_, false))
    {
        return;
    }
    camera.saved.take(seen.map_from_camera, seen.stamp, view_rule_);
    const DepthImage& depth = seen.depth;
    SavedView         view;
    view.stamp_s         = seen.stamp;
    view.camera          = camera.name;
    view.robot           = robots_[camera.robot].id;
    view.intrinsics      = seen.intrinsics;
    view.map_from_camera = seen.map_from_camera;
    view.rooms           = roomsShown(depth, seen.intrinsics, seen.map_from_camera);
    cv::Mat millimetres(depth.height, depth.width, CV_16U);
    for (int v = 0; v < depth.height; ++v)
    {
        const float* const row = depth.data + (static_cast<std::ptrdiff_t>(v) * depth.row_stride);
        std::transform(row, row + depth.width, millimetres.ptr<std::uint16_t>(v), [](float metres) {
            return cv::saturate_cast<std::uint16_t>(metres * 1e3F);
        });
    }
    // Encoded and written on the saver's thread; a full queue drops this view.
    std::ignore = saver_worker_->post([this, view = std::move(view), color, millimetres, hidden] {
        cv::Mat picture = bgrImage(*color);
        blur(picture, hidden);
        if (const std::string failure = views_->add(view, picture, millimetres); !failure.empty())
        {
            postCompletion([this, failure] {
                RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 60000, "%s", failure.c_str());
            });
        }
    });
}

void WorldModelNode::onSearchViews(
    const std::shared_ptr<rmw_request_id_t>&                 header,
    const canopy_msgs::srv::SearchViews::Request::SharedPtr& request)
{
    const auto refuse = [&](std::string message) {
        canopy_msgs::srv::SearchViews::Response response;
        response.message = std::move(message);
        search_views_srv_->send_response(*header, response);
    };
    const Room* room = request->room.empty() ? nullptr : rooms_.byText(request->room);
    if (!active() || !views_)
    {
        refuse("canopy keeps no pictures: views.enabled is off, or there is no world_dir");
    }
    else if (request->query.empty())
    {
        refuse("search for what? query is empty");
    }
    else if (!request->room.empty() && room == nullptr)
    {
        refuse(std::format("no room called '{}'", request->room));
    }
    else if (view_search_)
    {
        refuse(std::format(
            "still looking through the pictures for '{}'",
            view_search_->request->query));
    }
    else if (!segment_client_->service_is_ready())
    {
        refuse(std::format("nothing segments pictures at {}", segment_client_->get_service_name()));
    }
    else
    {
        const std::vector<SavedView> all    = views_->views();
        const ViewFilter             filter = filterOf(room, request->since, request->until);
        const std::size_t            most   = request->max_views == 0 ?
                                                  static_cast<std::size_t>(views_max_searched_) :
                                                  request->max_views;
        view_search_                        = std::make_unique<ViewSearch>();
        view_search_->header                = header;
        view_search_->request               = request;
        view_search_->kept                  = static_cast<std::size_t>(
            std::ranges::count_if(all, [&](const SavedView& view) { return filter.passes(view); }));
        for (const std::size_t at : viewsToSearch(all, filter, most))
        {
            view_search_->views.push_back(all[at]);
        }
        lookThroughNextView();
    }
}

void WorldModelNode::lookThroughNextView()
{
    if (view_search_->next == view_search_->views.size())
    {
        finishViewSearch();
        return;
    }
    const SavedView& view    = view_search_->views[view_search_->next];
    view_search_->asked_s    = now().seconds();
    view_search_->pending    = std::nullopt;
    const std::size_t number = view_search_->next;
    // Read on the saver's thread; asked from this one, whose callbacks take the answer.
    const bool queued = saver_worker_->post([this, id = view.id, number] {
        auto picture =
            std::make_shared<cv::Mat>(cv::imdecode(views_->picture(id), cv::IMREAD_COLOR));
        auto depth = std::make_shared<cv::Mat>(metres(views_->depth(id)));
        postCompletion([this, picture, depth, number] { segmentView(number, *picture, *depth); });
    });
    if (!queued)
    {
        // The queue is full of crops and saves: the timer tries this view again.
        view_search_->asked_s = -std::numeric_limits<double>::infinity();
    }
}

void WorldModelNode::segmentView(std::size_t number, const cv::Mat& picture, const cv::Mat& depth)
{
    if (!view_search_ || view_search_->next != number)
    {
        return;  // Given up meanwhile.
    }
    if (picture.empty() || depth.size() != picture.size())
    {
        ++view_search_->next;  // Forgotten, or dropped past the size limit, meanwhile.
        lookThroughNextView();
        return;
    }
    const SavedView& view          = view_search_->views[number];
    auto             segment       = std::make_shared<canopy_msgs::srv::Segment::Request>();
    segment->camera                = view.camera;
    segment->prompt                = view_search_->request->query;
    segment->image.header.stamp    = stampOf(view.stamp_s);
    segment->image.header.frame_id = view.camera;
    segment->image.width           = static_cast<std::uint32_t>(picture.cols);
    segment->image.height          = static_cast<std::uint32_t>(picture.rows);
    segment->image.encoding        = "bgr8";
    segment->image.step            = static_cast<std::uint32_t>(picture.cols) * 3U;
    segment->image.data.assign(picture.datastart, picture.dataend);
    using Answer    = rclcpp::Client<canopy_msgs::srv::Segment>::SharedFuture;
    const auto sent = segment_client_->async_send_request(
        segment,
        // rclcpp takes only callbacks that take the future by value.
        // NOLINTNEXTLINE(performance-unnecessary-value-param)
        [this, number, depth](Answer answer) { takeViewMasks(number, depth, *answer.get()); });
    view_search_->asked_s = now().seconds();
    view_search_->pending = sent.request_id;
}

void WorldModelNode::takeViewMasks(
    std::size_t number, const cv::Mat& depth, const canopy_msgs::srv::Segment::Response& answer)
{
    if (!view_search_ || view_search_->next != number)
    {
        return;
    }
    ViewSearch& search = *view_search_;
    if (!answer.success)
    {
        search.failure = answer.message;
    }
    else
    {
        ++search.searched;
        const SavedView& view = search.views[number];
        const FrameInput frame{
            .stamp           = view.stamp_s,
            .depth           = { depth.ptr<float>(0), depth.cols, depth.rows, depth.step1() },
            .intrinsics      = view.intrinsics,
            .map_from_camera = view.map_from_camera,
            .base_from_map   = std::nullopt
        };
        batch_.clear();
        for (const auto& instance : answer.masks.instances)
        {
            MaskInput mask;
            mask.label  = search.request->query;
            mask.score  = instance.score;
            mask.x      = static_cast<int>(instance.roi.x_offset);
            mask.y      = static_cast<int>(instance.roi.y_offset);
            mask.width  = static_cast<int>(instance.roi.width);
            mask.height = static_cast<int>(instance.roi.height);
            mask.mask   = instance.data.data();
            if (instance.data.size() != static_cast<std::size_t>(mask.width) * mask.height)
            {
                continue;
            }
            const auto lifted = liftMask(mask, frame, objects_.liftParams(), batch_);
            if (!lifted)
            {
                continue;
            }
            Eigen::AlignedBox3f box;
            for (const Eigen::Vector3f& point : lifted->points)
            {
                box.extend(point);
            }
            noteViewFind({ .box   = box.cast<double>(),
                           .score = instance.score,
                           .views = 1,
                           .view  = number,
                           .area  = cv::Rect(mask.x, mask.y, mask.width, mask.height) });
        }
        batch_.clear();
    }
    ++search.next;
    lookThroughNextView();
}

void WorldModelNode::noteViewFind(const ViewFind& find)
{
    std::vector<ViewFind>& finds = view_search_->finds;
    const auto             known = std::ranges::find_if(finds, [&](const ViewFind& other) {
        return (other.box.center() - find.box.center()).norm() <= kOnePlaceM;
    });
    if (known == finds.end())
    {
        finds.push_back(find);
        return;
    }
    const int views = known->views + (known->view != find.view ? 1 : 0);
    if (find.score > known->score)
    {
        *known = find;
    }
    known->views = views;
}

void WorldModelNode::finishViewSearch()
{
    const ViewSearch search = std::move(*view_search_);
    view_search_.reset();
    canopy_msgs::srv::SearchViews::Response response;
    response.success            = search.searched > 0 || search.views.empty();
    response.views_searched     = static_cast<std::uint32_t>(search.searched);
    response.views_kept         = static_cast<std::uint32_t>(search.kept);
    std::vector<ViewFind> finds = search.finds;
    std::ranges::sort(finds, std::ranges::greater{}, &ViewFind::score);
    std::string where;
    for (const ViewFind& find : finds)
    {
        const SavedView&           view   = search.views[find.view];
        const Eigen::Vector3d      middle = find.box.center();
        const Eigen::Vector3d      size   = find.box.sizes();
        canopy_msgs::msg::ViewFind found;
        found.score      = find.score;
        found.views      = static_cast<std::uint32_t>(find.views);
        found.view       = viewMessage(view);
        found.roi        = regionOf(find.area);
        found.position.x = middle.x();
        found.position.y = middle.y();
        found.position.z = middle.z();
        found.size.x     = size.x();
        found.size.y     = size.y();
        found.size.z     = size.z();
        if (const Room* room = rooms_.byLabel(rooms_.labelAt(middle.x(), middle.y())))
        {
            found.room_id = room->id;
        }
        ExpectedPlace place;
        place.why        = ExpectedPlace::Why::kSeenThen;
        place.box        = { middle.head<2>(), size.head<2>(), 0.0 };
        place.z_min      = find.box.min().z();
        place.z_max      = find.box.max().z();
        place.since      = view.stamp_s;
        place.detail     = view.id;
        place.support    = objects_.supportOf(place.box, place.z_min);
        found.support_id = place.support != 0 ? objectId(place.support) : std::string{};
        if (const MappedObject* object = objectAt(middle))
        {
            found.object_id = objectId(object->id);
        }
        else if (search.request->keep)
        {
            objects_.tell(search.request->query, std::move(place));
            markChanged();
        }
        where += std::format(
            "{} {}{}",
            where.empty() ? "in" : ", in",
            found.room_id.empty() ? "no room" : found.room_id,
            found.support_id.empty() ? "" : " on " + found.support_id);
        response.finds.push_back(std::move(found));
    }
    const std::string looked =
        std::format("{} of {} pictures looked through", search.searched, search.kept);
    response.message =
        !response.success ?
            std::format("no picture could be searched: {}", search.failure) :
        response.finds.empty() ?
            std::format("no '{}' in them: {}", search.request->query, looked) :
            std::format("'{}' {}, unconfirmed since; {}", search.request->query, where, looked);
    RCLCPP_INFO(get_logger(), "searched the pictures: %s", response.message.c_str());
    publishSnapshot();  // Whoever has the answer may ask for what it added at
                        // once.
    search_views_srv_->send_response(*search.header, response);
}

const MappedObject* WorldModelNode::objectAt(const Eigen::Vector3d& point) const
{
    const MappedObject* smallest = nullptr;
    for (const MappedObject& object : objects_.objects())
    {
        // What stands on a table is in the table's box, or just above: the table is not it.
        if (shown(object) && !objects_.isSupport(object.label()) &&
            point.z() >= object.z_min - kSameThingM && point.z() <= object.z_max + kSameThingM &&
            detail::within(footprintOf(object), point.head<2>(), kSameThingM) &&
            (smallest == nullptr || object.box_size.prod() < smallest->box_size.prod()))
        {
            smallest = &object;
        }
    }
    return smallest;
}

void WorldModelNode::stepViewSearch()
{
    if (!view_search_ || now().seconds() - view_search_->asked_s < views_timeout_s_)
    {
        return;
    }
    if (view_search_->pending)
    {
        segment_client_->remove_pending_request(*view_search_->pending);
        view_search_->failure = std::format("no answer in {:.0f} s", views_timeout_s_);
        ++view_search_->next;
    }
    lookThroughNextView();
}

bool WorldModelNode::reaches(
    const SavedView& view, const Footprint& box, double z_min, double z_max) const
{
    const cv::Mat depth = views_->depth(view.id);
    if (depth.empty())
    {
        return false;
    }
    const Intrinsics&       k               = view.intrinsics;
    const Eigen::Isometry3d camera_from_map = view.map_from_camera.inverse();
    const double            slack           = 0.1 + (0.5 * box.size.maxCoeff());
    int                     reached         = 0;
    int                     asked           = 0;
    for (const double along : { -0.3, 0.0, 0.3 })
    {
        for (const double level : { 0.3, 0.6, 0.9 })
        {
            const Eigen::Vector2d at = box.centre + (Eigen::Rotation2Dd(box.yaw) *
                                                     Eigen::Vector2d(along * box.size.x(), 0.0));
            const Eigen::Vector3d point =
                camera_from_map *
                Eigen::Vector3d(at.x(), at.y(), z_min + (level * (z_max - z_min)));
            const int u = static_cast<int>(std::lround((k.fx * point.x() / point.z()) + k.cx));
            const int v = static_cast<int>(std::lround((k.fy * point.y() / point.z()) + k.cy));
            if (point.z() <= 0.0 || u < 0 || v < 0 || u >= depth.cols || v >= depth.rows)
            {
                continue;
            }
            const int millimetres = depth.at<std::uint16_t>(v, u);
            ++asked;
            reached += millimetres == 0 || 1e-3 * millimetres > point.z() - slack ? 1 : 0;
        }
    }
    return asked > 0 && reached >= kReachedShare * asked;
}

std::optional<WorldModelNode::Picture> WorldModelNode::pictureOf(
    std::span<const SavedView> views, double from_s, double to_s, const Spot& place,
    bool hidden_too) const
{
    const auto best = bestViewOf(
        views,
        { .room = {}, .from_s = from_s, .to_s = to_s },
        place.box,
        place.z_min,
        place.z_max,
        [&](const SavedView& view) {
            return hidden_too || reaches(view, place.box, place.z_min, place.z_max);
        });
    if (!best)
    {
        return std::nullopt;
    }
    return Picture{ .view = viewMessage(views[best->first]), .roi = regionOf(best->second.area) };
}

void WorldModelNode::onGetView(
    const canopy_msgs::srv::GetView::Request::SharedPtr&  request,
    const canopy_msgs::srv::GetView::Response::SharedPtr& response) const
{
    if (!views_)
    {
        response->message =
            "canopy keeps no pictures: views.enabled is off, or there is no world_dir";
        return;
    }
    const std::vector<SavedView> views = views_->views();
    std::optional<Picture>       chosen;
    if (!request->view_id.empty())
    {
        const auto named = std::ranges::find(views, request->view_id, &SavedView::id);
        if (named != views.end())
        {
            chosen.emplace();
            chosen->view = viewMessage(*named);
        }
    }
    else
    {
        const auto snapshot = world();
        const auto object   = std::ranges::find_if(snapshot->objects, [&](const auto& one) {
            return objectId(one->id) == request->object_id;
        });
        if (object == snapshot->objects.end())
        {
            response->message = std::format("no object '{}'", request->object_id);
            return;
        }
        const ViewFilter when = filterOf(nullptr, request->since, request->until);
        chosen                = pictureOf(
            views,
            when.from_s,
            when.to_s,
            { snapshot->footprintOf(**object), (*object)->z_min, (*object)->z_max },
            false);
    }
    const std::vector<std::uint8_t> picture =
        chosen ? views_->picture(chosen->view.id) : std::vector<std::uint8_t>{};
    if (picture.empty())
    {
        response->message = request->view_id.empty() ?
                                std::format("no picture kept shows {}", request->object_id) :
                                std::format("no picture '{}' is kept", request->view_id);
        return;
    }
    response->success            = true;
    response->view               = chosen->view;
    response->image.header.stamp = response->view.stamp;
    response->image.format       = "jpeg";
    response->image.data         = picture;
    response->roi                = chosen->roi;
}

void WorldModelNode::onForgetViews(
    const canopy_msgs::srv::ForgetViews::Request::SharedPtr&  request,
    const canopy_msgs::srv::ForgetViews::Response::SharedPtr& response)
{
    const Room* room     = request->room.empty() ? nullptr : rooms_.byText(request->room);
    const auto  filter   = filterOf(room, request->since, request->until);
    const bool  any_time = std::isinf(filter.from_s) && std::isinf(filter.to_s);
    if (!request->room.empty() && room == nullptr)
    {
        response->message = std::format("no room called '{}'", request->room);
        return;
    }
    if (room == nullptr && any_time && !request->everything)
    {
        response->message = "which pictures? a room, a time, or everything";
        return;
    }
    // What is on its way to disk lands first, or it would outlive this.
    saver_worker_->flush();
    drainCompletions();
    if (views_)
    {
        response->views = static_cast<std::uint32_t>(
            views_->forget([&](const SavedView& view) { return filter.passes(view); }));
    }
    std::vector<int> forgotten;
    for (const int id : crops_.ids())
    {
        const MappedObject* object = std::as_const(objects_).find(id);
        const bool          in_room =
            room == nullptr ||
            (object != nullptr &&
             rooms_.labelAt(object->box_centre.x(), object->box_centre.y()) == room->region.label);
        const bool in_time = any_time || (object != nullptr && object->last_seen >= filter.from_s &&
                                          object->first_seen <= filter.to_s);
        if (in_room && in_time)
        {
            forgotten.push_back(id);
        }
    }
    for (const int id : forgotten)
    {
        crops_.erase(id);
    }
    if (room == nullptr)
    {
        room_views_.clear();
    }
    else
    {
        room_views_.erase(room->id);
    }
    if (!world_dir_.empty() && !forgotten.empty())
    {
        const WorldLock lock(world_dir_, true);
        forgetCrops(world_dir_, forgotten);
    }
    response->crops   = static_cast<std::uint32_t>(forgotten.size());
    response->success = true;
    response->message =
        std::format("{} pictures and {} crops deleted", response->views, response->crops);
    RCLCPP_INFO(get_logger(), "%s", response->message.c_str());
}

}  // namespace canopy
