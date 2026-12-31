#ifndef CANOPY_BEHAVIORS__LOOK_STOP_HPP_
#define CANOPY_BEHAVIORS__LOOK_STOP_HPP_

/**
 * @file look_stop.hpp
 * @brief How long a robot that has turned somewhere to look stands there.
 */

#include <chrono>
#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/header.hpp>
#include <string>

#include "canopy_behaviors/ros_handle.hpp"

namespace canopy_behaviors
{

/**
 * @class LookStop
 * @brief A stop that ends once canopy has a still view from each of the robot's cameras, and after
 *        a set time at the latest.
 * @details canopy says since when it has them on `looked`; where nothing says so, as with a
 * detector that reads the cameras itself or without canopy, a stop lasts its whole time.
 */
class LookStop
{
public:
    using Clock = std::chrono::steady_clock;

    /**
     * @param ros The node to listen on.
     * @param group The group whose executor its owner spins.
     */
    LookStop(RosHandle ros, rclcpp::CallbackGroup::SharedPtr group);

    /**
     * @brief Begins a stop now.
     * @param topic canopy's `looked` topic; empty for a stop of the whole time.
     * @param longest_s How long it may last, s; none for a time that is no number.
     * @param base_frame The robot's, whose looks alone count when several share the map; empty for
     *        any.
     */
    void begin(const std::string& topic, double longest_s, const std::string& base_frame = {});

    /// Whether the robot may move on.
    [[nodiscard]] bool over() const { return looked_ || Clock::now() >= until_; }

private:
    RosHandle                                              ros_;
    rclcpp::CallbackGroup::SharedPtr                       group_;
    rclcpp::Subscription<std_msgs::msg::Header>::SharedPtr subscription_;
    std::string                                            topic_;  // The subscription's.
    std::string                                            base_frame_;
    rclcpp::Time                                           since_{ 0, 0, RCL_ROS_TIME };
    Clock::time_point                                      until_;
    bool                                                   looked_ = false;
};

}  // namespace canopy_behaviors

#endif  // CANOPY_BEHAVIORS__LOOK_STOP_HPP_
