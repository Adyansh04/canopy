/**
 * @file test_nodes.cpp
 * @brief canopy's tree nodes against stub services and a stub spin server: what each asks, what
 *        it hands on, how it waits, retries and gives up, and where it finds its ROS node.
 */

#include <behaviortree_cpp/bt_factory.h>
#include <behaviortree_cpp/decorators/loop_node.h>
#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <numbers>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp_action/rclcpp_action.hpp>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

#include "canopy_behaviors/nodes.hpp"

namespace canopy_behaviors
{
namespace
{

using namespace std::chrono_literals;
using NextViewpointSrv = canopy_msgs::srv::NextViewpoint;

/// rclcpp for every test of the binary.
class CanopyNodes : public ::testing::Test
{
protected:
    static void SetUpTestSuite() { rclcpp::init(0, nullptr); }
    static void TearDownTestSuite() { rclcpp::shutdown(); }
};

/// Stub servers on a node of their own, spun on a thread, and the node the tree's clients use.
class Stubs
{
public:
    rclcpp::Node::SharedPtr server = std::make_shared<rclcpp::Node>("stub_canopy");
    rclcpp::Node::SharedPtr client = std::make_shared<rclcpp::Node>("tree");

    Stubs()                        = default;
    Stubs(const Stubs&)            = delete;
    Stubs& operator=(const Stubs&) = delete;
    Stubs(Stubs&&)                 = delete;
    Stubs& operator=(Stubs&&)      = delete;
    ~Stubs()
    {
        executor_.cancel();
        if (spinner_.joinable())
        {
            spinner_.join();
        }
    }

    /// Starts serving, and returns once it does; call once every stub is made.
    void start()
    {
        executor_.add_node(server);
        spinner_ = std::jthread([this] { executor_.spin(); });
        // A cancel() before spin() has begun is lost, and the destructor's join would never end.
        while (!executor_.is_spinning())
        {
            std::this_thread::yield();
        }
    }

    /// A factory with canopy's nodes on the client node.
    [[nodiscard]] BT::BehaviorTreeFactory factory() const
    {
        BT::BehaviorTreeFactory made;
        registerNodes(made, RosHandle::of(client));
        return made;
    }

private:
    rclcpp::executors::MultiThreadedExecutor executor_;
    std::jthread                             spinner_;
};

/// Ticks @p tree until it ends or @p limit passes.
BT::NodeStatus run(BT::Tree& tree, std::chrono::milliseconds limit = 10s)
{
    const auto     deadline = std::chrono::steady_clock::now() + limit;
    BT::NodeStatus status   = tree.tickOnce();
    while (status == BT::NodeStatus::RUNNING && std::chrono::steady_clock::now() < deadline)
    {
        tree.sleep(5ms);
        status = tree.tickOnce();
    }
    return status;
}

std::string treeOf(const std::string& body)
{
    return R"(<root BTCPP_format="4"><BehaviorTree ID="Test">)" + body + "</BehaviorTree></root>";
}

/// A next_viewpoint stub that answers with @p answer and counts the calls.
struct ViewpointStub
{
    std::mutex                                            mutex;
    std::vector<NextViewpointSrv::Request>                asked;  // Guarded by mutex.
    std::function<void(int, NextViewpointSrv::Response&)> answer;
    rclcpp::Service<NextViewpointSrv>::SharedPtr          service;

    void serveOn(const rclcpp::Node::SharedPtr& node)
    {
        service = node->create_service<NextViewpointSrv>(
            "/canopy/next_viewpoint",
            [this](
                const std::shared_ptr<NextViewpointSrv::Request>&  request,
                const std::shared_ptr<NextViewpointSrv::Response>& response) {
                const std::lock_guard<std::mutex> lock(mutex);
                asked.push_back(*request);
                answer(static_cast<int>(asked.size()), *response);
            });
    }

    [[nodiscard]] std::size_t calls()
    {
        const std::lock_guard<std::mutex> lock(mutex);
        return asked.size();
    }
};

constexpr const char* kAskForAViewpoint =
    R"(<NextViewpoint strategy="target_search" target="mug" retry_s="0.1" timeout_s="5"
                     goal="{goal}" headings="{headings}" viewpoint_id="{id}" kind="{kind}"
                     target_id="{target_id}" room_id="{room}" outcome="{outcome}"
                     message="{message}"/>)";

TEST_F(CanopyNodes, NextViewpointHandsOnTheViewpointWhatItIsForAndWhatItSent)
{
    Stubs         stubs;
    ViewpointStub stub;
    stub.answer = [](int, NextViewpointSrv::Response& response) {
        response.status               = NextViewpointSrv::Response::STATUS_VIEWPOINT;
        response.viewpoint_id         = 7;
        response.pose.pose.position.x = 1.5;
        response.headings             = { 0.0F, 1.5F };
        response.kind                 = NextViewpointSrv::Response::KIND_VERIFY;
        response.target_id            = "O3";
        response.room_id              = "R1";
    };
    stub.serveOn(stubs.server);
    stubs.start();
    auto tree = stubs.factory().createTreeFromText(treeOf(kAskForAViewpoint));

    ASSERT_EQ(run(tree), BT::NodeStatus::SUCCESS);
    const auto& board = *tree.rootBlackboard();
    EXPECT_EQ(board.get<int>("id"), 7);
    EXPECT_DOUBLE_EQ(board.get<geometry_msgs::msg::PoseStamped>("goal").pose.position.x, 1.5);
    EXPECT_THAT(*board.get<BT::SharedQueue<double>>("headings"), ::testing::ElementsAre(0.0, 1.5));
    EXPECT_EQ(board.get<std::string>("kind"), "verify");
    EXPECT_EQ(board.get<std::string>("target_id"), "O3");
    EXPECT_EQ(board.get<std::string>("room"), "R1");
    EXPECT_EQ(board.get<std::string>("outcome"), "viewpoint");
    const std::lock_guard<std::mutex> lock(stub.mutex);
    ASSERT_EQ(stub.asked.size(), 1U);
    EXPECT_EQ(stub.asked.front().strategy, "target_search");
    EXPECT_EQ(stub.asked.front().target, "mug");
}

TEST_F(CanopyNodes, NextViewpointAsksAgainWhileCanopyCannotPlanYet)
{
    Stubs         stubs;
    ViewpointStub stub;
    stub.answer = [](int call, NextViewpointSrv::Response& response) {
        response.status   = call < 3 ? NextViewpointSrv::Response::STATUS_UNAVAILABLE :
                                       NextViewpointSrv::Response::STATUS_VIEWPOINT;
        response.headings = { 0.0F };
    };
    stub.serveOn(stubs.server);
    stubs.start();
    auto tree = stubs.factory().createTreeFromText(treeOf(kAskForAViewpoint));

    EXPECT_EQ(run(tree), BT::NodeStatus::SUCCESS);
    EXPECT_EQ(stub.calls(), 3U);
}

TEST_F(CanopyNodes, NextViewpointFailsWhenDoneAndHandsOnTheFind)
{
    Stubs         stubs;
    ViewpointStub stub;
    stub.answer = [](int, NextViewpointSrv::Response& response) {
        response.status    = NextViewpointSrv::Response::STATUS_DONE;
        response.target_id = "O5";
        response.message   = "found mug O5 1.2 m away";
    };
    stub.serveOn(stubs.server);
    stubs.start();
    auto tree = stubs.factory().createTreeFromText(treeOf(kAskForAViewpoint));

    EXPECT_EQ(run(tree), BT::NodeStatus::FAILURE);
    const auto& board = *tree.rootBlackboard();
    EXPECT_EQ(board.get<std::string>("outcome"), "done");
    EXPECT_EQ(board.get<std::string>("target_id"), "O5");
    EXPECT_EQ(board.get<std::string>("message"), "found mug O5 1.2 m away");
}

TEST_F(CanopyNodes, NextViewpointFailsAtOnceWhenCanopyRefuses)
{
    Stubs         stubs;
    ViewpointStub stub;
    stub.answer = [](int, NextViewpointSrv::Response& response) {
        response.status  = NextViewpointSrv::Response::STATUS_REFUSED;
        response.message = "target_search needs a target";
    };
    stub.serveOn(stubs.server);
    stubs.start();
    auto tree = stubs.factory().createTreeFromText(treeOf(kAskForAViewpoint));

    EXPECT_EQ(run(tree), BT::NodeStatus::FAILURE);
    EXPECT_EQ(stub.calls(), 1U);
    EXPECT_EQ(tree.rootBlackboard()->get<std::string>("outcome"), "error");
}

TEST_F(CanopyNodes, NextViewpointThatIsOnlyToldToWaitEndsInAnError)
{
    Stubs         stubs;
    ViewpointStub stub;
    stub.answer = [](int, NextViewpointSrv::Response& response) {
        response.status  = NextViewpointSrv::Response::STATUS_UNAVAILABLE;
        response.message = "no camera mount on TF yet";
    };
    stub.serveOn(stubs.server);
    stubs.start();
    auto tree = stubs.factory().createTreeFromText(treeOf(
        R"(<NextViewpoint retry_s="0.1" timeout_s="0.5" outcome="{outcome}" message="{message}"/>)"));

    EXPECT_EQ(run(tree), BT::NodeStatus::FAILURE);
    // Not a finished exploration: a tree that tells the two apart by outcome must see an error.
    EXPECT_EQ(tree.rootBlackboard()->get<std::string>("outcome"), "error");
    EXPECT_THAT(
        tree.rootBlackboard()->get<std::string>("message"),
        ::testing::HasSubstr("no camera mount on TF yet"));
}

TEST_F(CanopyNodes, ServiceNodeGivesUpWhenNoServerComes)
{
    Stubs stubs;
    stubs.start();
    auto tree = stubs.factory().createTreeFromText(
        treeOf(R"(<SaveWorld service_name="/nobody/save" timeout_s="0.3" message="{message}"/>)"));

    const auto started = std::chrono::steady_clock::now();
    EXPECT_EQ(run(tree), BT::NodeStatus::FAILURE);
    EXPECT_LT(std::chrono::steady_clock::now() - started, 3s);
    EXPECT_THAT(
        tree.rootBlackboard()->get<std::string>("message"),
        ::testing::HasSubstr("/nobody/save"));
    // A runner that reports failures reads the same words from the node.
    const Explained* explained = nullptr;
    tree.applyVisitor([&](const BT::TreeNode* node) {
        explained = explained != nullptr ? explained : dynamic_cast<const Explained*>(node);
    });
    ASSERT_NE(explained, nullptr);
    EXPECT_THAT(explained->failureText(), ::testing::HasSubstr("/nobody/save"));
}

TEST_F(CanopyNodes, WorldServicesReportSaveAndCleanUpAsCanopyAnswers)
{
    Stubs                      stubs;
    std::mutex                 mutex;
    std::vector<std::uint32_t> reports;  // Guarded by mutex.
    const auto report = stubs.server->create_service<canopy_msgs::srv::ReportViewpoint>(
        "/canopy/report_viewpoint",
        [&](const std::shared_ptr<canopy_msgs::srv::ReportViewpoint::Request>& request,
            const std::shared_ptr<canopy_msgs::srv::ReportViewpoint::Response>&) {
            const std::lock_guard<std::mutex> lock(mutex);
            reports.push_back(
                request->reached ? request->viewpoint_id : 1000 + request->viewpoint_id);
        });
    const auto save = stubs.server->create_service<std_srvs::srv::Trigger>(
        "/canopy/save",
        [](const std::shared_ptr<std_srvs::srv::Trigger::Request>&,
           const std::shared_ptr<std_srvs::srv::Trigger::Response>& response) {
            response->success = true;
        });
    const auto clean = stubs.server->create_service<std_srvs::srv::Trigger>(
        "/canopy/clean_up",
        [](const std::shared_ptr<std_srvs::srv::Trigger::Request>&,
           const std::shared_ptr<std_srvs::srv::Trigger::Response>& response) {
            response->success = false;
            response->message = "nothing to clean";
        });
    stubs.start();
    auto tree = stubs.factory().createTreeFromText(treeOf(R"(
        <Sequence>
          <ReportViewpoint viewpoint_id="4" reached="true"/>
          <ReportViewpoint viewpoint_id="5" reached="false"/>
          <SaveWorld/>
          <Inverter><CleanUpWorld message="{message}"/></Inverter>
        </Sequence>)"));

    EXPECT_EQ(run(tree), BT::NodeStatus::SUCCESS);
    EXPECT_EQ(tree.rootBlackboard()->get<std::string>("message"), "nothing to clean");
    const std::lock_guard<std::mutex> lock(mutex);
    EXPECT_THAT(reports, ::testing::ElementsAre(4U, 1005U));
}

TEST_F(CanopyNodes, ReportViewpointWithoutItsViewpointFailsAndSaysSo)
{
    Stubs stubs;
    stubs.start();
    auto tree = stubs.factory().createTreeFromText(
        treeOf(R"(<ReportViewpoint reached="true" message="{message}"/>)"));

    EXPECT_EQ(run(tree), BT::NodeStatus::FAILURE);
    EXPECT_EQ(tree.rootBlackboard()->get<std::string>("message"), "needs viewpoint_id and reached");
}

TEST_F(CanopyNodes, QueriesFindObjectsAndApproachPosesHandOnWhatCanopyFound)
{
    Stubs      stubs;
    const auto find = stubs.server->create_service<canopy_msgs::srv::FindObjects>(
        "/canopy/find_objects",
        [](const std::shared_ptr<canopy_msgs::srv::FindObjects::Request>&  request,
           const std::shared_ptr<canopy_msgs::srv::FindObjects::Response>& response) {
            response->found = request->query == "mug" && request->relation == "on";
            if (response->found)
            {
                response->objects.resize(2);
                response->objects[0].id = "O2";
                response->objects[1].id = "O4";
            }
        });
    const auto approach = stubs.server->create_service<canopy_msgs::srv::GetApproachPose>(
        "/canopy/get_approach_pose",
        [](const std::shared_ptr<canopy_msgs::srv::GetApproachPose::Request>&  request,
           const std::shared_ptr<canopy_msgs::srv::GetApproachPose::Response>& response) {
            response->success              = request->target == "O2" && request->robot == "beta";
            response->target_id            = request->target;
            response->pose.pose.position.y = 2.5;
        });
    stubs.start();
    auto tree = stubs.factory().createTreeFromText(treeOf(R"(
        <Sequence>
          <FindObjects query="mug" relation="on" relation_object_id="O9" object_id="{best}"
                       object_ids="{all}"/>
          <GetApproachPose target="{best}" robot="beta" pose="{pose}" target_id="{at}"/>
          <Inverter><FindObjects query="vase"/></Inverter>
        </Sequence>)"));

    EXPECT_EQ(run(tree), BT::NodeStatus::SUCCESS);
    const auto& board = *tree.rootBlackboard();
    EXPECT_EQ(board.get<std::string>("best"), "O2");
    EXPECT_THAT(board.get<std::vector<std::string>>("all"), ::testing::ElementsAre("O2", "O4"));
    EXPECT_EQ(board.get<std::string>("at"), "O2");
    EXPECT_DOUBLE_EQ(board.get<geometry_msgs::msg::PoseStamped>("pose").pose.position.y, 2.5);
}

TEST_F(CanopyNodes, AServerThatIsNotThereIsWaitedForOnlyAsLongAsTheTreeSays)
{
    Stubs stubs;
    stubs.start();
    auto tree = stubs.factory().createTreeFromText(
        treeOf(R"(<LookNow timeout_s="60" server_timeout_s="0.2" message="{message}"/>)"));

    const auto started = std::chrono::steady_clock::now();
    EXPECT_EQ(run(tree), BT::NodeStatus::FAILURE);
    EXPECT_LT(std::chrono::steady_clock::now() - started, 3s);
    EXPECT_EQ(tree.rootBlackboard()->get<std::string>("message"), "/canopy/look_now is not there");
}

TEST_F(CanopyNodes, LookNowAsksForWhatTheTaskNamesAndHandsOnWhatChanged)
{
    using LookNowSrv = canopy_msgs::srv::LookNow;
    Stubs               stubs;
    std::mutex          mutex;
    LookNowSrv::Request asked;  // Guarded by mutex.
    const auto          look = stubs.server->create_service<LookNowSrv>(
        "/canopy/look_now",
        [&](const std::shared_ptr<LookNowSrv::Request>&  request,
            const std::shared_ptr<LookNowSrv::Response>& response) {
            const std::lock_guard<std::mutex> lock(mutex);
            asked             = *request;
            response->success = true;
            response->message = "saw 2 objects";
            response->objects.resize(2);
            response->objects[0].id = "O2";
            response->objects[1].id = "O7";
            const auto happened     = [&](const std::string& id, const std::string& kind) {
                canopy_msgs::msg::ObjectEvent event;
                event.id   = id;
                event.kind = kind;
                response->events.push_back(event);
            };
            happened("O7", "appeared");
            happened("O3", "missing");
            happened("O3", "removed");
            happened("O2", "moved");
        });
    stubs.start();
    auto tree = stubs.factory().createTreeFromText(treeOf(R"(
        <LookNow cameras="head" also="toy robot;tea tin" save="false" timeout_s="12"
                 object_ids="{saw}" appeared="{new}" moved="{moved}" gone="{gone}"/>)"));

    EXPECT_EQ(run(tree), BT::NodeStatus::SUCCESS);
    const auto& board = *tree.rootBlackboard();
    const auto  ids   = [&board](const std::string& key) {
        return board.get<std::vector<std::string>>(key);
    };
    EXPECT_THAT(ids("saw"), ::testing::ElementsAre("O2", "O7"));
    EXPECT_THAT(ids("new"), ::testing::ElementsAre("O7"));
    EXPECT_THAT(ids("moved"), ::testing::ElementsAre("O2"));
    EXPECT_THAT(ids("gone"), ::testing::ElementsAre("O3"));
    const std::lock_guard<std::mutex> lock(mutex);
    EXPECT_THAT(asked.cameras, ::testing::ElementsAre("head"));
    EXPECT_THAT(asked.also, ::testing::ElementsAre("toy robot", "tea tin"));
    EXPECT_FALSE(asked.save);
    // canopy's own limit comes first, so the node hears why there was no look.
    EXPECT_FLOAT_EQ(asked.timeout_s, 10.0F);
}

TEST_F(CanopyNodes, LookNowLooksThroughEveryCameraAndSavesUnlessToldOtherwise)
{
    using LookNowSrv = canopy_msgs::srv::LookNow;
    Stubs             stubs;
    std::atomic<bool> as_expected{ false };
    const auto        look = stubs.server->create_service<LookNowSrv>(
        "/canopy/look_now",
        [&](const std::shared_ptr<LookNowSrv::Request>&  request,
            const std::shared_ptr<LookNowSrv::Response>& response) {
            as_expected = request->cameras.empty() && request->also.empty() && request->save;
            response->message = "the robot kept moving";
        });
    stubs.start();
    auto tree =
        stubs.factory().createTreeFromText(treeOf(R"(<LookNow also="" message="{message}"/>)"));

    EXPECT_EQ(run(tree), BT::NodeStatus::FAILURE);
    EXPECT_TRUE(as_expected);
    EXPECT_EQ(tree.rootBlackboard()->get<std::string>("message"), "the robot kept moving");
}

TEST_F(CanopyNodes, ReportsOfAPickAndAPlaceNameTheHandAndTheObject)
{
    using Handling = canopy_msgs::srv::ReportHandling;
    Stubs                          stubs;
    std::mutex                     mutex;
    std::vector<Handling::Request> asked;  // Guarded by mutex.
    const auto                     report = stubs.server->create_service<Handling>(
        "/canopy/report_handling",
        [&](const std::shared_ptr<Handling::Request>&  request,
            const std::shared_ptr<Handling::Response>& response) {
            const std::lock_guard<std::mutex> lock(mutex);
            asked.push_back(*request);
            response->success   = request->action != Handling::Request::LOST;
            response->object_id = response->success ? "O12" : "";
            response->message   = response->success ? "" : "holds nothing";
        });
    stubs.start();
    auto tree = stubs.factory().createTreeFromText(treeOf(R"(
        <Sequence>
          <ReportPicked hand_frame="left_palm" object_id="mug_4" words="red mug" world_id="{picked}"/>
          <ReportPlaced hand_frame="left_palm" world_id="{placed}"/>
          <Inverter><ReportPlaced hand_frame="left_palm" lost="true"/></Inverter>
          <Inverter><ReportPicked hand_frame="left_palm"/></Inverter>
          <Inverter><ReportPlaced hand_frame=""/></Inverter>
        </Sequence>)"));

    EXPECT_EQ(run(tree), BT::NodeStatus::SUCCESS);
    EXPECT_EQ(tree.rootBlackboard()->get<std::string>("picked"), "O12");
    EXPECT_EQ(tree.rootBlackboard()->get<std::string>("placed"), "O12");
    const std::lock_guard<std::mutex> lock(mutex);
    ASSERT_EQ(asked.size(), 3U);  // The last two say too little to be sent.
    EXPECT_EQ(asked[0].action, Handling::Request::PICKED);
    EXPECT_EQ(asked[0].hand_frame, "left_palm");
    EXPECT_EQ(asked[0].object_id, "mug_4");
    EXPECT_EQ(asked[0].words, "red mug");
    EXPECT_EQ(asked[1].action, Handling::Request::PLACED);
    EXPECT_EQ(asked[2].action, Handling::Request::LOST);
}

/// A set_pace stub that keeps what it was asked.
struct PaceStub
{
    std::mutex                                            mutex;
    std::vector<std::string>                              asked;  // Guarded by mutex.
    rclcpp::Service<canopy_msgs::srv::SetPace>::SharedPtr service;

    void serveOn(const rclcpp::Node::SharedPtr& node)
    {
        using SetPace = canopy_msgs::srv::SetPace;
        service       = node->create_service<SetPace>(
            "/canopy/set_pace",
            [this](
                const std::shared_ptr<SetPace::Request>&  request,
                const std::shared_ptr<SetPace::Response>& response) {
                const std::lock_guard<std::mutex> lock(mutex);
                asked.push_back(request->pace + (request->for_s > 0.0F ? " for a while" : ""));
                response->success = true;
            });
    }

    /// What was asked, once @p count requests are in or a second has passed.
    std::vector<std::string> after(std::size_t count)
    {
        const auto deadline = std::chrono::steady_clock::now() + 1s;
        while (std::chrono::steady_clock::now() < deadline)
        {
            {
                const std::lock_guard<std::mutex> lock(mutex);
                if (asked.size() >= count)
                {
                    return asked;
                }
            }
            std::this_thread::sleep_for(10ms);
        }
        const std::lock_guard<std::mutex> lock(mutex);
        return asked;
    }
};

TEST_F(CanopyNodes, WithPaceHoldsThePaceWhileItsChildRunsAndThenLetsGo)
{
    Stubs    stubs;
    PaceStub stub;
    stub.serveOn(stubs.server);
    stubs.start();
    // hold_s is renewed at half of it: once here, 0.5 s into the child's 0.8 s.
    auto tree = stubs.factory().createTreeFromText(
        treeOf(R"(<WithPace pace="explore" hold_s="1.0"><Sleep msec="800"/></WithPace>)"));

    // Discovery of the stub may take a moment, and the child does not wait for it.
    const auto deadline = std::chrono::steady_clock::now() + 5s;
    const auto client = stubs.client->create_client<canopy_msgs::srv::SetPace>("/canopy/set_pace");
    ASSERT_TRUE(client->wait_for_service(deadline - std::chrono::steady_clock::now()));
    EXPECT_EQ(run(tree), BT::NodeStatus::SUCCESS);
    const std::vector<std::string> asked = stub.after(3);
    ASSERT_GE(asked.size(), 2U);
    EXPECT_EQ(asked.front(), "explore for a while");
    EXPECT_EQ(asked.back(), "auto");
    EXPECT_EQ(std::ranges::count(asked, "auto"), 1);
}

TEST_F(CanopyNodes, WithPaceLetsGoWhenItIsHalted)
{
    Stubs    stubs;
    PaceStub stub;
    stub.serveOn(stubs.server);
    stubs.start();
    const auto client = stubs.client->create_client<canopy_msgs::srv::SetPace>("/canopy/set_pace");
    ASSERT_TRUE(client->wait_for_service(5s));
    auto tree = stubs.factory().createTreeFromText(
        treeOf(R"(<WithPace pace="routine"><Sleep msec="60000"/></WithPace>)"));
    EXPECT_EQ(run(tree, 1s), BT::NodeStatus::RUNNING);
    tree.haltTree();
    EXPECT_THAT(stub.after(2), ::testing::ElementsAre("routine for a while", "auto"));
}

TEST_F(CanopyNodes, WithPaceRunsItsChildWhetherCanopyIsThereOrNot)
{
    Stubs stubs;
    stubs.start();
    auto tree = stubs.factory().createTreeFromText(
        treeOf(R"(<WithPace pace="explore"><Sleep msec="50"/></WithPace>)"));
    EXPECT_EQ(run(tree), BT::NodeStatus::SUCCESS);
    auto wrong = stubs.factory().createTreeFromText(
        treeOf(R"(<WithPace pace="fast"><AlwaysSuccess/></WithPace>)"));
    EXPECT_EQ(run(wrong), BT::NodeStatus::FAILURE);
}

TEST_F(CanopyNodes, LookAroundTurnsByTheDifferenceToEachNextHeading)
{
    using Spin = nav2_msgs::action::Spin;
    Stubs              stubs;
    std::mutex         mutex;
    std::vector<float> turns;  // Guarded by mutex.
    const auto         server = rclcpp_action::create_server<Spin>(
        stubs.server,
        "spin",
        [&](const rclcpp_action::GoalUUID&, const std::shared_ptr<const Spin::Goal>& goal) {
            const std::lock_guard<std::mutex> lock(mutex);
            turns.push_back(goal->target_yaw);
            return rclcpp_action::GoalResponse::ACCEPT_AND_EXECUTE;
        },
        [](const std::shared_ptr<rclcpp_action::ServerGoalHandle<Spin>>&) {
            return rclcpp_action::CancelResponse::ACCEPT;
        },
        [](const std::shared_ptr<rclcpp_action::ServerGoalHandle<Spin>>& handle) {
            handle->succeed(std::make_shared<Spin::Result>());
        });
    stubs.start();
    auto tree = stubs.factory().createTreeFromText(
        treeOf(R"(<LookAround headings="{headings}" dwell_s="0.0"/>)"));
    const auto headings =
        std::make_shared<std::deque<double>>(std::deque<double>{ 0.5, 2.0, -2.5 });
    tree.rootBlackboard()->set<BT::SharedQueue<double>>("headings", headings);

    EXPECT_EQ(run(tree), BT::NodeStatus::SUCCESS);
    EXPECT_EQ(headings->size(), 3U);  // Read, not consumed.
    const std::lock_guard<std::mutex> lock(mutex);
    // From -2.5 to 2.0 is 1.78 rad the short way round, not -4.5.
    EXPECT_THAT(
        turns,
        ::testing::ElementsAre(
            ::testing::FloatNear(1.5F, 1e-5F),
            ::testing::FloatNear(static_cast<float>(2.0 * std::numbers::pi - 4.5), 1e-5F)));
}

/// Says on canopy's `looked`, ten times a second, that it has had still views since @p ago.
rclcpp::TimerBase::SharedPtr
sayLooked(const rclcpp::Node::SharedPtr& node, const rclcpp::Duration& ago)
{
    const auto publisher = node->create_publisher<std_msgs::msg::Header>("/canopy/looked", 1);
    return node->create_wall_timer(100ms, [node, publisher, ago] {
        std_msgs::msg::Header looked;
        looked.frame_id = "alpha/base";
        looked.stamp    = node->now() - ago;
        publisher->publish(looked);
    });
}

TEST_F(CanopyNodes, DwellEndsWithTheCamerasViewsAndNotWithThoseFromBefore)
{
    const auto dwelt = [](const rclcpp::Duration& ago, const std::string& ports) {
        Stubs      stubs;
        const auto saying = sayLooked(stubs.server, ago);
        stubs.start();
        auto       tree    = stubs.factory().createTreeFromText(treeOf("<Dwell " + ports + "/>"));
        const auto started = std::chrono::steady_clock::now();
        EXPECT_EQ(run(tree), BT::NodeStatus::SUCCESS);
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    };
    EXPECT_LT(dwelt(rclcpp::Duration(0ns), R"(dwell_s="4.0")"), 3.0);
    EXPECT_GE(dwelt(rclcpp::Duration(60s), R"(dwell_s="1.0")"), 1.0);
    EXPECT_GE(dwelt(rclcpp::Duration(0ns), R"(dwell_s="1.0" looked="")"), 1.0);
    // Of several robots, only its own cameras.
    EXPECT_LT(dwelt(rclcpp::Duration(0ns), R"(dwell_s="4.0" base_frame="alpha/base")"), 3.0);
    EXPECT_GE(dwelt(rclcpp::Duration(0ns), R"(dwell_s="1.0" base_frame="beta/base")"), 1.0);
}

TEST_F(CanopyNodes, LookAroundHaltedBeforeItsTurnIsAnsweredCancelsTheTurn)
{
    using Spin = nav2_msgs::action::Spin;
    Stubs                                                  stubs;
    std::atomic<bool>                                      sent{ false };
    std::atomic<bool>                                      cancelled{ false };
    std::mutex                                             mutex;
    std::shared_ptr<rclcpp_action::ServerGoalHandle<Spin>> turning;  // Guarded by mutex.
    const auto server = rclcpp_action::create_server<Spin>(
        stubs.server,
        "spin",
        [&](const rclcpp_action::GoalUUID&, const std::shared_ptr<const Spin::Goal>&) {
            sent = true;
            return rclcpp_action::GoalResponse::ACCEPT_AND_EXECUTE;
        },
        [&](const std::shared_ptr<rclcpp_action::ServerGoalHandle<Spin>>&) {
            cancelled = true;
            return rclcpp_action::CancelResponse::ACCEPT;
        },
        [&](const std::shared_ptr<rclcpp_action::ServerGoalHandle<Spin>>& handle) {
            const std::lock_guard<std::mutex> lock(mutex);
            turning = handle;  // Turns until cancelled.
        });
    stubs.start();
    const auto probe = rclcpp_action::create_client<Spin>(stubs.client, "spin");
    ASSERT_TRUE(probe->wait_for_action_server(5s));
    auto tree = stubs.factory().createTreeFromText(
        treeOf(R"(<LookAround headings="{headings}" dwell_s="0.0"/>)"));
    tree.rootBlackboard()->set<BT::SharedQueue<double>>(
        "headings",
        std::make_shared<std::deque<double>>(std::deque<double>{ 0.0, 1.5 }));

    // The second tick sends the turn; the halt comes before any tick reads its answer.
    ASSERT_EQ(tree.tickOnce(), BT::NodeStatus::RUNNING);
    ASSERT_EQ(tree.tickOnce(), BT::NodeStatus::RUNNING);
    const auto deadline = std::chrono::steady_clock::now() + 5s;
    while (!sent && std::chrono::steady_clock::now() < deadline)
    {
        std::this_thread::sleep_for(5ms);
    }
    ASSERT_TRUE(sent);
    tree.haltTree();

    while (!cancelled && std::chrono::steady_clock::now() < deadline)
    {
        std::this_thread::sleep_for(5ms);
    }
    EXPECT_TRUE(cancelled);
    const std::lock_guard<std::mutex> lock(mutex);
    if (turning != nullptr && turning->is_canceling())
    {
        turning->canceled(std::make_shared<Spin::Result>());
    }
}

TEST_F(CanopyNodes, RegistrationTakesTheNodeTheRootBlackboardHolds)
{
    Stubs         stubs;
    ViewpointStub stub;
    stub.answer = [](int, NextViewpointSrv::Response& response) {
        response.status = NextViewpointSrv::Response::STATUS_DONE;
    };
    stub.serveOn(stubs.server);
    stubs.start();
    BT::BehaviorTreeFactory factory;
    registerNodes(factory);
    const std::string xml = treeOf(R"(<NextViewpoint outcome="{outcome}"/>)");

    EXPECT_THROW(std::ignore = factory.createTreeFromText(xml), BT::RuntimeError);

    auto board = BT::Blackboard::create();
    board->set<rclcpp::Node::SharedPtr>("node", stubs.client);
    auto tree = factory.createTreeFromText(xml, board);
    EXPECT_EQ(run(tree), BT::NodeStatus::FAILURE);
    EXPECT_EQ(board->get<std::string>("outcome"), "done");
}

}  // namespace
}  // namespace canopy_behaviors
