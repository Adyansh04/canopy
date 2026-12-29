/**
 * @file bench_fusion.cpp
 * @brief Timings of canopy's per-frame work: coverage credit, mask fusion, absence checks, belief
 * updates, object search, 3D observations and snapshots, on an 848 x 480 depth frame from the
 * example apartment.
 *
 * Built with `-DCANOPY_BENCHMARKS=ON`, run as `build/canopy/bench_canopy`; not a test.
 */

#include <benchmark/benchmark.h>

#include <Eigen/Geometry>
#include <array>
#include <cmath>
#include <cstdint>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <string_view>
#include <vector>

#include "bench_fixtures.hpp"
#include "canopy/map/coverage_map.hpp"
#include "canopy/objects/object_map.hpp"
#include "canopy/objects/object_search.hpp"
#include "canopy/observations/camera_lift.hpp"
#include "canopy/observations/observation.hpp"
#include "canopy/rooms/room_model.hpp"
#include "canopy/rooms/room_typing.hpp"
#include "canopy/world/world_snapshot.hpp"

namespace canopy::bench
{
namespace
{

/// The node's camera path for one frame: each mask lifted into @p batch, then the frame, which
/// shows what is gone.
FusionOutcome fuseFrame(
    ObjectMap& map, const std::vector<MaskInput>& masks, const FrameInput& frame,
    ObservationBatch& batch)
{
    batch.clear();
    const LiftParams  lift = map.liftParams();
    const Intrinsics& k    = frame.intrinsics;
    for (const MaskInput& mask : masks)
    {
        std::optional<Observation> observation = liftMask(mask, frame, lift, batch);
        if (!observation)
        {
            continue;
        }
        observation->crop = CropView{ .x            = mask.x,
                                      .y            = mask.y,
                                      .width        = mask.width,
                                      .height       = mask.height,
                                      .image_width  = k.width,
                                      .image_height = k.height,
                                      .cx           = static_cast<float>(k.cx),
                                      .cy           = static_cast<float>(k.cy) };
        batch.add(*observation);
    }
    batch.add(SourceView{ DepthView{ .stamp           = frame.stamp,
                                     .depth           = frame.depth,
                                     .intrinsics      = k,
                                     .map_from_camera = frame.map_from_camera } });
    return map.integrate(batch, frame.stamp);
}

/// An object map that has seen @p masks twice, far enough apart to confirm every object.
ObjectMap confirmedMap(const std::vector<MaskInput>& masks, FrameInput frame)
{
    ObjectMap        map;
    ObservationBatch batch;
    frame.stamp = 1.0;
    static_cast<void>(fuseFrame(map, masks, frame, batch));
    frame.stamp = 2.0;
    static_cast<void>(fuseFrame(map, masks, frame, batch));
    return map;
}

void creditADepthFrame(benchmark::State& state)
{
    const cv::Mat      cells    = apartment();
    const GridGeometry geometry = geometryOf(cells);
    const FloorView    view(openestSpot(cells, geometry));
    CoverageMap        coverage;
    coverage.setMap(cells, geometry);
    for (auto _ : state)
    {
        benchmark::DoNotOptimize(coverage.integrate(view.image(), view.intrinsics, view.pose));
    }
}
BENCHMARK(creditADepthFrame)->Unit(benchmark::kMillisecond);

/// Eight masks over the bare floor: lifting runs, and the floor cut leaves nothing to fuse.
void fuseAFramesMasks(benchmark::State& state)
{
    const cv::Mat                   cells = apartment();
    const FloorView                 view(openestSpot(cells, geometryOf(cells)));
    const std::vector<std::uint8_t> filled(96 * 72, 255);
    const std::vector<cv::Rect>     rois  = clutterRois();
    const std::vector<MaskInput>    masks = masksOver(rois, filled, "box");
    const FrameInput                frame{ .stamp           = 1.0,
                                           .depth           = view.image(),
                                           .intrinsics      = view.intrinsics,
                                           .map_from_camera = view.pose };
    ObservationBatch                batch;
    for (auto _ : state)
    {
        state.PauseTiming();
        ObjectMap map;
        state.ResumeTiming();
        benchmark::DoNotOptimize(fuseFrame(map, masks, frame, batch));
    }
}
BENCHMARK(fuseAFramesMasks)->Unit(benchmark::kMillisecond);

/// Eight masks over things standing on the floor, seen again by a map that knows all eight: the
/// association and absorption a viewpoint's dwell repeats every frame.
void fuseIntoAWarmMap(benchmark::State& state)
{
    const cv::Mat               cells = apartment();
    FloorView                   view(openestSpot(cells, geometryOf(cells)));
    const std::vector<cv::Rect> rois = clutterRois();
    view.standUp(rois, 0.6F);
    const std::vector<std::uint8_t> filled(96 * 72, 255);
    const std::vector<MaskInput>    masks = masksOver(rois, filled, "box");
    FrameInput                      frame{ .stamp           = 3.0,
                                           .depth           = view.image(),
                                           .intrinsics      = view.intrinsics,
                                           .map_from_camera = view.pose };
    const ObjectMap                 warm = confirmedMap(masks, frame);
    state.counters["objects"]            = static_cast<double>(warm.objects().size());
    ObservationBatch batch;
    for (auto _ : state)
    {
        state.PauseTiming();
        ObjectMap map = warm;
        state.ResumeTiming();
        benchmark::DoNotOptimize(fuseFrame(map, masks, frame, batch));
    }
}
BENCHMARK(fuseIntoAWarmMap)->Unit(benchmark::kMillisecond);

/// The same eight objects gone: a frame without masks whose depth sees through where they stood.
void checkAbsenceOfMissingObjects(benchmark::State& state)
{
    const cv::Mat               cells = apartment();
    FloorView                   standing(openestSpot(cells, geometryOf(cells)));
    const FloorView             bare(openestSpot(cells, geometryOf(cells)));
    const std::vector<cv::Rect> rois = clutterRois();
    standing.standUp(rois, 0.6F);
    const std::vector<std::uint8_t> filled(96 * 72, 255);
    const ObjectMap                 warm = confirmedMap(
        masksOver(rois, filled, "box"),
        FrameInput{ .depth           = standing.image(),
                                    .intrinsics      = standing.intrinsics,
                                    .map_from_camera = standing.pose });
    const std::vector<MaskInput> none;
    const FrameInput             frame{ .stamp           = 3.0,
                                        .depth           = bare.image(),
                                        .intrinsics      = bare.intrinsics,
                                        .map_from_camera = bare.pose };
    state.counters["objects"] = static_cast<double>(warm.objects().size());
    std::int64_t voxels       = 0;
    for (const MappedObject& object : warm.objects())
    {
        voxels += static_cast<std::int64_t>(object.voxels.size());
    }
    ObservationBatch batch;
    for (auto _ : state)
    {
        state.PauseTiming();
        ObjectMap map = warm;
        state.ResumeTiming();
        benchmark::DoNotOptimize(fuseFrame(map, none, frame, batch));
    }
    // Items are voxels tested against the depth.
    state.SetItemsProcessed(state.iterations() * voxels);
}
BENCHMARK(checkAbsenceOfMissingObjects)->Unit(benchmark::kMillisecond);

/// One belief update, detections and absences in turn.
void updateABelief(benchmark::State& state)
{
    ExistenceBelief belief({}, 0.0);
    double          stamp    = 0.0;
    bool            detected = false;
    for (auto _ : state)
    {
        stamp += 0.1;
        detected = !detected;
        belief.observe(stamp, detected, SensorReliability{});
        benchmark::DoNotOptimize(belief.probability(stamp));
    }
}
BENCHMARK(updateABelief);

/// L2-normalised Gaussian vectors, the shape of SigLIP 2's 1152-wide embeddings.
Embedding randomEmbedding(std::mt19937& random)
{
    std::normal_distribution<float> gauss;
    Embedding                       embedding(1152);
    double                          norm = 0.0;
    for (float& value : embedding)
    {
        value = gauss(random);
        norm += static_cast<double>(value) * value;
    }
    const auto scale = static_cast<float>(1.0 / std::sqrt(norm));
    for (float& value : embedding)
    {
        value *= scale;
    }
    return embedding;
}

/// A query against a map of `state.range(0)` labelled, embedded objects.
void searchManyObjects(benchmark::State& state)
{
    static constexpr std::array<std::string_view, 8> kLabels{ "mug",   "chair", "table", "sofa",
                                                              "plant", "lamp",  "book",  "box" };
    std::mt19937                                     random(7);
    std::vector<MappedObject> objects(static_cast<std::size_t>(state.range(0)));
    for (std::size_t i = 0; i < objects.size(); ++i)
    {
        objects[i].id = static_cast<int>(i) + 1;
        objects[i].votes.emplace(kLabels[i % kLabels.size()], 1.0F);
        objects[i].embedding = randomEmbedding(random);
    }
    std::vector<const MappedObject*> candidates;
    candidates.reserve(objects.size());
    for (const MappedObject& object : objects)
    {
        candidates.push_back(&object);
    }
    const RoomTypeTable types =
        RoomTypeTable::fromYaml(std::string(CANOPY_BENCH_CONFIG) + "/room_types.yaml");
    const std::vector<float> query = randomEmbedding(random);
    for (auto _ : state)
    {
        benchmark::DoNotOptimize(searchObjects(candidates, "red mug", query, types, {}));
    }
}
BENCHMARK(searchManyObjects)->Arg(1000)->Arg(10000)->Unit(benchmark::kMillisecond);

/// One 3D detector observation of `state.range(0)` points, a cabinet's front and top, fused into a
/// map that already holds the cabinet: the observations_3d source's work per detection.
void fuseA3dObservation(benchmark::State& state)
{
    const auto                            count = static_cast<std::size_t>(state.range(0));
    std::vector<Eigen::Vector3f>          returns;
    std::mt19937                          random(5);
    std::uniform_real_distribution<float> along(0.0F, 1.0F);
    for (std::size_t i = 0; i < count; ++i)
    {
        // Half on the front face, half on the top: a 0.6 x 0.4 x 0.8 m cabinet from (2.8, 0.8).
        const float u = along(random);
        const float v = along(random);
        returns.emplace_back(
            i % 2 == 0 ? Eigen::Vector3f(2.8F, 0.8F + (0.4F * u), 0.8F * v) :
                         Eigen::Vector3f(2.8F + (0.6F * u), 0.8F + (0.4F * v), 0.8F));
    }
    ObservationBatch batch;
    const auto       observe = [&](double stamp) {
        batch.clear();
        Observation observation;
        observation.stamp = stamp;
        observation.label = batch.keepText("cabinet");
        observation.score = 0.8F;
        const auto points = batch.allocatePoints(returns.size());
        std::ranges::copy(returns, points.begin());
        observation.points = points;
        batch.add(observation);
    };
    ObjectMap warm;
    observe(1.0);
    static_cast<void>(warm.integrate(batch, 1.0));
    observe(2.0);
    for (auto _ : state)
    {
        state.PauseTiming();
        ObjectMap map = warm;
        state.ResumeTiming();
        benchmark::DoNotOptimize(map.integrate(batch, 2.0));
    }
}
BENCHMARK(fuseA3dObservation)->Arg(1000)->Arg(10000)->Unit(benchmark::kMillisecond);

/// The snapshot after a batch: eight of `state.range(0)` objects and the coverage changed, the
/// rest compared and shared.
void snapshotAfterABatch(benchmark::State& state)
{
    std::mt19937              random(11);
    std::vector<MappedObject> objects(static_cast<std::size_t>(state.range(0)));
    for (std::size_t i = 0; i < objects.size(); ++i)
    {
        objects[i].id = static_cast<int>(i) + 1;
        objects[i].votes.emplace("box", 1.0F);
        objects[i].embedding = randomEmbedding(random);
        objects[i].voxels.resize(200);
        for (std::size_t v = 0; v < objects[i].voxels.size(); ++v)
        {
            objects[i].voxels[v] = (i << 20) + v;
        }
    }
    const int          count    = static_cast<int>(objects.size());
    const cv::Mat      cells    = apartment();
    const GridGeometry geometry = geometryOf(cells);
    CoverageMap        coverage;
    coverage.setMap(cells, geometry);
    const RoomModel rooms;
    ObjectMap       map;
    map.restore(std::move(objects), count + 1);
    const auto        fitted  = std::make_shared<const FittedBoxes>();
    const auto        passers = std::make_shared<const std::vector<Passer>>();
    const WorldLayers layers{ .geometry = &geometry,
                              .cells    = &cells,
                              .plan     = &cells,
                              .coverage = &coverage,
                              .rooms    = &rooms,
                              .fitted   = &fitted,
                              .objects  = &map,
                              .passers  = &passers };
    SnapshotBuilder   builder;
    benchmark::DoNotOptimize(builder.build(layers));
    int round = 0;
    for (auto _ : state)
    {
        state.PauseTiming();
        for (int i = 0; i < 8; ++i)
        {
            map.find(1 + ((round * 8 + i) % count))->observations += 1;
        }
        coverage.markUnobservable(round % static_cast<int>(geometry.cellCount()));
        ++round;
        state.ResumeTiming();
        benchmark::DoNotOptimize(builder.build(layers));
    }
}
BENCHMARK(snapshotAfterABatch)->Arg(60)->Arg(1000)->Arg(10000)->Unit(benchmark::kMillisecond);

}  // namespace
}  // namespace canopy::bench
