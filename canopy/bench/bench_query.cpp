/**
 * @file bench_query.cpp
 * @brief find_objects' cost on a world of 1,000 and 10,000 objects: plain text, and a relation
 *        with distance and belief filters.
 */

#include <benchmark/benchmark.h>

#include <cmath>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "canopy/query/object_query.hpp"

namespace canopy::bench
{
namespace
{

/// @p count objects over a 40 m square: tables, each with a mug, and clutter of other labels.
WorldSnapshot worldOf(int count)
{
    WorldSnapshot world;
    world.min_observations = 1;
    world.rooms            = std::make_shared<const RoomModel>();
    std::mt19937                           random(7);
    std::uniform_real_distribution<double> where(0.0, 40.0);
    const std::vector<std::string> labels{ "chair", "book", "bottle", "plant", "lamp", "box" };
    for (int id = 1; id <= count; ++id)
    {
        MappedObject object;
        object.id           = id;
        object.observations = 3;
        object.box_size     = { 0.3, 0.3 };
        object.last_seen    = id;
        object.existence    = ExistenceBelief({}, object.last_seen);
        if (id % 10 == 1)
        {
            object.votes["table"] = 1.0F;
            object.box_centre     = { where(random), where(random) };
            object.box_size       = { 1.2, 0.8 };
            object.z_max = object.top = 0.75;
        }
        else if (id % 10 == 2)
        {
            object.votes["mug"] = 1.0F;
            object.support      = id - 1;
            object.box_centre   = Eigen::Vector2d::Zero();
            object.z_min        = 0.75;
            object.z_max        = 0.85;
        }
        else
        {
            object.votes[labels[static_cast<std::size_t>(id) % labels.size()]] = 1.0F;
            object.box_centre = { where(random), where(random) };
            object.z_max      = 0.5;
        }
        world.objects.push_back(std::make_shared<const MappedObject>(std::move(object)));
    }
    return world;
}

void queryByText(benchmark::State& state)
{
    const WorldSnapshot world = worldOf(static_cast<int>(state.range(0)));
    const RoomTypeTable types;
    const SearchParams  params;
    ObjectQuery         query;
    query.text  = "mug";
    query.now_s = 100.0;
    for (auto _ : state)
    {
        benchmark::DoNotOptimize(runQuery(world, query, types, params));
    }
}
BENCHMARK(queryByText)->Arg(1000)->Arg(10000)->Unit(benchmark::kMicrosecond);

void queryARelationNearby(benchmark::State& state)
{
    const WorldSnapshot world = worldOf(static_cast<int>(state.range(0)));
    const RoomTypeTable types;
    const SearchParams  params;
    ObjectQuery         query;
    query.text            = "mug";
    query.relation        = Relation::kOn;
    query.relation_object = 11;
    query.near            = Eigen::Vector2d(20.0, 20.0);
    query.near_radius_m   = 30.0;
    query.min_existence   = 0.5;
    query.now_s           = 100.0;
    for (auto _ : state)
    {
        benchmark::DoNotOptimize(runQuery(world, query, types, params));
    }
}
BENCHMARK(queryARelationNearby)->Arg(1000)->Arg(10000)->Unit(benchmark::kMicrosecond);

}  // namespace
}  // namespace canopy::bench
