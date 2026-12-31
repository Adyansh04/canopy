/**
 * @file world_snapshot.cpp
 * @brief Snapshots of the world model that share what did not change.
 */

#include "canopy/world/world_snapshot.hpp"

#include <algorithm>

namespace canopy
{

Footprint WorldSnapshot::footprintOf(const MappedObject& object) const
{
    if (fitted)
    {
        if (const auto box = fitted->find(object.id); box != fitted->end())
        {
            return box->second;
        }
    }
    return object.box();
}

const Room* WorldSnapshot::roomAt(double x, double y) const
{
    return rooms ? rooms->byLabel(rooms->labelAt(x, y)) : nullptr;
}

std::vector<const MappedObject*> WorldSnapshot::objectPointers() const
{
    std::vector<const MappedObject*> pointers;
    pointers.reserve(objects.size());
    for (const auto& object : objects)
    {
        pointers.push_back(object.get());
    }
    return pointers;
}

std::shared_ptr<const WorldSnapshot> SnapshotBuilder::build(const WorldLayers& layers)
{
    const Versions now{ .geometry = *layers.geometry,
                        .cells    = layers.cells->data,
                        .plan     = layers.plan->data,
                        .coverage = layers.coverage->version(),
                        .rooms    = layers.rooms->version(),
                        .objects  = layers.objects->version(),
                        .fitted   = layers.fitted->get(),
                        .passers  = layers.passers->get() };
    if (last_ && now == versions_)
    {
        return last_;
    }
    auto next              = std::make_shared<WorldSnapshot>();
    next->sequence         = last_ ? last_->sequence + 1 : 1;
    next->geometry         = *layers.geometry;
    next->cells            = *layers.cells;
    next->plan             = *layers.plan;
    next->fitted           = *layers.fitted;
    next->passers          = *layers.passers;
    next->min_observations = layers.objects->params().min_observations;
    next->coverage         = last_ && now.coverage == versions_.coverage ?
                                 last_->coverage :
                                 std::make_shared<const CoverageMap>(*layers.coverage);
    next->rooms            = last_ && now.rooms == versions_.rooms ?
                                 last_->rooms :
                                 std::make_shared<const RoomModel>(*layers.rooms);
    if (last_ && now.objects == versions_.objects)
    {
        next->objects = last_->objects;
        next->events  = last_->events;
        next->told    = last_->told;
    }
    else
    {
        const std::vector<MappedObject>& objects = layers.objects->objects();
        const std::vector<HeldObject>&   held    = layers.objects->held();
        next->objects.reserve(objects.size() + held.size());
        // Most stand in the list where they stood before; the others are looked for by their ids.
        bool       in_place = last_ != nullptr;
        const auto share    = [&](const MappedObject& object) {
            const std::size_t slot = next->objects.size();
            const bool        there =
                last_ && slot < last_->objects.size() && last_->objects[slot]->id == object.id;
            in_place = in_place && there;
            const std::shared_ptr<const MappedObject>* copy =
                there ? &last_->objects[slot] : lastCopy(object.id);
            next->objects.push_back(
                copy != nullptr && **copy == object ? *copy :
                                                      std::make_shared<const MappedObject>(object));
        };
        std::ranges::for_each(objects, share);
        std::ranges::for_each(held, share, &HeldObject::object);
        next->events =
            last_ && *last_->events == layers.objects->events() ?
                last_->events :
                std::make_shared<const std::deque<ObjectEvent>>(layers.objects->events());
        next->told = last_ && *last_->told == layers.objects->told() ?
                         last_->told :
                         std::make_shared<const std::vector<ToldThing>>(layers.objects->told());
        if (!in_place || next->objects.size() != last_->objects.size())
        {
            by_id_.clear();
            for (std::uint32_t index = 0; index < next->objects.size(); ++index)
            {
                by_id_.emplace_back(next->objects[index]->id, index);
            }
            std::ranges::sort(by_id_);
        }
    }
    last_     = std::move(next);
    versions_ = now;
    return last_;
}

void SnapshotBuilder::reset()
{
    last_.reset();
    versions_ = {};
    by_id_.clear();
}

const std::shared_ptr<const MappedObject>* SnapshotBuilder::lastCopy(int id) const
{
    const auto found = std::ranges::lower_bound(by_id_, std::pair{ id, std::uint32_t{ 0 } });
    if (!last_ || found == by_id_.end() || found->first != id)
    {
        return nullptr;
    }
    return &last_->objects[found->second];
}

}  // namespace canopy
