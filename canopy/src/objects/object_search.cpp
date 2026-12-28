/**
 * @file object_search.cpp
 * @brief Finding mapped objects by what a person calls them, or by an embedding of the words.
 */

#include "canopy/objects/object_search.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "canopy/observations/voxel_keys.hpp"

namespace canopy
{
namespace
{

std::string lowered(std::string_view text)
{
    std::string out(text);
    std::ranges::transform(out, out.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return out;
}

bool sameLetter(char a, char b)
{
    return std::tolower(static_cast<unsigned char>(a)) ==
           std::tolower(static_cast<unsigned char>(b));
}

/// The words of @p text, in lower case, split wherever it holds no letter or digit.
std::vector<std::string> wordsOf(std::string_view text)
{
    std::string spaced = lowered(text);
    std::ranges::replace_if(spaced, [](unsigned char c) { return std::isalnum(c) == 0; }, ' ');
    std::istringstream       tokens(spaced);
    std::vector<std::string> words;
    for (std::string token; tokens >> token;)
    {
        words.push_back(std::move(token));
    }
    return words;
}

/// Up to 0.1 for the words of @p asked, distinct, beyond the first that the object's label, name
/// or caption holds: among cubes, all matched by their label, "green cube" puts the one described
/// green first. Under the 0.2 between the scores it is added to, it never lifts a match past one.
double wordBonus(const std::vector<std::string>& asked, const MappedObject& object)
{
    if (asked.size() < 2)
    {
        return 0.0;
    }
    const std::vector<std::string> label   = wordsOf(object.label());
    const std::vector<std::string> name    = wordsOf(object.name);
    const std::vector<std::string> caption = wordsOf(object.caption);
    const auto holds = [](const std::vector<std::string>& words, const std::string& word) {
        return std::ranges::find(words, word) != words.end();
    };
    const auto held = std::ranges::count_if(asked, [&](const std::string& word) {
        return holds(label, word) || holds(name, word) || holds(caption, word);
    });
    return 0.1 * static_cast<double>(std::max<std::ptrdiff_t>(held - 1, 0)) /
           static_cast<double>(asked.size() - 1);
}

}  // namespace

std::string objectId(int id) { return "O" + std::to_string(id); }

bool equalsIgnoringCase(std::string_view a, std::string_view b)
{
    return std::ranges::equal(a, b, sameLetter);
}

bool containsWord(std::string_view haystack, std::string_view needle)
{
    return !needle.empty() && !std::ranges::search(haystack, needle, sameLetter).empty();
}

bool namesNothing(std::string_view query, const std::vector<std::string>& words)
{
    return std::ranges::all_of(wordsOf(query), [&](const std::string& token) {
        return std::ranges::find(words, token) != words.end();
    });
}

std::vector<SearchMatch> searchObjects(
    std::span<const MappedObject* const> candidates, std::string_view query,
    const std::vector<float>& query_embedding, const RoomTypeTable& types,
    const SearchParams& params)
{
    std::vector<SearchMatch> matches;
    // "dustbin" finds what the detector calls a trash can.
    const std::string wanted = types.canonical(std::string(query));
    const bool everything = query_embedding.empty() && namesNothing(query, params.everything_words);
    std::vector<std::string> asked = wordsOf(query);
    std::ranges::sort(asked);
    asked.erase(std::ranges::unique(asked).begin(), asked.end());
    for (const MappedObject* candidate : candidates)
    {
        const MappedObject& object = *candidate;
        double              score  = 0.0;
        // Nothing named is everything there, as "what is in the bedroom" asks.
        if (everything || equalsIgnoringCase(query, objectId(object.id)))
        {
            score = 1.0;
        }
        else if (!query.empty())
        {
            if (types.canonical(object.label()) == wanted || types.canonical(object.name) == wanted)
            {
                score = 1.0;
            }
            else if (
                containsWord(object.label(), query) || containsWord(query, object.label()) ||
                containsWord(object.name, query) || containsWord(object.name, wanted))
            {
                score = 0.8 + wordBonus(asked, object);
            }
            else if (std::ranges::any_of(object.other_names, [&](const std::string& name) {
                         return types.canonical(name) == wanted || containsWord(name, query);
                     }))
            {
                score = 0.7 + wordBonus(asked, object);
            }
            else if (containsWord(object.caption, query))
            {
                score = 0.6 + wordBonus(asked, object);
            }
            else
            {
                // A runner-up label: worth something in proportion to its share of the votes.
                float total = 0.0F;
                float vote  = 0.0F;
                for (const auto& [label, weight] : object.votes)
                {
                    total += weight;
                    vote += types.canonical(label) == wanted ? weight : 0.0F;
                }
                if (total > 0.0F)
                {
                    score = 0.5 * static_cast<double>(vote / total);
                }
            }
        }
        // No embedding on either side is -1, which scores nothing.
        const double cosine = ObjectMap::similarity(query_embedding, object.embedding);
        score               = std::max(
            score,
            std::clamp((cosine - params.embedding_floor) / params.embedding_span, 0.0, 1.0));
        if (score > 0.0)
        {
            matches.push_back({ .object = &object, .score = score });
        }
    }
    bestFirst(matches);
    return matches;
}

void bestFirst(std::vector<SearchMatch>& matches)
{
    // Equal scores go by id, so one query is answered alike every time.
    std::ranges::sort(matches, [](const SearchMatch& a, const SearchMatch& b) {
        return a.score != b.score ? a.score > b.score : a.object->id < b.object->id;
    });
}

const MappedObject* graspedObject(
    std::span<const MappedObject* const> near, std::span<const SearchMatch> named,
    const Eigen::Vector3d& at, const GraspReach& reach)
{
    const auto from_middle = [&at](const MappedObject& object) {
        return (object.centroid - at).norm();
    };
    // To the object itself: a hand in the empty corner of an L-shaped drill's box is not at it.
    const VoxelGrid grid(reach.voxel);
    const auto      from_object = [&at, &grid](const MappedObject& object) {
        double nearest = std::numeric_limits<double>::infinity();
        for (const std::uint64_t key : object.voxels)
        {
            nearest = std::min(nearest, (grid.centre(key) - at).norm());
        }
        return nearest - (0.5 * grid.size());
    };
    // Its middle no farther than a hand reaches, and half of it not much more: what is larger is
    // what the object lay in, such as a crate.
    const auto at_hand = [&](const MappedObject& object) {
        const double half = 0.5 * std::hypot(object.box_size.norm(), object.height());
        return half <= 1.5 * reach.hand && from_object(object) <= 0.5 * reach.hand;
    };
    const auto is_named = [&named](const MappedObject* object) {
        return std::ranges::find(named, object, &SearchMatch::object) != named.end();
    };
    const MappedObject* nearest = nullptr;
    const MappedObject* meant   = nullptr;
    for (const MappedObject* object : near)
    {
        if (!at_hand(*object))
        {
            continue;
        }
        if (nearest == nullptr || from_middle(*object) < from_middle(*nearest))
        {
            nearest = object;
        }
        if (is_named(object) && (meant == nullptr || from_middle(*object) < from_middle(*meant)))
        {
            meant = object;
        }
    }
    if (nearest != nullptr)
    {
        return meant != nullptr && from_middle(*meant) <= from_middle(*nearest) + reach.voxel ?
                   meant :
                   nearest;
    }
    // Of those the words fit as well as the best, the nearest.
    for (const SearchMatch& match : named)
    {
        if (match.score >= named.front().score - kScoreTie &&
            from_middle(*match.object) <= reach.hand + reach.drift &&
            (meant == nullptr || from_middle(*match.object) < from_middle(*meant)))
        {
            meant = match.object;
        }
    }
    return meant;
}

}  // namespace canopy
