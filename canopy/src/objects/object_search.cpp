/**
 * @file object_search.cpp
 * @brief Finding mapped objects by what a person calls them, or by an embedding of the words.
 */

#include "canopy/objects/object_search.hpp"

#include <algorithm>
#include <cctype>
#include <sstream>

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
    std::string spaced = lowered(query);
    std::ranges::replace_if(spaced, [](unsigned char c) { return std::isalnum(c) == 0; }, ' ');
    std::istringstream tokens(spaced);
    std::string        token;
    while (tokens >> token)
    {
        if (std::ranges::find(words, token) == words.end())
        {
            return false;
        }
    }
    return true;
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
                score = 0.8;
            }
            else if (containsWord(object.caption, query))
            {
                score = 0.6;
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
        if (object.state == ObjectState::kStale)
        {
            score *= 0.5;
        }
        if (score > 0.0)
        {
            matches.push_back({ .object = &object, .score = score });
        }
    }
    std::sort(matches.begin(), matches.end(), [](const SearchMatch& a, const SearchMatch& b) {
        return a.score > b.score;
    });
    return matches;
}

}  // namespace canopy
