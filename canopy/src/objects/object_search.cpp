/**
 * @file object_search.cpp
 * @brief Finding mapped objects by what a person calls them, or by an embedding of the words.
 */

#include "canopy/objects/object_search.hpp"

#include <algorithm>
#include <array>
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

/// @p c in lower case; of an umlaut's two bytes, each is what it is.
constexpr char lower(char c)
{
    return c >= 'A' && c <= 'Z' ? static_cast<char>(c + ('a' - 'A')) : c;
}

bool sameLetter(char a, char b) { return lower(a) == lower(b); }

/// What a thing scores whose name only has the word in it.
constexpr double kNamedWithIt = 0.4;

/// The next word of @p text from @p from on, as it is written; empty after the last.
std::string_view nextWord(std::string_view text, std::size_t from)
{
    const auto in_word = [&](std::size_t at) {
        const char c = lower(text[at]);
        return (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') ||
               static_cast<unsigned char>(c) > 127;
    };
    while (from < text.size() && !in_word(from))
    {
        ++from;
    }
    std::size_t end = from;
    while (end < text.size() && in_word(end))
    {
        ++end;
    }
    return text.substr(from, end - from);
}

/// Where in @p text its word @p word ends.
std::size_t endOf(std::string_view text, std::string_view word)
{
    return static_cast<std::size_t>(word.data() - text.data()) + word.size();
}

/// @p word without a plural's ending, if it has one.
std::string_view singularOf(std::string_view word)
{
    const std::size_t size = word.size();
    const bool        s    = size > 2 && lower(word[size - 1]) == 's';
    return word.substr(
        0,
        size - (s ? 1 : 0) - (s && size > 3 && lower(word[size - 2]) == 'e' ? 1 : 0));
}

/// Whether @p one and @p other are the same word, in the singular or the plural.
bool isSameWord(std::string_view one, std::string_view other)
{
    if (one.size() < other.size())
    {
        std::swap(one, other);
    }
    const std::string_view ending = one.substr(other.size());
    return ending.size() <= 2 && equalsIgnoringCase(one.substr(0, other.size()), other) &&
           (ending.empty() || equalsIgnoringCase(ending, "s") || equalsIgnoringCase(ending, "es"));
}

/// Whether @p word is @p kind, or a compound that ends with it.
bool isWord(std::string_view word, std::string_view kind)
{
    // What comes before has to be a word too, and hardly any is shorter: "stool" is no tool.
    constexpr std::size_t kLeastPart = 3;
    if (isSameWord(word, kind))
    {
        return true;
    }
    for (std::size_t part = kLeastPart; part < word.size(); ++part)
    {
        if (isSameWord(word.substr(part), kind))
        {
            return true;
        }
    }
    return false;
}

/// The part of @p name that says what the thing is: up to a "with" or an "on", and less the number
/// or the letter at its end that tells the thing from its like. A "pair of scissors" is scissors.
std::string_view kindPart(std::string_view name)
{
    constexpr std::array<std::string_view, 15> kThen{
        "with", "without", "of",   "on",    "in",     "at",   "by",    "for",
        "from", "to",      "near", "under", "behind", "next", "beside"
    };
    constexpr std::array<std::string_view, 8> kCounts{ "pair",  "set",  "piece",  "bunch",
                                                       "stack", "pile", "couple", "row" };
    const auto                                tells_apart = [](std::string_view word) {
        return word.size() == 1 ||
               std::ranges::all_of(word, [](char c) { return c >= '0' && c <= '9'; });
    };
    // As the "in" of a check-in desk or an in-tray, after a word before it.
    const auto hyphened = [&](std::string_view word) {
        const std::size_t end = endOf(name, word);
        return name[end - word.size() - 1] == '-' || (end < name.size() && name[end] == '-');
    };
    std::size_t      end = 0;
    std::string_view before;  // The word before.
    for (std::string_view word = nextWord(name, 0); !word.empty();
         word                  = nextWord(name, endOf(name, word)))
    {
        const auto is_word = [&](std::string_view other) { return equalsIgnoringCase(word, other); };
        const bool counted =
            is_word("of") && std::ranges::any_of(kCounts, [&](std::string_view of) {
                return isSameWord(before, of);
            });
        if (!before.empty() && !counted && !hyphened(word) && std::ranges::any_of(kThen, is_word))
        {
            break;
        }
        if (before.empty() || !tells_apart(word))
        {
            end = endOf(name, word);
        }
        before = word;
    }
    return name.substr(0, end);
}

/// Words to look for in many texts, of which hardly any has even their letters. It points into the
/// text it is made of.
class Sought
{
public:
    explicit Sought(std::string_view words)
      : words_(words)
    {
        for (std::string_view word = nextWord(words, 0); !word.empty();
             word                  = nextWord(words, endOf(words, word)))
        {
            const std::string_view letters = singularOf(word);
            letters_                       = letters.size() > letters_.size() ? letters : letters_;
        }
    }

    /// As containsWord().
    [[nodiscard]] bool isIn(std::string_view text) const
    {
        return hasLetters(text) && isAmong(text, /*to_end=*/false);
    }

    /// As namesA().
    [[nodiscard]] bool isKindOf(std::string_view name) const
    {
        return hasLetters(name) && isAmong(kindPart(name), /*to_end=*/true);
    }

private:
    [[nodiscard]] bool hasLetters(std::string_view text) const
    {
        return !letters_.empty() && !std::ranges::search(text, letters_, sameLetter).empty();
    }

    /// Whether @p text has the words one after the other; with @p to_end, as its last ones.
    [[nodiscard]] bool isAmong(std::string_view text, bool to_end) const
    {
        const std::string_view first = nextWord(words_, 0);
        for (std::string_view word = nextWord(text, 0); !word.empty();
             word                  = nextWord(text, endOf(text, word)))
        {
            bool        all = isWord(word, first);
            std::size_t end = endOf(text, word);
            for (std::string_view wanted = nextWord(words_, endOf(words_, first));
                 all && !wanted.empty();
                 wanted = nextWord(words_, endOf(words_, wanted)))
            {
                const std::string_view next = nextWord(text, end);
                all                         = !next.empty() && isSameWord(next, wanted);
                end                         = endOf(text, next);
            }
            if (all && (!to_end || nextWord(text, end).empty()))
            {
                return true;
            }
        }
        return false;
    }

    std::string_view words_;
    std::string_view letters_;  // Of the longest of them, in the singular.
};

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

bool containsWord(std::string_view text, std::string_view words)
{
    return Sought(words).isIn(text);
}

bool namesA(std::string_view name, std::string_view kind) { return Sought(kind).isKindOf(name); }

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
    const Sought           sought(query);
    const Sought           sought_as(wanted);
    const std::string_view asks_for = kindPart(query);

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
            const std::string label = object.label();
            const Sought      labelled(label);
            if (types.canonical(label) == wanted || types.canonical(object.name) == wanted)
            {
                score = 1.0;
            }
            else if (
                sought.isKindOf(label) || labelled.isKindOf(asks_for) ||
                sought.isKindOf(object.name) || sought_as.isKindOf(object.name))
            {
                score = 0.8 + wordBonus(asked, object);
            }
            else if (std::ranges::any_of(object.other_names, [&](const std::string& name) {
                         return types.canonical(name) == wanted || sought.isKindOf(name);
                     }))
            {
                score = 0.7 + wordBonus(asked, object);
            }
            else if (sought.isIn(object.caption))
            {
                score = 0.6 + wordBonus(asked, object);
            }
            else
            {
                // A runner-up label: worth something in proportion to its share of the votes.
                float total = 0.0F;
                float vote  = 0.0F;
                for (const auto& [voted, weight] : object.votes)
                {
                    total += weight;
                    vote += types.canonical(voted) == wanted ? weight : 0.0F;
                }
                if (total > 0.0F)
                {
                    score = 0.5 * static_cast<double>(vote / total);
                }
                if (sought.isIn(label) || labelled.isIn(query) || sought.isIn(object.name))
                {
                    score = std::max(score, kNamedWithIt);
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
