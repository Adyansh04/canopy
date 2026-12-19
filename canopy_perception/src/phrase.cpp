/**
 * @file phrase.cpp
 * @brief Detector phrases as ids.
 */

#include "canopy_perception/phrase.hpp"

#include <algorithm>
#include <cctype>

namespace canopy_perception
{

std::string slugify(std::string_view phrase)
{
    std::string out;
    out.reserve(phrase.size());
    for (const char character : phrase)
    {
        const auto raw = static_cast<unsigned char>(character);
        if (std::isalnum(raw) != 0)
        {
            out.push_back(static_cast<char>(std::tolower(raw)));
        }
        else if (!out.empty() && out.back() != '_')
        {
            out.push_back('_');
        }
    }
    while (!out.empty() && out.back() == '_')
    {
        out.pop_back();
    }
    return out;
}

bool isInstanceOf(std::string_view class_id, std::string_view slug)
{
    if (class_id == slug)
    {
        return true;
    }
    if (class_id.size() <= slug.size() + 1 || !class_id.starts_with(slug) ||
        class_id[slug.size()] != '_')
    {
        return false;
    }
    return std::ranges::all_of(class_id.substr(slug.size() + 1), [](char c) {
        return c >= '0' && c <= '9';
    });
}

bool narrows(std::string_view phrase, std::string_view listed)
{
    const std::string words = slugify(phrase);
    const std::string kind  = slugify(listed);
    return !kind.empty() && (words == kind || words.ends_with("_" + kind));
}

}  // namespace canopy_perception
