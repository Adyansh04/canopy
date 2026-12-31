/**
 * @file room_typing.cpp
 * @brief Naive Bayes room typing and its YAML table.
 */

#include "canopy/rooms/room_typing.hpp"

#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <set>

namespace canopy
{

namespace
{

std::string lowered(std::string text)
{
    std::transform(text.begin(), text.end(), text.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return text;
}

}  // namespace

RoomTypeTable RoomTypeTable::fromYaml(const std::string& path)
{
    const YAML::Node root = YAML::LoadFile(path);
    RoomTypeTable    table;
    table.unlisted = root["unlisted"].as<double>(table.unlisted);
    if (const YAML::Node hallway = root["hallway"])
    {
        auto& rule           = table.hallway;
        rule.max_width       = hallway["max_width"].as<double>(rule.max_width);
        rule.aspect          = hallway["aspect"].as<double>(rule.aspect);
        rule.most_objects    = hallway["most_objects"].as<std::size_t>(rule.most_objects);
        rule.corridor_aspect = hallway["corridor_aspect"].as<double>(rule.corridor_aspect);
        rule.probability     = hallway["probability"].as<double>(rule.probability);
    }

    const YAML::Node types = root["room_types"];
    for (const auto& entry : types)
    {
        table.types.push_back(entry.first.as<std::string>());
        table.priors.push_back(entry.second["prior"].as<double>(1.0));
    }
    for (std::size_t slot = 0; slot < table.types.size(); ++slot)
    {
        const YAML::Node objects = types[table.types[slot]]["objects"];
        for (const auto& object : objects)
        {
            auto& row = table.likelihood[object.first.as<std::string>()];
            row.resize(table.types.size(), table.unlisted);
            row[slot] = object.second.as<double>();
        }
    }
    for (const auto& type : root["open_plan"])
    {
        table.open_plan.push_back(type.as<std::string>());
    }
    for (const auto& group : root["synonyms"])
    {
        const auto word = group.first.as<std::string>();
        for (const auto& other : group.second)
        {
            table.synonyms[lowered(other.as<std::string>())] = word;
        }
    }
    return table;
}

std::string RoomTypeTable::canonical(const std::string& word) const
{
    std::string key   = lowered(word);
    const auto  found = synonyms.find(key);
    return found == synonyms.end() ? key : found->second;
}

std::vector<std::string> RoomTypeTable::withSynonyms(const std::vector<std::string>& words) const
{
    std::set<std::string> all(words.begin(), words.end());
    std::set<std::string> meant;
    for (const std::string& word : words)
    {
        meant.insert(canonical(word));
    }
    all.insert(meant.begin(), meant.end());
    for (const auto& [other, word] : synonyms)
    {
        if (meant.contains(word))
        {
            all.insert(other);
        }
    }
    return { all.begin(), all.end() };
}

RoomTyping classifyRoom(
    const RoomTypeTable& table, const std::vector<std::string>& labels, double length, double width)
{
    std::set<std::string> distinct;
    for (const std::string& label : labels)
    {
        distinct.insert(table.canonical(label));
    }
    const auto& hallway = table.hallway;
    const bool  narrow  = width > 0.0 && width < hallway.max_width;
    if (narrow && (length > hallway.corridor_aspect * width ||
                   (length > hallway.aspect * width && distinct.size() <= hallway.most_objects)))
    {
        return { "hallway", hallway.probability };
    }
    if (table.types.empty())
    {
        return {};
    }

    std::vector<double> score(table.types.size(), 0.0);
    for (std::size_t slot = 0; slot < table.types.size(); ++slot)
    {
        score[slot] = std::log(std::max(table.priors[slot], 1e-6));
    }
    bool evidence = false;
    for (const std::string& label : distinct)
    {
        const auto row = table.likelihood.find(label);
        if (row == table.likelihood.end())
        {
            continue;  // A label the table knows nothing about says nothing about the room.
        }
        evidence = true;
        for (std::size_t slot = 0; slot < table.types.size(); ++slot)
        {
            score[slot] += std::log(std::max(row->second[slot], 1e-6));
        }
    }
    if (!evidence)
    {
        return {};
    }

    const double top   = *std::max_element(score.begin(), score.end());
    double       total = 0.0;
    for (double& value : score)
    {
        value = std::exp(value - top);
        total += value;
    }
    const auto best =
        static_cast<std::size_t>(std::max_element(score.begin(), score.end()) - score.begin());
    return { table.types[best], score[best] / total };
}

std::string_view typeSourceName(TypeSource source)
{
    switch (source)
    {
        case TypeSource::kObjects:
            return "objects";
        case TypeSource::kDescriber:
            return "describer";
        case TypeSource::kOperator:
            return "operator";
        case TypeSource::kNone:
            break;
    }
    return "";
}

TypeSource typeSourceFrom(std::string_view name)
{
    for (const TypeSource source :
         { TypeSource::kObjects, TypeSource::kDescriber, TypeSource::kOperator })
    {
        if (name == typeSourceName(source))
        {
            return source;
        }
    }
    return TypeSource::kNone;
}

bool objectsRetype(
    const RoomTyping& objects, const RoomTyping& current, TypeSource source, double settled)
{
    if (source == TypeSource::kOperator)
    {
        return false;
    }
    if (source == TypeSource::kDescriber)
    {
        return !objects.type.empty() && objects.type != current.type &&
               objects.probability >= std::max(settled, current.probability);
    }
    // The confidence too: a stale low one would send a settled room to the describer.
    return objects.type != current.type || objects.probability != current.probability;
}

std::string roomWord(const std::string& name, const std::string& type)
{
    const std::string_view rest = std::string_view(name).substr(name.starts_with("room ") ? 5 : 0);
    const bool             given =
        name.starts_with("room ") && !rest.empty() &&
        (std::ranges::all_of(rest, [](unsigned char c) { return std::isupper(c) != 0; }) ||
         std::ranges::all_of(rest, [](unsigned char c) { return std::isdigit(c) != 0; }));
    std::string word = (name.empty() || given) && !type.empty() ? type : name;
    std::ranges::replace(word, '_', ' ');
    return word;
}

}  // namespace canopy
