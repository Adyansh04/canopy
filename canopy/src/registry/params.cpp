/**
 * @file params.cpp
 * @brief Parameters of one namespace, and the ones nothing read.
 */

#include "canopy/registry/params.hpp"

#include <utility>

namespace canopy
{

Params::Params(std::string scope, std::map<std::string, ParamValue> values)
  : scope_(std::move(scope))
  , values_(std::move(values))
{}

const ParamValue* Params::find(std::string_view key) const
{
    const auto found = values_.find(std::string(key));
    if (found == values_.end())
    {
        return nullptr;
    }
    read_.insert(found->first);
    return &found->second;
}

std::vector<std::string> Params::unread() const
{
    std::vector<std::string> keys;
    for (const auto& [key, value] : values_)
    {
        if (!read_.contains(key))
        {
            keys.push_back(key);
        }
    }
    return keys;
}

}  // namespace canopy
