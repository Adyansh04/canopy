#ifndef CANOPY__REGISTRY__REGISTRY_HPP_
#define CANOPY__REGISTRY__REGISTRY_HPP_

/**
 * @file registry.hpp
 * @brief Implementations of one interface by type name, filled by explicit calls at configure.
 */

#include <algorithm>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "canopy/registry/params.hpp"

namespace canopy
{

/**
 * @class Registry
 * @brief Makes an @p Interface from a type name and its parameters.
 * @details Filled by explicit add() calls, never by static initialisers (C++ Core Guidelines
 * I.22), so what exists is what configure registered.
 *
 * @tparam Interface The interface every type implements.
 */
template <class Interface>
class Registry
{
public:
    using Factory = std::function<std::unique_ptr<Interface>(const Params&)>;

    /// Adds @p type; a type added twice is a ConfigError.
    void add(std::string type, Factory factory)
    {
        if (!factories_.emplace(type, std::move(factory)).second)
        {
            throw ConfigError("type '" + type + "' is registered twice");
        }
    }

    /**
     * @brief An implementation of @p type made from @p params.
     * @throws ConfigError On an unknown type, or what the factory throws on a bad parameter.
     */
    [[nodiscard]] std::unique_ptr<Interface> make(std::string_view type, const Params& params) const
    {
        const auto factory = factories_.find(std::string(type));
        if (factory == factories_.end())
        {
            std::string known;
            for (const auto& [name, unused] : factories_)
            {
                known += (known.empty() ? "" : ", ") + name;
            }
            throw ConfigError(
                params.scope() + ".type '" + std::string(type) + "' is unknown; known: " + known);
        }
        return factory->second(params);
    }

    /// The registered types, sorted.
    [[nodiscard]] std::vector<std::string> types() const
    {
        std::vector<std::string> names;
        names.reserve(factories_.size());
        for (const auto& [name, unused] : factories_)
        {
            names.push_back(name);
        }
        return names;
    }

private:
    std::map<std::string, Factory> factories_;
};

}  // namespace canopy

#endif  // CANOPY__REGISTRY__REGISTRY_HPP_
