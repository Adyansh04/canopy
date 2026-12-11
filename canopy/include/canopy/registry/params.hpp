#ifndef CANOPY__REGISTRY__PARAMS_HPP_
#define CANOPY__REGISTRY__PARAMS_HPP_

/**
 * @file params.hpp
 * @brief One source's or strategy's parameters, as its YAML namespace gave them, without ROS.
 */

#include <cstdint>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace canopy
{

/// A configuration that cannot work: an unknown type, a missing or out-of-range value, a typo.
class ConfigError : public std::runtime_error
{
public:
    using std::runtime_error::runtime_error;
};

/// One parameter's value, in the types ROS parameters have.
using ParamValue = std::variant<
    bool, std::int64_t, double, std::string, std::vector<bool>, std::vector<std::int64_t>,
    std::vector<double>, std::vector<std::string>>;

/**
 * @class Params
 * @brief The parameters under one namespace, such as `source.head_camera.`, and which were read.
 * @details A value of the wrong type is a ConfigError naming the key; an integer is taken where a
 * floating-point value is asked for. unread() lists the keys nothing asked for, which configure
 * refuses as typos.
 */
class Params
{
public:
    /**
     * @param scope  The namespace, for messages: `source.head_camera`.
     * @param values The values by key, the namespace left out.
     */
    Params(std::string scope, std::map<std::string, ParamValue> values);

    /// The value of @p key, or @p fallback when it is not set.
    template <class T>
    [[nodiscard]] T get(std::string_view key, T fallback) const
    {
        const ParamValue* value = find(key);
        return value == nullptr ? std::move(fallback) : as<T>(key, *value);
    }

    /// The value of @p key; a ConfigError when it is not set.
    template <class T>
    [[nodiscard]] T require(std::string_view key) const
    {
        const ParamValue* value = find(key);
        if (value == nullptr)
        {
            throw ConfigError(scope_ + "." + std::string(key) + " is required");
        }
        return as<T>(key, *value);
    }

    /// Whether @p key is set; asking counts as reading it.
    [[nodiscard]] bool has(std::string_view key) const { return find(key) != nullptr; }

    /// Keys that are set and that nothing read, sorted.
    [[nodiscard]] std::vector<std::string> unread() const;

    /// The namespace, for messages.
    [[nodiscard]] const std::string& scope() const { return scope_; }

private:
    [[nodiscard]] const ParamValue* find(std::string_view key) const;

    template <class T>
    [[nodiscard]] T as(std::string_view key, const ParamValue& value) const
    {
        if constexpr (std::is_same_v<T, int>)
        {
            if (const auto* whole = std::get_if<std::int64_t>(&value))
            {
                return static_cast<int>(*whole);
            }
        }
        else
        {
            if (const T* typed = std::get_if<T>(&value))
            {
                return *typed;
            }
            if constexpr (std::is_same_v<T, double>)
            {
                if (const auto* whole = std::get_if<std::int64_t>(&value))
                {
                    return static_cast<double>(*whole);
                }
            }
        }
        throw ConfigError(scope_ + "." + std::string(key) + " has the wrong type");
    }

    std::string                       scope_;
    std::map<std::string, ParamValue> values_;
    mutable std::set<std::string>     read_;
};

}  // namespace canopy

#endif  // CANOPY__REGISTRY__PARAMS_HPP_
