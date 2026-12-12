#ifndef CANOPY_BEHAVIORS__EXPLAINED_HPP_
#define CANOPY_BEHAVIORS__EXPLAINED_HPP_

/**
 * @file explained.hpp
 * @brief Why a tree node last failed, for a runner to report.
 */

#include <string>
#include <utility>

namespace canopy_behaviors
{

/**
 * @class Explained
 * @brief A tree node that can say why it last failed, in the words of what it called.
 * @details Every canopy node is one; a runner that reports failures finds it with a dynamic_cast.
 */
class Explained
{
public:
    Explained()                            = default;
    Explained(const Explained&)            = delete;
    Explained& operator=(const Explained&) = delete;
    Explained(Explained&&)                 = delete;
    Explained& operator=(Explained&&)      = delete;
    virtual ~Explained()                   = default;

    /// Why the node last failed; empty when its latest run has not.
    [[nodiscard]] const std::string& failureText() const { return failure_text_; }

protected:
    void setFailureText(std::string text) { failure_text_ = std::move(text); }

private:
    std::string failure_text_;
};

}  // namespace canopy_behaviors

#endif  // CANOPY_BEHAVIORS__EXPLAINED_HPP_
